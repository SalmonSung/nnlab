"""Replay and regression.

replay start <case> --at pinned   re-submit every finished analysis job of the case with the SAME spec,
                                  the SAME commit (pinned worktree) and the SAME code copy for
                                  exploratory scripts, on the SAME host (same GPU type: seeded random
                                  numbers differ between RTX 4090 and RTX PRO 6000)
replay start <case> --at head     the same, but with the library at HEAD   (= tool regression)
replay check <case> <rid>         compare every numeric leaf of out/*.json, orig vs replay:
                                  |a - b| <= atol + rtol * |a|
regress <tool>                    replay --at head every SUCCESS case that used <tool>
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import cases, core, scheduler, telemetry


def _flatten(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _flatten(v, f"{prefix}[{i}]")
    elif isinstance(x, bool) or x is None or isinstance(x, str):
        yield prefix, x
    elif isinstance(x, (int, float)):
        yield prefix, float(x)


def compare_dirs(a: Path, b: Path, rtol: float, atol: float) -> dict:
    mism, n, worst = [], 0, 0.0
    files = sorted(p.relative_to(a) for p in a.rglob("*.json") if p.name != "selftest.json")
    missing = [str(f) for f in files if not (b / f).exists()]
    for f in files:
        if not (b / f).exists():
            continue
        fa, fb = dict(_flatten(json.load(open(a / f)))), dict(_flatten(json.load(open(b / f))))
        for k, va in fa.items():
            vb = fb.get(k, "<missing>")
            n += 1
            if isinstance(va, float) and isinstance(vb, float):
                if math.isnan(va) and math.isnan(vb):
                    continue
                d = abs(va - vb)
                rel = d / (abs(va) + 1e-12)
                worst = max(worst, rel if abs(va) > atol else 0.0)
                if d > atol + rtol * abs(va):
                    mism.append({"file": str(f), "key": k, "orig": va, "replay": vb})
            elif va != vb:
                mism.append({"file": str(f), "key": k, "orig": va, "replay": vb})
    return {"compared_values": n, "files": len(files), "missing_files": missing,
            "mismatches": mism[:50], "n_mismatch": len(mism), "max_rel_diff": worst,
            "reproduced": n > 0 and not mism and not missing}


def start(cid: str, at: str = "pinned", only_jobs: list[str] | None = None, agent: dict | None = None) -> dict:
    here = core.hostname()
    rid = core.new_id("r")
    items, skipped = [], []
    for j in cases.jobs(cid):
        if not j or j["spec"].get("selftest") or j["spec"].get("replay_of") or j.get("state") != "done":
            continue
        if only_jobs and j["job"] not in only_jobs:
            continue
        if j["plan"]["host"] != here:
            skipped.append({"orig": j["job"], "why": f"ran on {j['plan']['host']} ({j['plan']['gpu_type']}); "
                                                     f"replay it there"})
            continue
        spec = dict(j["spec"])
        spec.update({"replay_of": j["job"], "case": cid, "host": here, "agent": agent or {"role": "replay"}})
        spec["lib_ref"] = j["plan"]["commit"] if at == "pinned" else None
        if spec.get("script"):
            spec["script"] = str(core.RUNS / j["job"] / "code" / Path(j["plan"]["tool_path"]).name)
        if j["plan"]["mode"] == "shard":           # same shard count -> same batch composition per worker
            spec["gpus"] = spec["min_gpus"] = len(j["plan"]["gpus"])
        r = scheduler.submit(spec)
        items.append({"orig": j["job"], "tool": j["plan"]["tool"], "submit": r, "spec": spec})
    rec = {"rid": rid, "case": cid, "at": at, "host": here, "items": items, "skipped": skipped,
           "started": core.now_iso()}
    core.write_json(cases.case_dir(cid) / "replays" / f"{rid}.json", rec)
    return rec


def check(cid: str, rid: str, rtol: float = 1e-4, atol: float = 1e-6) -> dict:
    p = cases.case_dir(cid) / "replays" / f"{rid}.json"
    rec = core.read_json(p)
    if rec is None:
        raise FileNotFoundError(p)
    pending = []
    for it in rec["items"]:
        if it["submit"].get("status") == "busy" and it.get("spec"):   # retry items that found no free GPU
            it["submit"] = scheduler.submit(it["spec"])
        new = it["submit"].get("job")
        if not new:
            it["result"] = {"reproduced": None, "why": f"replay not launched yet: {it['submit'].get('status')} "
                                                       f"{it['submit'].get('why', '')}; run replay check again later"}
            pending.append(it["orig"])
            continue
        st = scheduler.status(new)
        if st["state"] == "running":
            pending.append(new)
            continue
        if st["state"] != "done":
            it["result"] = {"reproduced": False, "why": f"replay job {st['state']}"}
        else:
            it["result"] = compare_dirs(core.RUNS / it["orig"] / "out", core.RUNS / new / "out", rtol, atol)
        telemetry.emit("replay", case=cid, rid=rid, at=rec["at"], orig=it["orig"], job=new, tool=it["tool"],
                       reproduced=it["result"].get("reproduced"), max_rel_diff=it["result"].get("max_rel_diff"))
    rec["pending"] = pending
    rec["checked"] = core.now_iso()
    rec["rtol"], rec["atol"] = rtol, atol
    done = [it["result"].get("reproduced") for it in rec["items"] if "result" in it]
    rec["all_reproduced"] = bool(done) and not pending and all(done)
    core.write_json(p, rec)
    return rec


def regress(tool: str) -> dict:
    out = []
    for c in cases.list_cases():
        f = c["final"]
        if not f or f["outcome"] != "success":
            continue
        used = {j["plan"]["tool"] for j in cases.jobs(c["id"]) if j}
        if tool in used:
            out.append(start(c["id"], at="head", agent={"role": f"regress:{tool}"}))
    return {"tool": tool, "replays": [{"case": r["case"], "rid": r["rid"],
                                       "launched": sum(1 for i in r["items"] if i["submit"]["status"] == "launched"),
                                       "skipped": r["skipped"]} for r in out]}
