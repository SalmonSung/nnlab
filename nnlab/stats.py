"""nnlab stats: usage, GPU-hours, release cadence, case outcomes; pooled or split by model/host.

Model of a job/case = the model the LEAD stamped from the frames record (case.agent.model_verified);
if a case is not stamped yet, the sub-agent's self-report is used and marked with a trailing '?'.
Jobs submitted outside a case (lead smoke tests, selftests) count under 'lead/none'.
"""
from __future__ import annotations

import collections
import statistics
from pathlib import Path

from . import cases, core, telemetry

SMALL_N = 5


def _case_models() -> dict[str, str]:
    out = {}
    base = core.ROOT / "cases"
    for p in base.glob("*/case.json") if base.exists() else []:
        r = core.read_json(p) or {}
        a = r.get("agent", {})
        out[r.get("id")] = a.get("model_verified") or ((a.get("model_self") or "unknown") + "?")
    return out


def _model_of(ev: dict, cm: dict) -> str:
    if ev.get("case") and ev["case"] in cm:
        return cm[ev["case"]]
    m = (ev.get("agent") or {}).get("model_self")
    return (m + "?") if m else "lead/none"


def releases() -> list[dict]:
    try:
        raw = core.git("for-each-ref", "--sort=creatordate", "--format=%(refname:short)|%(creatordate:iso-strict)",
                       "refs/tags/lib-v*")
    except RuntimeError:
        return []
    out = []
    prev = None
    for line in raw.splitlines():
        tag, date = line.split("|")
        info = core.read_json(core.ROOT / "releases" / f"{tag}.json", {})
        d = core.parse_iso(date)
        out.append({"tag": tag, "date": date, "days_since_prev": round((d - prev).total_seconds() / 86400, 2)
                    if prev else None, "added": info.get("added", []), "changed": info.get("changed", []),
                    "deprecated": info.get("deprecated", [])})
        prev = d
    return out


def compute(by: str | None = None) -> dict:
    cm = _case_models()
    evs = list(telemetry.iter_events())
    tools = collections.defaultdict(lambda: {"calls": 0, "selftests": 0, "selftest_pass": 0, "ok": 0, "failed": 0,
                                             "gpu_hours": 0.0, "walls": [], "hosts": collections.Counter(),
                                             "by": collections.defaultdict(lambda: {"calls": 0, "gpu_hours": 0.0}),
                                             "tier": None, "last": None})
    submits = collections.defaultdict(collections.Counter)
    reject_why = collections.Counter()
    replays = collections.defaultdict(lambda: [0, 0])
    thr = collections.defaultdict(lambda: {"jobs": 0, "tokens_out": 0, "tokens_in": 0, "gpu_s": 0.0, "gen_s": 0.0, "tok_gen_timed": 0})
    for e in evs:
        k = e.get("kind")
        if k == "job_end":
            t = tools[e.get("tool", "?")]
            t["tier"] = e.get("tool_tier") or t["tier"]
            t["last"] = e["ts"]
            if e.get("selftest"):
                t["selftests"] += 1
                t["selftest_pass"] += int(bool(e.get("selftest_pass")))
                t["gpu_hours"] += e.get("gpu_hours") or 0
                continue
            t["gpu_hours"] += e.get("gpu_hours") or 0      # GPU-hours include replays: they are real cost
            if e.get("replay_of"):
                t["replay_calls"] = t.get("replay_calls", 0) + 1
                continue
            t["calls"] += 1
            t["ok" if e.get("status") == "done" else "failed"] += 1
            c = e.get("counters") or {}
            if e.get("status") == "done" and (c.get("tokens_out") or c.get("tokens_in")):
                key = (e.get("tool"), e.get("gpu_type"), e.get("backend") or (e.get("labels") or {}).get("backend") or "?",
                       _model_of(e, cm) if by == "model" else "")
                T = thr[key]
                T["jobs"] += 1
                T["tokens_out"] += c.get("tokens_out", 0)
                T["tokens_in"] += c.get("tokens_in", 0)
                T["gpu_s"] += (e.get("wall_s") or 0) * max(e.get("n_gpus") or 1, 1)
                if c.get("gen_seconds"):          # summed over shards = GPU-seconds spent generating
                    T["gen_s"] += c["gen_seconds"]
                    T["tok_gen_timed"] += c.get("tokens_out", 0)
            t["walls"].append(e.get("wall_s") or 0)
            t["hosts"][e.get("host")] += 1
            if by:
                g = _model_of(e, cm) if by == "model" else e.get("host")
                t["by"][g]["calls"] += 1
                t["by"][g]["gpu_hours"] += e.get("gpu_hours") or 0
        elif k == "submit":
            submits[e.get("host")][e.get("status")] += 1
            if e.get("status") == "rejected":
                reject_why[(e.get("why") or "")[:90]] += 1
        elif k == "replay":
            key = _model_of(e, cm) if by == "model" else "all"
            replays[key][0] += int(bool(e.get("reproduced")))
            replays[key][1] += 1
    tool_rows = []
    for name, t in tools.items():
        tool_rows.append({"tool": name, "tier": t["tier"], "calls": t["calls"], "ok": t["ok"], "failed": t["failed"],
                          "selftests": f"{t['selftest_pass']}/{t['selftests']}",
                          "gpu_hours": round(t["gpu_hours"], 3),
                          "median_wall_min": round(statistics.median(t["walls"]) / 60, 2) if t["walls"] else None,
                          "hosts": dict(t["hosts"]), "last_used": t["last"],
                          "by": {g: {"calls": v["calls"], "gpu_hours": round(v["gpu_hours"], 3)}
                                 for g, v in t["by"].items()}})
    tool_rows.sort(key=lambda r: -r["gpu_hours"])
    # cases ------------------------------------------------------------------------------------
    grp = collections.defaultdict(lambda: {"n": 0, "outcome": collections.Counter(), "category": collections.Counter(),
                                           "science": collections.Counter(), "overturned": 0, "gpu_hours": 0.0,
                                           "exploratory_tools": 0})
    for c in cases.list_cases():
        g = c["model"] if by == "model" else "all"
        G = grp[g]
        G["n"] += 1
        vs = cases.verdicts(c["id"])
        f = vs[-1] if vs else None
        G["outcome"][f["outcome"] if f else "open"] += 1
        if f and f.get("category"):
            G["category"][f["category"]] += 1
        if f:
            G["science"][f.get("science", "na")] += 1
        G["overturned"] += sum(1 for v in vs if v.get("overturns"))
        G["gpu_hours"] += sum(((j or {}).get("status") or {}).get("gpu_hours", 0) for j in cases.jobs(c["id"]))
        G["exploratory_tools"] += len(list((cases.case_dir(c["id"]) / "tools").glob("*.py")))
    case_rows = {g: {"n": v["n"], "small_n": v["n"] < SMALL_N, "outcome": dict(v["outcome"]),
                     "success_rate": round(v["outcome"]["success"] / v["n"], 3) if v["n"] else None,
                     "failure_categories": dict(v["category"]), "science": dict(v["science"]),
                     "verdict_overturns": v["overturned"], "gpu_hours": round(v["gpu_hours"], 3),
                     "exploratory_tools_written": v["exploratory_tools"]} for g, v in grp.items()}
    lessons = collections.Counter()
    lp = core.ROOT / "lessons" / "lessons.jsonl"
    if lp.exists():
        import json
        for line in lp.read_text().splitlines():
            if line.strip():
                lessons[json.loads(line).get("learned_from_model") or "n/a"] += 1
    rel = releases()
    gaps = [r["days_since_prev"] for r in rel if r["days_since_prev"] is not None]
    return {"generated": core.now_iso(), "by": by, "lib_version": core.lib_version(),
            "tools": tool_rows, "submits": {h: dict(c) for h, c in submits.items()},
            "top_reject_reasons": reject_why.most_common(8),
            "releases": rel, "mean_days_between_releases": round(statistics.mean(gaps), 2) if gaps else None,
            "cases": case_rows, "replays": {g: {"reproduced": a, "total": b} for g, (a, b) in replays.items()},
            "lessons_by_source_model": dict(lessons),
            "throughput": [{"tool": k[0], "gpu_type": k[1], "backend": k[2], "model": k[3] or None, "jobs": v["jobs"],
                            "tokens_out": v["tokens_out"], "tokens_in": v["tokens_in"],
                            "gen_tok_per_s_per_gpu": round(v["tokens_out"] / v["gpu_s"], 1) if v["gpu_s"] and v["tokens_out"] else None,
                            "read_tok_per_s_per_gpu": round(v["tokens_in"] / v["gpu_s"], 1) if v["gpu_s"] and v["tokens_in"] else None,
                            "pure_gen_tok_per_s_per_gpu": round(v["tok_gen_timed"] / v["gen_s"], 1) if v["gen_s"] else None}
                           for k, v in sorted(thr.items(), key=lambda kv: str(kv[0]))]}


def to_markdown(s: dict) -> str:
    L = [f"# nnlab stats ({s['generated'][:16]}, lib {s['lib_version']}" + (f", split by {s['by']})" if s["by"] else ")"), ""]
    L += ["## Tools (sorted by GPU-hours)", "",
          "| tool | tier | calls | ok/failed | selftests pass | GPU-h | median wall (min) | hosts | last used |",
          "|---|---|---:|---|---|---:|---:|---|---|"]
    for r in s["tools"]:
        L.append(f"| {r['tool']} | {r['tier']} | {r['calls']} | {r['ok']}/{r['failed']} | {r['selftests']} | "
                 f"{r['gpu_hours']} | {r['median_wall_min']} | {', '.join(f'{h}:{n}' for h, n in r['hosts'].items())} | "
                 f"{(r['last_used'] or '')[:16]} |")
    if s["by"]:
        L += ["", f"### GPU-hours and calls per tool, by {s['by']}", "", f"| tool | {s['by']} | calls | GPU-h |", "|---|---|---:|---:|"]
        for r in s["tools"]:
            for g, v in sorted(r["by"].items()):
                L.append(f"| {r['tool']} | {g} | {v['calls']} | {v['gpu_hours']} |")
    L += ["", "## Token throughput (tokens per GPU-second, finished jobs)", ""]
    if s.get("throughput"):
        bm = s["by"] == "model"
        L += ["| tool | GPU type | backend | " + ("model | " if bm else "") + "jobs | generated tok | read tok | gen tok/s/GPU (end to end) | gen tok/s/GPU (generation only) | read tok/s/GPU |",
              "|---|---|---|" + ("---|" if bm else "") + "---:|---:|---:|---:|---:|---:|"]
        for r in s["throughput"]:
            L.append(f"| {r['tool']} | {r['gpu_type']} | {r['backend']} | " + (f"{r['model']} | " if bm else "") +
                     f"{r['jobs']} | {r['tokens_out']} | {r['tokens_in']} | {r['gen_tok_per_s_per_gpu']} | {r['pure_gen_tok_per_s_per_gpu']} | {r['read_tok_per_s_per_gpu']} |")
    else:
        L.append("No token counters reported yet.")
    L += ["", "## Submit decisions per host", "", "| host | launched | busy | rejected |", "|---|---:|---:|---:|"]
    for h, c in sorted(s["submits"].items()):
        L.append(f"| {h} | {c.get('launched', 0)} | {c.get('busy', 0)} | {c.get('rejected', 0)} |")
    if s["top_reject_reasons"]:
        L += ["", "Top reject reasons:"] + [f"- {n} x {w}" for w, n in s["top_reject_reasons"]]
    L += ["", "## Library releases", ""]
    if s["releases"]:
        L += ["| tag | date | days since previous | added | changed | deprecated |", "|---|---|---:|---|---|---|"]
        for r in s["releases"]:
            L.append(f"| {r['tag']} | {r['date'][:16]} | {r['days_since_prev'] if r['days_since_prev'] is not None else '-'} | "
                     f"{', '.join(r['added']) or '-'} | {', '.join(r['changed']) or '-'} | {', '.join(r['deprecated']) or '-'} |")
        L.append(f"\nMean days between releases: {s['mean_days_between_releases']}")
    else:
        L.append("No releases yet.")
    L += ["", "## Cases" + (f" by {s['by']}" if s["by"] == "model" else ""), "",
          "| group | n | success rate | outcomes | failure categories | science | overturns | GPU-h | exploratory tools |",
          "|---|---:|---:|---|---|---|---:|---:|---:|"]
    for g, v in sorted(s["cases"].items()):
        flag = " (n<5: do not compare)" if v["small_n"] else ""
        L.append(f"| {g}{flag} | {v['n']} | {v['success_rate']} | {v['outcome']} | {v['failure_categories'] or '-'} | "
                 f"{v['science']} | {v['verdict_overturns']} | {v['gpu_hours']} | {v['exploratory_tools_written']} |")
    L += ["", "## Replays", ""] + [f"- {g}: {v['reproduced']}/{v['total']} reproduced" for g, v in s["replays"].items()] \
        if s["replays"] else ["", "## Replays", "", "None yet."]
    L += ["", "## Lessons by source model", ""] + ([f"- {m}: {n}" for m, n in s["lessons_by_source_model"].items()] or ["None yet."])
    return "\n".join(L) + "\n"
