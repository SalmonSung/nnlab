"""nnlab command line. Every command prints ONE JSON object on the last line (the client parses it)."""
from __future__ import annotations

import argparse
import re
import base64
import json
import os
import sys
from pathlib import Path

from . import cases, core, gpus, library, replay, scheduler, stats, telemetry


def _out(obj):
    print(json.dumps(obj, ensure_ascii=False, default=str))


def _spec(a) -> dict:
    if a.b64:
        return json.loads(base64.b64decode(a.b64).decode())
    if a.json:
        return json.loads(a.json)
    return json.load(open(a.file))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nnlab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit"); s.add_argument("--b64"); s.add_argument("--json"); s.add_argument("--file")
    s = sub.add_parser("stage"); s.add_argument("name"); s.add_argument("--b64", required=True)
    s.add_argument("--append", action="store_true")
    s = sub.add_parser("status"); s.add_argument("job")
    s = sub.add_parser("cancel"); s.add_argument("job")
    sub.add_parser("gpus")
    s = sub.add_parser("cat"); s.add_argument("path"); s.add_argument("--offset", type=int, default=0)
    s.add_argument("--len", type=int, default=45000)
    s = sub.add_parser("ls"); s.add_argument("path")
    s = sub.add_parser("case"); cs = s.add_subparsers(dest="sub", required=True)
    c = cs.add_parser("new"); c.add_argument("--b64", required=True)
    c = cs.add_parser("stamp"); c.add_argument("id"); c.add_argument("--model", required=True)
    c.add_argument("--frame"); c.add_argument("--by", default="lead")
    c = cs.add_parser("verdict"); c.add_argument("id"); c.add_argument("--tier", required=True)
    c.add_argument("--outcome", required=True); c.add_argument("--by", required=True); c.add_argument("--model")
    c.add_argument("--category"); c.add_argument("--science", default="na"); c.add_argument("--notes", default="")
    c = cs.add_parser("autocheck"); c.add_argument("id")
    c = cs.add_parser("show"); c.add_argument("id")
    cs.add_parser("list")
    c = cs.add_parser("note"); c.add_argument("id"); c.add_argument("--b64", required=True)
    c = cs.add_parser("put"); c.add_argument("id"); c.add_argument("rel"); c.add_argument("--b64", required=True)
    c.add_argument("--append", action="store_true")
    s = sub.add_parser("replay"); rs = s.add_subparsers(dest="sub", required=True)
    r = rs.add_parser("start"); r.add_argument("case"); r.add_argument("--at", default="pinned", choices=["pinned", "head"])
    r = rs.add_parser("check"); r.add_argument("case"); r.add_argument("rid")
    r.add_argument("--rtol", type=float, default=1e-4); r.add_argument("--atol", type=float, default=1e-6)
    s = sub.add_parser("regress"); s.add_argument("tool")
    s = sub.add_parser("stats"); s.add_argument("--by", choices=["model", "host"]); s.add_argument("--write", action="store_true")
    s = sub.add_parser("library"); s.add_argument("--write", action="store_true")
    s = sub.add_parser("release"); s.add_argument("version"); s.add_argument("--notes", required=True)
    s = sub.add_parser("lesson"); ls = s.add_subparsers(dest="sub", required=True)
    l = ls.add_parser("add"); l.add_argument("--b64", required=True)
    ls.add_parser("list")
    l = ls.add_parser("adopt"); l.add_argument("version"); l.add_argument("ids", nargs="+")
    s = sub.add_parser("branch"); bs = s.add_subparsers(dest="sub", required=True)
    b = bs.add_parser("new"); b.add_argument("slug")
    b = bs.add_parser("check"); b.add_argument("slug")
    b = bs.add_parser("merge"); b.add_argument("slug"); b.add_argument("--reviewer", required=True)
    b = bs.add_parser("put"); b.add_argument("slug"); b.add_argument("rel"); b.add_argument("--b64", required=True)
    b.add_argument("--append", action="store_true")
    b = bs.add_parser("commit"); b.add_argument("slug"); b.add_argument("--message", required=True)
    b.add_argument("--author", default="nnlab analyst")
    s = sub.add_parser("probe-pack"); s.add_argument("cases", nargs="+")
    s = sub.add_parser("sync"); s.add_argument("--message", default="data sync")
    a = ap.parse_args(argv)

    if a.cmd == "submit":
        return _out(scheduler.submit(_spec(a)))
    if a.cmd == "stage":   # large submit specs travel in chunks (ssh argument limit), then `submit --file`
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.name):
            return _out({"error": "bad stage name"})
        d = core.RUNS / "_staging"
        d.mkdir(parents=True, exist_ok=True)
        f = d / a.name
        with open(f, "ab" if a.append else "wb") as fh:
            fh.write(base64.b64decode(a.b64))
        return _out({"ok": True, "path": str(f), "size": f.stat().st_size})
    if a.cmd == "status":
        return _out(scheduler.status(a.job))
    if a.cmd == "cancel":
        return _out(scheduler.cancel(a.job))
    if a.cmd == "gpus":
        snap = gpus.snapshot()
        return _out({"host": snap["host"], "gpu_type": snap["gpu_type"], "n_gpus": snap["n_gpus"], "free": snap["free"],
                     "gpus": [{k: g[k] for k in ("index", "state", "who", "mem_used_mib", "mem_total_gb")} for g in snap["gpus"]],
                     "weights": sorted(p.name for p in core.WEIGHTS.iterdir()) if core.WEIGHTS.exists() else []})
    if a.cmd in ("cat", "ls"):
        p = Path(a.path)
        if not p.is_absolute():
            job, _, rel = a.path.partition(":")
            p = core.RUNS / job / rel if rel else core.RUNS / job
        allowed = (core.RUNS, core.ROOT, core.WT)
        if not any(str(p.resolve()).startswith(str(x.resolve())) for x in allowed):
            return _out({"error": f"only files under {[str(x) for x in allowed]}"})
        if a.cmd == "ls":
            return _out({"path": str(p), "entries": sorted(
                [str(q.relative_to(p)) + ("/" if q.is_dir() else f" {q.stat().st_size}") for q in p.rglob("*")])[:500]})
        if not p.exists():
            return _out({"error": f"no such file: {p}"})
        size = p.stat().st_size
        with open(p, "rb") as f:
            f.seek(a.offset)
            chunk = f.read(a.len)
        return _out({"path": str(p), "size": size, "offset": a.offset, "b64": base64.b64encode(chunk).decode()})
    if a.cmd == "case":
        if a.sub == "new":
            d = json.loads(base64.b64decode(a.b64).decode())
            return _out(cases.new(**d))
        if a.sub == "stamp":
            return _out(cases.stamp(a.id, a.model, a.frame, a.by))
        if a.sub == "verdict":
            return _out(cases.verdict(a.id, a.tier, a.outcome, a.by, a.model, a.category, a.science, a.notes))
        if a.sub == "autocheck":
            return _out(cases.autocheck(a.id))
        if a.sub == "show":
            return _out(cases.show(a.id))
        if a.sub == "list":
            return _out({"cases": cases.list_cases()})
        if a.sub in ("note", "put"):
            text = base64.b64decode(a.b64).decode()
            rel = "notes.md" if a.sub == "note" else a.rel
            p = (cases.case_dir(a.id) / rel).resolve()
            if not str(p).startswith(str(cases.case_dir(a.id).resolve())):
                return _out({"error": "path escapes the case dir"})
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a" if (a.sub == "note" or a.append) else "w") as f:
                f.write(text if a.sub == "put" else f"\n- [{core.now_iso()[:16]}] {text}")
            return _out({"ok": True, "path": str(p), "bytes": p.stat().st_size})
    if a.cmd == "replay":
        if a.sub == "start":
            return _out(replay.start(a.case, at=a.at))
        return _out(replay.check(a.case, a.rid, a.rtol, a.atol))
    if a.cmd == "regress":
        return _out(replay.regress(a.tool))
    if a.cmd == "stats":
        s_ = stats.compute(a.by)
        md = stats.to_markdown(s_)
        if a.write:
            name = f"stats_{core.now_iso()[:10]}" + (f"_by_{a.by}" if a.by else "")
            (core.ROOT / "reports").mkdir(exist_ok=True)
            (core.ROOT / "reports" / f"{name}.md").write_text(md)
            core.write_json(core.ROOT / "reports" / f"{name}.json", s_)
        return _out({"stats": s_, "markdown": md})
    if a.cmd == "library":
        md = library.render_library()
        if a.write:
            (core.ROOT / "LIBRARY.md").write_text(md)
        return _out({"markdown": md, "tools": library.library_tools(), "exploratory": library.exploratory_tools()})
    if a.cmd == "release":
        return _out(library.release(a.version, a.notes))
    if a.cmd == "lesson":
        if a.sub == "add":
            return _out(library.lesson_add(**json.loads(base64.b64decode(a.b64).decode())))
        if a.sub == "adopt":
            return _out(library.lesson_adopt(a.ids, a.version))
        return _out({"lessons": library.lessons()})
    if a.cmd == "branch":
        if a.sub == "new":
            return _out(library.branch_new(a.slug))
        if a.sub == "check":
            return _out(library.branch_check(a.slug))
        if a.sub == "put":
            return _out(library.branch_put(a.slug, a.rel, base64.b64decode(a.b64).decode(), a.append))
        if a.sub == "commit":
            return _out(library.branch_commit(a.slug, a.message, a.author))
        return _out(library.branch_merge(a.slug, a.reviewer))
    if a.cmd == "probe-pack":
        packs = []
        for cid in a.cases:
            rec = cases.load(cid)
            packs.append({"case": cid, "question": rec["question"], "hypothesis": rec["hypothesis"],
                          "task": rec["task"], "final": cases.final(cid), "agent": rec["agent"]})
        return _out({"probe_pack": packs})
    if a.cmd == "sync":
        (core.ROOT / "LIBRARY.md").write_text(library.render_library())
        core.git("add", "--", *[p for p in ("cases", "telemetry", "lessons", "reports", "reviews", "LIBRARY.md")
                                if (core.ROOT / p).exists()])
        if core.git("diff", "--cached", "--name-only"):
            core.git("commit", "-m", a.message)
        return _out({"commit": core.head_commit()})


if __name__ == "__main__":
    sys.exit(main())
