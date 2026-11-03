"""Tool library views, releases (CHANGELOG), lessons and agent branches."""
from __future__ import annotations

import json
from pathlib import Path

from . import core, telemetry

TOOLS_DIR = Path("nnlab") / "tools"


# ---- library view -------------------------------------------------------------------------------
def library_tools(root: Path | None = None) -> list[dict]:
    root = Path(root or core.ROOT)
    out = []
    for p in sorted((root / TOOLS_DIR).glob("*.py")):
        if p.stem.startswith("_"):
            continue
        m = core.read_tool_meta(p) or {"name": p.stem}
        m["file"] = str(p.relative_to(root))
        m["problems"] = core.tool_meta_problems(core.read_tool_meta(p), p)
        out.append(m)
    return out


def exploratory_tools() -> list[dict]:
    out = []
    base = core.ROOT / "cases"
    for p in sorted(base.glob("*/tools/*.py")) if base.exists() else []:
        m = core.read_tool_meta(p) or {"name": p.stem}
        m.update({"file": str(p.relative_to(core.ROOT)), "case": p.parent.parent.name, "tier": "exploratory"})
        out.append(m)
    return out


def usage() -> dict:
    u = {}
    for e in telemetry.iter_events():
        if e.get("kind") == "job_end" and not e.get("selftest"):
            r = u.setdefault(e.get("tool"), {"calls": 0, "gpu_hours": 0.0, "last": None})
            r["calls"] += 1
            r["gpu_hours"] += e.get("gpu_hours") or 0
            r["last"] = e["ts"]
    return u


def render_library() -> str:
    u = usage()
    lib = library_tools()
    L = [f"# nnlab tool library (v{core.lib_version()})", "",
         "Tiers: validated = known-answer selftest passes and the lead reviewed it; candidate = proposed for merge;",
         "exploratory = written by a sub-agent for one case, runnable via submit(script=...), not reviewed.", ""]
    for tier in ("validated", "candidate", "deprecated"):
        rows = [m for m in lib if m.get("tier") == tier]
        if not rows:
            continue
        L += [f"## {tier.capitalize()}", "", "| tool | version | purpose | added for | author model | calls | GPU-h |",
              "|---|---|---|---|---|---:|---:|"]
        for m in rows:
            us = u.get(m["name"], {})
            L.append(f"| {m['name']} | {m.get('version')} | {m.get('purpose')} | {m.get('added_for')} | "
                     f"{m.get('author_model')} | {us.get('calls', 0)} | {round(us.get('gpu_hours', 0), 3)} |")
        L.append("")
    ex = exploratory_tools()
    L += ["## Exploratory (per case)", ""]
    if ex:
        L += ["| tool | case | purpose | author model | calls | GPU-h |", "|---|---|---|---|---:|---:|"]
        for m in ex:
            us = u.get("x:" + Path(m["file"]).stem, {})
            L.append(f"| {m.get('name')} | {m['case']} | {m.get('purpose')} | {m.get('author_model')} | "
                     f"{us.get('calls', 0)} | {round(us.get('gpu_hours', 0), 3)} |")
    else:
        L.append("None yet.")
    bad = [p for m in lib for p in m["problems"]]
    if bad:
        L += ["", "## Card problems", ""] + [f"- {p}" for p in bad]
    return "\n".join(L) + "\n"


# ---- releases -------------------------------------------------------------------------------------
def _metas_at(ref: str | None) -> dict[str, dict]:
    if ref is None:
        return {m["name"]: m for m in library_tools()}
    try:
        names = core.git("ls-tree", "--name-only", f"{ref}:{TOOLS_DIR}").splitlines()
    except RuntimeError:
        return {}
    out = {}
    for n in names:
        if n.endswith(".py") and not n.startswith("_"):
            m = core.parse_tool_meta(core.git("show", f"{ref}:{TOOLS_DIR}/{n}")) or {"name": n[:-3]}
            out[m.get("name", n[:-3])] = m
    return out


def last_tag() -> str | None:
    try:
        tags = core.git("tag", "--list", "lib-v*", "--sort=creatordate").splitlines()
    except RuntimeError:
        return None
    return tags[-1] if tags else None


def release(version: str, notes: str) -> dict:
    if core.git("status", "--porcelain", "--", "nnlab").strip():
        raise RuntimeError("nnlab/ has uncommitted changes; commit them first")
    prev = last_tag()
    old, new = (_metas_at(prev) if prev else {}), _metas_at(None)   # first release: everything is new
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed = sorted(n for n in set(new) & set(old) if new[n].get("version") != old[n].get("version")
                     or new[n].get("tier") != old[n].get("tier"))
    deprecated = sorted(n for n in new if new[n].get("tier") == "deprecated" and old.get(n, {}).get("tier") != "deprecated")
    tag = f"lib-v{version}"
    info = {"tag": tag, "version": version, "previous": prev, "date": core.now_iso(), "notes": notes,
            "added": added, "changed": changed, "removed": removed, "deprecated": deprecated,
            "details": {n: {k: new[n].get(k) for k in ("version", "tier", "purpose", "added_for", "author_model")}
                        for n in added + changed}}
    (core.ROOT / "nnlab" / "VERSION").write_text(version + "\n")
    core.write_json(core.ROOT / "releases" / f"{tag}.json", info)
    sec = [f"## {tag} ({info['date'][:10]})", "", notes, ""]
    for n in added:
        d = info["details"][n]
        sec.append(f"- added {n} {d['version']} [{d['tier']}]: {d['purpose']} (for: {d['added_for']}; by {d['author_model']})")
    for n in changed:
        d = info["details"][n]
        sec.append(f"- changed {n} -> {d['version']} [{d['tier']}]: {d['purpose']}")
    for n in removed:
        sec.append(f"- removed {n}")
    cl = core.ROOT / "CHANGELOG.md"
    body = cl.read_text() if cl.exists() else "# nnlab changelog\n\n"
    head, _, rest = body.partition("\n\n")
    cl.write_text(head + "\n\n" + "\n".join(sec) + "\n\n" + rest)
    (core.ROOT / "LIBRARY.md").write_text(render_library())
    core.git("add", "nnlab/VERSION", "CHANGELOG.md", "LIBRARY.md", f"releases/{tag}.json")
    core.git("commit", "-m", f"release {tag}: {notes[:60]}")
    core.git("tag", "-a", tag, "-m", notes)
    telemetry.emit("release", tag=tag, added=added, changed=changed, removed=removed)
    return info


# ---- lessons ------------------------------------------------------------------------------------
LESSONS = Path("lessons") / "lessons.jsonl"


def lessons() -> list[dict]:
    p = core.ROOT / LESSONS
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def lesson_add(text: str, scope: str, source: str, cases: list[str] | None = None,
               learned_from_model: str | None = None, status: str = "candidate") -> dict:
    ls = lessons()
    rec = {"id": f"L{len(ls) + 1:03d}", "text": text, "scope": scope, "source": source, "cases": cases or [],
           "learned_from_model": learned_from_model, "status": status, "added": core.now_iso()}
    p = core.ROOT / LESSONS
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    render_lessons()
    telemetry.emit("lesson", lesson=rec["id"], scope=scope, learned_from_model=learned_from_model)
    return rec


def render_lessons() -> str:
    L = ["# nnlab lessons", "", "Status: candidate = recorded; adopted:<prompt version> = written into that system prompt.", ""]
    for scope in sorted({l["scope"] for l in lessons()}):
        L += [f"## {scope}", ""]
        for l in lessons():
            if l["scope"] == scope:
                src = l["source"] + (f"; cases {', '.join(l['cases'])}" if l["cases"] else "")
                L.append(f"- {l['id']} [{l['status']}] {l['text']} (source: {src}; from model: {l['learned_from_model'] or 'n/a'})")
        L.append("")
    txt = "\n".join(L)
    (core.ROOT / "lessons" / "LESSONS.md").write_text(txt)
    return txt


# ---- agent branches -------------------------------------------------------------------------------
def branch_new(slug: str) -> dict:
    wt = core.WT / slug
    if wt.exists():
        return {"worktree": str(wt), "branch": f"agent/{slug}", "existed": True}
    core.git("worktree", "add", "-b", f"agent/{slug}", str(wt), "HEAD")
    return {"worktree": str(wt), "branch": f"agent/{slug}", "existed": False}


def branch_put(slug: str, rel: str, text: str, append: bool = False) -> dict:
    wt = (core.WT / slug).resolve()
    p = (wt / rel).resolve()
    if not str(p).startswith(str(wt)) or "/.git" in str(p):
        raise ValueError("path escapes the worktree")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a" if append else "w") as f:
        f.write(text)
    return {"ok": True, "path": str(p), "bytes": p.stat().st_size}


def branch_commit(slug: str, message: str, author: str) -> dict:
    wt = core.WT / slug
    core.git("add", "-A", cwd=wt)
    if not core.git("diff", "--cached", "--name-only", cwd=wt):
        return {"ok": False, "why": "nothing to commit"}
    core.git("-c", f"user.name={author}", "commit", "-m", message, cwd=wt)
    return {"ok": True, "commit": core.head_commit(wt)}


def lesson_adopt(ids: list[str], version: str) -> dict:
    ls = lessons()
    for l in ls:
        if l["id"] in ids:
            l["status"] = f"adopted:{version}"
    p = core.ROOT / LESSONS
    p.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in ls))
    render_lessons()
    return {"adopted": [l["id"] for l in ls if l["id"] in ids], "version": version}


def branch_check(slug: str) -> dict:
    wt = core.WT / slug
    changed = core.git("diff", "--name-only", f"{core.MAIN}...agent/{slug}").splitlines() + \
        core.git("status", "--porcelain", cwd=wt).splitlines()
    tool_files = sorted({c.split()[-1] for c in changed if c.split()[-1].startswith(str(TOOLS_DIR)) and c.endswith(".py")})
    probs = {}
    for t in tool_files:
        p = wt / t
        if p.exists():
            probs[t] = core.tool_meta_problems(core.read_tool_meta(p), p)
    uncommitted = bool(core.git("status", "--porcelain", cwd=wt).strip())
    rec = {"slug": slug, "branch": f"agent/{slug}", "head": core.head_commit(wt), "tool_files": tool_files,
           "problems": probs, "uncommitted": uncommitted, "checked": core.now_iso(),
           "ready": not uncommitted and not any(probs.values())}
    core.write_json(core.ROOT / "reviews" / f"{slug}.json", rec)
    return rec


def branch_merge(slug: str, reviewer: str) -> dict:
    chk = branch_check(slug)
    if not chk["ready"]:
        return {"merged": False, "why": chk}
    core.git("merge", "--no-ff", f"agent/{slug}", "-m", f"merge agent/{slug} (reviewed by {reviewer})")
    return {"merged": True, "commit": core.head_commit(), "tools": chk["tool_files"]}
