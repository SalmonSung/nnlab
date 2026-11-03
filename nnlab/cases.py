"""Case ledger. One case = one analysis question worked on by one sub-agent.

cases/<id>/
  case.json        question, hypothesis, task text, agent (frame, self-reported model, VERIFIED model,
                   profile, prompt version), created
  notes.md         the agent's running notebook (handoff file for restarts)
  results/         small result files; results/summary.md is the agent's conclusion
  tools/           exploratory tools written for this case (*.py with a TOOL dict)
  jobs/<job>.json  written by submit() and the launcher: spec, plan (host, GPU type, commit), status
  verdicts/        one file per verdict: tier auto -> review (Fable) -> user; the highest tier wins
  replays/         replay batches and their comparisons

Engineering outcome and scientific result are separate fields: a refuted hypothesis measured with
valid tools is outcome=success, science=refuted.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import core, telemetry

TIER_RANK = {"auto": 0, "review": 1, "user": 2}


def case_dir(cid: str) -> Path:
    return core.ROOT / "cases" / cid


def new(slug: str, question: str, hypothesis: str = "", task: str = "", agent: dict | None = None,
        blind_of: str | None = None, tags: list[str] | None = None, budget_gpu_hours: float | None = None,
        budget_forward_passes: int | None = None) -> dict:
    slug = re.sub(r"[^a-z0-9-]+", "-", slug.lower()).strip("-")[:40]
    cid = f"{core.now_iso()[:10].replace('-', '')}-{slug}"
    base, k = cid, 2
    while case_dir(cid).exists():
        cid, k = f"{base}-{k}", k + 1
    d = case_dir(cid)
    for sub in ("results", "tools", "jobs", "verdicts", "replays"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    agent = dict(agent or {})
    agent.setdefault("model_verified", None)
    rec = {"id": cid, "question": question, "hypothesis": hypothesis, "task": task, "agent": agent,
           "blind_of": blind_of, "tags": tags or [], "budget_gpu_hours": budget_gpu_hours,
           "budget_forward_passes": budget_forward_passes,
           "created": core.now_iso(), "lib_version_at_open": core.lib_version(),
           "commit_at_open": core.head_commit()}
    core.write_json(d / "case.json", rec)
    (d / "notes.md").write_text(f"# {cid}\n\nQuestion: {question}\n\nHypothesis: {hypothesis}\n\n## Log\n")
    telemetry.emit("case", event="new", case=cid, agent=agent)
    return rec


def load(cid: str) -> dict:
    rec = core.read_json(case_dir(cid) / "case.json")
    if rec is None:
        raise FileNotFoundError(f"no case {cid}")
    return rec


def stamp(cid: str, model: str, frame: str | None = None, by: str = "lead") -> dict:
    """Write the VERIFIED model (read by the lead from the session's frames record)."""
    rec = load(cid)
    a = rec["agent"]
    a["model_verified"] = model
    a["model_verified_by"] = by
    if frame:
        a["frame_verified"] = frame
    a["model_mismatch"] = bool(a.get("model_self") and a["model_self"] != model)
    core.write_json(case_dir(cid) / "case.json", rec)
    telemetry.emit("case", event="stamp", case=cid, model=model, mismatch=a["model_mismatch"])
    return rec


def jobs(cid: str) -> list[dict]:
    return [core.read_json(p) for p in sorted((case_dir(cid) / "jobs").glob("*.json"))]


def verdicts(cid: str) -> list[dict]:
    return sorted((core.read_json(p) for p in (case_dir(cid) / "verdicts").glob("*.json")),
                  key=lambda v: (TIER_RANK.get(v["tier"], -1), v["at"]))


def final(cid: str) -> dict | None:
    v = verdicts(cid)
    return v[-1] if v else None


def verdict(cid: str, tier: str, outcome: str, by: str, model: str | None = None, category: str | None = None,
            science: str = "na", notes: str = "") -> dict:
    if tier not in TIER_RANK:
        raise ValueError(f"tier must be one of {list(TIER_RANK)}")
    if outcome not in core.OUTCOMES:
        raise ValueError(f"outcome must be one of {core.OUTCOMES}")
    if outcome == "failure" and category not in core.FAILURE_CATEGORIES:
        raise ValueError(f"a failure needs category in {core.FAILURE_CATEGORIES}")
    if science not in core.SCIENCE:
        raise ValueError(f"science must be one of {core.SCIENCE}")
    prev = final(cid)
    v = {"tier": tier, "outcome": outcome, "category": category, "science": science, "by": by,
         "model": model, "notes": notes, "at": core.now_iso(),
         "overturns": bool(prev and prev["tier"] != tier and
                           (prev["outcome"], prev.get("category")) != (outcome, category)),
         "previous": {k: prev.get(k) for k in ("tier", "outcome", "category")} if prev else None}
    core.write_json(case_dir(cid) / "verdicts" / f"{v['at'].replace(':', '')}_{tier}.json", v)
    telemetry.emit("case", event="verdict", case=cid, **{k: v[k] for k in ("tier", "outcome", "category",
                                                                         "science", "by", "model", "overturns")})
    return v


def autocheck(cid: str) -> dict:
    """Tier-1 mechanical checks. It never decides the science."""
    d = case_dir(cid)
    js = [j for j in jobs(cid) if j]
    problems, warnings = [], []
    real = [j for j in js if not j["spec"].get("selftest")]
    if not real:
        problems.append("no analysis job was run in this case")
    states = {}
    for j in real:
        states[j.get("state", "running")] = states.get(j.get("state", "running"), 0) + 1
    if states.get("running"):
        problems.append(f"{states['running']} job(s) still running or lost")
    failed = [j for j in real if j.get("state") == "failed"]
    done = [j for j in real if j.get("state") == "done"]
    if failed and not done:
        problems.append(f"all {len(failed)} analysis jobs failed")
    elif failed:
        warnings.append(f"{len(failed)} failed job(s) before {len(done)} successful one(s)")
    # library tools used must have a passing selftest at the same code
    passed = {(e.get("tool"), e.get("tool_sha256")) for e in telemetry.iter_events()
              if e.get("kind") == "job_end" and e.get("selftest") and e.get("selftest_pass")}
    for j in done:
        p = j["plan"]
        if p.get("tool_tier") in ("validated", "candidate") and (p["tool"], p.get("tool_sha256")) not in passed:
            warnings.append(f"tool {p['tool']} ({p.get('tool_sha256', '')[:8]}) has no passing selftest at this code")
    if not (d / "results" / "summary.md").exists():
        problems.append("results/summary.md (the agent's conclusion) is missing")
    gpu_h = sum((j.get("status") or {}).get("gpu_hours", 0) for j in js)
    rec = load(cid)
    if rec.get("budget_gpu_hours") and gpu_h > rec["budget_gpu_hours"]:
        warnings.append(f"GPU-hours {gpu_h:.2f} exceed the budget {rec['budget_gpu_hours']}")
    if rec["agent"].get("model_verified") is None:
        warnings.append("model not stamped by the lead yet")
    elif rec["agent"].get("model_mismatch"):
        warnings.append("self-reported model differs from the verified model")
    if not problems:
        outcome, cat = "success", None          # mechanics only; the review tier judges the science
    elif failed and not done:
        outcome, cat = "failure", "infra"       # provisional; the reviewer may re-label (e.g. tool_bug)
    else:
        outcome, cat = "inconclusive", None
    notes = "; ".join(problems + warnings) or "mechanics ok"
    v = verdict(cid, "auto", outcome, by="nnlab-autocheck", category=cat, notes=notes)
    return {"case": cid, "verdict": v, "problems": problems, "warnings": warnings, "gpu_hours": round(gpu_h, 3),
            "jobs": states}


def show(cid: str) -> dict:
    rec = load(cid)
    js = jobs(cid)
    return {**rec, "jobs": [{"job": j["job"], "tool": j["plan"]["tool"], "state": j.get("state"),
                             "host": j["plan"]["host"], "gpus": j["plan"]["gpus"],
                             "gpu_hours": (j.get("status") or {}).get("gpu_hours")} for j in js if j],
            "verdicts": verdicts(cid), "final": final(cid),
            "tools": sorted(p.name for p in (case_dir(cid) / "tools").glob("*.py"))}


def list_cases() -> list[dict]:
    out = []
    base = core.ROOT / "cases"
    for p in sorted(base.glob("*/case.json")) if base.exists() else []:
        rec = core.read_json(p)
        f = final(rec["id"])
        out.append({"id": rec["id"], "question": rec["question"][:80],
                    "model": rec["agent"].get("model_verified") or (rec["agent"].get("model_self") or "?") + "?",
                    "final": f and {k: f[k] for k in ("tier", "outcome", "category", "science")}})
    return out
