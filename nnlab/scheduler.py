"""submit(): the only call an analysis sub-agent needs.

It runs ON the target node (the client reaches it over ssh). It decides, under the node lock:
  launched  -> GPUs reserved, launcher started in the background (setsid), job dir created
  busy      -> not enough free GPUs now; retry_after_s says when to try again (no queue)
  rejected  -> this node can never run the spec (bad spec, weights missing, card too small)
It never moves a job to another node; the client attaches the other node's status for the agent.
"""
from __future__ import annotations

import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import core, gpus, telemetry

SPEC_DEFAULTS = {
    "tool": None, "script": None, "args": {}, "selftest": False,
    "parallel": "single", "gpus": 1, "min_gpus": 1, "gpu_mem_gb": None,
    "model": None, "host": core.DEFAULT_HOST, "case": None, "lib_ref": None,
    "branch": None, "est_minutes": None, "cpus": 8, "agent": {}, "replay_of": None, "note": "",
}


def _reply(status: str, spec: dict, **kw) -> dict:
    out = {"status": status, "host": core.hostname(), **kw}
    telemetry.emit("submit", status=status, tool=_tool_label(spec), case=spec.get("case"),
                   parallel=spec.get("parallel"), agent=spec.get("agent", {}),
                   why=kw.get("why"), job=kw.get("job"), retry_after_s=kw.get("retry_after_s"))
    return out


def _tool_label(spec: dict) -> str:
    if spec.get("tool"):
        return spec["tool"]
    if spec.get("script"):
        return "x:" + Path(spec["script"]).stem
    return "?"


def pin_code(ref: str | None, branch: str | None) -> tuple[Path, str]:
    """A read-only git worktree at the exact commit, so later commits never change a running job."""
    src = core.WT / branch if branch else core.ROOT
    commit = core.git("rev-parse", ref or "HEAD", cwd=src)
    pin = core.WT / "_pin" / commit[:12]
    if not (pin / "nnlab").exists():
        pin.parent.mkdir(parents=True, exist_ok=True)
        try:
            core.git("worktree", "add", "--detach", str(pin), commit, cwd=core.ROOT)
        except RuntimeError:
            if not (pin / "nnlab").exists():
                raise
    return pin, commit


def _weights_gb(model_dir: Path) -> float:
    return sum(p.stat().st_size for p in model_dir.rglob("*.safetensors")) / 1e9


def _median_minutes(tool: str) -> float | None:
    w = [e["wall_s"] / 60 for e in telemetry.iter_events() if e.get("kind") == "job_end"
         and e.get("tool") == tool and e.get("wall_s")]
    return statistics.median(w) if w else None


def _retry_after(snap: dict, tool: str) -> int:
    now = time.time()
    ends = []
    for g in snap["gpus"]:
        r = g.get("reservation")
        if r:
            if r.get("est_end"):
                ends.append(max(60, r["est_end"] - now))
            else:
                m = _median_minutes(tool)
                ends.append(60 * (m or 10))
    if ends:
        return int(min(7200, max(60, min(ends))))
    if any(g["state"] == "other_user" for g in snap["gpus"]):
        return 1800
    return 600


def submit(spec_in: dict) -> dict:
    spec = {**SPEC_DEFAULTS, **(spec_in or {})}
    spec["args"] = dict(spec.get("args") or {})
    here = core.hostname()
    # ---- static checks: rejected ----------------------------------------------------------
    if spec["host"] not in (here, None, "auto"):
        return _reply("rejected", spec, why=f"spec.host={spec['host']} but this is {here}")
    if spec["parallel"] not in core.PARALLEL_MODES:
        return _reply("rejected", spec, why=f"parallel must be one of {core.PARALLEL_MODES}")
    if bool(spec["tool"]) == bool(spec["script"]):
        return _reply("rejected", spec, why="give exactly one of tool= (library) or script= (exploratory .py)")
    try:
        code_root, commit = pin_code(spec["lib_ref"], spec["branch"])
    except RuntimeError as e:
        return _reply("rejected", spec, why=f"cannot pin code: {e}")
    if spec["tool"]:
        tool_file = code_root / "nnlab" / "tools" / f"{spec['tool']}.py"
        if not tool_file.exists():
            avail = sorted(p.stem for p in (code_root / "nnlab" / "tools").glob("*.py") if p.stem != "__init__")
            return _reply("rejected", spec, why=f"unknown tool {spec['tool']}; library has {avail}")
    else:
        tool_file = Path(os.path.expanduser(spec["script"]))
        if not tool_file.exists():
            return _reply("rejected", spec, why=f"script not found: {tool_file}")
    meta = core.read_tool_meta(tool_file) or {}
    if spec["script"]:
        meta = {**meta, "tier": "exploratory"}
        probs = [p for p in core.tool_meta_problems(meta, tool_file) if "tool card" not in p and "selftest" not in p]
        if probs:
            return _reply("rejected", spec, why="exploratory tool needs a literal TOOL dict and run(): " + "; ".join(probs))
    if spec["selftest"] and "def selftest(" not in tool_file.read_text():
        return _reply("rejected", spec, why=f"{tool_file.name} has no selftest(ctx)")
    if spec["case"] and spec["parallel"] != "cpu" and not spec["selftest"]:
        crec = core.read_json(core.ROOT / "cases" / spec["case"] / "case.json", {}) or {}
        budget = crec.get("budget_forward_passes")
        if budget is not None:
            used = sum(1 for p in (core.ROOT / "cases" / spec["case"] / "jobs").glob("*.json")
                       if (lambda j: j and j["spec"].get("parallel") != "cpu" and not j["spec"].get("selftest")
                           and not j["spec"].get("replay_of"))(core.read_json(p)))
            if used >= int(budget):
                return _reply("rejected", spec, why=f"forward-pass budget exhausted: {used}/{budget} GPU jobs used in case "
                                                    f"{spec['case']} (CPU jobs are not counted)")
            spec["pass_index"] = used + 1
    model = spec["model"] or spec["args"].get("model")
    need_gb = spec["gpu_mem_gb"]
    if model:
        mdir = core.WEIGHTS / model
        if not mdir.exists():
            have = sorted(p.name for p in core.WEIGHTS.iterdir()) if core.WEIGHTS.exists() else []
            return _reply("rejected", spec, why=f"weights '{model}' not on {here} ({core.WEIGHTS}); here: {have}")
        if need_gb is None:
            need_gb = round(_weights_gb(mdir) * float(meta.get("mem_factor", 1.3)) + 2, 1)
    try:
        snap = gpus.snapshot()
    except RuntimeError as e:
        return _reply("rejected", spec, why=str(e))
    card_gb = min((g["mem_total_gb"] for g in snap["gpus"]), default=0)
    mode = spec["parallel"]
    if mode == "cpu":
        want, k_min = 0, 0
    elif mode == "shard":
        want = snap["n_gpus"] if spec["gpus"] in ("all", None) else int(spec["gpus"])
        k_min = int(spec["min_gpus"] or 1)
    elif mode == "single":
        want = k_min = 1
    else:  # multi: one process spanning k cards
        want = k_min = int(spec["gpus"] if spec["gpus"] not in ("all", None) else snap["n_gpus"])
    if want > snap["n_gpus"] or k_min > snap["n_gpus"]:
        return _reply("rejected", spec, why=f"{here} has {snap['n_gpus']} GPUs, spec needs {max(want, k_min)}")
    if need_gb and mode in ("shard", "single") and need_gb > card_gb:
        return _reply("rejected", spec, why=f"needs ~{need_gb} GB per worker, {here} cards have {card_gb} GB; "
                      f"use parallel='multi' with gpus>=2, or host athena5 (96 GB cards)")
    if need_gb and mode == "multi" and need_gb > card_gb * want:
        return _reply("rejected", spec, why=f"needs ~{need_gb} GB, {want} x {card_gb} GB is not enough")
    # ---- dynamic: launched or busy, decided under the node lock ---------------------------
    with gpus.node_lock():
        snap = gpus.snapshot()
        free = snap["free"]
        if mode != "cpu" and len(free) < k_min:
            busy = {s: sum(1 for g in snap["gpus"] if g["state"] == s)
                    for s in ("reserved_nnlab", "other_user", "own_other", "unattributed_memory")}
            return _reply("busy", spec, retry_after_s=_retry_after(snap, _tool_label(spec)),
                          why=f"{len(free)}/{snap['n_gpus']} free on {here}, need {k_min}", occupancy=busy,
                          gpu_type=snap["gpu_type"])
        if mode == "cpu":
            take = []
        elif mode == "shard":
            take = free[: min(len(free), want)]       # use every free card up to the request
        else:
            take = free[:want]
        job = core.new_id("j")
        jd = core.RUNS / job
        (jd / "code").mkdir(parents=True, exist_ok=True)
        if spec["script"]:
            shutil.copy2(tool_file, jd / "code" / tool_file.name)
            tool_path = jd / "code" / tool_file.name
        else:
            tool_path = tool_file
        use_vllm = spec["args"].get("backend") == "vllm" or meta.get("python") == "vllm"
        worker_py = core.PY_VLLM if use_vllm else core.PY
        if use_vllm and not Path(worker_py).exists():
            return _reply("rejected", spec, why=f"backend vllm requested but {worker_py} does not exist on {here}")
        est_end = time.time() + 60 * float(spec["est_minutes"]) if spec["est_minutes"] else None
        plan = {"job": job, "host": here, "gpu_type": snap["gpu_type"], "gpus": take, "mode": mode,
                "n_workers": len(take) if mode == "shard" else 1, "code_root": str(code_root),
                "commit": commit, "lib_version": core.lib_version(code_root), "tool_path": str(tool_path),
                "tool_sha256": core.sha256_file(tool_path), "tool": _tool_label(spec),
                "tool_version": meta.get("version"), "tool_tier": meta.get("tier"),
                "need_gb": need_gb, "submitted": core.now_iso(), "est_end": est_end,
                "worker_py": worker_py, "backend": "vllm" if use_vllm else "hf"}
        core.write_json(jd / "spec.json", spec)
        core.write_json(jd / "plan.json", plan)
        env = {**os.environ, "PYTHONPATH": str(code_root), "NNLAB_JOB_DIR": str(jd)}
        log = open(jd / "launcher.log", "w")
        p = subprocess.Popen([core.PY, "-m", "nnlab.launcher", str(jd)], cwd=str(jd), env=env,
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        gpus.reserve(take, job, p.pid, est_end)
        core.write_json(jd / "status.json", {"state": "running", "launcher_pid": p.pid, "host": here,
                                             "started": core.now_iso()})
    if spec["case"]:
        core.write_json(core.ROOT / "cases" / spec["case"] / "jobs" / f"{job}.json",
                        {"job": job, "spec": spec, "plan": plan, "state": "running"})
    return _reply("launched", spec, job=job, gpus=take, gpu_type=snap["gpu_type"], commit=commit[:12],
                  job_dir=str(jd), need_gb=need_gb, tool_tier=meta.get("tier"))


def status(job: str) -> dict:
    jd = core.RUNS / job
    st = core.read_json(jd / "status.json")
    if st is None:
        return {"job": job, "state": "unknown", "why": f"no {jd}/status.json"}
    if st.get("state") == "running" and st.get("host") == core.hostname() and not core.pid_alive(st.get("launcher_pid")):
        st["state"] = "lost"
        st["why"] = "launcher process is gone without writing a final status"
    shards = sorted((jd / "shards").glob("*/_done.json")) if (jd / "shards").exists() else []
    st["shards_done"] = len(shards)
    st["plan"] = core.read_json(jd / "plan.json", {})
    return {"job": job, **st}


def cancel(job: str) -> dict:
    st = core.read_json(core.RUNS / job / "status.json", {})
    pid = st.get("launcher_pid")
    if st.get("host") != core.hostname():
        return {"job": job, "ok": False, "why": f"job runs on {st.get('host')}; cancel it there"}
    if pid and core.pid_alive(pid):
        os.killpg(os.getpgid(int(pid)), 15)
        return {"job": job, "ok": True}
    return {"job": job, "ok": False, "why": "not running"}


if __name__ == "__main__":
    import json
    print(json.dumps(submit(json.loads(sys.argv[1]))))
