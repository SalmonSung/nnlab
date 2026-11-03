"""Background launcher of one job: one worker per reserved GPU, then merge, then bookkeeping.

Started by scheduler.submit() with setsid; it owns the GPU reservations until it exits.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import core, gpus, telemetry


def main(job_dir: str) -> int:
    jd = Path(job_dir)
    spec, plan = core.read_json(jd / "spec.json"), core.read_json(jd / "plan.json")
    t0 = time.time()
    n = plan["n_workers"]
    mode = plan["mode"]
    procs = []
    for i in range(n):
        if mode == "shard":
            vis = str(plan["gpus"][i])
        elif mode in ("single", "multi"):
            vis = ",".join(str(g) for g in plan["gpus"])
        else:
            vis = ""
        threads = str(spec.get("cpus", 8)) if mode == "cpu" else "4"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": vis, "OMP_NUM_THREADS": threads,
               "MKL_NUM_THREADS": threads, "TOKENIZERS_PARALLELISM": "false",
               "HF_HOME": str(core.SCRATCH / "hf_home"), "PYTHONPATH": plan["code_root"]}
        log = open(jd / f"worker_{i}.log", "w")
        procs.append(subprocess.Popen([plan.get("worker_py", core.PY), "-m", "nnlab.worker", str(jd), str(i), str(n)],
                                      cwd=str(jd), env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    merge_err = None
    if all(c == 0 for c in codes) and not spec.get("selftest"):
        try:
            from .worker import load_tool, Ctx
            mod = load_tool(plan["tool_path"])
            if hasattr(mod, "merge"):
                ctx = Ctx(jd, -1, n, spec, plan)
                mod.merge(spec.get("args", {}), ctx)
        except Exception:
            merge_err = traceback.format_exc()
            (jd / "merge_error.log").write_text(merge_err)
    wall = time.time() - t0
    n_gpu = len(plan["gpus"])
    counters, labels, worker_walls = {}, {}, []
    for p in sorted((jd / "shards").glob("*/_done.json")) if (jd / "shards").exists() else []:
        d = core.read_json(p, {})
        worker_walls.append(d.get("wall_s") or 0)
        for k, v in (d.get("counters") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                counters[k] = counters.get(k, 0) + v
            else:
                labels[k] = v
    thr = {}
    if counters.get("tokens_out"):
        thr["tokens_out_per_s"] = round(counters["tokens_out"] / wall, 1)
        thr["tokens_out_per_s_per_gpu"] = round(counters["tokens_out"] / wall / max(n_gpu, 1), 1)
    if counters.get("tokens_in"):
        thr["tokens_in_per_s"] = round(counters["tokens_in"] / wall, 1)
    ok = all(c == 0 for c in codes) and merge_err is None
    selftest = core.read_json(jd / "out" / "selftest.json") if spec.get("selftest") else None
    st = {"state": "done" if ok else "failed", "exit_codes": codes, "merge_error": bool(merge_err),
          "wall_s": round(wall, 1), "gpu_hours": round(n_gpu * wall / 3600, 4), "n_gpus": n_gpu,
          "host": plan["host"], "gpu_type": plan["gpu_type"], "finished": core.now_iso(),
          "launcher_pid": os.getpid(), "counters": counters, "labels": labels, "throughput": thr,
          "worker_wall_s": worker_walls}
    if selftest is not None:
        st["selftest_pass"] = selftest.get("pass") is True   # strict: a string "False" must not count as a pass
    core.write_json(jd / "status.json", st)
    gpus.release(plan["gpus"], plan["job"])
    telemetry.emit("job_end", job=plan["job"], tool=plan["tool"], tool_version=plan.get("tool_version"),
                   tool_tier=plan.get("tool_tier"), tool_sha256=plan.get("tool_sha256"),
                   lib_version=plan.get("lib_version"), commit=plan.get("commit"), case=spec.get("case"),
                   parallel=mode, n_gpus=n_gpu, gpu_type=plan["gpu_type"], wall_s=st["wall_s"],
                   gpu_hours=st["gpu_hours"], status=st["state"], selftest=spec.get("selftest"),
                   selftest_pass=st.get("selftest_pass"), agent=spec.get("agent", {}),
                   replay_of=spec.get("replay_of"), backend=plan.get("backend"), counters=counters, labels=labels, throughput=thr)
    if spec.get("case"):
        p = core.ROOT / "cases" / spec["case"] / "jobs" / f"{plan['job']}.json"
        rec = core.read_json(p, {"job": plan["job"], "spec": spec, "plan": plan})
        rec.update({"state": st["state"], "status": st})
        core.write_json(p, rec)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
