"""One worker process of a job. A tool module provides:

    TOOL = dict(name=..., version=..., tier=..., purpose=..., added_for=..., author_model=..., outputs=...)
    def run(args, ctx): ...          # required; ctx.items(seq) gives this shard's part
    def merge(args, ctx): ...        # optional; runs once after all shards (CPU, in the launcher)
    def selftest(ctx): -> dict       # required for candidate/validated; must return {"pass": bool, ...}
"""
from __future__ import annotations

import os
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

from . import core


def load_tool(path: str):
    spec = importlib.util.spec_from_file_location(f"nnlab_tool_{Path(path).stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Ctx:
    def __init__(self, job_dir: Path, shard: int, n: int, spec: dict, plan: dict):
        self.job_dir = Path(job_dir)
        self.job = plan["job"]
        self.shard_index = shard          # -1 inside merge()
        self.num_shards = n
        self.spec, self.plan = spec, plan
        self.args = spec.get("args", {})
        self.host, self.gpu_type = plan["host"], plan["gpu_type"]
        if shard < 0 or plan["mode"] != "shard":
            self.out_dir = self.job_dir / "out"
        else:
            self.out_dir = self.job_dir / "shards" / str(shard)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.final_dir = self.job_dir / "out"
        self.final_dir.mkdir(parents=True, exist_ok=True)

    # data parallel helpers -------------------------------------------------------------
    def items(self, seq):
        """[(global_index, item)] for this shard (round robin)."""
        if self.num_shards <= 1 or self.shard_index < 0:
            return list(enumerate(seq))
        return [(i, x) for i, x in enumerate(seq) if i % self.num_shards == self.shard_index]

    def shard_dirs(self):
        """Where run() wrote its per-worker output: shards/<i> in shard mode, out/ otherwise."""
        if self.plan["mode"] != "shard":
            return [self.final_dir]
        return sorted((p for p in (self.job_dir / "shards").glob("*") if p.is_dir()), key=lambda p: int(p.name))

    # environment helpers ---------------------------------------------------------------
    @property
    def device(self) -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def weights(self, name: str) -> Path:
        p = core.WEIGHTS / name
        if not p.exists():
            raise FileNotFoundError(f"weights {name} not on {self.host}")
        return p

    def log(self, *msg):
        print(f"[{time.strftime('%H:%M:%S')}][shard {self.shard_index}]", *msg, flush=True)

    def save_json(self, name: str, obj, final: bool = False):
        core.write_json((self.final_dir if final else self.out_dir) / name, obj)

    # throughput counters -> telemetry (summed over shards by the launcher) --------------------
    COUNTERS = ("tokens_in", "tokens_out", "sequences", "items", "forward_passes")

    def report(self, **kw):
        """e.g. ctx.report(tokens_out=n_generated, tokens_in=n_prompt, sequences=k, backend='vllm').
        Numbers accumulate; strings (backend, ...) are labels."""
        c = getattr(self, "_counters", {})
        for k, v in kw.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                c[k] = c.get(k, 0) + v
            else:
                c[k] = v
        self._counters = c


def _triton_env() -> None:
    """Triton 3.7 compiles Blackwell (sm_120) kernels with its bundled ptxas-blackwell (CUDA 13.1). The node
    driver 575 only supports CUDA 12.9, so the resulting cubin segfaults in cuModuleLoadData (seen with vLLM's
    Gated-DeltaNet kernels on athena5). Point Triton at the node's CUDA 12.9 ptxas and use a separate cache so
    kernels built by the 13.1 ptxas are never reused."""
    p129 = "/usr/local/cuda-12.9/bin/ptxas"
    if os.path.exists(p129):
        os.environ.setdefault("TRITON_PTXAS_BLACKWELL_PATH", p129)
        os.environ.setdefault("TRITON_PTXAS_PATH", p129)
        os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/{os.environ.get('USER', 'u')}/triton_cache_ptxas129")
    # JIT/compile caches must be node-local: 8 workers JIT-compiling into one NFS home cache left a vLLM
    # EngineCore in uninterruptible NFS wait (D state, unkillable, GPU memory held) on athena4, 2026-11-03.
    loc = f"/tmp/{os.environ.get('USER', 'u')}/cache"
    os.environ.setdefault("VLLM_CACHE_ROOT", f"{loc}/vllm")
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", f"{loc}/flashinfer_home")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{loc}/inductor")


def main(job_dir: str, shard: int, n: int) -> int:
    _triton_env()
    jd = Path(job_dir)
    spec, plan = core.read_json(jd / "spec.json"), core.read_json(jd / "plan.json")
    t0 = time.time()
    ctx = Ctx(jd, shard, n, spec, plan)
    ok, err = True, None
    try:
        mod = load_tool(plan["tool_path"])
        if spec.get("selftest"):
            res = mod.selftest(ctx)
            core.write_json(jd / "out" / "selftest.json", res)   # pass/fail is read by the launcher;
            # a selftest that RAN but did not pass is a finished job with selftest_pass=False, not a crash
        else:
            mod.run(spec.get("args", {}), ctx)
    except Exception:
        ok, err = False, traceback.format_exc()
        print(err, file=sys.stderr, flush=True)
    done_dir = jd / "shards" / str(shard)
    core.write_json(done_dir / "_done.json", {"ok": ok, "wall_s": round(time.time() - t0, 1), "error": err,
                                              "counters": getattr(ctx, "_counters", {})})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))
