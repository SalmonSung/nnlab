"""GPU discovery and reservation on the current node.

A GPU is FREE only if
  * no compute process runs on it (anyone's, including our own non-nnlab jobs),
  * its used memory is below FREE_MEM_MIB (catches processes nvidia-smi cannot attribute), and
  * no live nnlab reservation holds it.
Reservations are node-local files LOCKS/gpu<i>.json written under an exclusive flock, so two
submits on the same node can never take the same card. A reservation whose launcher pid is dead
is stale and is cleared.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from . import core

FREE_MEM_MIB = 2000


def _smi(query: str, kind: str = "gpu") -> list[list[str]]:
    fake = os.environ.get("NNLAB_FAKE_SMI")
    if fake:  # tests: {"gpu": [[...]], "apps": [[...]], "users": {pid: user}}
        d = json.load(open(fake))
        return d["gpu" if kind == "gpu" else "apps"]
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    r = subprocess.run(["nvidia-smi", f"{flag}={query}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {r.stderr.strip()[:300]}")
    return [[x.strip() for x in line.split(",")] for line in r.stdout.strip().splitlines() if line.strip()]


def _user_of(pid: str) -> str:
    fake = os.environ.get("NNLAB_FAKE_SMI")
    if fake:
        return json.load(open(fake)).get("users", {}).get(str(pid), "?")
    r = subprocess.run(["ps", "-o", "user:32=", "-p", str(pid)], capture_output=True, text=True)
    return r.stdout.strip() or "?"


def _res_path(i: int) -> Path:
    return core.LOCKS / f"gpu{i}.json"


def reservations() -> dict[int, dict]:
    out = {}
    if not core.LOCKS.exists():
        return out
    for p in core.LOCKS.glob("gpu*.json"):
        d = core.read_json(p)
        if not d:
            continue
        if not core.pid_alive(d.get("pid")) and time.time() - d.get("t", 0) > 60:
            p.unlink(missing_ok=True)   # stale: launcher died
            continue
        out[int(p.stem[3:])] = d
    return out


def snapshot() -> dict:
    """Per-GPU state of this node."""
    me = os.environ.get("USER") or _user_of(str(os.getpid()))
    rows = _smi("index,uuid,name,memory.total,memory.used,utilization.gpu")
    apps = _smi("gpu_uuid,pid,used_memory", kind="apps")
    by_uuid: dict[str, list[tuple[str, str]]] = {}
    for a in apps:
        if len(a) >= 2:
            by_uuid.setdefault(a[0], []).append((a[1], _user_of(a[1])))
    res = reservations()
    gpus = []
    for r in rows:
        i, uuid, name, tot, used, util = int(r[0]), r[1], r[2], int(float(r[3])), int(float(r[4])), r[5]
        procs = by_uuid.get(uuid, [])
        users = sorted({u for _, u in procs})
        if i in res:
            state, who = "reserved_nnlab", res[i].get("job")
        elif any(u != me for u in users):
            state, who = "other_user", " ".join(u for u in users if u != me)
        elif procs:
            state, who = "own_other", "own non-nnlab process"
        elif used >= FREE_MEM_MIB:
            state, who = "unattributed_memory", f"{used} MiB used"
        else:
            state, who = "free", ""
        gpus.append({"index": i, "name": name, "mem_total_gb": round(tot / 1024, 1),
                     "mem_used_mib": used, "util": util, "state": state, "who": who,
                     "reservation": res.get(i)})
    return {"host": core.hostname(), "gpu_type": gpus[0]["name"] if gpus else "none",
            "n_gpus": len(gpus), "free": [g["index"] for g in gpus if g["state"] == "free"], "gpus": gpus}


@contextmanager
def node_lock():
    core.LOCKS.mkdir(parents=True, exist_ok=True)
    with open(core.LOCKS / "scheduler.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def reserve(indices: list[int], job: str, pid: int, est_end: float | None) -> None:
    for i in indices:
        core.write_json(_res_path(i), {"job": job, "pid": pid, "t": time.time(), "est_end": est_end})


def release(indices: list[int], job: str) -> None:
    for i in indices:
        p = _res_path(i)
        d = core.read_json(p)
        if d and d.get("job") == job:
            p.unlink(missing_ok=True)
