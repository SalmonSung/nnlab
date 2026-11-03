"""Append-only telemetry. One JSONL file per writing process (no NFS locking needed).

Event kinds
  submit      a submit() decision: status launched | busy | rejected (+ reason)
  job_end     one finished job = one tool call: wall, GPU-hours, exit status
  replay      a replay comparison: reproduced true/false
  case        case lifecycle: new | stamp | verdict | close
  release     a library release
  lesson      a lesson added
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import core

_FILE: Path | None = None


def _file() -> Path:
    global _FILE
    if _FILE is None:
        month = time.strftime("%Y-%m")
        d = core.ROOT / "telemetry" / "events" / month
        d.mkdir(parents=True, exist_ok=True)
        _FILE = d / f"{core.hostname()}-{os.getpid()}-{int(time.time())}.jsonl"
    return _FILE


def emit(kind: str, **fields) -> dict:
    ev = {"ts": core.now_iso(), "kind": kind, "host": core.hostname(), **fields}
    with open(_file(), "a") as f:
        f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
    return ev


def iter_events(root: Path | None = None):
    base = Path(root or core.ROOT) / "telemetry" / "events"
    if not base.exists():
        return
    for p in sorted(base.rglob("*.jsonl")):
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
