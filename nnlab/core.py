"""Shared paths, ids, git helpers and small file utilities (stdlib only)."""
from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import os
import random
import socket
import string
import subprocess
from pathlib import Path

HOME = Path(os.path.expanduser("~"))
ROOT = Path(os.environ.get("NNLAB_ROOT", HOME / "nnlab"))          # git repo (NFS, all nodes)
RUNS = Path(os.environ.get("NNLAB_RUNS", HOME / "nnlab_runs"))     # job dirs (NFS, not in git)
WT = Path(os.environ.get("NNLAB_WT", HOME / "nnlab_wt"))           # git worktrees (agent branches, pins)
SCRATCH = Path(os.environ.get("NNLAB_SCRATCH", "/tmp/salmon940526"))  # node-local disk
LOCKS = SCRATCH / "nnlab_locks"                                   # node-local GPU reservations
WEIGHTS = Path(os.environ.get("NNLAB_WEIGHTS", SCRATCH / "weights"))
PY = os.environ.get("NNLAB_PY", str(HOME / "venvs/jlens/bin/python"))          # transformers stack
PY_VLLM = os.environ.get("NNLAB_PY_VLLM", str(HOME / "venvs/vllm-cu129/bin/python"))  # vLLM 0.32.0+cu129: drivers are CUDA 12.9  # vLLM stack (generation)

HOSTS = ("athena4", "athena5", "athena6")
DEFAULT_HOST = "athena4"
MAIN = "main"
PARALLEL_MODES = ("shard", "single", "multi", "cpu")
TIERS = ("exploratory", "candidate", "validated", "deprecated")
OUTCOMES = ("success", "failure", "inconclusive")
FAILURE_CATEGORIES = (
    "tool_bug",          # the code was wrong
    "invalid_readout",   # a control or known-answer check failed, the measurement means nothing
    "underpowered",      # too few items / samples to decide
    "infra",             # host, disk, GPU, environment, transfer
    "spec_misread",      # the agent answered a different question than the task
    "budget_exhausted",  # stopped by the job / GPU-hour budget before an answer
    "other",
)
SCIENCE = ("supported", "refuted", "mixed", "na")   # a refuted hypothesis is still a SUCCESS case


def hostname() -> str:
    return socket.gethostname().split(".")[0]


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def parse_iso(s: str) -> _dt.datetime:
    return _dt.datetime.fromisoformat(s)


def new_id(prefix: str = "") -> str:
    t = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    r = "".join(random.choice(string.ascii_lowercase + string.digits) for _ in range(4))
    return f"{prefix}{t}-{hostname()}-{r}"


def sha256_file(p: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def write_json(p: Path, obj, atomic: bool = True) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with open(tmp if atomic else p, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
    if atomic:
        os.replace(tmp, p)


def read_json(p: Path, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def git(*args, cwd: Path | None = None, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=str(cwd or ROOT), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def head_commit(cwd: Path | None = None) -> str:
    try:
        return git("rev-parse", "HEAD", cwd=cwd)
    except RuntimeError:
        return "uncommitted"


def lib_version(code_root: Path | None = None) -> str:
    p = Path(code_root or ROOT) / "nnlab" / "VERSION"
    try:
        return p.read_text().strip()
    except FileNotFoundError:
        return "0.0.0"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True


def read_tool_meta(py_file: Path) -> dict | None:
    """Read the TOOL = dict(...) / {...} literal of a tool module WITHOUT importing it (no torch)."""
    try:
        return parse_tool_meta(Path(py_file).read_text())
    except FileNotFoundError:
        return None


def parse_tool_meta(text: str) -> dict | None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "TOOL" for t in node.targets):
            v = node.value
            try:
                if isinstance(v, ast.Call) and getattr(v.func, "id", None) == "dict":
                    return {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords}
                return ast.literal_eval(v)
            except ValueError:
                return None
    return None


TOOL_REQUIRED = ("name", "version", "tier", "purpose", "added_for", "author_model", "outputs")


def tool_meta_problems(meta: dict | None, py_file: Path) -> list[str]:
    if meta is None:
        return [f"{py_file.name}: no literal TOOL dict"]
    probs = [f"{py_file.name}: TOOL missing '{k}'" for k in TOOL_REQUIRED if not meta.get(k)]
    if meta.get("tier") not in TIERS:
        probs.append(f"{py_file.name}: tier must be one of {TIERS}")
    src = Path(py_file).read_text()
    if "def run(" not in src:
        probs.append(f"{py_file.name}: no run(args, ctx)")
    if meta.get("tier") in ("candidate", "validated") and "def selftest(" not in src:
        probs.append(f"{py_file.name}: candidate/validated tools need selftest(ctx)")
    if meta.get("tier") in ("candidate", "validated") and not Path(py_file).with_suffix(".md").exists():
        probs.append(f"{py_file.name}: missing tool card {Path(py_file).with_suffix('.md').name}")
    return probs
