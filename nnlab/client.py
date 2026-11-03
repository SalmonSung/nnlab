"""nnlab client for the Claude Science `repl` (stdlib only; it talks to the nodes through host.compute).

Load it in a repl cell (always the current library version):

    _c = host.compute.create("ssh:athena4")
    exec(_c.call_command("cat ~/nnlab/nnlab/client.py", intent="load nnlab client").stdout)
    nn = NNLab(host, frame_id="<your Frame ID>", profile="NN_ANALYST", prompt_version="v1")

Then:
    nn.submit(tool="activation_capture", args={...}, parallel="shard", gpus="all", case=cid)
      -> {"status": "launched", "job": ..., "host": "athena4", "gpus": [...]}
       | {"status": "busy", "retry_after_s": 600, "why": ..., "other_hosts": {...}}
       | {"status": "rejected", "why": ..., "other_hosts": {...}}
    nn.wait(job), nn.status(job), nn.read(job, "out/metrics.json"), nn.ls(job)
    nn.case_new(...), nn.note(cid, text), nn.put(cid, "results/summary.md", text), nn.put_tool(cid, "x.py", src)
"""
import base64 as _b64
import uuid as _uuid
_BINARY_EXT = (".npy", ".npz", ".pt", ".pth", ".safetensors", ".bin", ".pkl", ".gz", ".png", ".parquet")
import json as _json
import shlex as _shlex
import time as _time

NNLAB_HOSTS = ("athena4", "athena5", "athena6")
NNLAB_BIN = "~/nnlab/bin/nnlab"


class NNLab:
    def __init__(self, host, frame_id=None, profile=None, prompt_version=None, default_host="athena4"):
        self._host = host
        self._c = {}
        try:
            model_self = host.current_model()
        except Exception:
            model_self = None
        self.agent = {"frame": frame_id, "model_self": model_self, "profile": profile,
                      "prompt_version": prompt_version}
        self.default_host = default_host

    # -- transport --------------------------------------------------------------------------------
    def _compute(self, node):
        if node not in self._c:
            self._c[node] = self._host.compute.create(f"ssh:{node}")
        return self._c[node]

    def cli(self, node, *args, intent="nnlab"):
        cmd = NNLAB_BIN + " " + " ".join(_shlex.quote(str(a)) for a in args)
        r = self._compute(node).call_command(cmd, intent=intent)
        lines = [l for l in (r.stdout or "").strip().splitlines() if l.strip()]
        if not lines:
            return {"error": "no output", "stderr": (r.stderr or "")[-1500:], "node": node}
        try:
            return _json.loads(lines[-1])
        except ValueError:
            return {"error": "non-JSON output", "stdout": (r.stdout or "")[-1500:],
                    "stderr": (r.stderr or "")[-1500:], "node": node}

    @staticmethod
    def _enc(obj):
        return _b64.b64encode(_json.dumps(obj).encode()).decode()

    @staticmethod
    def _node_of(job_or_case):
        for h in NNLAB_HOSTS:
            if f"-{h}-" in job_or_case:
                return h
        return None

    # -- jobs -------------------------------------------------------------------------------------
    def gpus(self, node=None):
        return self.cli(node or self.default_host, "gpus", intent="nnlab gpu status")

    def submit(self, tool=None, script=None, args=None, parallel="single", gpus=1, min_gpus=1, host=None,
               model=None, case=None, gpu_mem_gb=None, est_minutes=None, cpus=8, branch=None,
               lib_ref=None, selftest=False, note=""):
        """parallel: 'shard' (one worker per free GPU, data split), 'single' (1 GPU),
        'multi' (one process over `gpus` cards), 'cpu'. host defaults to athena4; there is NO automatic
        move to the other host: read `why` and `other_hosts`, then decide."""
        node = host or self.default_host
        spec = {"tool": tool, "script": script, "args": args or {}, "parallel": parallel, "gpus": gpus,
                "min_gpus": min_gpus, "host": node, "model": model, "case": case, "gpu_mem_gb": gpu_mem_gb,
                "est_minutes": est_minutes, "cpus": cpus, "branch": branch, "lib_ref": lib_ref,
                "selftest": selftest, "agent": self.agent, "note": note}
        enc = self._enc(spec)
        if len(enc) <= 60000:
            r = self.cli(node, "submit", "--b64", enc, intent=f"nnlab submit {tool or script}")
        else:   # large args (e.g. thousands of texts): stage the spec on NFS in chunks, then submit --file
            raw, name, st = _json.dumps(spec).encode(), f"spec-{_uuid.uuid4().hex}.json", None
            for i in range(0, len(raw), 45000):
                st = self.cli(node, "stage", name, "--b64", _b64.b64encode(raw[i:i + 45000]).decode(),
                              *(["--append"] if i else []), intent="nnlab stage spec")
                if not st.get("ok"):
                    return {"status": "rejected", "why": f"staging the spec failed: {st}"}
            r = self.cli(node, "submit", "--file", st["path"], intent=f"nnlab submit {tool or script}")
        if r.get("status") != "launched":
            r["other_hosts"] = {}
            for h in NNLAB_HOSTS:
                if h != node:
                    g = self.gpus(h)
                    r["other_hosts"][h] = {"free": g.get("free"), "gpu_type": g.get("gpu_type"),
                                           "weights": g.get("weights")} if "free" in g else g
        return r

    def status(self, job):
        if not job or not self._node_of(job):
            return {"state": "unknown", "why": f"not a job id: {job!r} (a busy/rejected submit has no job)"}
        return self.cli(self._node_of(job), "status", job, intent="nnlab status")

    def wait(self, job, timeout_s=3600, poll_s=30):
        t0 = _time.time()
        while True:
            st = self.status(job)
            if st.get("state") != "running" or _time.time() - t0 > timeout_s:
                return st
            _time.sleep(poll_s)

    def cancel(self, job):
        return self.cli(self._node_of(job), "cancel", job, intent="nnlab cancel")

    def ls(self, job, rel=""):
        return self.cli(self._node_of(job) or self.default_host, "ls", f"{job}:{rel}" if rel else job)

    def read(self, job, rel, max_bytes=3_000_000, as_json=None):
        """Read a (small) result file; transfers in base64 slices to stay under the 64 KB stdout limit."""
        node = self._node_of(job) or self.default_host
        buf, off, size = b"", 0, None
        while size is None or off < min(size, max_bytes):
            r = self.cli(node, "cat", f"{job}:{rel}", "--offset", off, "--len", 45000, intent="nnlab read")
            if "b64" not in r:
                return r
            size = r["size"]
            chunk = _b64.b64decode(r["b64"])
            if not chunk:
                break
            buf += chunk
            off += len(chunk)
        if size is not None and size > max_bytes:
            raise ValueError(f"{rel} is {size} bytes > max_bytes={max_bytes}; pass max_bytes={size} to read it all "
                             "(nothing returned rather than a silently truncated file)")
        # Binary files come back as bytes (never decode with errors="replace": that silently corrupts them).
        if rel.endswith(_BINARY_EXT):
            return buf
        try:
            txt = buf.decode("utf-8")
        except UnicodeDecodeError:
            return buf
        if as_json or (as_json is None and rel.endswith(".json")):
            return _json.loads(txt)
        return txt

    # -- cases ------------------------------------------------------------------------------------
    def case_new(self, slug, question, hypothesis="", task="", tags=None, budget_gpu_hours=None, blind_of=None,
                 budget_forward_passes=None):
        d = {"slug": slug, "question": question, "hypothesis": hypothesis, "task": task, "agent": self.agent,
             "tags": tags or [], "budget_gpu_hours": budget_gpu_hours, "blind_of": blind_of,
             "budget_forward_passes": budget_forward_passes}
        return self.cli(self.default_host, "case", "new", "--b64", self._enc(d), intent="nnlab case new")

    def note(self, cid, text):
        return self.cli(self.default_host, "case", "note", cid, "--b64",
                        _b64.b64encode(text.encode()).decode(), intent="nnlab note")

    def put(self, cid, rel, text):
        """Write a file inside the case dir (results/summary.md, tools/<name>.py, ...), chunked."""
        data = text.encode()
        step = 60000
        r = None
        for i in range(0, max(len(data), 1), step):
            r = self.cli(self.default_host, "case", "put", cid, rel, "--b64",
                         _b64.b64encode(data[i:i + step]).decode(), *(["--append"] if i else []),
                         intent="nnlab put")
        return r

    def put_tool(self, cid, filename, source):
        """Register an exploratory tool for this case; run it with submit(script=<returned path>)."""
        r = self.put(cid, f"tools/{filename}", source)
        if r and r.get("ok"):
            r["submit_with"] = {"script": r["path"]}
        return r

    # -- library branches (proposing a tool for the shared library) ----------------------------------
    def branch_new(self, slug):
        return self.cli(self.default_host, "branch", "new", slug, intent="nnlab branch new")

    def branch_put(self, slug, rel, text):
        data, step, r = text.encode(), 60000, None
        for i in range(0, max(len(data), 1), step):
            r = self.cli(self.default_host, "branch", "put", slug, rel, "--b64",
                         _b64.b64encode(data[i:i + step]).decode(), *(["--append"] if i else []), intent="nnlab branch put")
        return r

    def branch_commit(self, slug, message):
        return self.cli(self.default_host, "branch", "commit", slug, "--message", message,
                        "--author", f"nnlab analyst ({self.agent.get('model_self')})", intent="nnlab branch commit")

    def branch_check(self, slug):
        return self.cli(self.default_host, "branch", "check", slug, intent="nnlab branch check")

    def lessons(self):
        return self.cli(self.default_host, "lesson", "list", intent="nnlab lessons")["lessons"]

    def show(self, cid):
        return self.cli(self.default_host, "case", "show", cid, intent="nnlab case show")

    def library(self):
        return self.cli(self.default_host, "library", intent="nnlab library")["markdown"]
