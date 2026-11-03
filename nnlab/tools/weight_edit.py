TOOL = dict(
    name="weight_edit", version="0.1.0", tier="candidate",
    purpose="Apply explicit weight edits (project out a direction, scale/zero rows or columns, add a delta, set a tensor) and save a loadable edited model with a hash manifest",
    added_for="initial toolkit (2026-11-03): causal tests by direct weight edits, no training",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/model/ (from_pretrained-loadable), out/manifest.json (per tensor: changed entries, delta norm, sha256 before/after)",
    mem_factor=3.0,
)
"""args
  model, base_edit_dir (optional: start from an earlier edit), dtype 'bfloat16' (save dtype)
  edits: list of ops on parameters named as in model.named_parameters(), matrices seen as [out, in]
         (GPT-2 Conv1D weights are transposed automatically):
    {"op": "project_out", "param": P, "direction": [..] | "/abs/path.npy", "side": "output"|"input",
     "alpha": 1.0, "columns": [..] (output side: limit to these input columns) | "rows": [..] (input side)}
        output side: W' = W - alpha * u u^T W     (u unit vector in the output space)
        input side:  W' = W - alpha * W v v^T     (v unit vector in the input space)
    {"op": "scale", "param": P, "rows": [..] | "cols": [..], "factor": f}
    {"op": "zero",  "param": P, "rows": [..] | "cols": [..]}
    {"op": "add",   "param": P, "delta": "/abs/path.npy"}           (shape [out, in])
    {"op": "set",   "param": P, "value": "/abs/path.npy"}
  protect: list of parameter-name substrings that must not be edited (refused)
Run with parallel='single' (GPU) or 'cpu'. Use the result in other tools with args edit_dir=<job_dir>/out/model.
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from nnlab.tools import _hf


def _vec(x):
    v = np.load(x) if isinstance(x, str) else np.asarray(x, dtype=np.float64)
    return torch.tensor(v, dtype=torch.float64).flatten()


def _sha(t: torch.Tensor) -> str:
    """sha256 of the raw bytes (any dtype, including bfloat16)."""
    return hashlib.sha256(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _is_conv1d(model, pname):
    mod = model.get_submodule(pname.rsplit(".", 1)[0])
    return type(mod).__name__ == "Conv1D"


def apply_op(W: torch.Tensor, op: dict) -> torch.Tensor:
    """W is [out, in] float64. Returns the edited copy."""
    W = W.clone()
    o = op["op"]
    if o == "project_out":
        a = float(op.get("alpha", 1.0))
        if op.get("side", "output") == "output":
            u = _vec(op["direction"])
            u = u / u.norm()
            cols = op.get("columns")
            sub = W if cols is None else W[:, cols]
            sub = sub - a * torch.outer(u, u @ sub)
            if cols is None:
                W = sub
            else:
                W[:, cols] = sub
        else:
            v = _vec(op["direction"])
            v = v / v.norm()
            rows = op.get("rows")
            sub = W if rows is None else W[rows, :]
            sub = sub - a * torch.outer(sub @ v, v)
            if rows is None:
                W = sub
            else:
                W[rows, :] = sub
    elif o in ("scale", "zero"):
        f = 0.0 if o == "zero" else float(op["factor"])
        if op.get("rows") is not None:
            W[op["rows"], :] *= f
        elif op.get("cols") is not None:
            W[:, op["cols"]] *= f
        else:
            raise ValueError(f"{o} needs rows or cols")
    elif o == "add":
        d = op["delta"]
        W = W + torch.tensor(np.load(d) if isinstance(d, str) else np.asarray(d), dtype=torch.float64).reshape(W.shape)
    elif o == "set":
        W = torch.tensor(np.load(op["value"]), dtype=torch.float64).reshape(W.shape)
    else:
        raise ValueError(f"unknown op {o}")
    return W


@torch.no_grad()
def edit_model(model, edits, protect=()):
    params = dict(model.named_parameters())
    manifest = {}
    for k, op in enumerate(edits):
        p = op["param"]
        if any(s in p for s in protect):
            raise ValueError(f"edit {k}: parameter {p} is protected")
        if p not in params:
            raise KeyError(f"edit {k}: no parameter {p}")
        t = params[p]
        before = _sha(t)
        conv = _is_conv1d(model, p)
        W = t.detach().double().cpu()
        W = W.T if conv else W
        W2 = apply_op(W, op)
        new = (W2.T if conv else W2).to(t.dtype)
        changed = int((new != t.detach().cpu()).sum())
        delta = (W2 - W)
        t.copy_(new.to(t.device))
        rec = manifest.setdefault(p, {"shape": list(t.shape), "sha256_before": before, "ops": []})
        rec["ops"].append({k2: v for k2, v in op.items() if k2 != "param" and not (isinstance(v, list) and len(v) > 64)})
        rec["changed_entries"] = rec.get("changed_entries", 0) + changed
        rec["delta_fro"] = float(delta.norm())
        rec["rel_delta"] = float(delta.norm() / (W.norm() + 1e-12))
        rec["sha256_after"] = _sha(t)
    return manifest


def run(args, ctx):
    src = args.get("base_edit_dir")
    save_dtype = _hf.DTYPES[args.get("dtype", "bfloat16")]
    model, tok = _hf.load(args["model"], "float32", ctx.device, src)
    names = {op["param"] for op in args["edits"]}
    params = dict(model.named_parameters())
    orig_saved = {n: params[n].detach().to(save_dtype).cpu().clone() for n in names if n in params}
    manifest = edit_model(model, args["edits"], tuple(args.get("protect", [])))
    model.to(save_dtype)
    params = dict(model.named_parameters())
    for n, before in orig_saved.items():           # what actually changes in the SAVED dtype
        after = params[n].detach().cpu()
        manifest[n]["changed_entries_saved"] = int((after != before).sum())
        manifest[n]["sha256_before_saved"] = _sha(before)
        manifest[n]["sha256_after_saved"] = _sha(after)
        manifest[n]["saved_dtype"] = str(save_dtype).replace("torch.", "")
    out = ctx.final_dir / "model"
    model.save_pretrained(out)
    orig = _hf.model_path(args["model"])
    for f in orig.iterdir():                     # tokenizer, chat template, configs the loader needs
        if f.is_file() and not f.name.endswith(".safetensors") and "safetensors.index" not in f.name \
                and f.name != "NNLAB_MANIFEST.json" and not (out / f.name).exists():
            shutil.copy2(f, out / f.name)
    n_total = sum(p.numel() for p in model.parameters())
    ctx.save_json("manifest.json", {"base_model": args["model"], "base_edit_dir": src, "tensors": manifest,
                                    "changed_entries_total_fp64_math": sum(r["changed_entries"] for r in manifest.values()),
                                    "changed_entries_total_saved": sum(r.get("changed_entries_saved", 0) for r in manifest.values()),
                                    "share_of_all_weights_saved": sum(r.get("changed_entries_saved", 0) for r in manifest.values()) / n_total},
                  final=True)
    ctx.save_json("metrics.json", {p: {"changed_entries_saved": r.get("changed_entries_saved"), "rel_delta": round(r["rel_delta"], 6)}
                                   for p, r in manifest.items()}, final=True)


def selftest(ctx):
    """Known answers: (1) output-side projection leaves no component along u (alpha 1) and halves it
    (alpha 0.5); (2) a column-restricted edit leaves the other columns bit-identical; (3) on GPT-2
    (Conv1D, transposed storage) the edit is applied in the [out, in] view, untouched tensors keep their
    hashes after save/load, and the reloaded edited tensor equals the in-memory one."""
    g = torch.Generator().manual_seed(0)
    W = torch.randn(64, 32, generator=g, dtype=torch.float64)
    u = torch.randn(64, generator=g, dtype=torch.float64)
    un = u / u.norm()
    W1 = apply_op(W, {"op": "project_out", "direction": u.tolist(), "alpha": 1.0})
    Wh = apply_op(W, {"op": "project_out", "direction": u.tolist(), "alpha": 0.5})
    Wc = apply_op(W, {"op": "project_out", "direction": u.tolist(), "columns": [0, 5, 7]})
    keep = [c for c in range(32) if c not in (0, 5, 7)]
    res = {"proj_residual": float((un @ W1).abs().max()),
           "half_ratio": float((un @ Wh).norm() / (un @ W).norm()),
           "other_columns_identical": bool(torch.equal(Wc[:, keep], W[:, keep]))}
    ok = res["proj_residual"] < 1e-10 and abs(res["half_ratio"] - 0.5) < 1e-9 and res["other_columns_identical"]
    if _hf.model_path("gpt2").exists():
        from transformers import AutoModelForCausalLM
        model, _ = _hf.load("gpt2", "float32", "cpu")
        before = {n: _sha(p) for n, p in model.named_parameters()}
        d = torch.randn(768, generator=g, dtype=torch.float64)
        man = edit_model(model, [{"op": "project_out", "param": "transformer.h.0.mlp.c_proj.weight",
                                  "direction": d.tolist(), "side": "output"}])
        Wout = model.get_parameter("transformer.h.0.mlp.c_proj.weight").detach().double().T   # [out=768, in=3072]
        res["gpt2_conv1d_proj_residual"] = float(((d / d.norm()) @ Wout).abs().max())
        tmp = ctx.out_dir / "gpt2_edit"
        model.save_pretrained(tmp)
        re_ = AutoModelForCausalLM.from_pretrained(tmp, dtype=torch.float32)
        after = {n: _sha(p) for n, p in re_.named_parameters()}
        changed = sorted(n for n in before if before[n] != after.get(n))
        res["gpt2_changed_tensors"] = changed
        res["gpt2_reload_matches"] = after["transformer.h.0.mlp.c_proj.weight"] == man["transformer.h.0.mlp.c_proj.weight"]["sha256_after"]
        shutil.rmtree(tmp, ignore_errors=True)
        ok = ok and res["gpt2_conv1d_proj_residual"] < 1e-4 and changed == ["transformer.h.0.mlp.c_proj.weight"] \
            and res["gpt2_reload_matches"]
    res["pass"] = bool(ok)
    return res
