TOOL = dict(
    name="weight_stats", version="0.1.0", tier="candidate",
    purpose="Per-matrix statistics without running the model: norms, top singular values, effective rank, and how much of each matrix lies along given directions",
    added_for="initial toolkit (2026-11-03): read structure directly from the weights",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/stats.json (per tensor), out/metrics.json (summary)",
    mem_factor=2.0,
)
"""args
  model, edit_dir (optional)
  params    list of fnmatch patterns over parameter names (default: all 2-D weights except embeddings)
  topk 8    number of singular values kept
  directions {name: [..] | "/abs/path.npy"}: for each matrix of matching size, the share of its squared
            Frobenius norm along the direction on the output side (||u^T W||^2 / ||W||^2) and input side
Matrices are seen as [out, in] (GPT-2 Conv1D transposed). Run parallel='single' (GPU) or 'cpu'.
"""
import fnmatch

import numpy as np
import torch

from nnlab.tools import _hf
from nnlab.tools.weight_edit import _is_conv1d, _vec


@torch.no_grad()
def matrix_stats(W: torch.Tensor, topk: int, dirs: dict) -> dict:
    W = W.float()
    s = torch.linalg.svdvals(W)
    p = (s ** 2) / (s ** 2).sum()
    fro2 = float((W ** 2).sum())
    r = {"shape": list(W.shape), "fro": float(fro2 ** 0.5), "max_abs": float(W.abs().max()),
         "mean": float(W.mean()), "std": float(W.std()), "top_sv": s[:topk].tolist(),
         "eff_rank": float(torch.exp(-(p * torch.log(p + 1e-30)).sum())), "along": {}}
    for name, u in dirs.items():
        u = u.to(W.device).float()
        u = u / u.norm()
        if u.numel() == W.shape[0]:
            r["along"][f"{name}:out"] = float(((u @ W) ** 2).sum() / fro2)
        if u.numel() == W.shape[1]:
            r["along"][f"{name}:in"] = float(((W @ u) ** 2).sum() / fro2)
    return r


def run(args, ctx):
    model, _ = _hf.load(args["model"], "float32", ctx.device, args.get("edit_dir"))
    pats = args.get("params")
    dirs = {k: _vec(v) for k, v in (args.get("directions") or {}).items()}
    out = {}
    names = [(n, p) for n, p in model.named_parameters() if p.ndim == 2]
    for _, (n, p) in ctx.items(names):
        if pats is None and ("embed" in n or "wte" in n or "wpe" in n or "lm_head" in n):
            continue
        if pats is not None and not any(fnmatch.fnmatch(n, x) for x in pats):
            continue
        W = p.T if _is_conv1d(model, n) else p
        out[n] = matrix_stats(W, int(args.get("topk", 8)), dirs)
    ctx.save_json("stats.json", out)


def merge(args, ctx):
    import json
    allst = {}
    for d in ctx.shard_dirs():
        allst.update(json.load(open(d / "stats.json")))
    ctx.save_json("stats.json", allst, final=True)
    ctx.save_json("metrics.json", {"n_tensors": len(allst),
                                   "eff_rank": {k: round(v["eff_rank"], 3) for k, v in allst.items()},
                                   "top_sv0": {k: round(v["top_sv"][0], 4) for k, v in allst.items()}}, final=True)


def selftest(ctx):
    """Known answers on a planted matrix W = 10 u v^T + 0.001 noise (512 x 256). The noise carries
    0.001^2 * 131072 = 0.13 of squared norm against 100 for the signal, so: top singular value ~ 10,
    effective rank < 1.1, and > 99% of the energy along u (output side) and v (input side)."""
    g = torch.Generator().manual_seed(1)
    u, v = torch.randn(512, generator=g), torch.randn(256, generator=g)
    u, v = u / u.norm(), v / v.norm()
    W = 10 * torch.outer(u, v) + 0.001 * torch.randn(512, 256, generator=g)
    r = matrix_stats(W, 4, {"u": u, "v": v})
    ok = abs(r["top_sv"][0] - 10) < 0.1 and r["eff_rank"] < 1.1 and r["along"]["u:out"] > 0.99 and r["along"]["v:in"] > 0.99
    return {"top_sv": r["top_sv"], "eff_rank": r["eff_rank"], "along": r["along"], "pass": bool(ok)}
