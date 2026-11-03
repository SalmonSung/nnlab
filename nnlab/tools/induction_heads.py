TOOL = dict(
    name="induction_heads", version="0.1.0", tier="candidate",
    purpose="Induction (copying) score of every softmax-attention head on repeated random token sequences",
    added_for="initial toolkit (2026-11-03): locate copying heads; known-answer check of attention readout",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/scores.npy [L, H] (NaN for linear-attention layers), out/metrics.json (top heads)",
    mem_factor=2.0,
)
"""args: model, n_seqs 64, seq_len 50, seed 0, batch_size 8, topk 10
Score of head (l, h) = mean attention from each token of the 2nd copy to the token right after its
earlier occurrence (Olsson et al. 2022). Linear-attention layers (e.g. Qwen3.5 Gated DeltaNet) have no
attention matrix and get NaN.
"""
import json

import numpy as np
import torch

from nnlab.tools import _hf


@torch.no_grad()
def scores(model, tok, n_seqs, T, seed, batch_size):
    g = torch.Generator().manual_seed(seed)
    V = min(len(tok), 30000)
    seqs = torch.randint(1000, V, (n_seqs, T), generator=g)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    x = torch.cat([torch.full((n_seqs, 1), bos), seqs, seqs], 1)
    L = len(_hf.layers(model))
    sums, cnt = None, 0
    q = torch.arange(1 + T + 1, 1 + 2 * T)        # 2nd-copy positions whose earlier occurrence has a successor
    k = q - T + 1
    dev = _hf.first_device(model)
    for b in range(0, n_seqs, batch_size):
        o = model(input_ids=x[b:b + batch_size].to(dev), output_attentions=True, use_cache=False)
        per = []
        H = None
        for l in range(L):
            a = o.attentions[l] if o.attentions is not None and l < len(o.attentions) else None
            if a is None:
                per.append(None)
                continue
            H = a.shape[1]
            per.append(a[:, :, q, k].float().mean(-1).sum(0).cpu())
        H = H or 1
        s = torch.stack([p if p is not None else torch.full((H,), float("nan")) for p in per])
        sums = s if sums is None else sums + s
        cnt += x[b:b + batch_size].shape[0]
    return (sums / cnt).numpy(), cnt


def run(args, ctx):
    model, tok = _hf.load(args["model"], args.get("dtype", "float32"), "cuda", args.get("edit_dir"), attn="eager")
    n, T = args.get("n_seqs", 64), args.get("seq_len", 50)
    my = [i for i, _ in ctx.items(list(range(n)))]
    s, c = scores(model, tok, len(my), T, args.get("seed", 0) * 1000 + max(ctx.shard_index, 0), args.get("batch_size", 8))
    np.save(ctx.out_dir / "sum.npy", s * c)
    ctx.save_json("count.json", {"n": c, "layer_kinds": _hf.layer_kinds(model)})
    ctx.report(tokens_in=c * (2 * T + 1), sequences=c)


def merge(args, ctx):
    tot, n, kinds = None, 0, None
    for d in ctx.shard_dirs():
        s = np.load(d / "sum.npy")
        meta = json.load(open(d / "count.json"))
        tot = s if tot is None else tot + s
        n += meta["n"]
        kinds = meta["layer_kinds"]
    sc = tot / n
    np.save(ctx.final_dir / "scores.npy", sc)
    flat = [(float(sc[l, h]), l, h) for l in range(sc.shape[0]) for h in range(sc.shape[1]) if not np.isnan(sc[l, h])]
    flat.sort(reverse=True)
    ctx.save_json("metrics.json", {"n_seqs": n, "layer_kinds": kinds,
                                   "top": [{"layer": l, "head": h, "score": round(s, 4)} for s, l, h in flat[: args.get("topk", 10)]],
                                   "max_score": round(flat[0][0], 4) if flat else None}, final=True)


def selftest(ctx):
    """Known answers on GPT-2 small: the literature induction heads (5.1, 5.5, 6.9, 7.2, 7.10) dominate
    the top 5, a trained head scores > 0.4, and the same architecture with random weights stays < 0.2."""
    from transformers import AutoConfig, AutoModelForCausalLM
    if not _hf.model_path("gpt2").exists():
        return {"pass": False, "why": "gpt2 weights not on this host"}
    model, tok = _hf.load("gpt2", "float32", "cuda", attn="eager")
    sc, _ = scores(model, tok, 32, 50, 0, 8)
    flat = sorted(((sc[l, h], l, h) for l in range(sc.shape[0]) for h in range(sc.shape[1])), reverse=True)
    top5 = [f"{l}.{h}" for _, l, h in flat[:5]]
    lit = {"5.1", "5.5", "6.9", "7.2", "7.10"}
    torch.manual_seed(0)
    rnd = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(_hf.model_path("gpt2")),
                                           attn_implementation="eager").cuda().eval()
    sr, _ = scores(rnd, tok, 16, 50, 0, 8)
    res = {"top5": top5, "top5_scores": [round(float(s), 4) for s, _, _ in flat[:5]],
           "overlap_with_literature": sorted(set(top5) & lit), "random_init_max": round(float(np.nanmax(sr)), 4)}
    res["pass"] = bool(len(set(top5) & lit) >= 3 and flat[0][0] > 0.4 and np.nanmax(sr) < 0.2)
    return res
