TOOL = dict(
    name="pairwise_cosine",
    version="0.1.0",
    tier="exploratory",
    purpose="Per-layer cosine similarity between last-token residuals of two texts, for a list of text pairs",
    added_for="20261103-harness-test-s2-pairwise-cosine: library has no pairwise-similarity tool; harness test S2",
    author_model="claude-sonnet-5",
    outputs="out/cosine.npy [n_pairs, n_layers] float32, out/index.json, out/metrics.json",
)
"""args
  model        weights dir name (e.g. 'qwen3-0.6b-base')
  pairs        list of [text_a, text_b] (plain strings)
  labels       optional list of strings (e.g. 'identical'/'different'), same length as pairs, for bookkeeping
  max_len 4096, batch_size 16, dtype 'bfloat16'
Residual convention: resid[0] = embeddings, resid[l] = output of block l-1 (l = 1..L), pre-final-norm,
matching every other nnlab tool (see _hf module docstring).
"""
import json

import numpy as np
import torch

from nnlab.tools import _hf


@torch.no_grad()
def _last_token_resid(model, tok, texts, max_len, batch_size):
    """Returns [n_texts, L+1, d] float32 array of last-token residuals at every layer."""
    L = len(_hf.layers(model))
    hooks = _hf.BlockHooks(model, ("resid",), list(range(L)))
    dev = _hf.first_device(model)
    tok.padding_side = "right"
    out = []
    for b in range(0, len(texts), batch_size):
        batch = texts[b:b + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len,
                   add_special_tokens=False).to(dev)
        hooks.clear()
        o = model(**enc, output_hidden_states=True, use_cache=False)
        mask = enc["attention_mask"].bool()
        lens = mask.sum(1)
        per_layer = []
        for l in range(L + 1):
            h = o.hidden_states[0] if l == 0 else hooks.store["resid"][l - 1]
            h = h.float()
            v = h[torch.arange(h.shape[0]), lens - 1]
            per_layer.append(v.cpu())
        stacked = torch.stack(per_layer, 1)  # [B, L+1, d]
        out.extend(list(stacked.numpy()))
    hooks.remove()
    return np.stack(out)  # [n_texts, L+1, d]


def run(args, ctx):
    model, tok = _hf.load(args["model"], args.get("dtype", "bfloat16"), "cuda")
    pairs = args["pairs"]
    labels = args.get("labels")
    mine = ctx.items(pairs)  # [(global_idx, [a, b])]
    idx = [g for g, _ in mine]
    flat_texts = []
    for _, (a, b) in mine:
        flat_texts.append(a)
        flat_texts.append(b)
    resid = _last_token_resid(model, tok, flat_texts, args.get("max_len", 4096), args.get("batch_size", 16))
    # resid: [2*n_pairs, L+1, d] interleaved a,b,a,b,...
    a_vecs = resid[0::2]  # [n_pairs, L+1, d]
    b_vecs = resid[1::2]
    num = (a_vecs * b_vecs).sum(-1)
    den = np.linalg.norm(a_vecs, axis=-1) * np.linalg.norm(b_vecs, axis=-1) + 1e-9
    cos = (num / den).astype(np.float32)  # [n_pairs, L+1]
    np.save(ctx.out_dir / "cosine.npy", cos)
    ctx.report(tokens_in=int(flat_texts.__len__()), items=len(idx))
    ctx.save_json("index.json", {"global_index": idx,
                                  "labels": [labels[g] for g in idx] if labels else None,
                                  "n_layers": a_vecs.shape[1]})


def merge(args, ctx):
    parts = [(d, json.load(open(d / "index.json"))) for d in ctx.shard_dirs()]
    order = np.argsort(np.concatenate([np.array(p["global_index"]) for _, p in parts]))
    cos = np.concatenate([np.load(d / "cosine.npy") for d, _ in parts])[order]
    labels_flat = sum(([l for l in p["labels"]] if p["labels"] else [None] * len(p["global_index"])
                        for _, p in parts), [])
    labels_sorted = [labels_flat[i] for i in order]
    np.save(ctx.final_dir / "cosine.npy", cos.astype(np.float32))
    metrics = {
        "n_pairs": int(cos.shape[0]),
        "n_layers": int(cos.shape[1]),
        "mean_cosine_per_layer": cos.mean(0).round(6).tolist(),
    }
    if labels_sorted and any(l is not None for l in labels_sorted):
        for lab in sorted(set(l for l in labels_sorted if l is not None)):
            sel = [i for i, l in enumerate(labels_sorted) if l == lab]
            metrics[f"mean_cosine_per_layer__{lab}"] = cos[sel].mean(0).round(6).tolist()
            metrics[f"min_cosine__{lab}"] = float(cos[sel].min())
            metrics[f"max_cosine__{lab}"] = float(cos[sel].max())
    ctx.save_json("index.json", {"labels": labels_sorted, "n_layers": int(cos.shape[1])}, final=True)
    ctx.save_json("metrics.json", metrics, final=True)
