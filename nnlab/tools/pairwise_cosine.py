TOOL = dict(
    name="pairwise_cosine",
    version="0.1.0",
    tier="candidate",
    purpose="Per-layer cosine similarity between last-token residuals of two texts, for a list of text pairs",
    added_for="20261103-harness-test-s2-pairwise-cosine (S5 branch proposal): no library tool computes pairwise "
               "similarity directly; activation_capture + a manual diff script was the only path before this.",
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
Caution: pool is always 'last' token; if every item in `pairs` ends on the same token (e.g. all end in
"."), layer-0 cosine is trivially 1.0 for every pair, identical or not (same embedding vector).
Pick pairs whose final token differs when a non-trivial layer-0 baseline matters.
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


def _cosine_for_pairs(model, tok, pairs, max_len, batch_size):
    flat_texts = []
    for a, b in pairs:
        flat_texts.append(a)
        flat_texts.append(b)
    resid = _last_token_resid(model, tok, flat_texts, max_len, batch_size)
    a_vecs = resid[0::2]
    b_vecs = resid[1::2]
    num = (a_vecs * b_vecs).sum(-1)
    den = np.linalg.norm(a_vecs, axis=-1) * np.linalg.norm(b_vecs, axis=-1) + 1e-9
    return (num / den).astype(np.float32)  # [n_pairs, L+1]


def run(args, ctx):
    model, tok = _hf.load(args["model"], args.get("dtype", "bfloat16"), "cuda")
    pairs = args["pairs"]
    labels = args.get("labels")
    mine = ctx.items(pairs)  # [(global_idx, [a, b])]
    idx = [g for g, _ in mine]
    cos = _cosine_for_pairs(model, tok, [p for _, p in mine], args.get("max_len", 4096), args.get("batch_size", 16))
    np.save(ctx.out_dir / "cosine.npy", cos)
    ctx.report(tokens_in=int(2 * len(idx)), items=len(idx))
    ctx.save_json("index.json", {"global_index": idx,
                                  "labels": [labels[g] for g in idx] if labels else None,
                                  "n_layers": cos.shape[1]})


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


def selftest(ctx):
    """Known answer: identical-text pairs (different final token so layer 0 is non-trivial) must give
    cosine 1.0 at every layer (bit-exact forward pass, same input twice); a pair of unrelated texts with
    different final tokens must give cosine < 0.9999 at layer 0 (different embeddings) and the model with
    its own output reused does not silently return all-NaN or all-zero."""
    res = {"checks": {}}
    for name in ("gpt2", "qwen3-0.6b-base"):
        if not _hf.model_path(name).exists():
            res["checks"][name] = "skipped: weights not on this host"
            continue
        model, tok = _hf.load(name, "float32", "cuda")
        identical_pairs = [
            ["The sky turned a deep shade of orange at dusk.", "The sky turned a deep shade of orange at dusk."],
            ["Researchers published their findings in a peer reviewed journal.",
             "Researchers published their findings in a peer reviewed journal."],
        ]
        different_pairs = [
            ["The sky turned a deep shade of orange at dusk.", "The engine failed during the final test flight."],
            ["Researchers published their findings in a peer reviewed journal.",
             "The bakery closed early because of a power outage."],
        ]
        cos_id = _cosine_for_pairs(model, tok, identical_pairs, 512, 4)
        cos_diff = _cosine_for_pairs(model, tok, different_pairs, 512, 4)
        max_dev_identical = float(np.abs(cos_id - 1.0).max())
        layer0_diff_cos = float(cos_diff[:, 0].max())
        ok = max_dev_identical < 1e-4 and layer0_diff_cos < 0.9999 and np.isfinite(cos_id).all()
        res["checks"][name] = {"max_dev_identical": max_dev_identical, "layer0_diff_cos_max": layer0_diff_cos,
                               "pass": bool(ok)}
        del model
        torch.cuda.empty_cache()
    ran = [v for v in res["checks"].values() if isinstance(v, dict)]
    res["pass"] = bool(ran) and all(bool(v["pass"]) for v in ran)
    return res
