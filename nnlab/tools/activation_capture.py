TOOL = dict(
    name="activation_capture", version="0.1.0", tier="candidate",
    purpose="Teacher-forced pass over texts; saves pooled residual / MLP-out / mixer-out / MLP-activation vectors per layer",
    added_for="initial toolkit (2026-11-03): building block for probes, directions and contrasts",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/<site>.npy [n_items, n_layers, dim] float32, out/index.json, out/metrics.json",
    mem_factor=1.6,
)
"""args
  model        weights dir name (e.g. 'qwen3.5-0.8b') ; edit_dir: optional edited model dir (from weight_edit)
  texts | texts_file        raw strings, or objects with 'text' (and optional 'id')
  chats | chats_file        objects {'user': ..., 'assistant': ...}: rendered with the chat template
                            (enable_thinking default true; the assistant text is appended verbatim)
  sites        subset of ['resid', 'mlp_out', 'mixer_out', 'mlp_act']   (default ['resid'])
  layers       'all' or list. resid: 0 = embeddings, l = output of block l-1. Others: block index 0..L-1
  pool         'last' | 'mean' | 'all' ('all' keeps every token; only for <= 64 items)
  max_len 4096, batch_size 8, dtype 'bfloat16'
Right padding is used: in a causal model the padded tail cannot change earlier positions.
"""
import json

import numpy as np
import torch

from nnlab.tools import _hf


def _texts(args, tok):
    items = []
    if args.get("chats") is not None or args.get("chats_file"):
        for k, c in enumerate(_hf.read_items(args, "chats")):
            p = _hf.chat_prompt(tok, c["user"], args.get("enable_thinking", True))
            items.append({"id": c.get("id", k), "text": p + c.get("assistant", "")})
    else:
        for k, t in enumerate(_hf.read_items(args, "texts")):
            items.append(t if isinstance(t, dict) else {"id": k, "text": t})
    return items


@torch.no_grad()
def capture(model, tok, items, sites, layer_ids, pool, max_len, batch_size):
    L = len(_hf.layers(model))
    blk = sorted({l - 1 for l in layer_ids if l >= 1}) if "resid" in sites else []
    other_layers = [l for l in layer_ids if l < L]
    hooks = _hf.BlockHooks(model, sites, sorted(set(blk) | (set(other_layers) if set(sites) - {"resid"} else set())))
    out = {s: [] for s in sites}
    ntok = []
    tok.padding_side = "right"
    dev = _hf.first_device(model)
    for b in range(0, len(items), batch_size):
        batch = items[b:b + batch_size]
        enc = tok([x["text"] for x in batch], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len, add_special_tokens=False).to(dev)
        hooks.clear()
        o = model(**enc, output_hidden_states="resid" in sites, use_cache=False)
        mask = enc["attention_mask"].bool()
        lens = mask.sum(1)
        for s in sites:
            per_layer = []
            for l in layer_ids:
                if s == "resid":
                    h = o.hidden_states[0] if l == 0 else hooks.store["resid"][l - 1]
                else:
                    if l >= L:
                        continue
                    h = hooks.store[s][l]
                h = h.float()
                if pool == "last":
                    v = h[torch.arange(h.shape[0]), lens - 1]
                elif pool == "mean":
                    v = (h * mask[..., None]).sum(1) / lens[:, None]
                else:
                    v = h
                per_layer.append(v.cpu())
            stacked = torch.stack(per_layer, 1)      # [B, n_layers, (T,) d]
            out[s].extend(list(stacked.numpy()) if pool != "all" else
                          [stacked[i, :, : lens[i]].numpy() for i in range(len(batch))])
        ntok.extend(lens.tolist())
    hooks.remove()
    return out, ntok


def run(args, ctx):
    model, tok = _hf.load(args["model"], args.get("dtype", "bfloat16"), "cuda", args.get("edit_dir"))
    L = len(_hf.layers(model))
    sites = args.get("sites", ["resid"])
    layer_ids = list(range(L + 1)) if args.get("layers", "all") == "all" else [int(x) for x in args["layers"]]
    items = _texts(args, tok)
    mine = ctx.items(items)
    pool = args.get("pool", "last")
    if pool == "all" and len(items) > 64:
        raise ValueError("pool='all' is limited to 64 items")
    out, ntok = capture(model, tok, [x for _, x in mine], sites, layer_ids, pool, args.get("max_len", 4096),
                        args.get("batch_size", 8))
    idx = [g for g, _ in mine]
    for s in sites:
        if pool == "all":
            np.savez(ctx.out_dir / f"{s}.npz", **{str(g): a for g, a in zip(idx, out[s])})
        else:
            np.save(ctx.out_dir / f"{s}.npy", np.stack(out[s]) if out[s] else np.zeros((0,)))
    ctx.report(tokens_in=int(sum(ntok)), items=len(idx))
    ctx.save_json("index.json", {"global_index": idx, "ids": [x["id"] for _, x in mine], "n_tokens": ntok,
                                 "layers": layer_ids, "sites": sites, "pool": pool, "layer_kinds": _hf.layer_kinds(model)})


def merge(args, ctx):
    parts = [(d, json.load(open(d / "index.json"))) for d in ctx.shard_dirs()]
    order = np.argsort(np.concatenate([p["global_index"] for _, p in parts]))
    meta = parts[0][1]
    metrics = {"n_items": int(len(order)), "layers": meta["layers"], "pool": meta["pool"]}
    for s in meta["sites"]:
        if meta["pool"] == "all":
            continue
        arr = np.concatenate([np.load(d / f"{s}.npy") for d, _ in parts if np.load(d / f"{s}.npy").size])[order]
        np.save(ctx.final_dir / f"{s}.npy", arr.astype(np.float32))
        metrics[s] = {"shape": list(arr.shape), "mean_norm_per_layer": np.linalg.norm(arr, axis=-1).mean(0).round(4).tolist()}
    ids = sum((p["ids"] for _, p in parts), [])
    ntok = sum((p["n_tokens"] for _, p in parts), [])
    ctx.save_json("index.json", {"ids": [ids[i] for i in order], "n_tokens": [ntok[i] for i in order],
                                 "layers": meta["layers"], "sites": meta["sites"], "pool": meta["pool"],
                                 "layer_kinds": meta["layer_kinds"]}, final=True)
    ctx.save_json("metrics.json", metrics, final=True)


def selftest(ctx):
    """Known answers: (1) hooked block outputs equal HF hidden_states for every non-final layer;
    (2) results do not depend on batch padding (one text alone vs in a padded batch)."""
    res = {"checks": {}}
    texts = ["The cat sat on the mat because it was tired.", "Hi", "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16"]
    for name in ("gpt2", "qwen3.5-0.8b"):
        if not _hf.model_path(name).exists():
            res["checks"][name] = "skipped: weights not on this host"
            continue
        model, tok = _hf.load(name, "float32", "cuda")
        L = len(_hf.layers(model))
        hooks = _hf.BlockHooks(model, ("resid",))
        enc = tok(texts[:1], return_tensors="pt").to(_hf.first_device(model))
        with torch.no_grad():
            o = model(**enc, output_hidden_states=True, use_cache=False)
        d_hook = max(float((hooks.store["resid"][l - 1] - o.hidden_states[l]).abs().max()) for l in range(1, L))
        hooks.remove()
        single = [capture(model, tok, [{"text": t}], ["resid"], list(range(L + 1)), "mean", 512, 1)[0]["resid"][0]
                  for t in texts]
        batched = capture(model, tok, [{"text": t} for t in texts], ["resid"], list(range(L + 1)), "mean", 512, 3)[0]["resid"]
        rel = max(float(np.abs(a - b).max() / (np.abs(a).max() + 1e-9)) for a, b in zip(single, batched))
        res["checks"][name] = {"hook_vs_hidden_states_maxabs": d_hook, "padding_invariance_maxrel": rel,
                               "pass": d_hook < 1e-4 and rel < 1e-3}
        del model
        torch.cuda.empty_cache()
    ran = [v for v in res["checks"].values() if isinstance(v, dict)]
    res["pass"] = bool(ran) and all(v["pass"] for v in ran)
    return res
