TOOL = dict(
    name="logit_lens", version="0.1.0", tier="candidate",
    purpose="Decode every layer's residual through final norm + unembedding; top-k tokens and target log-prob/rank per layer",
    added_for="initial toolkit (2026-11-03): where in depth a token becomes readable",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/lens.jsonl (one row per text), out/metrics.json (mean target log-prob and rank per layer)",
    mem_factor=1.6,
)
"""args
  model, edit_dir (optional), texts | texts_file | chats | chats_file (as in activation_capture)
  targets      optional: one token string or id per text, scored at the LAST position of each text
  topk 10, layers 'all' (0 = embeddings ... L = last block output), dtype 'bfloat16', batch_size 8
Uses hooked block outputs (pre final norm) and applies the final norm ONCE, so layer L equals the
model's own logits exactly (checked by selftest).
"""
import json

import numpy as np
import torch

from nnlab.tools import _hf
from nnlab.tools.activation_capture import _texts


@torch.no_grad()
def lens(model, tok, items, layer_ids, topk, targets=None, batch_size=8):
    norm, head = _hf.final_norm(model), model.get_output_embeddings()
    L = len(_hf.layers(model))
    hooks = _hf.BlockHooks(model, ("resid",))
    tok.padding_side = "right"
    dev = _hf.first_device(model)
    rows = []
    for b in range(0, len(items), batch_size):
        batch = items[b:b + batch_size]
        enc = tok([x["text"] for x in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        hooks.clear()
        o = model(**enc, output_hidden_states=True, use_cache=False)
        last = enc["attention_mask"].sum(1) - 1
        ar = torch.arange(len(batch), device=dev)
        per = []
        for l in layer_ids:
            h = o.hidden_states[0] if l == 0 else hooks.store["resid"][l - 1]
            v = h[ar, last]
            logits = head(norm(v.to(next(norm.parameters()).device))).float()
            per.append(logits.log_softmax(-1))
        lp = torch.stack(per, 1)                         # [B, n_layers, V]
        top = lp.topk(topk, -1)
        for i, x in enumerate(batch):
            r = {"id": x["id"], "n_tokens": int(last[i]) + 1, "layers": layer_ids,
                 "topk_ids": top.indices[i].tolist(), "topk_logprob": top.values[i].round(decimals=4).tolist(),
                 "model_logits_maxabs_diff_last_layer": None}
            if layer_ids[-1] == L:
                r["model_logits_maxabs_diff_last_layer"] = float(
                    (lp[i, -1] - o.logits[i, last[i]].float().log_softmax(-1)).abs().max())
            if targets is not None:
                t = targets[b + i]
                tid = t if isinstance(t, int) else tok.encode(t, add_special_tokens=False)[0]
                tl = lp[i, :, tid]
                r["target_id"] = tid
                r["target_logprob"] = tl.round(decimals=4).tolist()
                r["target_rank"] = (lp[i] > tl[:, None]).sum(-1).tolist()
            rows.append(r)
    hooks.remove()
    return rows


def run(args, ctx):
    model, tok = _hf.load(args["model"], args.get("dtype", "bfloat16"), "cuda", args.get("edit_dir"))
    L = len(_hf.layers(model))
    layer_ids = list(range(L + 1)) if args.get("layers", "all") == "all" else [int(x) for x in args["layers"]]
    items = _texts(args, tok)
    mine = ctx.items(items)
    targets = args.get("targets")
    rows = lens(model, tok, [x for _, x in mine], layer_ids, args.get("topk", 10),
                [targets[g] for g, _ in mine] if targets else None, args.get("batch_size", 8))
    with open(ctx.out_dir / "lens.jsonl", "w") as f:
        for (g, _), r in zip(mine, rows):
            f.write(json.dumps({"global_index": g, **r}) + "\n")
    ctx.report(tokens_in=sum(r["n_tokens"] for r in rows), items=len(rows))


def merge(args, ctx):
    rows = []
    for d in ctx.shard_dirs():
        rows += [json.loads(l) for l in open(d / "lens.jsonl")]
    rows.sort(key=lambda r: r["global_index"])
    with open(ctx.final_dir / "lens.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    m = {"n_items": len(rows), "layers": rows[0]["layers"] if rows else []}
    if rows and "target_logprob" in rows[0]:
        m["mean_target_logprob"] = np.mean([r["target_logprob"] for r in rows], 0).round(4).tolist()
        m["median_target_rank"] = np.median([r["target_rank"] for r in rows], 0).tolist()
    ctx.save_json("metrics.json", m, final=True)


def selftest(ctx):
    """Known answer: the lens at the last layer equals the model's own next-token log-probs."""
    res = {"checks": {}}
    texts = [{"id": 0, "text": "The capital of France is"}, {"id": 1, "text": "1, 2, 3, 4,"}]
    for name in ("gpt2", "qwen3.5-0.8b"):
        if not _hf.model_path(name).exists():
            res["checks"][name] = "skipped: weights not on this host"
            continue
        model, tok = _hf.load(name, "float32", "cuda")
        L = len(_hf.layers(model))
        rows = lens(model, tok, texts, list(range(L + 1)), 5)
        d = max(r["model_logits_maxabs_diff_last_layer"] for r in rows)
        res["checks"][name] = {"last_layer_vs_model_logprob_maxabs": d, "pass": d < 1e-3,
                               "top1_last_layer": [tok.decode([r["topk_ids"][-1][0]]) for r in rows]}
        del model
        torch.cuda.empty_cache()
    ran = [v for v in res["checks"].values() if isinstance(v, dict)]
    res["pass"] = bool(ran) and all(v["pass"] for v in ran)
    return res
