TOOL = dict(
    name="ov_selfscore", version="0.0.1", tier="exploratory",
    purpose="Weights only (no model input): for every full-attention head, OV self-logit score of tokens: how much attending to token t raises (copy) or lowers (copy suppression) the logit of t, using the token embedding passed through the layer's input norm gain as the value-side proxy",
    added_for="20261103-e01-blind-o-r40: classify heads as copiers vs copy-suppressors from the weights",
    author_model="claude-opus-5-5",
    outputs="out/metrics.json (per head median/mean self-score over tokens, score for Wait)",
)
import json
import numpy as np
import torch

def run(args, ctx):
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "float32", "cpu")
    L = _hf.layers(model)
    E = model.model.embed_tokens.weight.detach()
    ids = torch.arange(int(args.get("first", 2000)), int(args.get("last", 40000)))
    wid = tok.encode("Wait", add_special_tokens=False)[0]; wid2 = tok.encode(" Wait", add_special_tokens=False)[0]
    ids = torch.cat([ids, torch.tensor([wid, wid2])])
    gf = model.model.norm(torch.ones(1, E.shape[1]))[0]
    U = E[ids] * gf                                  # unembedding (tied) through final norm gain
    out = {}
    nH = model.config.num_attention_heads
    with torch.no_grad():
        for li, lay in enumerate(L):
            if not hasattr(lay, "self_attn"): continue
            a = lay.self_attn
            x = lay.input_layernorm(E[ids][None])[0]          # normed embedding
            V = a.v_proj(x)                                   # n, 2*256
            hd = 256; g = nH // model.config.num_key_value_heads
            Wo = a.o_proj.weight                              # D, nH*hd
            for h in range(nH):
                kv = h // g
                o = V[:, kv * hd:(kv + 1) * hd] @ Wo[:, h * hd:(h + 1) * hd].T     # n, D
                s = (o * U).sum(-1)
                # normalise by typical cross-token score: self minus mean over random others
                perm = torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))
                cross = (o * U[perm]).sum(-1)
                d = (s - cross)
                out[f"L{li}H{h}"] = {"self_minus_cross_median": round(float(d[:-2].median()), 4), "frac_negative": round(float((d[:-2] < 0).float().mean()), 3),
                                     "wait": round(float(d[-2]), 4), "space_wait": round(float(d[-1]), 4), "out_norm": round(float(o.norm(dim=-1).mean()), 3)}
    ctx.save_json("metrics.json", out, final=True)
