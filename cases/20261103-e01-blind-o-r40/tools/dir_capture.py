TOOL = dict(
    name="dir_capture", version="0.0.1", tier="exploratory",
    purpose="Teacher-forced capture of per-layer mean normalised mixer inputs (input_layernorm output) at first-content tokens of thinking lines, split by token class (Wait vs other first words), plus all generated tokens; for building token-identity directions",
    added_for="20261103-e01-blind-o-r40: direction that carries 'this line starts with Wait' into attention values",
    author_model="claude-opus-5-5",
    outputs="out/means.npz (sum_<cls> [nL, D], cnt_<cls>), out/metrics.json",
)
import json
from pathlib import Path
import numpy as np
import torch

def run(args, ctx):
    from nnlab.tools import _hf
    import importlib.util
    spec = importlib.util.spec_from_file_location("wc", args["wait_causal_path"]); wc = importlib.util.module_from_spec(spec); spec.loader.exec_module(wc)
    model, tok = _hf.load(args["model"], "bfloat16", "cuda", args.get("edit_dir"))
    L = _hf.layers(model); nL = len(L); D = model.config.hidden_size
    wids = wc._single(tok, ["Wait", " Wait"])
    cls = ["wait", "other", "all"]
    sums = {c: torch.zeros(nL, D, device="cuda", dtype=torch.float64) for c in cls}
    sq = {c: torch.zeros(nL, device="cuda", dtype=torch.float64) for c in cls}
    cnt = {c: 0 for c in cls}
    cache = {}
    for _, it in ctx.items(args["items"]):
        b = wc.build(it, tok, cache)
        ids = b["ids"]
        first = [p + 1 for p in b["pos"]]                 # positions of first content tokens
        isw = [ids[q] in wids for q in first]
        store = {}; hs = []
        for li, lay in enumerate(L):
            hs.append(lay.input_layernorm.register_forward_hook(lambda m, i, o, li=li: store.__setitem__(li, o[0])))
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
        for hh in hs: hh.remove()
        Wq = torch.tensor([q for q, w in zip(first, isw) if w], device="cuda", dtype=torch.long)
        Oq = torch.tensor([q for q, w in zip(first, isw) if not w], device="cuda", dtype=torch.long)
        Aq = torch.arange(b["gstart"], len(ids), device="cuda")
        for c, Q in (("wait", Wq), ("other", Oq), ("all", Aq)):
            if len(Q) == 0: continue
            X = torch.stack([store[li][Q].float() for li in range(nL)])     # nL, n, D
            sums[c] += X.sum(1).double(); sq[c] += X.pow(2).sum((1, 2)).double(); cnt[c] += len(Q)
        store.clear()
    np.savez(ctx.out_dir / "means.npz", **{f"sum_{c}": sums[c].cpu().numpy() for c in cls}, **{f"sq_{c}": sq[c].cpu().numpy() for c in cls},
             **{f"cnt_{c}": np.array(cnt[c]) for c in cls})
    ctx.report(tokens_in=cnt["all"], backend="hf")

def merge(args, ctx):
    acc = None
    for d in ctx.shard_dirs():
        z = dict(np.load(d / "means.npz"))
        acc = z if acc is None else {k: acc[k] + z[k] for k in acc}
    np.savez(ctx.final_dir / "means.npz", **acc)
    ctx.save_json("metrics.json", {k: int(v) for k, v in acc.items() if k.startswith("cnt_")}, final=True)
