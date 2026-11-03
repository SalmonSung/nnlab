TOOL = dict(name="norm_profile", version="0.0.1", tier="exploratory",
    purpose="smoke: residual norm per layer at the last token", added_for="20261103-smoke-harness-0-6b",
    author_model="claude-opus-5-5", outputs="out/metrics.json")
def run(args, ctx):
    import torch
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "bfloat16", "cuda")
    hooks = _hf.BlockHooks(model, ("resid",))
    texts = [t for _, t in ctx.items(args["texts"])]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        model(**enc, use_cache=False)
    norms = [float(hooks.store["resid"][l][:, -1].float().norm(dim=-1).mean()) for l in sorted(hooks.store["resid"])]
    ctx.save_json("metrics.json", {"norms": [round(x, 3) for x in norms]}, final=True)
    ctx.report(tokens_in=int(enc["attention_mask"].sum()))
