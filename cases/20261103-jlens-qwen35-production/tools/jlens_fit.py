TOOL = dict(
    name="jlens_fit", version="0.1.0", tier="exploratory",
    purpose="Production J-lens fit with the Qwen3 recipe (fp32, 1,000 x 128-token WikiText passages, chosen target layer); writes the full lens and two disjoint halves for the noise floor",
    added_for="20261103-jlens-qwen35-production: user asked to fit the Qwen3.5-0.8B lens on athena6",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/lens_fp32.pt, out/half_A.pt (passages 0-499), out/half_B.pt (500-999), out/metrics.json (split-half cos and rel diff per layer)",
)
"""args: model, prompts_file, n_prompts 1000, target_layer -2, dim_batch 16, max_seq_len 128.
Each shard fits its passages of half A and of half B separately (checkpointed, resumable); merge() combines
them with JacobianLens.merge (n_prompts-weighted mean), exactly like the Qwen3 production lenses."""
import json
import time


def run(args, ctx):
    import torch
    import jlens
    from jlens.fitting import fit
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "float32", "cuda")
    m = jlens.from_hf(model, tok)
    n = int(args.get("n_prompts", 1000))
    prompts = json.load(open(args["prompts_file"]))[:n]
    mine = ctx.items(prompts)
    halves = {"A": [p for g, p in mine if g < n // 2], "B": [p for g, p in mine if g >= n // 2]}
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    info = {}
    for h, ps in halves.items():
        if not ps:
            continue
        lens = fit(m, ps, target_layer=int(args.get("target_layer", -2)), dim_batch=int(args.get("dim_batch", 16)),
                   max_seq_len=int(args.get("max_seq_len", 128)), checkpoint_path=str(ctx.out_dir / f"ckpt_{h}.pt"),
                   checkpoint_every=5)
        lens.save(str(ctx.out_dir / f"lens_{h}.pt"), dtype=torch.float32)
        info[h] = {"n": len(ps), "seconds": round(time.time() - t0, 1)}
        ctx.log(f"half {h}: {len(ps)} passages done")
    dt = time.time() - t0
    ctx.save_json("shard.json", {"halves": info, "seconds": round(dt, 1),
                                 "s_per_prompt": round(dt / max(len(mine), 1), 2),
                                 "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    ctx.report(tokens_in=len(mine) * int(args.get("max_seq_len", 128)), items=len(mine))


def merge(args, ctx):
    import torch
    try:
        from jlens import JacobianLens
    except ImportError:
        from jlens.lens import JacobianLens
    A, B, meta = [], [], []
    for d in ctx.shard_dirs():
        meta.append(json.load(open(d / "shard.json")))
        if (d / "lens_A.pt").exists():
            A.append(JacobianLens.load(str(d / "lens_A.pt")))
        if (d / "lens_B.pt").exists():
            B.append(JacobianLens.load(str(d / "lens_B.pt")))
    la, lb = JacobianLens.merge(A), JacobianLens.merge(B)
    full = JacobianLens.merge([la, lb])
    for name, l in (("half_A.pt", la), ("half_B.pt", lb), ("lens_fp32.pt", full)):
        l.save(str(ctx.final_dir / name), dtype=torch.float32)
    cos, rel = {}, {}
    for layer in full.source_layers:
        a, b = la.jacobians[layer], lb.jacobians[layer]
        cos[str(layer)] = round(float((a * b).sum() / (a.norm() * b.norm())), 5)
        rel[str(layer)] = round(float((a - b).norm() / full.jacobians[layer].norm()), 4)
    ctx.save_json("metrics.json", {
        "n_prompts": full.n_prompts, "n_half_A": la.n_prompts, "n_half_B": lb.n_prompts,
        "source_layers": full.source_layers, "d_model": full.d_model,
        "split_half_cos": cos, "split_half_rel_diff": rel,
        "s_per_prompt_mean": round(sum(m_["s_per_prompt"] for m_ in meta) / len(meta), 2),
        "peak_gb_max": max(m_["peak_gb"] for m_ in meta)}, final=True)
