TOOL = dict(
    name="jlens_feasibility", version="0.0.1", tier="exploratory",
    purpose="Can anthropics/jacobian-lens fit a J-lens on Qwen3.5 (Gated DeltaNet + attention hybrid)? Time, memory, gradient flow, shard agreement",
    added_for="20261103-jlens-qwen35-feasibility: user asked whether the Qwen3 J-lens recipe transfers to Qwen3.5",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/metrics.json (s/prompt, peak GB, per-layer Frobenius norm, split-half cosine per layer)",
)
"""args: model, prompts_file (json list of strings), n_prompts 16, target_layer -2, dim_batch 16, max_seq_len 128
Same recipe as the production Qwen3 lenses: fp32, penultimate target, default skip_first."""
import json
import time


def run(args, ctx):
    import torch
    import jlens
    from jlens.fitting import fit
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "float32", "cuda")
    m = jlens.from_hf(model, tok)
    prompts = json.load(open(args["prompts_file"]))[: int(args.get("n_prompts", 16))]
    mine = [p for _, p in ctx.items(prompts)]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    lens = fit(m, mine, target_layer=int(args.get("target_layer", -2)), dim_batch=int(args.get("dim_batch", 16)),
               max_seq_len=int(args.get("max_seq_len", 128)))
    dt = time.time() - t0
    J = {int(k): v.detach().float().cpu() for k, v in lens.jacobians.items()}
    torch.save(J, ctx.out_dir / "J.pt")
    ctx.save_json("shard.json", {"n_prompts": len(mine), "seconds": round(dt, 1),
                                 "s_per_prompt": round(dt / max(len(mine), 1), 2),
                                 "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                 "layers": sorted(J), "layer_kinds": _hf.layer_kinds(model),
                                 "fro": {str(l): float(J[l].norm()) for l in sorted(J)}})
    ctx.report(tokens_in=len(mine) * int(args.get("max_seq_len", 128)), items=len(mine))


def merge(args, ctx):
    import torch
    shards = [(json.load(open(d / "shard.json")), torch.load(d / "J.pt")) for d in ctx.shard_dirs()]
    layers = shards[0][0]["layers"]
    half = len(shards) // 2
    A = {l: sum(s[1][l] for s in shards[:half]) / half for l in layers}
    B = {l: sum(s[1][l] for s in shards[half:]) / (len(shards) - half) for l in layers}
    cos = {str(l): round(float((A[l] * B[l]).sum() / (A[l].norm() * B[l].norm())), 4) for l in layers}
    ctx.save_json("metrics.json", {
        "n_shards": len(shards), "prompts": sum(s[0]["n_prompts"] for s in shards),
        "s_per_prompt_mean": round(sum(s[0]["s_per_prompt"] for s in shards) / len(shards), 2),
        "peak_gb_max": max(s[0]["peak_gb"] for s in shards),
        "layer_kinds": shards[0][0]["layer_kinds"],
        "fro_mean": {str(l): round(sum(s[0]["fro"][str(l)] for s in shards) / len(shards), 3) for l in layers},
        "split_half_cos": cos,
        "note": "split half over shards of 2 prompts each: a noise floor for 16 prompts, not the 1,000-prompt lens"},
        final=True)
