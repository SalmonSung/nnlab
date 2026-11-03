TOOL = dict(
    name="jlens_fit", version="0.1.0", tier="candidate",
    purpose="Fit a Jacobian lens (J-lens) with the production recipe: fp32, 1,000 x 128-token WikiText passages, chosen target layer; writes the full lens and two disjoint halves for the noise floor.",
    added_for="Qwen3.5-0.8B production lens (case 20261103-jlens-qwen35-production); promoted from that case's exploratory tool on the user's request.",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/lens_fp32.pt, out/half_A.pt (first half of the passages), out/half_B.pt (second half), out/metrics.json (split-half cos and rel diff per layer, s/passage, peak GB)",
)
"""Jacobian lens: J_l[i, :] = mean over valid source positions s of d(sum_t h_target[t, i]) / d h_l[s]
(valid = skip the first 16 positions and the last one); readout of a residual h at layer l = unembed(J_l h).

args:
  model           nnlab weight name (any HF causal LM that jlens.from_hf supports; Qwen3, Qwen3.5, GPT-2 tested)
  edit_dir        optional edited copy (weight_edit output) to fit the lens of an edited model
  prompts_file    JSON list of passages (default ~/nnlab_data/jlens/prompts_wikitext1000.json, the Qwen3 corpus)
  n_prompts       1000;  halves A = first n/2, B = the rest
  target_layer    -2 (penult, the house default) or -1 (final)
  dim_batch 16, max_seq_len 128
Run parallel="shard": every worker fits its passages of half A and of half B separately (checkpointed,
resumable); merge() combines them with JacobianLens.merge (n_prompts-weighted mean). Stays fp32: bf16 fitting
damages early-layer lenses.  Cost: Qwen3.5-0.8B 10.9 s/passage, 17.3 GB peak on RTX PRO 6000 (2026-11-03)."""
import json
import os
import time

DEFAULT_PROMPTS = "~/nnlab_data/jlens/prompts_wikitext1000.json"


def _lens_cls():
    try:
        from jlens import JacobianLens
    except ImportError:
        from jlens.lens import JacobianLens
    return JacobianLens


def run(args, ctx):
    import torch
    import jlens
    from jlens.fitting import fit
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "float32", "cuda", edit_dir=args.get("edit_dir"))
    m = jlens.from_hf(model, tok)
    n = int(args.get("n_prompts", 1000))
    prompts = json.load(open(os.path.expanduser(args.get("prompts_file", DEFAULT_PROMPTS))))[:n]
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
        lens.save(str(ctx.out_dir / f"lens_{h}.pt"), dtype=torch.float32)     # NB: save() defaults to fp16
        info[h] = {"n": len(ps), "seconds": round(time.time() - t0, 1)}
        ctx.log(f"half {h}: {len(ps)} passages done")
    dt = time.time() - t0
    ctx.save_json("shard.json", {"halves": info, "seconds": round(dt, 1),
                                 "s_per_prompt": round(dt / max(len(mine), 1), 2),
                                 "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    ctx.report(tokens_in=len(mine) * int(args.get("max_seq_len", 128)), items=len(mine))


def merge(args, ctx):
    import torch
    JacobianLens = _lens_cls()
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
        a, b = la.jacobians[layer].double(), lb.jacobians[layer].double()   # fp64: fp32 dot over d^2 terms overshoots
        cos[str(layer)] = round(float((a * b).sum() / (a.norm() * b.norm())), 5)
        rel[str(layer)] = round(float((a - b).norm() / full.jacobians[layer].double().norm()), 4)
    ctx.save_json("metrics.json", {
        "n_prompts": full.n_prompts, "n_half_A": la.n_prompts, "n_half_B": lb.n_prompts,
        "source_layers": full.source_layers, "d_model": full.d_model,
        "split_half_cos": cos, "split_half_rel_diff": rel,
        "s_per_prompt_mean": round(sum(m_["s_per_prompt"] for m_ in meta) / len(meta), 2),
        "peak_gb_max": max(m_["peak_gb"] for m_ in meta)}, final=True)


PROMPT_A = ("The river rises in the northern hills and flows south through a broad valley of farms and small towns, "
            "where it is joined by several streams before it turns east toward the coast and the old harbour city.")
PROMPT_B = ("In 1887 the society opened a reading room in the town hall, and within a decade its library had grown to "
            "several thousand volumes on history, natural science, travel and the local trades of the county.")


def _manual_rows(model, ids, blocks, src_layers, tgt, dims, skip_first=16):
    """Independent autograd computation of J rows from the definition (no jlens code)."""
    import torch
    acts, hs = {}, []
    def mk(i):
        def hook(mod, inp, out):
            t = out if torch.is_tensor(out) else out[0]
            if i in src_layers and not t.requires_grad:   # jlens.from_hf freezes the parameters
                t.requires_grad_(True)
            acts[i] = t
        return hook
    for i in set(src_layers) | {tgt}:
        hs.append(blocks[i].register_forward_hook(mk(i)))
    try:
        with torch.enable_grad():
            model(ids)
            T = ids.shape[1]
            pos = torch.arange(skip_first, T - 1, device=ids.device)
            rows = {s: [] for s in src_layers}
            for i in dims:
                gs = torch.autograd.grad(acts[tgt][0, pos, i].sum(), [acts[s] for s in src_layers], retain_graph=True)
                for s, g in zip(src_layers, gs):
                    rows[s].append(g[0, pos].float().mean(0).cpu())
    finally:
        for h in hs:
            h.remove()
    return {s: torch.stack(v) for s, v in rows.items()}


def selftest(ctx):
    """Known answers: (1) jlens rows equal an independent autograd computation from the definition;
    (2) fit() over two passages equals the mean of the per-passage Jacobians; (3) merging two one-passage lenses
    (the shard/merge path) equals fitting both at once."""
    import torch
    import jlens
    from jlens.fitting import fit, jacobian_for_prompt
    from nnlab.tools import _hf
    JacobianLens = _lens_cls()
    res = {"checks": {}}
    for name in ("gpt2", "qwen3.5-0.8b"):
        if not _hf.model_path(name).exists():
            res["checks"][name] = "skipped: weights not on this host"
            continue
        model, tok = _hf.load(name, "float32", "cuda")
        m = jlens.from_hf(model, tok)
        L = m.n_layers
        tgt = L - 2
        srcs = [1, L // 2]
        d = m.d_model
        dims = [0, 7, d // 2, d - 1]
        J, T, nv = jacobian_for_prompt(m, PROMPT_A, srcs, target_layer=tgt, dim_batch=8, max_seq_len=128)
        ids = m.encode(PROMPT_A, max_length=128).to(_hf.first_device(model))
        man = _manual_rows(model, ids, _hf.layers(model), srcs, tgt, dims)
        e1 = max(float((J[s][dims] - man[s]).abs().max() / man[s].abs().max()) for s in srcs)
        JB, _, _ = jacobian_for_prompt(m, PROMPT_B, [srcs[1]], target_layer=tgt, dim_batch=8, max_seq_len=128)
        both = fit(m, [PROMPT_A, PROMPT_B], target_layer=tgt, dim_batch=16, max_seq_len=128)
        s = srcs[1]
        mean_ab = (J[s] + JB[s]) / 2
        e2 = float((both.jacobians[s] - mean_ab).norm() / mean_ab.norm())
        la = fit(m, [PROMPT_A], target_layer=tgt, dim_batch=16, max_seq_len=128)
        lb = fit(m, [PROMPT_B], target_layer=tgt, dim_batch=16, max_seq_len=128)
        mg = JacobianLens.merge([la, lb])
        e3 = max(float((mg.jacobians[l] - both.jacobians[l]).norm() / both.jacobians[l].norm()) for l in both.source_layers)
        res["checks"][name] = {"rows_vs_autograd_max_rel": e1, "fit_vs_mean_rel": e2, "merge_vs_joint_rel": e3,
                               "seq_len": T, "n_valid_positions": nv, "jacobian_norm_layer": float(J[s].norm()),
                               "pass": e1 < 1e-4 and e2 < 1e-5 and e3 < 1e-5 and float(J[s].norm()) > 0}
        del model, m
        torch.cuda.empty_cache()
    ran = [v for v in res["checks"].values() if isinstance(v, dict)]
    res["pass"] = bool(ran) and all(v["pass"] for v in ran)
    return res
