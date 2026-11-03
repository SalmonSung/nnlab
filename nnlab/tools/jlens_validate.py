TOOL = dict(
    name="jlens_validate", version="0.1.0", tier="candidate",
    purpose="Validate a fitted J-lens: pass@k of intermediate answers (J-lens vs logit lens) on Anthropic's six lens-eval sets, per-layer top-10 rate, qualitative top-5 readouts.",
    added_for="Qwen3.5-0.8B production lens (case 20261103-jlens-qwen35-production); same eval as the Qwen3 family (jl_merge_eval2.py), promoted on the user's request.",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/metrics.json (evals.<set>.pass@k.{jlens,logit}, top10_rate_by_layer, n_intermediates_scored, qualitative); shards/<i>/ranks.json (per-intermediate rank by layer)",
)
"""args:
  model        nnlab weight name; edit_dir optional
  lens_job     job id of a jlens_fit run (uses <job>/out/lens_fp32.pt), or lens_path = explicit .pt path
  evaldir      default ~/src/jacobian-lens/data/evaluations (lens-eval-<set>.json with items[prompt, intermediates])
  eval_limit   0 = all items (551 over six sets)
Scoring: for each intermediate, its single-token surface forms (case, leading space, number words <= 20,
operator synonyms); rank = 1 + number of vocabulary entries with a strictly higher lens logit (best form);
best over layers -> pass@k.  Never validate with next-token agreement: by design the J-lens is the worst
next-token predictor mid-network.  Run parallel="shard" (items round-robin); about 1 min on 2 GPUs for 0.8B."""
import glob
import json
import os

KS = [1, 5, 10, 50, 100]
DEFAULT_EVALDIR = "~/src/jacobian-lens/data/evaluations"
NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
       "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
OPS = {"multiplication": ["×", "*", "times", "multiply", "multiplied", "product"], "addition": ["+", "plus", "add", "sum"],
       "subtraction": ["-", "minus", "subtract", "difference"], "division": ["÷", "/", "divided", "divide"]}
QUAL = ["Fact: The currency used in the country shaped like a boot is",
        "Fact: The number of legs on the animal that spins webs is", "He drank a cup of hot"]


def variants(tok, x):
    """Single-token ids of the surface forms of an intermediate answer."""
    base = list(x) if isinstance(x, list) else [x]
    forms_all = set()
    for s in base:
        s = str(s)
        forms = {s, s.lower(), s.capitalize()}
        if s.isdigit() and int(s) <= 20:
            forms |= {NUM[int(s)], NUM[int(s)].capitalize()}
        if s.lower() in OPS:
            forms |= set(OPS[s.lower()])
        for f in forms:
            forms_all |= {f, " " + f}
    ids = set()
    for f in forms_all:
        t = tok(f, add_special_tokens=False).input_ids
        if len(t) == 1:
            ids.add(t[0])
    return sorted(ids)


def ranks_by_layer(lg, cand):
    """lg [L, V] lens logits, cand token ids -> [L] best (smallest) rank; rank = 1 + #strictly higher."""
    import torch
    return torch.stack([(lg > lg[:, c:c + 1]).sum(1) for c in cand]).min(0).values + 1


def readpos(tok, name, ids):
    if name == "poetry":
        toks = [tok.decode([i]) for i in ids[0].tolist()]
        nl = [k for k, t in enumerate(toks) if "\n" in t]
        return nl[-1] if nl else ids.shape[1] - 1
    return ids.shape[1] - 1


def _items(evaldir, limit):
    out = []
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(evaldir), "lens-eval-*.json"))):
        name = os.path.basename(f)[len("lens-eval-"):-5]
        its = json.load(open(f))["items"]
        if limit:
            its = its[:limit]
        out += [(name, i, it) for i, it in enumerate(its)]
    return out


def _lens_path(args):
    if args.get("lens_path"):
        return os.path.expanduser(args["lens_path"])
    return os.path.expanduser(f"~/nnlab_runs/{args['lens_job']}/out/lens_fp32.pt")


def run(args, ctx):
    import torch
    import jlens
    from jlens.lens import JacobianLens
    from nnlab.tools import _hf
    hf, tok = _hf.load(args["model"], "float32", "cuda", edit_dir=args.get("edit_dir"))
    m = jlens.from_hf(hf, tok)
    full = JacobianLens.load(_lens_path(args))
    layers = full.source_layers
    mine = ctx.items(_items(args.get("evaldir", DEFAULT_EVALDIR), args.get("eval_limit", 0)))
    rows, n_tok = [], 0
    with torch.no_grad():
        for k, (_gi, (name, idx, it)) in enumerate(mine):
            ids = m.encode(it["prompt"], max_length=512)
            p = readpos(tok, name, ids)
            n_tok += int(ids.shape[1])
            out = {}
            for mode, uj in (("jlens", True), ("logit", False)):
                ll, _, _ = full.apply(m, it["prompt"], positions=[p], use_jacobian=uj)
                out[mode] = torch.stack([ll[l][0] for l in layers])
            for inter in it["intermediates"]:
                cand = variants(tok, inter)
                rec = {"set": name, "item": idx, "inter": str(inter), "single_token": bool(cand)}
                if cand:
                    for mode in ("jlens", "logit"):
                        rec[mode] = [int(r) for r in ranks_by_layer(out[mode], cand).tolist()]
                rows.append(rec)
            if k % 50 == 0:
                ctx.log(f"{k + 1}/{len(mine)} items")
    ctx.save_json("ranks.json", {"layers": layers, "rows": rows})
    if ctx.shard_index <= 0:
        Q = {}
        for ptxt in QUAL:
            Q[ptxt] = {}
            for mode, uj in (("jlens", True), ("logit", False)):
                ll, ml, _ = full.apply(m, ptxt, positions=[-1], use_jacobian=uj)
                Q[ptxt][mode] = {l: [tok.decode([t]) for t in ll[l][0].topk(5).indices] for l in layers[::3] + [layers[-1]]}
            Q[ptxt]["model_next"] = [tok.decode([t]) for t in ml[0].topk(5).indices]
        ctx.save_json("qualitative.json", Q)
    ctx.report(tokens_in=n_tok, items=len(mine))


def merge(args, ctx):
    layers, rows, Q = None, [], {}
    for d in ctx.shard_dirs():
        r = json.load(open(os.path.join(d, "ranks.json")))
        layers = r["layers"]
        rows += r["rows"]
        q = os.path.join(d, "qualitative.json")
        if os.path.exists(q):
            Q = json.load(open(q))
    ev = {}
    for name in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == name]
        sc = [r for r in rs if r["single_token"]]
        e = {"n_items": len({r["item"] for r in rs}), "n_intermediates_scored": len(sc),
             "n_not_single_token": len(rs) - len(sc), "pass@k": {}, "top10_rate_by_layer": {}}
        for mode in ("jlens", "logit"):
            best = [min(r[mode]) for r in sc]
            e["pass@k"][mode] = {k: round(sum(b <= k for b in best) / max(1, len(best)), 3) for k in KS}
            e["top10_rate_by_layer"][mode] = [round(sum(r[mode][li] <= 10 for r in sc) / max(1, len(sc)), 3)
                                              for li in range(len(layers))]
        ev[name] = e
    ctx.save_json("metrics.json", {"model": args["model"], "lens": _lens_path(args), "source_layers": layers,
                                   "evals": ev, "qualitative": Q}, final=True)


def selftest(ctx):
    """Known answers: surface-form mapping (3 -> three, multiplication -> times); rank arithmetic incl. ties;
    logit-mode readout = lm_head(final_norm(h_l)) from HF hidden states; an identity lens reads exactly like the
    logit lens; model_logits = the HF model's own logits."""
    import torch
    import jlens
    from jlens.lens import JacobianLens
    from nnlab.tools import _hf
    res = {"checks": {}}
    lg = torch.tensor([[0.1, 0.5, 0.3], [0.9, 0.2, 0.2]])
    r1, r2 = ranks_by_layer(lg, [2]).tolist(), ranks_by_layer(lg, [1, 2]).tolist()
    res["checks"]["ranks"] = {"got": [r1, r2], "pass": r1 == [2, 2] and r2 == [1, 2]}
    for name in ("gpt2", "qwen3.5-0.8b"):
        if not _hf.model_path(name).exists():
            res["checks"][name] = "skipped: weights not on this host"
            continue
        hf, tok = _hf.load(name, "float32", "cuda")
        m = jlens.from_hf(hf, tok)
        three = tok(" three", add_special_tokens=False).input_ids
        times = tok(" times", add_special_tokens=False).input_ids
        v3, vm_ = variants(tok, "3"), variants(tok, "multiplication")
        ok_var = (len(three) != 1 or three[0] in v3) and (len(times) != 1 or times[0] in vm_)
        L, d = m.n_layers, m.d_model
        lays = [0, L // 2, L - 2]
        ident = JacobianLens(jacobians={l: torch.eye(d) for l in lays}, n_prompts=1, d_model=d)
        ptxt = QUAL[2]
        llJ, mlJ, ids = ident.apply(m, ptxt, positions=[-1], use_jacobian=True)
        llL, mlL, _ = ident.apply(m, ptxt, positions=[-1], use_jacobian=False)
        with torch.no_grad():
            o = hf(ids.to(_hf.first_device(hf)), output_hidden_states=True)
            norm = _hf.final_norm(hf)
            man = {l: hf.lm_head(norm(o.hidden_states[l + 1][0, -1:])).float().cpu() for l in lays}
            model_ref = o.logits[0, -1:].float().cpu()
        scale = float(model_ref.abs().max())
        e_logit = max(float((llL[l] - man[l]).abs().max()) for l in lays) / scale
        e_ident = max(float((llJ[l] - llL[l]).abs().max()) for l in lays) / scale
        e_model = float((mlL - model_ref).abs().max()) / scale
        res["checks"][name] = {"variants_ok": ok_var, "logit_vs_manual_rel": e_logit, "identity_vs_logit_rel": e_ident,
                               "model_logits_vs_hf_rel": e_model,
                               "pass": ok_var and e_logit < 1e-4 and e_ident < 1e-5 and e_model < 1e-4}
        del hf, m
        torch.cuda.empty_cache()
    ran = [v for v in res["checks"].values() if isinstance(v, dict)]
    res["pass"] = bool(ran) and all(v["pass"] for v in ran)
    return res
