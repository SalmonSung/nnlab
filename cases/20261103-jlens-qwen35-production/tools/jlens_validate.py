TOOL = dict(
    name="jlens_validate",
    version="0.0.1",
    tier="exploratory",
    purpose="Validate a fitted J-lens: pass@k of intermediate answers (J-lens vs logit lens) on Anthropic's six lens-eval sets, per-layer top-10 rate, qualitative top-5 readouts.",
    added_for="20261103-jlens-qwen35-production: same eval as jl_merge_eval2.py (Qwen3 family), but for an already-merged lens file, sharded over GPUs.",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/metrics.json (pass@k per eval set and mode, top10_rate_by_layer, qualitative); shards/<i>/ranks.json",
)
"""args: model (nnlab name), lens_path, evaldir, eval_limit (0 = all). No next-token metric (J-lens is by design the
worst next-token predictor mid-network)."""
import glob, json, os

KS = [1, 5, 10, 50, 100]
NUM = ["zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen","fourteen",
       "fifteen","sixteen","seventeen","eighteen","nineteen","twenty"]
OPS = {"multiplication": ["×", "*", "times", "multiply", "multiplied", "product"], "addition": ["+", "plus", "add", "sum"],
       "subtraction": ["-", "minus", "subtract", "difference"], "division": ["÷", "/", "divided", "divide"]}


def _items(evaldir, limit):
    out = []
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(evaldir), "lens-eval-*.json"))):
        name = os.path.basename(f)[len("lens-eval-"):-5]
        its = json.load(open(f))["items"]
        if limit:
            its = its[:limit]
        out += [(name, i, it) for i, it in enumerate(its)]
    return out


def run(args, ctx):
    import torch, jlens
    from jlens.lens import JacobianLens
    from nnlab.tools import _hf
    hf, tok = _hf.load(args["model"], "float32", "cuda")
    m = jlens.from_hf(hf, tok)
    full = JacobianLens.load(os.path.expanduser(args["lens_path"]))
    layers = full.source_layers

    def variants(x):
        base = list(x) if isinstance(x, list) else [x]
        forms_all = set()
        for s in base:
            s = str(s); forms = {s, s.lower(), s.capitalize()}
            if s.isdigit() and int(s) <= 20: forms |= {NUM[int(s)], NUM[int(s)].capitalize()}
            if s.lower() in OPS: forms |= set(OPS[s.lower()])
            for f in forms: forms_all |= {f, " " + f}
        ids = set()
        for f in forms_all:
            t = tok(f, add_special_tokens=False).input_ids
            if len(t) == 1: ids.add(t[0])
        return sorted(ids)

    def readpos(name, ids):
        if name == "poetry":
            toks = [tok.decode([i]) for i in ids[0].tolist()]
            nl = [k for k, t in enumerate(toks) if "\n" in t]
            return nl[-1] if nl else ids.shape[1] - 1
        return ids.shape[1] - 1

    mine = ctx.items(_items(args["evaldir"], args.get("eval_limit", 0)))
    rows, n_tok = [], 0
    with torch.no_grad():
        for k, (_gi, (name, idx, it)) in enumerate(mine):
            ids = m.encode(it["prompt"], max_length=512); p = readpos(name, ids); n_tok += int(ids.shape[1])
            out = {}
            for mode, uj in (("jlens", True), ("logit", False)):
                ll, _, _ = full.apply(m, it["prompt"], positions=[p], use_jacobian=uj)
                out[mode] = torch.stack([ll[l][0] for l in layers])
            for inter in it["intermediates"]:
                cand = variants(inter)
                rec = {"set": name, "item": idx, "inter": str(inter), "single_token": bool(cand)}
                if cand:
                    for mode in ("jlens", "logit"):
                        lg = out[mode]
                        ranks = torch.stack([(lg > lg[:, c:c + 1]).sum(1) for c in cand]).min(0).values + 1
                        rec[mode] = [int(r) for r in ranks.tolist()]
                rows.append(rec)
            if k % 50 == 0:
                ctx.log(f"{k + 1}/{len(mine)} items")
    ctx.save_json("ranks.json", {"layers": layers, "rows": rows})
    if ctx.shard_index <= 0:
        Q = {}
        for ptxt in ["Fact: The currency used in the country shaped like a boot is",
                     "Fact: The number of legs on the animal that spins webs is", "He drank a cup of hot"]:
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
        layers = r["layers"]; rows += r["rows"]
        q = os.path.join(d, "qualitative.json")
        if os.path.exists(q): Q = json.load(open(q))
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
    res = {"model": args["model"], "lens_path": args["lens_path"], "source_layers": layers, "evals": ev, "qualitative": Q}
    ctx.save_json("metrics.json", res, final=True)
