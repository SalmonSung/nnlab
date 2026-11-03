TOOL = dict(
    name="wait_causal", version="0.0.2", tier="exploratory",
    purpose="Teacher-forced causal test: under head/neuron scalings, P(Wait) at the first content token of thinking lines (by category), log-prob of all generated tokens (cost on normal text), and for the base condition each full-attention head's attention mass from line starts onto earlier Wait tokens",
    added_for="20261103-e01-blind-o-r40: test whether specific heads drive the self-reinforcing Wait habit",
    author_model="claude-opus-5-5",
    outputs="out/metrics.json (per condition), out/per_text.json, out/attn_wait.json",
)
import json
from pathlib import Path
import numpy as np
import torch

PROCEED = ["So", "Therefore", "Thus", "The", "Final", "Ready", "Yes", "This", "Now", "Next"]

def _single(tok, words):
    out = []
    for w in words:
        e = tok.encode(w, add_special_tokens=False)
        if len(e) == 1: out.append(e[0])
    return out

def _is_pad(s):
    return s.strip(" \t*-#>") == "" and "\n" not in s

def build(it, tok, cache):
    from nnlab.tools import _hf
    gf = it["gen_file"]
    if gf not in cache:
        cache[gf] = {(r["id"], r["sample"]): r["text"] for r in map(json.loads, open(Path(gf).expanduser()))}
    text = cache[gf][(it["id"], it["sample"])]
    if it["kind"] == "loop":
        text = text[:it["onset_char"] + it.get("reps_after", 600)]
    else:
        k = text.find("</think>"); text = text[:k + 8] if k >= 0 else text
    prompt = _hf.chat_prompt(tok, it["prompt"], True)
    enc = tok(prompt + text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]; off = [o[0] - len(prompt) for o in enc["offset_mapping"]]
    strs = [tok.decode([i]) for i in ids]
    T = len(ids); pos, cat = [], []
    for p in range(T - 1):
        if off[p] < 0 or off[p + 1] < 0: continue
        if _is_pad(strs[p + 1]) or "\n" in strs[p + 1]: continue
        q = p
        while q >= 0 and _is_pad(strs[q]): q -= 1
        if q < 0 or not strs[q].endswith("\n"): continue
        if it["kind"] == "healthy": c = "hline"
        else:
            oc = it["onset_char"]; sc = it.get("solved_char")
            c = "inloop" if off[p] >= oc else ("solved" if sc is not None and off[p] >= sc else "presolved")
        pos.append(p); cat.append(c)
    gstart = next(i for i, o in enumerate(off) if o >= 0)
    return dict(ids=ids, pos=pos, cat=cat, gstart=gstart)

def run(args, ctx):
    from nnlab.tools import _hf
    import importlib.util
    spec = importlib.util.spec_from_file_location("loop_tf", args["loop_tf_path"]); lt = importlib.util.module_from_spec(spec); spec.loader.exec_module(lt)
    model, tok = _hf.load(args["model"], "bfloat16", "cuda", args.get("edit_dir"))
    L = _hf.layers(model)
    wids = _single(tok, ["Wait", " Wait"]); pids = _single(tok, PROCEED)
    W = model.lm_head.weight.float()
    cache = {}
    items = [it for _, it in ctx.items(args["items"])]
    built = [(build(it, tok, cache), it) for it in items]
    full = [i for i, l in enumerate(L) if hasattr(l, "self_attn")]
    per = []; attn = {"sum": np.zeros((len(full), model.config.num_attention_heads)), "n": 0}
    for cond in args["conditions"]:
        ab = lt.Ablator(model, cond["ops"])
        for b, it in built:
            ids = b["ids"]; T = len(ids)
            store = {}; hs = []
            want_attn = cond["name"] == "base" and args.get("attn", True) and it["kind"] == "loop"
            if want_attn:
                model.config._attn_implementation = "eager"
                for k, l in enumerate(full):
                    hs.append(L[l].self_attn.register_forward_hook(lambda m, i, o, k=k: store.__setitem__(k, o[1][0])))
            x = torch.tensor([ids], device="cuda")
            with torch.no_grad():
                try:
                    h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
                finally:
                    for hh in hs: hh.remove()
                    model.config._attn_implementation = "sdpa"
                y = x[0, 1:]
                lp_all = torch.empty(T - 1, device="cuda")
                for a in range(0, T - 1, 1024):
                    e = min(T - 1, a + 1024)
                    lp_all[a:e] = (h[a:e].float() @ W.T).log_softmax(-1).gather(1, y[a:e, None])[:, 0]
                P = torch.tensor(b["pos"], device="cuda", dtype=torch.long)
                lg = (h[P].float() @ W.T).log_softmax(-1)
                pw = torch.logsumexp(lg[:, wids], -1).exp().cpu().numpy()
                pp = torch.logsumexp(lg[:, pids], -1).exp().cpu().numpy()
                if want_attn:
                    idt = torch.tensor(ids, device="cuda")
                    isw = torch.isin(idt, torch.tensor(wids, device="cuda")).float()
                    for k in range(len(full)):
                        A = store[k].float()[:, P, :]                 # H, n, T
                        attn["sum"][k] += (A * isw[None, None, :]).sum(-1).mean(-1).cpu().numpy()
                    attn["n"] += 1
            gs = b["gstart"]
            rec = {"cond": cond["name"], "key": it["key"], "kind": it["kind"], "gen_lp": float(lp_all[gs - 1:].mean()),
                   "n_gen": int(T - gs)}
            cats = np.array(b["cat"])
            for c in ["hline", "presolved", "solved", "inloop"]:
                s = cats == c
                rec[f"pw_{c}"] = float(pw[s].mean()) if s.any() else None
                rec[f"pp_{c}"] = float(pp[s].mean()) if s.any() else None
                rec[f"n_{c}"] = int(s.sum())
            isw_line = [int(ids[p + 1] in wids) for p in b["pos"]]
            prior = np.concatenate([[0], np.cumsum(isw_line)[:-1]]) / np.maximum(1, np.arange(len(isw_line)))
            rec["line_prior"] = np.round(prior, 3).tolist(); rec["line_pw"] = np.round(pw, 4).tolist(); rec["line_cat"] = b["cat"]
            per.append(rec)
            store.clear(); torch.cuda.empty_cache()
        ab.remove()
    ctx.save_json("per_text.json", per)
    ctx.save_json("attn.json", {"sum": attn["sum"].tolist(), "n": attn["n"], "full": full})
    ctx.report(tokens_in=int(sum(len(b["ids"]) for b, _ in built) * len(args["conditions"])), backend="hf")

def merge(args, ctx):
    per = []; A = None; n = 0
    for d in ctx.shard_dirs():
        per += json.load(open(d / "per_text.json"))
        a = json.load(open(d / "attn.json")); n += a["n"]
        A = np.array(a["sum"]) if A is None else A + np.array(a["sum"])
        full = a["full"]
    json.dump(per, open(ctx.final_dir / "per_text.json", "w"))
    ctx.save_json("attn_wait.json", {"mean_mass_on_prev_wait": (A / max(1, n)).round(4).tolist(), "n": n, "full_layers": full}, final=True)
    m = {}
    base = {r["key"]: r for r in per if r["cond"] == "base"}
    for c in args["conditions"]:
        rows = [r for r in per if r["cond"] == c["name"]]
        out = {}
        for f in ["gen_lp"] + [f"pw_{k}" for k in ["hline", "presolved", "solved", "inloop"]] + [f"pp_{k}" for k in ["hline", "solved"]]:
            for kind in ["loop", "healthy"]:
                v = [r[f] for r in rows if r["kind"] == kind and r[f] is not None]
                d = [r[f] - base[r["key"]][f] for r in rows if r["kind"] == kind and r[f] is not None and base.get(r["key"], {}).get(f) is not None]
                if v:
                    out[f"{f}|{kind}"] = [round(float(np.mean(v)), 5), round(float(np.mean(d)), 5), round(float(np.std(d) / np.sqrt(len(d))), 5), len(v)]
        m[c["name"]] = out
    ctx.save_json("metrics.json", m, final=True)
