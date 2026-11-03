TOOL = dict(
    name="stop_dla", version="0.0.1", tier="exploratory",
    purpose="Teacher-forced decomposition of the end-of-thinking decision: at line-start positions of saved generations, log-prob of </think> and Wait, and direct logit attribution of every mixer/MLP output and every MLP neuron to </think> and Wait, split by position category",
    added_for="20261103-e01-blind-o-r40: why does the model not close its thinking after it has the answer",
    author_model="claude-opus-5-5",
    outputs="out/metrics.json, out/positions.json (per position lp + per-component DLA), out/neurons_<cat>_<tgt>.npy sums, out/counts.json",
)
"""args
  model, edit_dir
  items: {key, gen_file, id, sample, prompt, kind: loop|healthy, onset_char (loop), solved_char (optional), reps_after (loop: chars after onset to keep)}
Categories of line-start positions (position p whose token contains a newline; we read the prediction for p+1):
  stop      healthy text, next token is </think>
  hline     healthy text, other line starts in thinking
  presolved loop text, line starts before solved_char
  solved    loop text, line starts between solved_char and loop onset
  inloop    loop text, line starts after onset
"""
import json
from pathlib import Path
import numpy as np
import torch

CATS = ["stop", "hline", "presolved", "solved", "inloop"]

def _wait_ids(tok):
    ids = set()
    for s in ["Wait", " Wait"]:
        e = tok.encode(s, add_special_tokens=False)
        if len(e) == 1: ids.add(e[0])
    return sorted(ids)

def run(args, ctx):
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "bfloat16", "cuda", args.get("edit_dir"))
    L = _hf.layers(model); nL = len(L)
    te = tok.convert_tokens_to_ids("</think>"); wids = _wait_ids(tok)
    W = model.lm_head.weight
    g = model.model.norm(torch.ones(1, model.config.hidden_size, device="cuda", dtype=torch.bfloat16)).float()[0]
    u_end = (W[te].float() * g); u_wait = (W[wids].float().mean(0) * g)
    # per-neuron logit weights: W_down[:, n] . u
    Wd = [l.mlp.down_proj.weight.float() for l in L]          # [D, F]
    nw_end = torch.stack([u_end @ w for w in Wd]); nw_wait = torch.stack([u_wait @ w for w in Wd])   # [nL, F]
    F = nw_end.shape[1]
    sums = {(c, t): torch.zeros(nL, F, device="cuda", dtype=torch.float64) for c in CATS for t in ("end", "wait")}
    actsum = {c: torch.zeros(nL, F, device="cuda", dtype=torch.float64) for c in CATS}
    counts = {c: 0 for c in CATS}
    positions = []
    nl_tok = set(i for i in range(len(tok)) if False)
    cache = {}
    for _, it in ctx.items(args["items"]):
        gf = it["gen_file"]
        if gf not in cache:
            cache[gf] = {(r["id"], r["sample"]): r["text"] for r in map(json.loads, open(Path(gf).expanduser()))}
        text = cache[gf][(it["id"], it["sample"])]
        if it["kind"] == "loop":
            text = text[:it["onset_char"] + it.get("reps_after", 600)]
        else:
            k = text.find("</think>")
            text = text[:k + len("</think>")] if k >= 0 else text
        prompt = _hf.chat_prompt(tok, it["prompt"], True)
        enc = tok(prompt + text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]; off = [o[0] - len(prompt) for o in enc["offset_mapping"]]
        T = len(ids)
        x = torch.tensor([ids], device="cuda")
        store = {}
        hs = []
        for li, lay in enumerate(L):
            hs.append(_hf.mixer(lay)[0].register_forward_hook(lambda m, i, o, li=li: store.__setitem__(("mix", li), (o[0] if isinstance(o, tuple) else o)[0])))
            hs.append(lay.mlp.down_proj.register_forward_pre_hook(lambda m, i, li=li: store.__setitem__(("act", li), i[0][0])))
            hs.append(lay.mlp.register_forward_hook(lambda m, i, o, li=li: store.__setitem__(("mlp", li), o[0])))
        hs.append(L[-1].register_forward_hook(lambda m, i, o: store.__setitem__("fin", (o[0] if isinstance(o, tuple) else o)[0])))
        with torch.no_grad():
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
        for hh in hs: hh.remove()
        # line-start positions in the generated part
        pos, cat = [], []
        for p in range(T - 1):
            if off[p] < 0: continue
            s = tok.decode([ids[p]])
            if "\n" not in s: continue
            if it["kind"] == "healthy":
                c = "stop" if ids[p + 1] == te else "hline"
                if ids[p] == te: continue
            else:
                oc = it["onset_char"]; sc = it.get("solved_char")
                if off[p] >= oc: c = "inloop"
                elif sc is not None and off[p] >= sc: c = "solved"
                else: c = "presolved"
            pos.append(p); cat.append(c)
        if not pos: continue
        P = torch.tensor(pos, device="cuda")
        with torch.no_grad():
            lg = (h[P].float() @ W.float().T).log_softmax(-1)
            lp_end = lg[:, te].cpu().numpy(); lp_wait = torch.logsumexp(lg[:, wids], -1).cpu().numpy()
            rms = store["fin"][P].float().pow(2).mean(-1).add(model.config.rms_norm_eps).sqrt()
            dla = {}
            for kind in ("mix", "mlp"):
                M = torch.stack([store[(kind, li)][P].float() for li in range(nL)])      # nL, n, D
                dla[kind + "_end"] = ((M @ u_end) / rms).cpu().numpy()                  # nL, n
                dla[kind + "_wait"] = ((M @ u_wait) / rms).cpu().numpy()
            for ci, c in enumerate(cat):
                pass
            for c in CATS:
                sel = [j for j, cc in enumerate(cat) if cc == c]
                if not sel: continue
                S_ = torch.tensor(sel, device="cuda")
                A = torch.stack([store[("act", li)][P[S_]].float() for li in range(nL)])  # nL, n, F
                Ar = A / rms[S_][None, :, None]
                sums[(c, "end")] += (Ar * nw_end[:, None, :]).sum(1).double()
                sums[(c, "wait")] += (Ar * nw_wait[:, None, :]).sum(1).double()
                actsum[c] += A.sum(1).double()
                counts[c] += len(sel)
        for j, (p, c) in enumerate(zip(pos, cat)):
            positions.append({"key": it["key"], "p": p, "cat": c, "lp_end": float(lp_end[j]), "lp_wait": float(lp_wait[j]),
                              "mix_end": dla["mix_end"][:, j].round(4).tolist(), "mlp_end": dla["mlp_end"][:, j].round(4).tolist(),
                              "mix_wait": dla["mix_wait"][:, j].round(4).tolist(), "mlp_wait": dla["mlp_wait"][:, j].round(4).tolist(),
                              "next": int(ids[p + 1])})
        store.clear(); torch.cuda.empty_cache()
    ctx.save_json("positions.json", positions)
    ctx.save_json("counts.json", counts)
    for (c, t), v in sums.items():
        np.save(ctx.out_dir / f"neurons_{c}_{t}.npy", v.cpu().numpy())
    for c, v in actsum.items():
        np.save(ctx.out_dir / f"act_{c}.npy", v.cpu().numpy())
    ctx.report(tokens_in=int(sum(1 for _ in positions)), backend="hf")

def merge(args, ctx):
    pos = []; counts = {c: 0 for c in CATS}; arr = {}
    for d in ctx.shard_dirs():
        pos += json.load(open(d / "positions.json"))
        for c, n in json.load(open(d / "counts.json")).items(): counts[c] += n
        for f in d.glob("*.npy"):
            arr[f.name] = arr.get(f.name, 0) + np.load(f)
    json.dump(pos, open(ctx.final_dir / "positions.json", "w"))
    for k, v in arr.items(): np.save(ctx.final_dir / k, v)
    m = {"counts": counts}
    for c in CATS:
        r = [p for p in pos if p["cat"] == c]
        if r:
            m[c] = {"n": len(r), "p_end_mean": float(np.mean([np.exp(p["lp_end"]) for p in r])),
                    "lp_end_median": float(np.median([p["lp_end"] for p in r])),
                    "p_wait_mean": float(np.mean([np.exp(p["lp_wait"]) for p in r]))}
    ctx.save_json("metrics.json", m, final=True)
