TOOL = dict(
    name="wait_dla", version="0.0.1", tier="exploratory",
    purpose="Teacher-forced decomposition of the 'Wait' (re-verify) decision at the first content token of each thinking line: log-prob of Wait vs proceed tokens, and direct logit attribution of every attention head, GDN head, MLP and MLP neuron onto (Wait - proceed), split by position category",
    added_for="20261103-e01-blind-o-r40: which components drive re-verification after the answer is found",
    author_model="claude-opus-5-5",
    outputs="out/metrics.json, out/positions.json, out/heads.json, out/neu_<cat>.npy (sum of neuron DLA), out/act_<cat>.npy, out/counts.json",
)
import json, re
from pathlib import Path
import numpy as np
import torch

CATS = ["hline", "presolved", "solved", "inloop"]
PROCEED = ["So", "Therefore", "Thus", "The", "Final", "Ready", "Yes", "This", "Now", "Next"]

def _single(tok, words):
    out = []
    for w in words:
        e = tok.encode(w, add_special_tokens=False)
        if len(e) == 1: out.append(e[0])
    return out

def run(args, ctx):
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "bfloat16", "cuda", args.get("edit_dir"))
    L = _hf.layers(model); nL = len(L); D = model.config.hidden_size
    te = tok.convert_tokens_to_ids("</think>")
    wids = _single(tok, ["Wait", " Wait"]); pids = _single(tok, PROCEED)
    W = model.lm_head.weight.float()
    g = model.model.norm(torch.ones(1, D, device="cuda", dtype=torch.bfloat16)).float()[0]
    u = (W[wids].mean(0) - W[pids].mean(0)) * g                       # Wait - proceed, through the norm gain
    nw = torch.stack([u @ l.mlp.down_proj.weight.float() for l in L])  # nL, F
    F = nw.shape[1]
    # per-head output weights onto u
    full = [i for i, l in enumerate(L) if hasattr(l, "self_attn")]
    head_u = {}
    for i, l in enumerate(L):
        if hasattr(l, "self_attn"):
            Wo = l.self_attn.o_proj.weight.float(); nh = model.config.num_attention_heads
        else:
            Wo = l.linear_attn.out_proj.weight.float(); nh = 16
        hd = Wo.shape[1] // nh
        head_u[i] = (nh, hd, (u @ Wo))                                    # [nh*hd]
    neu = {c: torch.zeros(nL, F, device="cuda", dtype=torch.float64) for c in CATS}
    act = {c: torch.zeros(nL, F, device="cuda", dtype=torch.float64) for c in CATS}
    hsum = {c: {i: torch.zeros(head_u[i][0], device="cuda", dtype=torch.float64) for i in range(nL)} for c in CATS}
    counts = {c: 0 for c in CATS}; positions = []
    ws = set(i for i in range(min(len(tok), 300000)) if False)
    cache = {}
    def is_pad(s):
        return s.strip(" \t*-#>") == "" and "\n" not in s
    for _, it in ctx.items(args["items"]):
        gf = it["gen_file"]
        if gf not in cache:
            cache[gf] = {(r["id"], r["sample"]): r["text"] for r in map(json.loads, open(Path(gf).expanduser()))}
        text = cache[gf][(it["id"], it["sample"])]
        if it["kind"] == "loop":
            text = text[:it["onset_char"] + it.get("reps_after", 600)]
        else:
            k = text.find("</think>"); text = text[:k] if k >= 0 else text
        prompt = _hf.chat_prompt(tok, it["prompt"], True)
        enc = tok(prompt + text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]; off = [o[0] - len(prompt) for o in enc["offset_mapping"]]
        T = len(ids)
        strs = [tok.decode([i]) for i in ids]
        pos, cat = [], []
        for p in range(T - 1):
            if off[p] < 0 or off[p + 1] < 0: continue
            if is_pad(strs[p + 1]) or "\n" in strs[p + 1]: continue
            # p must be a newline token, or padding tokens back to a newline token
            q = p
            while q >= 0 and is_pad(strs[q]): q -= 1
            if q < 0 or not strs[q].endswith("\n"): continue
            if it["kind"] == "healthy": c = "hline"
            else:
                oc = it["onset_char"]; sc = it.get("solved_char")
                c = "inloop" if off[p] >= oc else ("solved" if sc is not None and off[p] >= sc else "presolved")
            pos.append(p); cat.append(c)
        if not pos: continue
        store = {}; hs = []
        for li, lay in enumerate(L):
            m = lay.self_attn.o_proj if hasattr(lay, "self_attn") else lay.linear_attn.out_proj
            hs.append(m.register_forward_pre_hook(lambda m_, i, li=li: store.__setitem__(("hin", li), i[0][0])))
            hs.append(lay.mlp.down_proj.register_forward_pre_hook(lambda m_, i, li=li: store.__setitem__(("act", li), i[0][0])))
        hs.append(L[-1].register_forward_hook(lambda m_, i, o: store.__setitem__("fin", (o[0] if isinstance(o, tuple) else o)[0])))
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
            for hh in hs: hh.remove()
            P = torch.tensor(pos, device="cuda")
            lg = (h[P].float() @ W.T).log_softmax(-1)
            lpw = torch.logsumexp(lg[:, wids], -1).cpu().numpy(); lpp = torch.logsumexp(lg[:, pids], -1).cpu().numpy()
            rms = store["fin"][P].float().pow(2).mean(-1).add(model.config.rms_norm_eps).sqrt()
            hd_pos = np.zeros((len(pos), nL), dtype=np.float32)       # per layer mixer DLA (sum of heads)
            for li in range(nL):
                nh, hdim, hu = head_u[li]
                X = store[("hin", li)][P].float()                      # n, nh*hd
                contrib = (X * hu).view(len(pos), nh, hdim).sum(-1) / rms[:, None]   # n, nh
                hd_pos[:, li] = contrib.sum(-1).cpu().numpy()
                for c in CATS:
                    sel = torch.tensor([j for j, cc in enumerate(cat) if cc == c], device="cuda", dtype=torch.long)
                    if len(sel): hsum[c][li] += contrib[sel].sum(0).double()
                A = store[("act", li)][P].float()
                contribn = A * nw[li] / rms[:, None]
                for c in CATS:
                    sel = torch.tensor([j for j, cc in enumerate(cat) if cc == c], device="cuda", dtype=torch.long)
                    if len(sel):
                        neu[c][li] += contribn[sel].sum(0).double(); act[c][li] += A[sel].sum(0).double()
        for c in cat: counts[c] += 1
        for j, (p, c) in enumerate(zip(pos, cat)):
            positions.append({"key": it["key"], "p": p, "cat": c, "lpw": float(lpw[j]), "lpp": float(lpp[j]),
                              "next": int(ids[p + 1]), "is_wait": int(ids[p + 1] in wids), "mixer_dla": hd_pos[j].round(3).tolist()})
        store.clear(); torch.cuda.empty_cache()
    ctx.save_json("positions.json", positions); ctx.save_json("counts.json", counts)
    for c in CATS:
        np.save(ctx.out_dir / f"neu_{c}.npy", neu[c].cpu().numpy()); np.save(ctx.out_dir / f"act_{c}.npy", act[c].cpu().numpy())
    ctx.save_json("heads.json", {c: {str(i): hsum[c][i].cpu().numpy().tolist() for i in range(nL)} for c in CATS})
    ctx.report(tokens_in=len(positions), backend="hf")

def merge(args, ctx):
    pos = []; counts = {c: 0 for c in CATS}; arr = {}; H = None
    for d in ctx.shard_dirs():
        pos += json.load(open(d / "positions.json"))
        for c, n in json.load(open(d / "counts.json")).items(): counts[c] += n
        for f in d.glob("*.npy"): arr[f.name] = arr.get(f.name, 0) + np.load(f)
        h = json.load(open(d / "heads.json"))
        if H is None: H = h
        else:
            for c in h:
                for i in h[c]: H[c][i] = (np.array(H[c][i]) + np.array(h[c][i])).tolist()
    json.dump(pos, open(ctx.final_dir / "positions.json", "w"))
    for k, v in arr.items(): np.save(ctx.final_dir / k, v)
    ctx.save_json("heads.json", H, final=True); ctx.save_json("counts.json", counts, final=True)
    m = {}
    for c in CATS:
        r = [p for p in pos if p["cat"] == c]
        if r: m[c] = {"n": len(r), "p_wait": float(np.mean([np.exp(p["lpw"]) for p in r])), "p_proceed": float(np.mean([np.exp(p["lpp"]) for p in r])),
                      "share_wait_actual": float(np.mean([p["is_wait"] for p in r]))}
    ctx.save_json("metrics.json", m, final=True)
