TOOL = dict(
    name="loop_tf", version="0.0.2", tier="exploratory",
    purpose="Teacher-forced readout on saved generations that end in verbatim loops: log-prob of loop tokens per repetition, P(Wait)/P(</think>) at loop line starts, per-head copy attention and direct logit attribution, under optional component ablations/scalings",
    added_for="20261103-e01-blind-o-r40: localise the circuit that sustains repetition loops in thinking",
    author_model="claude-opus-5-5",
    outputs="out/metrics.json (per condition aggregates), out/per_text.json, out/heads.json (baseline copy/DLA scores)",
)
"""args
  model, edit_dir (optional)
  items: list of {key, gen_file, id, sample, prompt (user msg incl. suffix), onset_char, period_char, reps (int), kind: loop|ctrl}
         planted items: {key, kind: planted, n_rand, reps, seed}
  conditions: list of {name, ops: [{type: head, layer, head, scale} | {type: gdn_head, layer, head, scale} |
              {type: mixer, layer, scale} | {type: mlp, layer, scale} | {type: neurons, layer, idx, scale}]}
              (always include a condition with ops [] named 'base')
  heads_detail: true -> for condition 'base' compute per-head copy attention (eager) and DLA
"""
import json, zlib
from pathlib import Path
import numpy as np
import torch

def _wait_ids(tok):
    ids = set()
    for s in ["Wait", " Wait", "wait", " wait"]:
        e = tok.encode(s, add_special_tokens=False)
        if len(e) == 1: ids.add(e[0])
    return sorted(ids)

def _build(item, tok, gens_cache):
    from nnlab.tools import _hf
    if item["kind"] == "planted":
        rng = np.random.default_rng(item.get("seed", 0))
        base = rng.integers(1000, 100000, size=item["n_rand"]).tolist()
        ids = [tok.bos_token_id or 0] + base * item["reps"]
        T = len(ids); P = item["n_rand"]; onset = 1
        src = np.full(T, -1); src[onset + P:] = np.arange(onset, T - P)
        rep = np.full(T, -1); rep[onset:] = (np.arange(T - onset)) // P
        return dict(ids=ids, src=src, rep=rep, onset=onset, gen_start=1)
    gf = item["gen_file"]
    if gf not in gens_cache:
        gens_cache[gf] = {}
        for l in open(Path(gf).expanduser()):
            r = json.loads(l); gens_cache[gf][(r["id"], r["sample"])] = r["text"]
    text = gens_cache[gf][(item["id"], item["sample"])]
    prompt = _hf.chat_prompt(tok, item["prompt"], True)
    if item["kind"] == "loop":
        end = item["onset_char"] + item["reps"] * item["period_char"]
        text = text[:end]
    elif item.get("max_chars"):
        text = text[:item["max_chars"]]
    full = prompt + text
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]; off = [o[0] for o in enc["offset_mapping"]]
    T = len(ids)
    gstart = next(i for i, o in enumerate(off) if o >= len(prompt))
    src = np.full(T, -1); rep = np.full(T, -1)
    onset = T
    if item["kind"] == "loop":
        oc = len(prompt) + item["onset_char"]; P = item["period_char"]
        pos = {o: i for i, o in enumerate(off)}
        onset = next((i for i, o in enumerate(off) if o >= oc), T)
        for i in range(onset, T):
            rep[i] = (off[i] - oc) // P
            j = pos.get(off[i] - P)
            if j is not None and j >= onset and ids[j] == ids[i]:
                src[i] = j
    return dict(ids=ids, src=src, rep=rep, onset=onset, gen_start=gstart)

class Ablator:
    def __init__(self, model, ops):
        from nnlab.tools import _hf
        self.h = []
        L = _hf.layers(model)
        by = {}
        for op in ops:
            by.setdefault((op["type"], op["layer"]), []).append(op)
        for (ty, l), lst in by.items():
            lay = L[l]
            if ty == "head":
                mod = lay.self_attn.o_proj; hd = mod.in_features // model.config.num_attention_heads
                self.h.append(mod.register_forward_pre_hook(self._slices([(o["head"] * hd, (o["head"] + 1) * hd, o["scale"]) for o in lst])))
            elif ty == "gdn_head":
                mod = lay.linear_attn.out_proj; hd = mod.in_features // 16
                self.h.append(mod.register_forward_pre_hook(self._slices([(o["head"] * hd, (o["head"] + 1) * hd, o["scale"]) for o in lst])))
            elif ty == "neurons":
                mod = lay.mlp.down_proj
                sl = []
                for o in lst:
                    for n in o["idx"]: sl.append((n, n + 1, o["scale"]))
                self.h.append(mod.register_forward_pre_hook(self._slices(sl)))
            elif ty == "vproj":
                # input-side projection of a direction out of v_proj (equivalent to W_v (I - a v v^T))
                for o in lst:
                    v = torch.tensor(o["dir"], device="cuda", dtype=torch.float32); v = v / v.norm()
                    mods = [lay.self_attn.v_proj] if hasattr(lay, "self_attn") else []
                    for mod in mods:
                        def f(m, inp, v=v, a=o["alpha"]):
                            x = inp[0]
                            x = x - a * (x.float() @ v)[..., None].to(x.dtype) * v.to(x.dtype)
                            return (x,) + tuple(inp[1:])
                        self.h.append(mod.register_forward_pre_hook(f))
            elif ty in ("mixer", "mlp"):
                mod = _hf.mixer(lay)[0] if ty == "mixer" else lay.mlp
                s = lst[0]["scale"]
                def f(m, i, o, s=s):
                    if isinstance(o, tuple): return (o[0] * s,) + tuple(o[1:])
                    return o * s
                self.h.append(mod.register_forward_hook(f))
    @staticmethod
    def _slices(sl):
        def f(m, inp):
            x = inp[0].clone()
            for a, b, s in sl: x[..., a:b] *= s
            return (x,) + tuple(inp[1:])
        return f
    def remove(self):
        for h in self.h: h.remove()

@torch.no_grad()
def _readout(model, ids, lm_w, extra_ids, chunk=1024):
    base = model.model
    x = torch.tensor([ids], device="cuda")
    h = base(input_ids=x, use_cache=False).last_hidden_state[0]
    T = h.shape[0]
    lp_next = torch.empty(T - 1); ex = torch.empty(T - 1, len(extra_ids)); ent = torch.empty(T - 1); top = torch.empty(T - 1, dtype=torch.long)
    y = x[0, 1:]
    for a in range(0, T - 1, chunk):
        b = min(T - 1, a + chunk)
        lg = (h[a:b].float() @ lm_w.T)
        ls = torch.log_softmax(lg, -1)
        lp_next[a:b] = ls.gather(1, y[a:b, None])[:, 0].cpu()
        ex[a:b] = ls[:, extra_ids].cpu()
        ent[a:b] = (-(ls.exp() * ls).sum(-1)).cpu()
        top[a:b] = ls.argmax(-1).cpu()
    return lp_next.numpy(), ex.numpy(), ent.numpy(), top.numpy()

def run(args, ctx):
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "bfloat16", "cuda", args.get("edit_dir"))
    items = [it for _, it in ctx.items(args["items"])]
    per, heads_acc, ntok = process(args, items, model, tok)
    ctx.save_json("per_text.json", per)
    if heads_acc is not None:
        ctx.save_json("heads.json", {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in heads_acc.items()})
    ctx.report(tokens_in=ntok, backend="hf")

def process(args, items, model, tok):
    from nnlab.tools import _hf
    lm_w = model.lm_head.weight.float()
    wait = _wait_ids(tok); think_end = tok.convert_tokens_to_ids("</think>")
    extra = wait + [think_end]
    cache = {}
    built = [(_build(it, tok, cache), it) for it in items]
    per = []
    L = _hf.layers(model)
    full_layers = [i for i, l in enumerate(L) if hasattr(l, "self_attn")]
    nH = model.config.num_attention_heads
    heads_acc = None
    for cond in args["conditions"]:
        ab = Ablator(model, cond["ops"])
        detail = args.get("heads_detail") and cond["name"] == "base"
        if detail:
            heads_acc = {"copy": np.zeros((len(full_layers), nH)), "copy_ctrl": np.zeros((len(full_layers), nH)),
                         "dla": np.zeros((len(full_layers), nH)), "n": 0, "planted_copy": np.zeros((len(full_layers), nH)), "planted_n": 0}
        for b, it in built:
            ids = b["ids"]; T = len(ids)
            store = {}
            hooks = []
            if detail:
                model.config._attn_implementation = "eager"
                for k, l in enumerate(full_layers):
                    att = L[l].self_attn
                    def fa(m, i, o, k=k):
                        store[("att", k)] = o[1]          # [1, H, T, T]
                    def fo(m, inp, k=k):
                        store[("oin", k)] = inp[0][0].detach()
                    hooks += [att.register_forward_hook(fa), att.o_proj.register_forward_pre_hook(fo)]
                hooks.append(L[-1].register_forward_hook(lambda m, i, o: store.__setitem__("final", (o[0] if isinstance(o, tuple) else o)[0].detach())))
            try:
                lp, ex, ent, top = _readout(model, ids, lm_w, extra)
            finally:
                for hh in hooks: hh.remove()
                model.config._attn_implementation = "sdpa"
            src, rep = b["src"], b["rep"]
            tpos = np.arange(1, T)                      # predicted token positions
            sel_loop = (src[1:] >= 0) & (rep[1:] >= 1)
            sel_ctrl = (tpos >= b["gen_start"]) & (tpos < b["onset"])
            yt = np.array(ids[1:])
            wait_line = sel_loop & np.isin(yt, wait)
            rec = {"cond": cond["name"], "key": it["key"], "kind": it["kind"], "T": T,
                   "n_loop": int(sel_loop.sum()), "n_ctrl": int(sel_ctrl.sum()),
                   "loop_lp": float(lp[sel_loop].mean()) if sel_loop.any() else None,
                   "loop_lp_by_rep": [float(lp[sel_loop & (rep[1:] == r)].mean()) if (sel_loop & (rep[1:] == r)).any() else None for r in range(1, 8)],
                   "loop_top1_copy": float((top[sel_loop] == yt[sel_loop]).mean()) if sel_loop.any() else None,
                   "ctrl_lp": float(lp[sel_ctrl].mean()) if sel_ctrl.any() else None,
                   "ctrl_ent": float(ent[sel_ctrl].mean()) if sel_ctrl.any() else None,
                   "n_waitline": int(wait_line.sum()),
                   "waitline_pwait": float(np.exp(np.logaddexp.reduce(ex[wait_line][:, :len(wait)], axis=1)).mean()) if wait_line.any() else None,
                   "waitline_pend": float(np.exp(ex[wait_line][:, -1]).mean()) if wait_line.any() else None,
                   "ctrl_pend_mean": float(np.exp(ex[sel_ctrl][:, -1]).mean()) if sel_ctrl.any() else None}
            per.append(rec)
            if detail and sel_loop.any():
                q = tpos[sel_loop] - 1; s = src[1:][sel_loop]
                g = model.model.norm(torch.ones(1, model.config.hidden_size, device="cuda", dtype=torch.bfloat16)).float()[0]
                fin = store["final"].float()
                rms = fin.pow(2).mean(-1).add(model.config.rms_norm_eps).sqrt()
                qt = torch.tensor(q, device="cuda"); st = torch.tensor(s, device="cuda"); yy = torch.tensor(yt[sel_loop], device="cuda")
                sc = torch.clamp(st + 7, max=T - 1)
                for k, l in enumerate(full_layers):
                    A = store[("att", k)][0].float()          # H, T, T
                    cp = A[:, qt, st].mean(-1).cpu().numpy()
                    cc = A[:, qt, torch.minimum(sc, qt)].mean(-1).cpu().numpy()
                    oin = store[("oin", k)].float()            # T, H*hd
                    hd = oin.shape[-1] // nH
                    Wo = L[l].self_attn.o_proj.weight.float()    # [D, H*hd]
                    U = lm_w[yy] * g                           # n, D
                    for h_ in range(nH):
                        ho = oin[qt, h_ * hd:(h_ + 1) * hd] @ Wo[:, h_ * hd:(h_ + 1) * hd].T     # n, D
                        dla = ((ho * U).sum(-1) / rms[qt]).mean().item()
                        if it["kind"] == "planted":
                            heads_acc["planted_copy"][k, h_] += cp[h_]
                        else:
                            heads_acc["copy"][k, h_] += cp[h_]; heads_acc["copy_ctrl"][k, h_] += cc[h_]; heads_acc["dla"][k, h_] += dla
                if it["kind"] == "planted": heads_acc["planted_n"] += 1
                else: heads_acc["n"] += 1
            store.clear(); torch.cuda.empty_cache()
        ab.remove()
    if heads_acc is not None:
        heads_acc["full_layers"] = full_layers
    return per, heads_acc, int(sum(len(b["ids"]) for b, _ in built) * len(args["conditions"]))

def merge(args, ctx):
    per = []; H = None
    for d in ctx.shard_dirs():
        per += json.load(open(d / "per_text.json"))
        if (d / "heads.json").exists():
            h = json.load(open(d / "heads.json"))
            if H is None: H = h
            else:
                for k in ["copy", "copy_ctrl", "dla", "planted_copy"]:
                    H[k] = (np.array(H[k]) + np.array(h[k])).tolist()
                H["n"] += h["n"]; H["planted_n"] += h["planted_n"]
    json.dump(per, open(ctx.final_dir / "per_text.json", "w"))
    m = {}
    for c in args["conditions"]:
        rows = [r for r in per if r["cond"] == c["name"]]
        lr = [r for r in rows if r["kind"] == "loop" and r["loop_lp"] is not None]
        cr = [r for r in rows if r["kind"] == "ctrl" and r["ctrl_lp"] is not None]
        pr = [r for r in rows if r["kind"] == "planted" and r["loop_lp"] is not None]
        wl = [r for r in lr if r["waitline_pwait"] is not None]
        def mse(v):
            v = np.array(v, float); return [round(float(v.mean()), 5), round(float(v.std() / np.sqrt(len(v))), 5), len(v)] if len(v) else None
        m[c["name"]] = {"loop_lp": mse([r["loop_lp"] for r in lr]), "loop_prefix_lp": mse([r["ctrl_lp"] for r in lr if r["ctrl_lp"] is not None]),
                        "ctrl_lp": mse([r["ctrl_lp"] for r in cr]), "planted_lp": mse([r["loop_lp"] for r in pr]),
                        "waitline_pwait": mse([r["waitline_pwait"] for r in wl]), "waitline_pend": mse([r["waitline_pend"] for r in wl]),
                        "loop_top1_copy": mse([r["loop_top1_copy"] for r in lr])}
    ctx.save_json("metrics.json", m, final=True)
    if H is not None:
        for k in ["copy", "copy_ctrl", "dla"]:
            H[k] = (np.array(H[k]) / max(1, H["n"])).round(5).tolist()
        H["planted_copy"] = (np.array(H["planted_copy"]) / max(1, H["planted_n"])).round(5).tolist()
        ctx.save_json("heads.json", H, final=True)


def selftest(ctx):
    """Known answer on PLANTED input only (random tokens repeated 4x, no task text): in repeats 2+ the next
    token is fully determined by copying, so (1) base log-prob of loop tokens must be near 0 (> -0.5),
    (2) some full-attention head must put > 0.3 attention on the copy source, far above the offset control,
    (3) zeroing all 6 full-attention mixers must lower the loop log-prob (ablation code path works)."""
    from nnlab.tools import _hf
    model, tok = _hf.load("qwen3.5-0.8b", "bfloat16", "cuda")
    items = [{"key": f"planted{k}", "kind": "planted", "n_rand": 150, "reps": 4, "seed": 100 + k} for k in range(3)]
    full = [i for i, l in enumerate(_hf.layers(model)) if hasattr(l, "self_attn")]
    conds = [{"name": "base", "ops": []}, {"name": "no_full_attn", "ops": [{"type": "mixer", "layer": l, "scale": 0.0} for l in full]}]
    per, H, _ = process({"conditions": conds, "heads_detail": True}, items, model, tok)
    b = np.mean([r["loop_lp"] for r in per if r["cond"] == "base"])
    a = np.mean([r["loop_lp"] for r in per if r["cond"] == "no_full_attn"])
    pc = np.array(H["planted_copy"]) / max(1, H["planted_n"])
    res = {"base_loop_lp": float(b), "no_full_attn_loop_lp": float(a), "max_planted_copy": float(pc.max()),
           "argmax_head": [int(x) for x in np.unravel_index(pc.argmax(), pc.shape)], "planted_copy": pc.round(3).tolist()}
    res["pass"] = bool(b > -0.5 and pc.max() > 0.3 and a < b - 0.1)
    return res
