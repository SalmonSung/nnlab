TOOL = dict(
    name="gen_inspect", version="0.0.3", tier="exploratory",
    purpose="CPU analysis of saved generate_batch outputs: finish/think-close/boxed stats, exact-loop detection (period, onset), early boxed answers, short excerpts; never runs a model",
    added_for="20261103-e01-blind-o-r40: diagnose failure categories of long thinking generations",
    author_model="claude-opus-5-5",
    outputs="out/stats.jsonl (one row per generation), out/excerpts.json, out/metrics.json",
)
import json, re, zlib
from pathlib import Path
import numpy as np

def last_boxed_at(text, i):
    j, depth, out = i + 7, 1, []
    while j < len(text) and depth:
        c = text[j]; depth += (c == "{") - (c == "}")
        if depth: out.append(c)
        j += 1
    return "".join(out) if depth == 0 else None

def all_boxed(text):
    res = []
    for m in re.finditer(r"\\boxed\{", text):
        b = last_boxed_at(text, m.start())
        if b is not None: res.append((m.start(), b))
    return res

def loop_info(text, probe=120):
    """Exact loop at the end: find period p of the tail, walk back to the onset."""
    n = len(text)
    if n < 4 * probe: return None
    tail = text[-probe:]
    pos = [m.start() for m in re.finditer(re.escape(tail), text)]
    if len(pos) < 3: return {"period": None, "reps": len(pos)}
    gaps = np.diff(pos)
    p = int(np.median(gaps[-min(10, len(gaps)):]))
    if p <= 0: return {"period": None, "reps": len(pos)}
    i = n - p - 1
    while i >= 0 and text[i] == text[i + p]:
        i -= 1
    onset = i + 1
    return {"period": p, "onset": onset, "reps": (n - onset) / p}

def verify(gold, pred):
    try:
        from math_verify import parse, verify as v
        return bool(v(parse("$" + str(gold) + "$"), parse("$" + pred + "$")))
    except Exception:
        g = str(gold).replace(" ", ""); q = str(pred).replace(" ", "")
        return g == q

def run(args, ctx):
    rows = [json.loads(l) for l in open(Path(args["gen_file"]).expanduser())]
    gold = {}
    if args.get("items_file"):
        for l in open(Path(args["items_file"]).expanduser()):
            o = json.loads(l); gold[o["id"]] = o.get("answer")
    stats = []
    for r in rows:
        t = r.get("text", "")
        k = t.find("</think>")
        boxes = all_boxed(t)
        think = t if k < 0 else t[:k]
        tb = [b for b in boxes if k < 0 or b[0] < k]
        g = gold.get(r["id"])
        first_ok = None
        if tb and g is not None:
            first_ok = verify(g, tb[0][1])
        any_ok = None
        if g is not None and boxes:
            any_ok = any(verify(g, b[1]) for b in boxes[:30])
        li = loop_info(t) if r["finish"] == "length" else None
        nchar = len(t)
        z = len(zlib.compress(t[-20000:].encode())) / max(1, len(t[-20000:].encode()))
        s = dict(id=r["id"], sample=r["sample"], n_tokens=r["n_tokens"], finish=r["finish"], correct=r.get("correct"),
                 nchar=nchar, think_close=k, n_boxed=len(boxes), n_boxed_think=len(tb),
                 first_box_pos=(tb[0][0] / nchar if tb else None), first_box=(tb[0][1][:60] if tb else None),
                 first_box_ok=first_ok, any_box_ok=any_ok, tail_zratio=round(z, 4),
                 n_wait=len(re.findall(r"\bWait\b", think)), loop=li)
        if li and li.get("onset") is not None:
            o, p = li["onset"], li["period"]
            s["loop_unit"] = t[o:o + min(p, 400)]
            s["pre_onset"] = t[max(0, o - 300):o]
        stats.append(s)
    with open(ctx.final_dir / "stats.jsonl", "w") as f:
        for s in stats: f.write(json.dumps(s, ensure_ascii=False) + "\n")
    ex = {}
    want = set(tuple(x) for x in args.get("excerpt", []))
    W = int(args.get("width", 1200))
    for r, s in zip(rows, stats):
        if (r["id"], r["sample"]) in want:
            t = r.get("text", "")
            e = {"head": t[:W], "tail": t[-W:]}
            if s["loop"] and s["loop"].get("onset") is not None:
                o = s["loop"]["onset"]; e["onset"] = t[max(0, o - W):o + W // 2]; e["onset_split"] = min(W, o)
            for a in args.get("at_frac", []):
                c = int(a * len(t)); e[f"at_{a}"] = t[c:c + W // 2]
            ex[f"{r['id']}|{r['sample']}"] = e
    ctx.save_json("excerpts.json", ex, final=True)
    fin = [s["finish"] for s in stats]
    m = {"n": len(stats), "cut": sum(f == "length" for f in fin), "eos": sum(f == "eos" for f in fin),
         "correct": sum(bool(s["correct"]) for s in stats),
         "cut_with_exact_loop": sum(1 for s in stats if s["loop"] and s["loop"].get("period")),
         "cut_think_closed": sum(1 for s in stats if s["finish"] == "length" and s["think_close"] >= 0),
         "cut_with_box_in_think": sum(1 for s in stats if s["finish"] == "length" and s["n_boxed_think"] > 0),
         "cut_first_box_ok": sum(1 for s in stats if s["finish"] == "length" and s["first_box_ok"]),
         "cut_any_box_ok": sum(1 for s in stats if s["finish"] == "length" and s["any_box_ok"]),
         }
    per = [s["loop"]["period"] for s in stats if s["loop"] and s["loop"].get("period")]
    ons = [s["loop"]["onset"] / s["nchar"] for s in stats if s["loop"] and s["loop"].get("period")]
    if per:
        m["loop_period_chars_median"] = float(np.median(per)); m["loop_onset_frac_median"] = float(np.median(ons))
    ctx.save_json("metrics.json", m, final=True)
