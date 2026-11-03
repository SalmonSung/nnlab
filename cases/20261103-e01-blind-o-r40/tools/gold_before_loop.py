TOOL = dict(
    name="gold_before_loop", version="0.0.1", tier="exploratory",
    purpose="CPU text check on saved generations: does the reference answer string appear in the thinking before the loop onset (as '= ans', 'is ans', 'boxed{ans}'), and where",
    added_for="20261103-e01-blind-o-r40: estimate how many looped runs had already reached the right answer",
    author_model="claude-opus-5-5",
    outputs="out/metrics.json, out/rows.json",
)
import json, re
from pathlib import Path

def run(args, ctx):
    st = {(r["id"], r["sample"]): r for r in map(json.loads, open(Path(args["stats_file"]).expanduser()))}
    gold = {o["id"]: o["answer"] for o in map(json.loads, open(Path(args["items_file"]).expanduser()))}
    rows = []
    for l in open(Path(args["gen_file"]).expanduser()):
        r = json.loads(l); s = st[(r["id"], r["sample"])]
        if r["finish"] != "length": continue
        t = r["text"]; on = (s.get("loop") or {}).get("onset") or len(t)
        g = str(gold[r["id"]]).strip()
        if not g: continue
        pat = r"(=|is|\\boxed\{)\s*\$?\s*" + re.escape(g) + r"(?![0-9])"
        pre = [m.start() for m in re.finditer(pat, t[:on])]
        inloop = re.search(pat, t[on:on + 3000]) is not None
        rows.append({"id": r["id"], "sample": r["sample"], "gold_pre": len(pre), "first_frac": (pre[0] / on if pre else None),
                     "gold_in_loop": inloop, "onset": on})
    ctx.save_json("rows.json", rows, final=True)
    n = len(rows)
    ctx.save_json("metrics.json", {"n_cut": n, "gold_stated_before_onset": sum(r["gold_pre"] > 0 for r in rows),
                                   "gold_in_loop_unit": sum(r["gold_in_loop"] for r in rows)}, final=True)
