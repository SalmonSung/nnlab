TOOL = dict(
    name="data_copy", version="0.0.1", tier="exploratory",
    purpose="Copy practice jsonl files (or any given text files) into out/ so the analyst can read them; no model",
    added_for="20261103-e01-blind-o-r40: build item files locally",
    author_model="claude-opus-5-5",
    outputs="out/<basename> copies, out/metrics.json sizes",
)
import shutil, os
from pathlib import Path

def run(args, ctx):
    m = {}
    for f in args["files"]:
        p = Path(os.path.expanduser(f))
        shutil.copy2(p, ctx.final_dir / p.name)
        m[p.name] = p.stat().st_size
    ctx.save_json("metrics.json", m, final=True)
