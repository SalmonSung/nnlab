TOOL = dict(name="toy_probe", version="0.0.1", tier="candidate", purpose="x", added_for="smoke", author_model="lead", outputs="out/metrics.json")
def run(args, ctx):
    ctx.save_json("metrics.json", {"ok": 1}, final=True)
