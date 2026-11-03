TOOL = dict(
    name="my_probe",                       # short snake_case name
    version="0.0.1",
    tier="exploratory",                    # exploratory tools live in cases/<case>/tools/
    purpose="one sentence: what this measures",
    added_for="<case id>: why the library tools were not enough",
    author_model="<your model id>",
    outputs="out/... files and what they hold",
)
"""Run with nn.submit(script=<path returned by nn.put_tool>, args={...}, parallel=..., case=<case id>).
ctx gives: ctx.items(seq) (this shard's part), ctx.out_dir, ctx.final_dir, ctx.device, ctx.log(),
ctx.save_json(name, obj, final=False), ctx.report(tokens_in=..., tokens_out=..., backend=...).
Shared HF helpers: from nnlab.tools import _hf  (load, layers, final_norm, mixer, mlp, BlockHooks, chat_prompt).
Write small numeric summaries to out/metrics.json: replay compares every number in out/*.json.
"""


def run(args, ctx):
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "bfloat16", "cuda")
    ...


def merge(args, ctx):          # optional: combine shard outputs (ctx.shard_dirs()) into ctx.final_dir
    ...
