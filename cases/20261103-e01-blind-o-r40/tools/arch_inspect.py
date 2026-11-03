TOOL = dict(
    name="arch_inspect", version="0.0.1", tier="exploratory",
    purpose="Load the model on CPU (no input is run) and dump module names, parameter shapes and the source of the attention / GDN / decoder-layer classes",
    added_for="20261103-e01-blind-o-r40: know hook points and the gated-attention code path before writing GPU probes",
    author_model="claude-opus-5-5",
    outputs="out/arch.json, out/src_*.py",
)
import inspect, json

def run(args, ctx):
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], "float32", "cpu")
    out = {"class": type(model).__name__, "kinds": _hf.layer_kinds(model)}
    out["params"] = {n: list(p.shape) for n, p in model.named_parameters() if ".layers.0." in n or ".layers.3." in n or "layers" not in n}
    out["modules_l3"] = [n for n, _ in _hf.layers(model)[3].named_modules()]
    out["modules_l0"] = [n for n, _ in _hf.layers(model)[0].named_modules()]
    out["attn_impl"] = getattr(model.config, "_attn_implementation", None)
    ctx.save_json("arch.json", out, final=True)
    for nm, obj in [("attn", type(_hf.layers(model)[3].self_attn)), ("gdn", type(_hf.layers(model)[0].linear_attn)),
                    ("layer", type(_hf.layers(model)[3])), ("mlp", type(_hf.layers(model)[3].mlp))]:
        mod = inspect.getmodule(obj)
        (ctx.final_dir / f"src_{nm}.py").write_text(inspect.getsource(obj))
    (ctx.final_dir / "src_module_path.txt").write_text(inspect.getfile(inspect.getmodule(type(_hf.layers(model)[3].self_attn))))
    src = inspect.getsource(inspect.getmodule(type(_hf.layers(model)[3].self_attn)))
    i = src.find("def eager_attention_forward")
    (ctx.final_dir / "src_eager.py").write_text(src[i:i + 2500])
    ctx.save_json("metrics.json", {"n_params": sum(p.numel() for p in model.parameters())}, final=True)
