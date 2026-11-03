"""Shared helpers for HF causal LMs (Qwen3, Qwen3.5, Llama-like, GPT-2). Not a tool (leading underscore).

Residual convention used by every nnlab tool:
  resid[0]   = embedding output (input of block 0)
  resid[l]   = output of block l-1 (l = 1..L), taken with a forward hook, i.e. BEFORE the final norm.
HF's own hidden_states[-1] is already final-normed for Qwen/Llama/GPT-2, so never apply the final
norm to it again; nnlab uses the hooked block outputs instead.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from nnlab import core

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def model_path(name: str) -> Path:
    p = Path(name)
    return p if p.is_absolute() else core.WEIGHTS / name


def load(name: str, dtype: str = "bfloat16", device: str = "cuda", edit_dir: str | None = None,
         attn: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = Path(edit_dir) if edit_dir else model_path(name)
    kw = {"dtype": DTYPES[dtype]}
    if attn:
        kw["attn_implementation"] = attn
    if device == "cuda" and torch.cuda.device_count() > 1:      # parallel='multi': spread over the cards
        model = AutoModelForCausalLM.from_pretrained(src, device_map="auto", **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(src, **kw)
        if device == "cuda" and torch.cuda.is_available():
            model = model.cuda()
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_path(name))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def base(model):
    for attr in ("model", "transformer", "gpt_neox"):
        if hasattr(model, attr):
            return getattr(model, attr)
    raise ValueError("unknown architecture")


def layers(model):
    b = base(model)
    for attr in ("layers", "h"):
        if hasattr(b, attr):
            return getattr(b, attr)
    raise ValueError("no layer list")


def final_norm(model):
    b = base(model)
    for attr in ("norm", "ln_f", "final_layer_norm"):
        if hasattr(b, attr):
            return getattr(b, attr)
    raise ValueError("no final norm")


def mixer(layer):
    """The token-mixing sublayer: softmax attention or linear attention (Gated DeltaNet)."""
    for attr in ("self_attn", "linear_attn", "attn", "attention"):
        if hasattr(layer, attr):
            return getattr(layer, attr), attr
    raise ValueError("no mixer")


def mlp(layer):
    for attr in ("mlp", "feed_forward"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    raise ValueError("no mlp")


def down_proj(layer):
    m = mlp(layer)
    for attr in ("down_proj", "c_proj", "fc2", "dense_4h_to_h"):
        if hasattr(m, attr):
            return getattr(m, attr)
    raise ValueError("no MLP output projection")


def layer_kinds(model) -> list[str]:
    return [mixer(l)[1] for l in layers(model)]


def chat_prompt(tok, user: str, enable_thinking: bool = True, system: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def read_items(args: dict, key: str = "texts") -> list:
    """Items come inline (args[key]) or from a file: .json (list) or .jsonl (one object per line)."""
    if args.get(key) is not None:
        return list(args[key])
    f = args.get(f"{key}_file")
    if not f:
        raise ValueError(f"give {key}=[...] or {key}_file=path")
    p = Path(f).expanduser()
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return json.loads(p.read_text())


def first_device(model):
    return next(model.parameters()).device


class BlockHooks:
    """Collect block outputs (resid), MLP outputs, mixer outputs and MLP down_proj inputs."""

    def __init__(self, model, sites=("resid",), layer_ids=None):
        self.model, self.sites = model, set(sites)
        L = layers(model)
        self.ids = list(range(len(L))) if layer_ids is None else list(layer_ids)
        self.store: dict[str, dict[int, torch.Tensor]] = {s: {} for s in self.sites}
        self.handles = []
        for i in self.ids:
            lay = L[i]
            if "resid" in self.sites:
                self.handles.append(lay.register_forward_hook(self._out("resid", i)))
            if "mlp_out" in self.sites:
                self.handles.append(mlp(lay).register_forward_hook(self._out("mlp_out", i)))
            if "mixer_out" in self.sites:
                self.handles.append(mixer(lay)[0].register_forward_hook(self._out("mixer_out", i)))
            if "mlp_act" in self.sites:
                self.handles.append(down_proj(lay).register_forward_pre_hook(self._inp("mlp_act", i)))

    def _out(self, site, i):
        def f(mod, inp, out):
            self.store[site][i] = (out[0] if isinstance(out, tuple) else out).detach()
        return f

    def _inp(self, site, i):
        def f(mod, inp):
            self.store[site][i] = inp[0].detach()
        return f

    def clear(self):
        for s in self.store:
            self.store[s] = {}

    def remove(self):
        for h in self.handles:
            h.remove()
