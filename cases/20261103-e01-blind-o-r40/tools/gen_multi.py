TOOL = dict(
    name="gen_multi", version="0.0.1", tier="exploratory",
    purpose="Paired sampled generation of the same items/seeds under several weight conditions (original and edited dirs) inside ONE pass: shards are split into condition groups; per-condition accuracy, cut share, tokens, and paired differences vs the first condition",
    added_for="20261103-e01-blind-o-r40: compare original vs edited weights on identical problems and seeds within one counted pass",
    author_model="claude-opus-5-5",
    outputs="out/generations.jsonl (cond, id, sample, n_tokens, finish, pred, correct, text), out/metrics.json",
)
"""args: everything generate_batch takes (backend must be 'vllm') plus
  conditions: [{name, edit_dir (null = original weights)}]   first = reference
  The number of shards should be a multiple of len(conditions) (else groups are uneven).
"""
import json, time
import numpy as np


def _mm_kw(path):
    import json as _j, os as _o
    try:
        arch = _j.load(open(_o.path.join(path, "config.json"))).get("architectures", [""])[0]
    except Exception:
        arch = ""
    return {"limit_mm_per_prompt": {"image": 0, "video": 0}} if "ConditionalGeneration" in arch else {}

def _gen_vllm(args, ctx, rows):
    """= generate_batch._gen_vllm, except limit_mm_per_prompt is only passed for multimodal checkpoints."""
    from nnlab.tools import generate_batch as gb
    from nnlab.tools import _hf
    gb._vllm_env()
    from vllm import LLM, SamplingParams
    path = args.get("edit_dir") or str(_hf.model_path(args["model"]))
    mx = int(args.get("max_new_tokens", 1024))
    llm = LLM(model=path, tokenizer=str(_hf.model_path(args["model"])), dtype=args.get("dtype", "bfloat16"),
              gpu_memory_utilization=float(args.get("gpu_memory_utilization", 0.85)),
              max_model_len=int(args.get("max_model_len", mx + 4096)), seed=int(args.get("seed", 0)),
              enable_prefix_caching=True, enforce_eager=bool(args.get("enforce_eager", False)), **_mm_kw(path))
    temp = float(args.get("temperature", 0.6))
    sps = [SamplingParams(temperature=temp, top_p=float(args.get("top_p", 0.95)) if temp > 0 else 1.0,
                          top_k=int(args.get("top_k", 20)) if temp > 0 else -1,
                          presence_penalty=float(args.get("presence_penalty", 0.0)), max_tokens=mx,
                          seed=gb._seed(args.get("seed", 0), r["id"], r["sample"]), skip_special_tokens=False)
           for r in rows]
    res = llm.generate([r["prompt_text"] for r in rows], sps)
    out = []
    for i, r in enumerate(res):
        o = r.outputs[0]
        out.append((i, o.text, len(o.token_ids), "eos" if o.finish_reason == "stop" else o.finish_reason, len(r.prompt_token_ids)))
    return out

def run(args, ctx):
    from nnlab.tools import generate_batch as gb
    from nnlab.tools import _hf
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(_hf.model_path(args["model"]))
    rows = gb._prompts(args, tok)
    C = len(args["conditions"]); ns = max(1, ctx.num_shards); si = max(0, ctx.shard_index)
    c = si % C
    group = [s for s in range(ns) if s % C == c]
    j = group.index(si)
    mine = [(k, r) for k, r in enumerate(rows) if k % len(group) == j]
    cond = args["conditions"][c]
    a = dict(args); a["edit_dir"] = cond.get("edit_dir")
    t0 = time.time()
    gens = _gen_vllm(a, ctx, [r for _, r in mine])
    dt = time.time() - t0
    n_out = 0
    with open(ctx.out_dir / "generations.jsonl", "w") as f:
        for i, text, n, fin, n_prompt in sorted(gens):
            k, r = mine[i]
            pred = gb.last_boxed(text)
            rec = {"cond": cond["name"], "global_index": k, "id": r["id"], "sample": r["sample"], "n_tokens": n, "finish": fin,
                   "pred": pred, "correct": gb.mv_correct(text, r["answer"]) if r.get("answer") is not None else None}
            if args.get("keep_text", True): rec["text"] = text
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); n_out += n
    ctx.report(tokens_out=n_out, sequences=len(gens), gen_seconds=round(dt, 1), backend="vllm")

def merge(args, ctx):
    rows = []
    for d in ctx.shard_dirs():
        rows += [json.loads(l) for l in open(d / "generations.jsonl")]
    rows.sort(key=lambda r: (r["cond"], r["global_index"]))
    with open(ctx.final_dir / "generations.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    m = {}
    names = [c["name"] for c in args["conditions"]]
    by = {n: {(r["id"], r["sample"]): r for r in rows if r["cond"] == n} for n in names}
    ref = by[names[0]]
    for n in names:
        R = list(by[n].values())
        if not R: continue
        acc = np.array([bool(r["correct"]) for r in R], float)
        e = {"n": len(R), "accuracy": round(float(acc.mean()), 4), "accuracy_se": round(float(acc.std() / np.sqrt(len(acc))), 4),
             "cut_share": round(float(np.mean([r["finish"] == "length" for r in R])), 4),
             "answered_share": round(float(np.mean([bool(r["pred"]) for r in R])), 4),
             "mean_tokens": round(float(np.mean([r["n_tokens"] for r in R])), 1)}
        common = [k for k in by[n] if k in ref]
        if n != names[0] and common:
            d = np.array([float(bool(by[n][k]["correct"])) - float(bool(ref[k]["correct"])) for k in common])
            e["paired_n"] = len(common); e["acc_diff"] = round(float(d.mean()), 4); e["acc_diff_se"] = round(float(d.std(ddof=1) / np.sqrt(len(d))), 4)
            e["wins"] = int((d > 0).sum()); e["losses"] = int((d < 0).sum())
        m[n] = e
    ctx.save_json("metrics.json", m, final=True)


def selftest(ctx):
    """Known answer, generic text only (no task problems): vLLM loads weight_edit output dirs; an identity edit
    (factor 1.0) reproduces the original prompt log-probs exactly (< 1e-3 mean abs), and a real edit changes them."""
    import gc, torch
    from nnlab.tools import generate_batch as gb
    from nnlab.tools import _hf
    gb._vllm_env()
    from vllm import LLM, SamplingParams
    texts = ["The quick brown fox jumps over the lazy dog because it wanted to", "Water boils at one hundred degrees Celsius at sea level, and"]
    out = {}
    for name, path in [("orig", str(_hf.model_path("qwen3.5-0.8b"))), ("identity", ctx.args["identity_dir"]), ("edit", ctx.args["edit_dir"])]:
        llm = LLM(model=path, tokenizer=str(_hf.model_path("qwen3.5-0.8b")), dtype="bfloat16", gpu_memory_utilization=0.3,
                  max_model_len=512, enforce_eager=True, **_mm_kw(path))
        o = llm.generate(texts, SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0))
        out[name] = [np.array([list(d.values())[0].logprob for d in x.prompt_logprobs[1:]]) for x in o]
        del llm; gc.collect(); torch.cuda.empty_cache()
    d_id = float(np.mean([np.abs(a - b).mean() for a, b in zip(out["orig"], out["identity"])]))
    d_ed = float(np.mean([np.abs(a - b).mean() for a, b in zip(out["orig"], out["edit"])]))
    return {"identity_mean_abs_diff": d_id, "edit_mean_abs_diff": d_ed, "pass": bool(d_id < 1e-3 and d_ed > 1e-3)}
