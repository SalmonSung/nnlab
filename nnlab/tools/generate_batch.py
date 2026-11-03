TOOL = dict(
    name="generate_batch", version="0.1.0", tier="candidate",
    purpose="Sampled generation for many prompts x samples (chat template, thinking on/off); records length, finish reason, optional boxed-answer grading",
    added_for="initial toolkit (2026-11-03): behavioural readout for any edit or model comparison",
    author_model="claude-opus-5-5 (lead)",
    outputs="out/generations.jsonl, out/metrics.json (n, mean tokens, share cut at max tokens, accuracy if graded)",
    mem_factor=2.5,
)
"""args
  model, edit_dir (optional edited model dir from weight_edit)
  items | items_file   objects {'id', 'prompt'} (user message, rendered with the chat template) or {'id', 'text'}
                       (raw text, no template); optional 'answer' for grading
  user_suffix          appended to every prompt after a newline (e.g. an answer-format instruction)
  enable_thinking true, n 1 (samples per item), max_new_tokens 1024
  temperature 0.6, top_p 0.95, top_k 20, presence_penalty 0.0, seed 0
  backend 'hf' | 'vllm'   (vLLM runs from ~/venvs/vllm; the scheduler picks the interpreter)
  hf: batch_size 32     vllm: gpu_memory_utilization 0.85, max_model_len (default prompt + max_new_tokens)
  extract 'boxed' | null ; grade true -> exact match after light normalisation (NOT a full math checker)
  keep_text true (set false to store only lengths/answers for very large runs)
Replay note: sampled outputs are reproducible only for the same backend, GPU type and batch layout;
replay sampled runs with statistical criteria, or use temperature 0 for exact replays.
"""
import json
import re
import time
import zlib

import numpy as np


def _items(args):
    from nnlab.tools import _hf
    return _hf.read_items(args, "items")


def last_boxed(text: str):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + len("\\boxed{"), 1, []
    while j < len(text) and depth:
        c = text[j]
        depth += (c == "{") - (c == "}")
        if depth:
            out.append(c)
        j += 1
    return "".join(out) if depth == 0 else None


def mv_correct(response: str, gold: str) -> bool:
    """math-verify, as in the reference evaluation: the last boxed answer of the response vs the gold answer."""
    from math_verify import parse, verify
    b = last_boxed(response)
    if b is None:
        return False
    try:
        return bool(verify(parse("$" + str(gold) + "$"), parse("$" + b + "$")))
    except Exception:
        return False


def norm_answer(s):
    if s is None:
        return None
    s = str(s).strip().strip("$").replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s).rstrip(".").replace("dfrac", "frac").replace("tfrac", "frac")
    try:
        return repr(float(s.replace(",", "")))
    except ValueError:
        return s


def _prompts(args, tok):
    from nnlab.tools import _hf
    rows = []
    for k, it in enumerate(_items(args)):
        it = it if isinstance(it, dict) else {"id": k, "prompt": it}
        if "text" in it:
            p = it["text"]
        else:
            u = it["prompt"] + (("\n" + args["user_suffix"]) if args.get("user_suffix") else "")
            p = _hf.chat_prompt(tok, u, args.get("enable_thinking", True))
        for s in range(int(args.get("n", 1))):
            rows.append({"id": it.get("id", k), "sample": s, "prompt_text": p, "answer": it.get("answer")})
    return rows


def presence_processor(start: int, pen: float):
    """vLLM-style presence penalty for HF: subtract `pen` once from every token already GENERATED
    (positions >= start), whatever its count; prompt tokens are not penalised."""
    import torch
    from transformers import LogitsProcessor

    class Presence(LogitsProcessor):
        def __call__(self, input_ids, scores):
            gen = input_ids[:, start:]
            if pen and gen.shape[1]:
                seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, gen, True)
                scores = scores - pen * seen.to(scores.dtype)
            return scores
    return Presence()


def _seed(base, item_id, sample):
    return (zlib.crc32(f"{base}|{item_id}|{sample}".encode()) & 0x7FFFFFFF)


def _gen_hf(args, ctx, rows):
    import torch
    from transformers import LogitsProcessorList
    from nnlab.tools import _hf
    model, tok = _hf.load(args["model"], args.get("dtype", "bfloat16"), "cuda", args.get("edit_dir"))
    tok.padding_side = "left"
    pen = float(args.get("presence_penalty", 0.0))

    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    out, bs = [], int(args.get("batch_size", 32))
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt_text"]))
    temp = float(args.get("temperature", 0.6))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([rows[i]["prompt_text"] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(_seed(args.get("seed", 0), rows[idx[0]]["id"], rows[idx[0]]["sample"]))
        kw = dict(max_new_tokens=int(args.get("max_new_tokens", 1024)), pad_token_id=tok.pad_token_id,
                  logits_processor=LogitsProcessorList([presence_processor(enc["input_ids"].shape[1], pen)]))
        if temp > 0:
            kw.update(do_sample=True, temperature=temp, top_p=float(args.get("top_p", 0.95)), top_k=int(args.get("top_k", 20)))
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            g = model.generate(**enc, **kw)[:, enc["input_ids"].shape[1]:].cpu().tolist()
        for i, seq in zip(idx, g):
            n = len(seq)
            fin = "length"
            for t, x in enumerate(seq):
                if x in eos:
                    n, fin = t + 1, "eos"
                    break
            out.append((i, tok.decode(seq[:n], skip_special_tokens=False), n, fin,
                        int(enc["attention_mask"][idx.index(i)].sum())))
        ctx.log(f"hf batch {b // bs + 1}/{(len(order) + bs - 1) // bs}")
    return out


def _vllm_env():
    """FlashInfer kernels are not available on these nodes (no flashinfer-cubin, no nvcc on PATH), yet vLLM
    still picks the FlashInfer top-p/top-k sampler and the engine dies at start-up (seen on athena5).
    Use the PyTorch sampler instead."""
    import os
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    for c in ("/usr/local/cuda-12.9", "/usr/local/cuda"):
        if os.path.isdir(c + "/bin"):
            os.environ.setdefault("CUDA_HOME", c)
            break


def _gen_vllm(args, ctx, rows):
    _vllm_env()
    from vllm import LLM, SamplingParams
    from nnlab.tools import _hf
    path = args.get("edit_dir") or str(_hf.model_path(args["model"]))
    mx = int(args.get("max_new_tokens", 1024))
    llm = LLM(model=path, tokenizer=str(_hf.model_path(args["model"])), dtype=args.get("dtype", "bfloat16"),
              gpu_memory_utilization=float(args.get("gpu_memory_utilization", 0.85)),
              max_model_len=int(args.get("max_model_len", mx + 4096)), seed=int(args.get("seed", 0)),
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0},   # text only
              enforce_eager=bool(args.get("enforce_eager", False)))
    temp = float(args.get("temperature", 0.6))
    sps = [SamplingParams(temperature=temp, top_p=float(args.get("top_p", 0.95)) if temp > 0 else 1.0,
                          top_k=int(args.get("top_k", 20)) if temp > 0 else -1,
                          presence_penalty=float(args.get("presence_penalty", 0.0)), max_tokens=mx,
                          seed=_seed(args.get("seed", 0), r["id"], r["sample"]), skip_special_tokens=False)
           for r in rows]
    res = llm.generate([r["prompt_text"] for r in rows], sps)
    out = []
    for i, r in enumerate(res):
        o = r.outputs[0]
        out.append((i, o.text, len(o.token_ids), "eos" if o.finish_reason == "stop" else o.finish_reason,
                    len(r.prompt_token_ids)))
    return out


def run(args, ctx):
    backend = args.get("backend", "hf")
    if backend == "vllm":
        from transformers import AutoTokenizer
        from nnlab.tools import _hf
        tok = AutoTokenizer.from_pretrained(_hf.model_path(args["model"]))
    else:
        from transformers import AutoTokenizer
        from nnlab.tools import _hf
        tok = AutoTokenizer.from_pretrained(_hf.model_path(args["model"]))
    allrows = _prompts(args, tok)
    mine = ctx.items(allrows)
    rows = [r for _, r in mine]
    t0 = time.time()
    gens = _gen_vllm(args, ctx, rows) if backend == "vllm" else _gen_hf(args, ctx, rows)
    dt = time.time() - t0
    keep = args.get("keep_text", True)
    n_out = n_in = 0
    with open(ctx.out_dir / "generations.jsonl", "w") as f:
        for i, text, n, fin, n_prompt in sorted(gens):
            r = rows[i]
            pred = last_boxed(text) if args.get("extract") == "boxed" else None
            rec = {"global_index": mine[i][0], "id": r["id"], "sample": r["sample"], "n_tokens": n, "finish": fin,
                   "prompt_tokens": n_prompt, "pred": pred}
            if args.get("grade") and r.get("answer") is not None:
                if args.get("grader") == "math_verify":
                    rec["correct"] = mv_correct(text, r["answer"])
                else:
                    rec["correct"] = norm_answer(pred) == norm_answer(r["answer"])
            if keep:
                rec["text"] = text
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out += n
            n_in += n_prompt
    ctx.report(tokens_out=n_out, tokens_in=n_in, sequences=len(gens), gen_seconds=round(dt, 2), backend=backend)
    ctx.save_json("timing.json", {"generate_s": round(dt, 1), "tokens_out": n_out,
                                  "tok_per_s": round(n_out / dt, 1) if dt else None})


def merge(args, ctx):
    rows = []
    for d in ctx.shard_dirs():
        rows += [json.loads(l) for l in open(d / "generations.jsonl")]
    rows.sort(key=lambda r: r["global_index"])
    with open(ctx.final_dir / "generations.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = len(rows)
    m = {"n": n, "backend": args.get("backend", "hf"), "max_new_tokens": args.get("max_new_tokens", 1024),
         "mean_tokens": round(float(np.mean([r["n_tokens"] for r in rows])), 1) if n else None,
         "cut_share": round(sum(r["finish"] == "length" for r in rows) / n, 4) if n else None,
         "answered_share": round(sum(r["pred"] is not None for r in rows) / n, 4) if n and args.get("extract") else None}
    g = [r["correct"] for r in rows if "correct" in r]
    if g:
        m["accuracy"] = round(float(np.mean(g)), 4)
        m["accuracy_se"] = round(float(np.std(g) / np.sqrt(len(g))), 4)
        m["graded"] = len(g)
    ctx.save_json("metrics.json", m, final=True)


def selftest(ctx):
    """Known answers. hf backend: (1) greedy batched with left padding == greedy one at a time (GPT-2);
    (2) the presence-penalty processor lowers exactly the generated tokens by the penalty.
    vllm backend (run with args backend='vllm'): vLLM prompt log-probs agree with transformers
    teacher-forced log-probs on Qwen3.5-0.8B within 0.05 nats on average."""
    import torch
    from nnlab.tools import _hf
    if ctx.args.get("backend") == "vllm":
        _vllm_env()
        from vllm import LLM, SamplingParams
        name = ctx.args.get("model", "qwen3.5-0.8b")
        texts = ["The quick brown fox jumps over the lazy dog because", "def fib(n):\n    return n if n < 2 else"]
        model, tok = _hf.load(name, "bfloat16", "cuda")
        hf = []
        for t in texts:
            ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            with torch.no_grad():
                lp = model(ids).logits.float().log_softmax(-1)[0, :-1].gather(1, ids[0, 1:, None])[:, 0]
            hf.append(lp.cpu().numpy())
        del model
        torch.cuda.empty_cache()
        llm = LLM(model=str(_hf.model_path(name)), dtype="bfloat16", gpu_memory_utilization=0.5, max_model_len=512,
                  limit_mm_per_prompt={"image": 0, "video": 0}, enforce_eager=True)
        outs = llm.generate(texts, SamplingParams(max_tokens=1, prompt_logprobs=0))
        diffs = []
        for o, h in zip(outs, hf):
            v = np.array([list(d.values())[0].logprob for d in o.prompt_logprobs[1:]])
            diffs.append(float(np.abs(v[: len(h)] - h).mean()))
        return {"backend": "vllm", "mean_abs_logprob_diff": diffs, "pass": max(diffs) < 0.05}
    res = {"backend": "hf"}
    model, tok = _hf.load("gpt2", "float32", "cuda")
    tok.padding_side = "left"
    prompts = ["Once upon a time", "The meaning of life is", "1 2 3", "In 1492 Columbus"]
    single = []
    for p in prompts:
        e = tok(p, return_tensors="pt").to("cuda")
        single.append(model.generate(**e, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)[0, e.input_ids.shape[1]:].tolist())
    e = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    batched = model.generate(**e, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)[:, e.input_ids.shape[1]:].tolist()
    res["greedy_batch_equals_single"] = [a == b for a, b in zip(single, batched)]
    scores = torch.zeros(2, 10)
    ids = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 5]])           # prompt = first 2 tokens
    pen = presence_processor(2, 1.5)(ids, scores.clone())
    res["presence_penalty_ok"] = bool(pen[0, 3] == -1.5 and pen[0, 4] == -1.5 and pen[0, 1] == 0 and pen[1, 5] == -1.5 and pen[1, 3] == 0)
    res["boxed_ok"] = last_boxed("so \\boxed{\\frac{1}{2}} and \\boxed{42}") == "42" and norm_answer("$\\dfrac{1}{2}$") == norm_answer("\\frac{1}{2}")
    res["pass"] = sum(res["greedy_batch_equals_single"]) >= 3 and res["presence_penalty_ok"] and res["boxed_ok"]
    return res
