# 20261103-harness-test-s8-vllm-generate

Question: Harness test: does generate_batch with backend='vllm' work end to end on qwen3.5-0.8b (16 short math items, n=2, max_new_tokens=256, enable_thinking=False, extract boxed, grade=True, parallel=single)?

Hypothesis: Harness test only; no science claim.

## Log

- [2026-11-03T14:25] S8: athena4 still 0/8 free (occupied by non-mine job from S7 observation, ongoing). Using athena5 (free, has qwen3.5-0.8b weights) instead, per 'why'+'other_hosts' guidance; this is not a resubmit-loop, just picking the host the reply shows free.
- [2026-11-03T14:25] S8: submitted generate_batch backend=vllm on qwen3.5-0.8b, athena5, single GPU -> job j20261103-142524-athena5-bhms
- [2026-11-03T14:26] S8: generate_batch backend=vllm on qwen3.5-0.8b (16 math items, n=2, max_new_tokens=256, enable_thinking=False, extract=boxed, grade=True, single GPU, athena5) -> job j20261103-142524-athena5-bhms FAILED, exit_code=1, wall_s=25.0. Worker log root cause line: "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}" -- the actual root cause is NOT visible in worker_0.log; the EngineCore subprocess log stops right after 'Using LBNHC KV cache layout' and then the parent sends SIGTERM, with Failed core proc(s)={} (empty). No environment fix attempted per task instructions.