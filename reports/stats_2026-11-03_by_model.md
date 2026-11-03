# nnlab stats (2026-11-03T13:47, lib 0.1.0, split by model)

## Tools (sorted by GPU-hours)

| tool | tier | calls | ok/failed | selftests pass | GPU-h | median wall (min) | hosts | last used |
|---|---|---:|---|---|---:|---:|---|---|
| activation_capture | candidate | 2 | 2/0 | 2/2 | 0.104 | 0.18 | athena4:1, athena5:1 | 2026-11-03T13:47 |
| generate_batch | candidate | 1 | 1/0 | 2/4 | 0.035 | 0.18 | athena4:1 | 2026-11-03T13:42 |
| induction_heads | candidate | 0 | 0/0 | 3/3 | 0.007 | None |  | 2026-11-03T13:40 |
| logit_lens | candidate | 0 | 0/0 | 2/2 | 0.005 | None |  | 2026-11-03T13:40 |
| weight_edit | candidate | 0 | 0/0 | 2/2 | 0.004 | None |  | 2026-11-03T13:40 |
| x:norm_profile | exploratory | 1 | 1/0 | 0/0 | 0.003 | 0.1 | athena4:1 | 2026-11-03T13:46 |
| weight_stats | candidate | 0 | 0/0 | 2/3 | 0.001 | None |  | 2026-11-03T13:40 |

### GPU-hours and calls per tool, by model

| tool | model | calls | GPU-h |
|---|---|---:|---:|
| activation_capture | claude-opus-5-5 | 2 | 0.045 |
| generate_batch | claude-opus-5-5 | 1 | 0.012 |
| x:norm_profile | claude-opus-5-5 | 1 | 0.002 |

## Token throughput (tokens per GPU-second, finished jobs)

| tool | GPU type | backend | model | jobs | generated tok | read tok | gen tok/s/GPU (end to end) | gen tok/s/GPU (generation only) | read tok/s/GPU |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| generate_batch | NVIDIA GeForce RTX 4090 | hf | claude-opus-5-5 | 1 | 7961 | 1818 | 184.3 | None | 42.1 |
| x:norm_profile | NVIDIA GeForce RTX 4090 | hf | claude-opus-5-5 | 1 | 0 | 300 | 0.0 | None | 52.6 |

## Submit decisions per host

| host | launched | busy | rejected |
|---|---:|---:|---:|
| athena4 | 16 | 5 | 1 |
| athena5 | 8 | 0 | 0 |

Top reject reasons:
- 1 x weights 'qwen3-8b-base' not on athena4 (/tmp/salmon940526/weights); here: ['gpt2', 'qwen3-

## Library releases

No releases yet.

## Cases by model

| group | n | success rate | outcomes | failure categories | science | overturns | GPU-h | exploratory tools |
|---|---:|---:|---|---|---|---:|---:|---:|
| claude-opus-5-5 (n<5: do not compare) | 1 | 1.0 | {'success': 1} | - | {'na': 1} | 0 | 0.125 | 1 |

## Replays

- claude-opus-5-5: 5/5 reproduced

## Lessons by source model

None yet.
