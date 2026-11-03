# 20261103-jlens-qwen35-production

Question: Fit the production J-lens of Qwen3.5-0.8B (penultimate target) with the Qwen3 recipe: fp32, the same 1,000 WikiText passages, two disjoint 500-passage halves.

Hypothesis: split-half agreement comparable to Qwen3-0.6B (0.996 at L0)

## Log

- [2026-11-03T14:18] job j20261103-141814-athena6-9e7n: jlens_fit 1,000 passages, penult target, fp32, shard over athena6 GPUs [0, 1, 2, 3, 4]