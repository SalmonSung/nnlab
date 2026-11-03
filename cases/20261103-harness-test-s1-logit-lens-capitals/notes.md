# 20261103-harness-test-s1-logit-lens-capitals

Question: At which layer does Qwen3-0.6B-Base first rank the capital city as top-1 for 'The capital of <country> is', across 32 single-token capitals?

Hypothesis: Harness smoke test S1 -- not a science claim; exercising logit_lens + activation_capture end to end.

## Log

- [2026-11-03T14:06] S1: 32 countries/capitals confirmed single-token with leading space on qwen3-0.6b-base tokenizer. texts=32