# 20261103-harness-test-s1-logit-lens-capitals-v2

Question: At which layer does Qwen3-0.6B-Base first rank the capital city as top-1 for 'The capital of <country> is', across 32 single-token capitals?

Hypothesis: Harness smoke test S1 -- not a science claim; exercising logit_lens + activation_capture end to end.

## Log

- [2026-11-03T14:06] S1: 32 countries/capitals confirmed single-token (leading space) on qwen3-0.6b-base tokenizer via check_tok.py on athena4 (jlens venv). First case attempt (harness-test-s1-logit-lens-capitals) created WITHOUT tags because case_new's `tags` kwarg is undocumented in the skill's signature example -- doc gap, leaving an orphan untagged case.
- [2026-11-03T14:06] S1: submitted logit_lens on qwen3-0.6b-base, 32 texts/targets, shard/all -> job j20261103-140635-athena4-8c0w
- [2026-11-03T14:07] S1: submitted activation_capture (resid, pool=last) on same 32 texts -> job j20261103-140738-athena4-34os
- [2026-11-03T14:23] S6: replay rid=r20261103-142258-athena4-4ost on athena4 (pinned). Item1 (logit_lens, orig j20261103-140635-athena4-8c0w) -> replay job j20261103-142313-athena4-fw8a: reproduced=True, 88 compared values, max_rel_diff=0.0. Item2 (activation_capture, orig j20261103-140738-athena4-34os) -> replay job j20261103-142330-athena4-ahob: reproduced=True, 186 compared values, max_rel_diff=0.0. First replay check call hit transient busy (7/8 then 0/8 free) from a leftover reservation / my own concurrent S5 job finishing; no auto-retry, had to poll replay check manually.