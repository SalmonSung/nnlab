# 20261103-harness-test-s5-branch-propose

Question: Harness test: propose the S2 pairwise_cosine tool as a candidate library tool on a branch, with selftest, and check its status without merging.

Hypothesis: Harness test only; no science claim.

## Log

- [2026-11-03T14:20] S5: created branch 'pairwise-cosine', put nnlab/tools/pairwise_cosine.py (tier=candidate, with selftest) and .md card, committed: {'ok': True, 'commit': 'da75a146c379cafbe8079134e9d1d55b119acbb0'}
- [2026-11-03T14:21] S5: submitted selftest=True for pairwise_cosine on branch pairwise-cosine -> job j20261103-142104-athena4-3y6n
- [2026-11-03T14:22] S5 BUG (own mistake, not harness): first selftest FAILED -- job j20261103-142104-athena4-3y6n gave layer0_diff_cos_max=1.0000001 for gpt2 because my 'different' test pairs both ended in '.', the exact degenerate case I'd already documented in the Limits section. Fixed by using pairs with genuinely different final tokens (verified via tokenizer check), recommitted as 2fe8dc449302281ca642dce6b3241db02590bdda.