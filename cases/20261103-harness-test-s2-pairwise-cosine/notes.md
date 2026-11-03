# 20261103-harness-test-s2-pairwise-cosine

Question: Exploratory tool test: per-layer cosine similarity between last-token residuals of text pairs, sharded + merged, with a known-answer check (identical pairs -> cosine 1.0).

Hypothesis: Harness test only; no science claim.

## Log

- [2026-11-03T14:11] S2: registered pairwise_cosine.py exploratory tool, path=/misc/home/salmon940526/nnlab/cases/20261103-harness-test-s2-pairwise-cosine/tools/pairwise_cosine.py
- [2026-11-03T14:11] S2: submitted pairwise_cosine on qwen3-0.6b-base, 32 pairs (16 identical/16 different), shard/all -> job j20261103-141105-athena4-q78t
- [2026-11-03T14:12] Lead note received 2026-11-03 14:13 JST: nnlab commit c7cb46d fixed a bug where tools with merge() failed in parallel='single'/'multi'/'cpu' with FileNotFoundError .../shards/0/<file>. My S1/S2 jobs so far used parallel='shard' only, so not affected; will watch for this in S3/S4 single-mode jobs and record if hit (should be pre-fixed for jobs submitted after 14:13).