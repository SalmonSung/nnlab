# pairwise_cosine

Tier: candidate (lead review pending until its selftest passes on athena4 and athena5)
Added: v0.1.0, harness test case 20261103-harness-test-s2-pairwise-cosine / S5 branch proposal, 2026-11-03, author: claude-sonnet-5

## Question it answers
How similar are two texts' last-token residual representations, at every layer? Useful as a quick
representational-similarity probe (e.g. comparing a prompt against a paraphrase, or an edited model's
representation against the base model's) without writing a one-off activation_capture + diff script each time.

## Inputs
model, pairs (list of [text_a, text_b]), labels (optional, for grouped summary stats), max_len, batch_size,
dtype. Full argument list: the docstring at the top of `pairwise_cosine.py`.

## Known-answer test (selftest)
Identical-text pairs (final token differs across pairs, to avoid the layer-0 degenerate case documented
in Limits) must give cosine 1.0 at every layer, within 1e-4 (bit-exact forward pass on the same input
twice). An unrelated pair with a different final token must give layer-0 cosine < 0.9999 (the two last
tokens are different embeddings). Checked on gpt2 and qwen3-0.6b-base.

## Limits
`pool` is always 'last' token. If every pair in a batch happens to share the same final token (e.g. every
sentence ends in "."), layer-0 cosine is trivially 1.0 for every pair regardless of content similarity --
this was found while testing the tool itself (harness test S2) and is now called out in the docstring.
No support for chat-templated inputs (texts only, no `chats`/`chats_file` like activation_capture).

## History
- 0.1.0 (2026-11-03): initial version, proposed from harness test case S2 exploratory tool.
