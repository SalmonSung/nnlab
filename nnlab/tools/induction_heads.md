# induction_heads

Tier: candidate (lead review pending until its selftest passes on athena4 and athena5)
Added: v0.1.0, initial toolkit, 2026-11-03, author: lead (claude-opus-5-5)

## Question it answers
Which softmax-attention heads copy the token after an earlier occurrence (induction heads)?

## Inputs
model, n_seqs, seq_len, seed. Full argument list: the docstring at the top of `induction_heads.py`.

## Known-answer test (selftest)
On GPT-2 small, at least 3 of the top 5 heads are among the literature heads 5.1, 5.5, 6.9, 7.2, 7.10; the top trained score is > 0.4; the same architecture with random weights stays < 0.2.

## Limits
Needs eager attention (slower). Linear-attention layers (Qwen3.5 Gated DeltaNet) have no attention matrix and get NaN.
Measures the attention PATTERN only (QK). An edit to the same head's OV path (value/output projection, GPT-2 `c_proj`
columns) leaves that head's own score bit-identical; its causal effect shows up only in later layers or in the
logits. An unchanged score after an OV edit does not mean the edit failed (harness test, 2026-11-03).

## History
- 0.1.0 (2026-11-03): initial version.
