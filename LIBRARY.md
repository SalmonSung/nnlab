# nnlab tool library (v0.1.0)

Tiers: validated = known-answer selftest passes and the lead reviewed it; candidate = proposed for merge;
exploratory = written by a sub-agent for one case, runnable via submit(script=...), not reviewed.

## Candidate

| tool | version | purpose | added for | author model | calls | GPU-h |
|---|---|---|---|---|---:|---:|
| activation_capture | 0.1.0 | Teacher-forced pass over texts; saves pooled residual / MLP-out / mixer-out / MLP-activation vectors per layer | initial toolkit (2026-11-03): building block for probes, directions and contrasts | claude-opus-5-5 (lead) | 4 | 0.098 |
| generate_batch | 0.1.0 | Sampled generation for many prompts x samples (chat template, thinking on/off); records length, finish reason, optional boxed-answer grading | initial toolkit (2026-11-03): behavioural readout for any edit or model comparison | claude-opus-5-5 (lead) | 2 | 0.024 |
| induction_heads | 0.1.0 | Induction (copying) score of every softmax-attention head on repeated random token sequences | initial toolkit (2026-11-03): locate copying heads; known-answer check of attention readout | claude-opus-5-5 (lead) | 0 | 0 |
| logit_lens | 0.1.0 | Decode every layer's residual through final norm + unembedding; top-k tokens and target log-prob/rank per layer | initial toolkit (2026-11-03): where in depth a token becomes readable | claude-opus-5-5 (lead) | 0 | 0 |
| weight_edit | 0.1.0 | Apply explicit weight edits (project out a direction, scale/zero rows or columns, add a delta, set a tensor) and save a loadable edited model with a hash manifest | initial toolkit (2026-11-03): causal tests by direct weight edits, no training | claude-opus-5-5 (lead) | 0 | 0 |
| weight_stats | 0.1.0 | Per-matrix statistics without running the model: norms, top singular values, effective rank, and how much of each matrix lies along given directions | initial toolkit (2026-11-03): read structure directly from the weights | claude-opus-5-5 (lead) | 0 | 0 |

## Exploratory (per case)

| tool | case | purpose | author model | calls | GPU-h |
|---|---|---|---|---:|---:|
| jlens_feasibility | 20261103-jlens-qwen35-feasibility | Can anthropics/jacobian-lens fit a J-lens on Qwen3.5 (Gated DeltaNet + attention hybrid)? Time, memory, gradient flow, shard agreement | claude-opus-5-5 (lead) | 1 | 0.083 |
| norm_profile | 20261103-smoke-harness-0-6b | smoke: residual norm per layer at the last token | claude-opus-5-5 | 2 | 0.003 |
