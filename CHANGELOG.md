# nnlab changelog

## lib-v0.2.0 (2026-11-03)

First tagged release. Initial toolkit (activation_capture, logit_lens, induction_heads, generate_batch with HF/vLLM, weight_edit, weight_stats) plus J-lens tools jlens_fit and jlens_validate (candidate; selftests pass on Qwen3.5-0.8B on athena6, GPT-2 part pending on athena4/5). Fixes since the harness test: Blackwell ptxas, node-local JIT caches, binary-safe nn.read, staged large specs, answered_share.

- added activation_capture 0.1.0 [candidate]: Teacher-forced pass over texts; saves pooled residual / MLP-out / mixer-out / MLP-activation vectors per layer (for: initial toolkit (2026-11-03): building block for probes, directions and contrasts; by claude-opus-5-5 (lead))
- added generate_batch 0.1.0 [candidate]: Sampled generation for many prompts x samples (chat template, thinking on/off); records length, finish reason, optional boxed-answer grading (for: initial toolkit (2026-11-03): behavioural readout for any edit or model comparison; by claude-opus-5-5 (lead))
- added induction_heads 0.1.0 [candidate]: Induction (copying) score of every softmax-attention head on repeated random token sequences (for: initial toolkit (2026-11-03): locate copying heads; known-answer check of attention readout; by claude-opus-5-5 (lead))
- added jlens_fit 0.1.0 [candidate]: Fit a Jacobian lens (J-lens) with the production recipe: fp32, 1,000 x 128-token WikiText passages, chosen target layer; writes the full lens and two disjoint halves for the noise floor. (for: Qwen3.5-0.8B production lens (case 20261103-jlens-qwen35-production); promoted from that case's exploratory tool on the user's request.; by claude-opus-5-5 (lead))
- added jlens_validate 0.1.0 [candidate]: Validate a fitted J-lens: pass@k of intermediate answers (J-lens vs logit lens) on Anthropic's six lens-eval sets, per-layer top-10 rate, qualitative top-5 readouts. (for: Qwen3.5-0.8B production lens (case 20261103-jlens-qwen35-production); same eval as the Qwen3 family (jl_merge_eval2.py), promoted on the user's request.; by claude-opus-5-5 (lead))
- added logit_lens 0.1.0 [candidate]: Decode every layer's residual through final norm + unembedding; top-k tokens and target log-prob/rank per layer (for: initial toolkit (2026-11-03): where in depth a token becomes readable; by claude-opus-5-5 (lead))
- added weight_edit 0.1.0 [candidate]: Apply explicit weight edits (project out a direction, scale/zero rows or columns, add a delta, set a tensor) and save a loadable edited model with a hash manifest (for: initial toolkit (2026-11-03): causal tests by direct weight edits, no training; by claude-opus-5-5 (lead))
- added weight_stats 0.1.0 [candidate]: Per-matrix statistics without running the model: norms, top singular values, effective rank, and how much of each matrix lies along given directions (for: initial toolkit (2026-11-03): read structure directly from the weights; by claude-opus-5-5 (lead))

Sections are written by `nnlab release`.
