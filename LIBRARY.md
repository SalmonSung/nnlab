# nnlab tool library (v0.2.0)

Tiers: validated = known-answer selftest passes and the lead reviewed it; candidate = proposed for merge;
exploratory = written by a sub-agent for one case, runnable via submit(script=...), not reviewed.

## Candidate

| tool | version | purpose | added for | author model | calls | GPU-h |
|---|---|---|---|---|---:|---:|
| activation_capture | 0.1.0 | Teacher-forced pass over texts; saves pooled residual / MLP-out / mixer-out / MLP-activation vectors per layer | initial toolkit (2026-11-03): building block for probes, directions and contrasts | claude-opus-5-5 (lead) | 7 | 0.168 |
| generate_batch | 0.1.0 | Sampled generation for many prompts x samples (chat template, thinking on/off); records length, finish reason, optional boxed-answer grading | initial toolkit (2026-11-03): behavioural readout for any edit or model comparison | claude-opus-5-5 (lead) | 16 | 5.265 |
| induction_heads | 0.1.0 | Induction (copying) score of every softmax-attention head on repeated random token sequences | initial toolkit (2026-11-03): locate copying heads; known-answer check of attention readout | claude-opus-5-5 (lead) | 5 | 0.011 |
| jlens_fit | 0.1.0 | Fit a Jacobian lens (J-lens) with the production recipe: fp32, 1,000 x 128-token WikiText passages, chosen target layer; writes the full lens and two disjoint halves for the noise floor. | Qwen3.5-0.8B production lens (case 20261103-jlens-qwen35-production); promoted from that case's exploratory tool on the user's request. | claude-opus-5-5 (lead) | 0 | 0 |
| jlens_validate | 0.1.0 | Validate a fitted J-lens: pass@k of intermediate answers (J-lens vs logit lens) on Anthropic's six lens-eval sets, per-layer top-10 rate, qualitative top-5 readouts. | Qwen3.5-0.8B production lens (case 20261103-jlens-qwen35-production); same eval as the Qwen3 family (jl_merge_eval2.py), promoted on the user's request. | claude-opus-5-5 (lead) | 0 | 0 |
| logit_lens | 0.1.0 | Decode every layer's residual through final norm + unembedding; top-k tokens and target log-prob/rank per layer | initial toolkit (2026-11-03): where in depth a token becomes readable | claude-opus-5-5 (lead) | 5 | 0.053 |
| weight_edit | 0.1.0 | Apply explicit weight edits (project out a direction, scale/zero rows or columns, add a delta, set a tensor) and save a loadable edited model with a hash manifest | initial toolkit (2026-11-03): causal tests by direct weight edits, no training | claude-opus-5-5 (lead) | 12 | 0.008 |
| weight_stats | 0.1.0 | Per-matrix statistics without running the model: norms, top singular values, effective rank, and how much of each matrix lies along given directions | initial toolkit (2026-11-03): read structure directly from the weights | claude-opus-5-5 (lead) | 3 | 0.005 |

## Exploratory (per case)

| tool | case | purpose | author model | calls | GPU-h |
|---|---|---|---|---:|---:|
| arch_inspect | 20261103-e01-blind-o-r40 | Load the model on CPU (no input is run) and dump module names, parameter shapes and the source of the attention / GDN / decoder-layer classes | claude-opus-5-5 | 1 | 0.0 |
| data_copy | 20261103-e01-blind-o-r40 | Copy practice jsonl files (or any given text files) into out/ so the analyst can read them; no model | claude-opus-5-5 | 2 | 0.0 |
| dir_capture | 20261103-e01-blind-o-r40 | Teacher-forced capture of per-layer mean normalised mixer inputs (input_layernorm output) at first-content tokens of thinking lines, split by token class (Wait vs other first words), plus all generated tokens; for building token-identity directions | claude-opus-5-5 | 1 | 0.029 |
| gen_inspect | 20261103-e01-blind-o-r40 | CPU analysis of saved generate_batch outputs: finish/think-close/boxed stats, exact-loop detection (period, onset), early boxed answers, short excerpts; never runs a model | claude-opus-5-5 | 3 | 0.0 |
| gen_multi | 20261103-e01-blind-o-r40 | Paired sampled generation of the same items/seeds under several weight conditions (original and edited dirs) inside ONE pass: shards are split into condition groups; per-condition accuracy, cut share, tokens, and paired differences vs the first condition | claude-opus-5-5 | 0 | 0 |
| gold_before_loop | 20261103-e01-blind-o-r40 | CPU text check on saved generations: does the reference answer string appear in the thinking before the loop onset (as '= ans', 'is ans', 'boxed{ans}'), and where | claude-opus-5-5 | 1 | 0.0 |
| loop_tf | 20261103-e01-blind-o-r40 | Teacher-forced readout on saved generations that end in verbatim loops: log-prob of loop tokens per repetition, P(Wait)/P(</think>) at loop line starts, per-head copy attention and direct logit attribution, under optional component ablations/scalings | claude-opus-5-5 | 2 | 0.064 |
| ov_selfscore | 20261103-e01-blind-o-r40 | Weights only (no model input): for every full-attention head, OV self-logit score of tokens: how much attending to token t raises (copy) or lowers (copy suppression) the logit of t, using the token embedding passed through the layer's input norm gain as the value-side proxy | claude-opus-5-5 | 1 | 0.0 |
| stop_dla | 20261103-e01-blind-o-r40 | Teacher-forced decomposition of the end-of-thinking decision: at line-start positions of saved generations, log-prob of </think> and Wait, and direct logit attribution of every mixer/MLP output and every MLP neuron to </think> and Wait, split by position category | claude-opus-5-5 | 1 | 0.034 |
| wait_causal | 20261103-e01-blind-o-r40 | Teacher-forced causal test: under head/neuron scalings, P(Wait) at the first content token of thinking lines (by category), log-prob of all generated tokens (cost on normal text), and for the base condition each full-attention head's attention mass from line starts onto earlier Wait tokens | claude-opus-5-5 | 3 | 0.105 |
| wait_dla | 20261103-e01-blind-o-r40 | Teacher-forced decomposition of the 'Wait' (re-verify) decision at the first content token of each thinking line: log-prob of Wait vs proceed tokens, and direct logit attribution of every attention head, GDN head, MLP and MLP neuron onto (Wait - proceed), split by position category | claude-opus-5-5 | 1 | 0.032 |
| pairwise_cosine | 20261103-harness-test-s2-pairwise-cosine | Per-layer cosine similarity between last-token residuals of two texts, for a list of text pairs | claude-sonnet-5 | 1 | 0.024 |
| crash_on_purpose | 20261103-harness-test-s7-failure-recording | Intentionally raises an exception, to test nnlab's failure recording (harness test S7) | claude-sonnet-5 | 1 | 0.0 |
| jlens_feasibility | 20261103-jlens-qwen35-feasibility | Can anthropics/jacobian-lens fit a J-lens on Qwen3.5 (Gated DeltaNet + attention hybrid)? Time, memory, gradient flow, shard agreement | claude-opus-5-5 (lead) | 1 | 0.083 |
| jlens_fit | 20261103-jlens-qwen35-production | Production J-lens fit with the Qwen3 recipe (fp32, 1,000 x 128-token WikiText passages, chosen target layer); writes the full lens and two disjoint halves for the noise floor | claude-opus-5-5 (lead) | 1 | 3.054 |
| jlens_validate | 20261103-jlens-qwen35-production | Validate a fitted J-lens: pass@k of intermediate answers (J-lens vs logit lens) on Anthropic's six lens-eval sets, per-layer top-10 rate, qualitative top-5 readouts. | claude-opus-5-5 (lead) | 1 | 0.031 |
| norm_profile | 20261103-smoke-harness-0-6b | smoke: residual norm per layer at the last token | claude-opus-5-5 | 2 | 0.003 |
