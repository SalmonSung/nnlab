# jlens_fit

Tier: candidate (lead review pending until its selftest passes on athena4 and athena5)
Added: v0.1.0, 2026-11-03, author: lead (claude-opus-5-5); promoted from the exploratory tool of case 20261103-jlens-qwen35-production on the user's request.

## Question it answers
What does each layer's residual "mean" in the output vocabulary, once carried forward through the rest of the network?
A Jacobian lens (J-lens) is fitted per source layer l: J_l = mean over passages and positions of d h_target / d h_l
(one-hot cotangent at the target residual summed over target positions; mean over source positions, skipping the
first 16 and the last). Readout of a residual h at layer l = unembed(J_l h). Fitting is backward passes only; no
parameter is changed.

## Inputs
model, edit_dir (fit the lens of an edited model), prompts_file (default ~/nnlab_data/jlens/prompts_wikitext1000.json,
the corpus of all our Qwen3 lenses), n_prompts 1000, target_layer -2 (penult, house default) or -1, dim_batch, max_seq_len 128.
Run parallel="shard"; the outputs feed jlens_validate (lens_job=<this job>).

## Known-answer test (selftest)
On GPT-2 and Qwen3.5-0.8B: (1) jlens rows equal an independent autograd computation from the definition (4 output dims,
2 source layers, max rel error < 1e-4); (2) fit() over two passages equals the mean of the two per-passage Jacobians
(< 1e-5); (3) merging two one-passage lenses, the shard/merge path, equals fitting both at once (< 1e-5).

## Limits
fp32 only (bf16 fitting damages early-layer lenses: up to 29% error at Qwen3-32B). One backward per dim_batch output
dims per passage: Qwen3.5-0.8B 10.9 s/passage, 17.3 GB peak (1,000 passages = 3.05 GPU-h on 5 RTX PRO 6000).
Lenses are corpus-conditional; the first third of the layers is noisy (compare halves A/B for the noise floor).

## Results so far
Qwen3.5-0.8B penult lens (job j20261103-141814-athena6-9e7n): split-half cos 0.995 (L0) to 0.9999 (L21),
rel diff 10.1% to 2.1%.

## History
- 0.1.0 (2026-11-03): promoted to the library; selftest added; split-half cos computed in fp64.
