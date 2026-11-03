# jlens_validate

Tier: candidate (lead review pending until its selftest passes on athena4 and athena5)
Added: v0.1.0, 2026-11-03, author: lead (claude-opus-5-5); same evaluation as the Qwen3 family lenses (jl_merge_eval2.py).

## Question it answers
Does a fitted J-lens read the model's intermediate (unsaid) answers, and better than the logit lens?
On Anthropic's six lens-eval sets (association, multihop, multilingual, order-ops, poetry, typo; 551 items), each
intermediate answer gets the best rank of its single-token surface forms at each layer; pass@k = share whose best rank
over layers is <= k, for the J-lens and the logit lens on the same positions.

## Inputs
model, edit_dir, lens_job (a jlens_fit job) or lens_path, evaldir (default ~/src/jacobian-lens/data/evaluations), eval_limit.
Run parallel="shard".

## Known-answer test (selftest)
Rank arithmetic on a hand-made logit table (ties count as not higher); surface forms (3 -> " three",
multiplication -> " times"); on GPT-2 and Qwen3.5-0.8B: the logit-mode readout equals lm_head(final_norm(h_l)) from HF
hidden states, an identity lens reads exactly like the logit lens, and model_logits equal the HF model's logits.

## Limits
Never use next-token agreement to judge a J-lens (by design it is the worst next-token predictor mid-network).
Only single-token surface forms are scored, so the scored count depends on the tokenizer (Qwen3.5 248k vocab vs Qwen3 151k):
compare models by trend, not cell by cell. Poetry and association are near 0 for every small model.

## Results so far
Qwen3.5-0.8B penult lens (job j20261103-150944-athena6-k5tz): pass@10 J/logit typo 0.594/0.354, multilingual 0.336/0.216,
order-ops 0.294/0.156, multihop 0.25/0.11, poetry 0.01/0.031, association 0/0.

## History
- 0.1.0 (2026-11-03): initial library version.
