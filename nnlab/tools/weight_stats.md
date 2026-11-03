# weight_stats

Tier: candidate (lead review pending until its selftest passes on athena4 and athena5)
Added: v0.1.0, initial toolkit, 2026-11-03, author: lead (claude-opus-5-5)

## Question it answers
What structure can be read from the weights alone (norms, spectra, alignment with a direction)?

## Inputs
model, edit_dir, params (patterns), topk, directions. Full argument list: the docstring at the top of `weight_stats.py`.

## Known-answer test (selftest)
On a planted 512 x 256 matrix 10 u v^T + noise: top singular value ~ 10, effective rank < 1.1, > 99% of the energy along u and v.

## Limits
Full SVD per matrix; skip the embedding / unembedding (large vocab) unless asked.

## History
- 0.1.0 (2026-11-03): initial version.
