# logit_lens

Tier: candidate (lead review pending until its selftest passes on athena4 and athena5)
Added: v0.1.0, initial toolkit, 2026-11-03, author: lead (claude-opus-5-5)

## Question it answers
At which depth does a token become readable from the residual stream?

## Inputs
model, texts or chats, optional targets (one per text, scored at the last position), topk, layers. Full argument list: the docstring at the top of `logit_lens.py`.

## Known-answer test (selftest)
The lens at the last layer equals the model's own next-token log-probs (max abs < 1e-3, fp32), on GPT-2 and Qwen3.5-0.8B.

## Limits
Plain logit lens (no tuned lens); early layers of large models decode poorly by construction.

## History
- 0.1.0 (2026-11-03): initial version.
