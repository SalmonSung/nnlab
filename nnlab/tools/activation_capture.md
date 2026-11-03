# activation_capture

Tier: candidate (lead review pending until its selftest passes on athena4 and athena5)
Added: v0.1.0, initial toolkit, 2026-11-03, author: lead (claude-opus-5-5)

## Question it answers
What does the model write into its residual stream, MLPs or token mixers at each layer for these texts?

## Inputs
model, texts or chats, sites (resid / mlp_out / mixer_out / mlp_act), layers, pool (last / mean / all). Full argument list: the docstring at the top of `activation_capture.py`.

## Known-answer test (selftest)
Hooked block outputs equal HF hidden_states for every non-final layer (max abs < 1e-4, fp32); results do not change with batch padding (max rel < 1e-3). Run on GPT-2, plus Qwen3.5-0.8B where present.

## Limits
Right padding only. For pool='all', at most 64 items. Qwen3.5 linear-attention layers report their mixer output like any other layer.

## History
- 0.1.0 (2026-11-03): initial version.
