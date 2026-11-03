# generate_batch

Tier: candidate (lead review pending until its selftest passes on athena4 and athena5)
Added: v0.1.0, initial toolkit, 2026-11-03, author: lead (claude-opus-5-5)

## Question it answers
How does the model (or an edited copy) behave when it generates: accuracy, length, how often it hits the token limit?

## Inputs
model, edit_dir, items (prompt or raw text, optional answer), n samples, sampling settings, presence_penalty, backend hf or vllm, extract boxed, grade. Full argument list: the docstring at the top of `generate_batch.py`.

## Known-answer test (selftest)
hf: greedy batched generation with left padding equals one-at-a-time greedy (GPT-2, at least 3 of 4 prompts); the presence-penalty processor lowers exactly the generated tokens; the boxed-answer extractor handles nesting. vllm: prompt log-probs agree with transformers within 0.05 nats on Qwen3.5-0.8B.

## Limits
Grading is exact match after light normalisation, not a full math-equivalence checker. Sampled runs replay exactly only on the same backend, GPU type and batch layout; replay them statistically.

## History
- 0.1.0 (2026-11-03): initial version.
