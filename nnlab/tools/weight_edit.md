# weight_edit

Tier: candidate (lead review pending until its selftest passes on athena4 and athena5)
Added: v0.1.0, initial toolkit, 2026-11-03, author: lead (claude-opus-5-5)

## Question it answers
What happens to behaviour if we change specific weights directly (no training)?

## Inputs
model, edits (project_out / scale / zero / add / set on named parameters, matrices seen as [out, in]), protect, base_edit_dir. Full argument list: the docstring at the top of `weight_edit.py`.

## Known-answer test (selftest)
Output-side projection removes the component along u exactly (alpha 1) and halves it (alpha 0.5); column-limited edits leave other columns bit-identical; on GPT-2 (Conv1D) only the edited tensor changes after save/load and the reloaded tensor matches the manifest hash.

## Limits
Saves a full model copy per edit (1.7 GB for Qwen3.5-0.8B) under the job dir on NFS.

## History
- 0.1.0 (2026-11-03): initial version.
