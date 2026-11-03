# 20261103-harness-test-s7-failure-recording

Question: Harness test: does nnlab correctly record a job that fails on purpose (worker log shows traceback), and what does case autocheck write as a verdict for a failed job?

Hypothesis: Harness test only; no science claim.

## Log

- [2026-11-03T14:24] S7: athena4 busy (0/8 free, retry_after_s=3593) due to another job j20261103-142409-athena4-h0yy (not mine, concurrent use by another account/sub-agent on shared host). Submitting to athena5 instead (free, and crash tool needs no real GPU work).
- [2026-11-03T14:24] S7: crash_on_purpose job j20261103-142432-athena5-1naj on athena5 ended state=failed, exit_code=1. worker_0.log shows full traceback ending in RuntimeError('harness-test-s7: deliberate failure...'). Running case autocheck now.
- [2026-11-03T14:24] S7: autocheck verdict: outcome=failure, category='infra', science='na', notes='all 1 analysis jobs failed; results/summary.md missing'. Observation: autocheck classified a deliberate RuntimeError inside the tool's run() as category='infra' rather than 'tool_bug' -- seems to default any failed job to 'infra' rather than inspecting the traceback to distinguish an in-tool exception (tool_bug) from a real infrastructure failure (infra). Writing results/summary.md now so a second autocheck run can be compared.