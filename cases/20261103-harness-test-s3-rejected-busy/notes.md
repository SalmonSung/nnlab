# 20261103-harness-test-s3-rejected-busy

Question: Harness test: does the scheduler correctly reject an 8B model on athena4 (24GB cards) and correctly report busy with a sensible retry_after_s when a GPU is occupied?

Hypothesis: Harness test only; no science claim.

## Log

- [2026-11-03T14:12] S3a: logit_lens qwen3-8b-base on athena4 -> rejected (weights not present on athena4). other_hosts shows athena5 has qwen3-8b-base. Resubmitting tiny version (4 prompts, parallel=single) on athena5 per reply guidance.
- [2026-11-03T14:13] S3a: tiny (4 prompt, single GPU) logit_lens qwen3-8b-base on athena5 -> job j20261103-141237-athena5-3kbf done, no merge error (confirms lead's fix at c7cb46d for single-mode merge FileNotFoundError works).
- [2026-11-03T14:14] S3b BUG: submitting activation_capture with 2000 inline texts (shard,all,athena4) failed with 'ProviderError: host.compute.ssh: ssh exec failed: E2BIG: argument list too long, posix_spawn ssh' -- nnlab's cli() passes the whole spec (base64, measured 221348 bytes for this payload) as a single ssh command-line argument with no file/stdin path for large specs. Working around via texts_file (writing texts to NFS home and passing texts_file= instead of inline texts=) to keep S3b progressing.
- [2026-11-03T14:14] S3b: while job j20261103-141413-athena4-n5e6 (2000-text activation_capture via texts_file workaround) occupied all 8 GPUs on athena4, submitted single-GPU logit_lens -> got 'busy', retry_after_s=175, why='0/8 free on athena4, need 1'. No resubmit loop; now waiting for occupying job to measure actual finish time vs retry_after_s estimate.
- [2026-11-03T14:15] S3b: retry_after_s=175 was a large overestimate -- actual occupying job finished in ~38s (predicted remaining time came from est_minutes=3 passed at submission minus elapsed, i.e. a static bound not an adaptive one). After GPUs freed, resubmitted the single-GPU job -> job j20261103-141505-athena4-4kzd, done, no merge error.