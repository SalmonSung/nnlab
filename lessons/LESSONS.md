# nnlab lessons

Status: candidate = recorded; adopted:<prompt version> = written into that system prompt.

## analysis

- L013 [candidate] Qwen3.5-0.8B: only layers 3, 7, 11, 15, 19, 23 are softmax attention (self_attn); the other 18 are Gated DeltaNet (linear_attn) with no attention matrix. Attention-pattern tools return NaN there; use mixer outputs or patching instead. (source: nnlab load probe 2026-11-03; cases 20261103-smoke-harness-0-6b; from model: claude-opus-5-5)
- L014 [candidate] Qwen3 0.6B and 1.7B are code smoke tests only: their numbers are not reported and do not decide anything. Decisions rest on 4B and 8B (Base and post). (source: user rule 2026-10-31; from model: n/a)
- L015 [candidate] A refuted hypothesis measured with valid tools is a SUCCESS case (science=refuted). Report negative results plainly; do not keep searching for a configuration that makes the hypothesis hold. (source: user rule 2026-11-03; from model: n/a)
- L016 [candidate] A component that is more active on correct answers is not causal evidence (correct answers come from easier, shorter items). Change it and show the predicted change in behaviour, with several strengths (dose-response), on items not used to find it. (source: harness design 2026-11-03 (general methodology); from model: n/a)

## environment

- L017 [candidate] On Blackwell nodes (athena5/athena6, sm_120) Triton's bundled ptxas-blackwell (CUDA 13.1) is newer than driver 575 (CUDA 12.9): kernels segfault in cuModuleLoadData and vLLM dies with only 'Engine core initialization failed'. The worker now points Triton at /usr/local/cuda-12.9/bin/ptxas; if a new venv or tool segfaults at kernel load, check this first. (source: lead: vLLM edited-model check on athena5; from model: n/a)

## infra

- L001 [candidate] Start every GPU worker with OMP_NUM_THREADS=4 and MKL_NUM_THREADS=4; eight workers with default thread counts stall start-up for minutes (load average 500+). nnlab's launcher sets this; set it yourself in any raw script. (source: athena5 host notes 2026-10-18; from model: n/a)
- L002 [candidate] Fill the host: data-parallel work goes out as parallel='shard' with gpus='all' (one worker per free GPU, items split), not one GPU at a time. (source: user rule 2026-10-24; from model: n/a)
- L003 [candidate] Large outputs (dumps, activations of many items) go to the NFS home, never to /tmp: the athena5 root disk filled to 100% on 2026-10-31. Job dirs under ~/nnlab_runs are already on NFS. (source: athena5 host notes 2026-10-31; from model: n/a)
- L004 [candidate] Never cat or print large files through call_command: stdout is cut at about 64 KB without an error. Read results with nn.read(job, path), which moves base64 slices. (source: athena5 host notes 2026-10-19; from model: n/a)
- L005 [candidate] call_command times out after 60 s. Long work goes through nn.submit (background launcher); never sleep or wait inside a shell command. (source: athena5 host notes 2026-10-19; from model: n/a)
- L006 [candidate] The GPU driver on athena4 and athena5 is 575.57 (CUDA 12.9). Wheels built for CUDA 13 (torch +cu130, the default PyPI vLLM 0.33) cannot initialise CUDA; use cu128/cu129 builds. nnlab's vLLM interpreter is ~/venvs/vllm-cu129. (source: nnlab build 2026-11-03; cases 20261103-smoke-harness-0-6b; from model: claude-opus-5-5)
- L007 [candidate] Other accounts use the same machines (on 2026-11-03 another user's process held athena5 GPU 0). Never assume 8 free cards: read the 'gpus' field of the submit reply and size shards from it. (source: nnlab smoke case 2026-11-03; cases 20261103-smoke-harness-0-6b; from model: claude-opus-5-5)

## method

- L019 [candidate] When comparing an edited model with the original, use a no-op edit saved in the same dtype (factor 1.0) as the baseline, so bf16 save/round-trip noise is not read as an edit effect. (source: Harness test (s-r9) S4; from model: n/a)

## reproducibility

- L008 [candidate] Seeded random numbers differ between RTX 4090 (athena4) and RTX PRO 6000 (athena5): anything rebuilt from seeded randomness must run on the same GPU type. nnlab replays pin the original host for this reason. (source: project memory 2026-10-26 (random dictionary broke the 1.7B R control); from model: n/a)
- L009 [candidate] Sampled generations replay exactly only with the same backend, GPU type, shard count and batch layout (the smoke replay reproduced HF sampling bit for bit under these conditions). Compare vLLM sampled runs statistically. (source: nnlab smoke case 2026-11-03; cases 20261103-smoke-harness-0-6b; from model: claude-opus-5-5)

## tool-writing

- L010 [candidate] A selftest must return a real Python bool in 'pass'. numpy booleans are written to JSON as the string 'True'/'False', and a string 'False' is truthy. (source: nnlab build 2026-11-03 (induction_heads selftest); cases 20261103-smoke-harness-0-6b; from model: claude-opus-5-5)
- L011 [candidate] Derive known-answer thresholds from the planted signal before running: compute the noise energy against the signal energy. A planted rank-1 test failed because noise 0.01 over 512x256 entries carries 13% of the energy, not because the tool was wrong. (source: nnlab build 2026-11-03 (weight_stats selftest); cases 20261103-smoke-harness-0-6b; from model: claude-opus-5-5)
- L012 [candidate] HF hidden_states[-1] is already final-normed for Qwen, Llama and GPT-2. Decode hooked block outputs (pre-norm) and apply the final norm exactly once; the logit_lens selftest checks the last layer against the model's own log-probs. (source: nnlab initial toolkit 2026-11-03; cases 20261103-smoke-harness-0-6b; from model: claude-opus-5-5)

## tool:induction_heads

- L018 [candidate] induction_heads scores the QK attention pattern only; an OV edit of the same head leaves its own score unchanged, so read the effect downstream (later-layer scores or logits). (source: Harness test (s-r9) S4; from model: n/a)
