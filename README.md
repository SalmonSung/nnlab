# nnlab

Tool library, GPU job scheduler, case ledger and telemetry for neural-network analysis sub-agents.
Master copy: `~/nnlab` on the shared NFS home (athena4 and athena5 see the same files).

- Submit work: `nnlab submit` (through the repl client `nnlab/client.py`). Default host athena4, athena5 on request.
  Replies: launched | busy (retry_after_s) | rejected (why). No automatic move between hosts, no queue.
- Library: `LIBRARY.md` (generated), `CHANGELOG.md` (one section per release), `releases/`.
  Tiers: validated / candidate / exploratory (per case, `cases/<case>/tools/`).
- Cases: `cases/<case>/` with tiered verdicts (auto -> review -> user) and replays.
- Telemetry: `telemetry/events/<month>/*.jsonl`; `nnlab stats [--by model|host]` -> `reports/`.
- Lessons and prompts: `lessons/`, `prompts/`.
