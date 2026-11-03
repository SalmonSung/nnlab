# 20261103-harness-test-s4-weight-edit-dose-respons

Question: Harness test: does weight_edit + induction_heads correctly show a dose-response when scaling GPT-2 head 5.5's output projection columns by 1.0/0.5/0.0, vs a control edit on a random non-induction head?

Hypothesis: Harness test only; no science claim about GPT-2 induction heads.

## Log

- [2026-11-03T14:16] S4: baseline (unedited) induction_heads on gpt2, single GPU, 64 seqs/50 len, seed 0 -> job j20261103-141623-athena4-4n2i
- [2026-11-03T14:17] S4: weight_edit h55_f1.0 job=j20261103-141713-athena4-mdx3 -> induction_heads job=j20261103-141753-athena4-ih6f
- [2026-11-03T14:17] S4: weight_edit h55_f0.5 job=j20261103-141714-athena4-stp0 -> induction_heads job=j20261103-141754-athena4-ogun
- [2026-11-03T14:17] S4: weight_edit h55_f0.0 job=j20261103-141714-athena4-r86i -> induction_heads job=j20261103-141754-athena4-ze8t
- [2026-11-03T14:17] S4: weight_edit ctrl_h54_f0.0 job=j20261103-141715-athena4-587e -> induction_heads job=j20261103-141755-athena4-4m3b
- [2026-11-03T14:20] S4: baseline induction_heads gpt2 -> head(5,5) score=0.9382 (top head). Control head chosen: (5,4) baseline score=3.5e-7 (near-zero). 4 weight_edit jobs (scale cols 320:384 by 1.0/0.5/0.0 on head5.5; control: scale cols 256:320 by 0.0 on head5.4), then induction_heads on each edit_dir. manifest.json confirms edits applied (sha256 changes for f!=1.0, changed_entries=49152 for full-column zero, unchanged for f=1.0).
- [2026-11-03T14:20] S4 KEY FINDING: head(5,5)'s OWN induction score is bit-identical (0.9392746090888977) across f=1.0/0.5/0.0 AND the control -- NO within-head dose response, because induction_heads measures the QK attention PATTERN (softmax over o.attentions), which is architecturally independent of c_proj (the OV output projection we edited). The edit changes what head5.5 WRITES to the residual, not where it ATTENDS. Comparing edited models against the f=1.0 (same-dtype) baseline isolates a real downstream dose-response in LAYERS 6-11's attention patterns: max abs diff grows from 0 (layers 0-5, exactly invariant) to 0.039 (f=0.5) to ~0.05-0.07 (f=0.0) in layers 6-11, while the control edit (ablating a near-zero-induction head) only perturbs downstream layers by <=0.01. This is not a harness bug; it is a mismatch between the causal lever (OV edit) and the specific readout (QK-pattern score at the SAME layer/head) that the task scenario did not flag -- worth recording as a methodology/documentation gap.