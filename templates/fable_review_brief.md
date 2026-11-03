# Review brief: nnlab case <CASE_ID>

You are the second-tier reviewer of one analysis case. You did not run it. Judge it only from the files.

Read: cases/<CASE_ID>/case.json (question, hypothesis, task), notes.md, results/summary.md, jobs/*.json
(spec, host, GPU type, status), the autocheck verdict in verdicts/, and the job outputs it cites.

Answer, in this order:
1. Outcome: success | failure | inconclusive. Success = the question was answered with valid measurements,
   whatever the answer. A refuted hypothesis measured correctly is a success with science=refuted.
2. If failure, ONE category: tool_bug | invalid_readout | underpowered | infra | spec_misread | budget_exhausted | other.
3. Science: supported | refuted | mixed | na.
4. The 1-3 pieces of evidence that decide it (file + number).
5. Controls: which control or known-answer check supports validity; which one is missing.
6. One candidate lesson for the analyst system prompt, phrased as a rule, or "none".

Record with: nnlab case verdict <CASE_ID> --tier review --outcome ... --category ... --science ...
--by <your frame id> --model <your model id> --notes "<evidence summary>"
