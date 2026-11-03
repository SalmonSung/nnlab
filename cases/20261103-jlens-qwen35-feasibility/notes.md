# 20261103-jlens-qwen35-feasibility

Question: Can the production Qwen3 J-lens recipe (anthropics/jacobian-lens, fp32, penultimate target, 128-token WikiText passages) be fitted on Qwen3.5-0.8B, and at what cost?

Hypothesis: jlens.from_hf auto-detects the Qwen3.5 layout; backward passes through Gated DeltaNet layers give non-zero Jacobians

## Log
