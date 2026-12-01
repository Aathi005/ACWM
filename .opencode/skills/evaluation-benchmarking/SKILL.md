---
name: evaluation-benchmarking
description: Baselines, metrics, QASPER setup, and scientific integrity rules
---
# Evaluation & Benchmarking Rules
- Baselines to compare: Fixed Top-k RAG, Full-Context Input, Re-ranked Retrieval, Fixed-Context Compression, and ACWM.
- Metrics: Answer Relevance, Faithfulness, Evidence Coverage, Recall@5, Context Tokens, Latency (ms), and `Token Reduction (%) = ((T_base - T_ACWM) / T_base) * 100`.
- Build and test evaluation pipelines on small local fixtures first; ask user before downloading full QASPER data.
- Scientific integrity: NEVER hardcode paper numbers (e.g., 84.6%, 43.6%, 1038 tokens) as measured outputs. Save raw reproducible experiment JSON/CSV outputs under `experiments/results/`.
