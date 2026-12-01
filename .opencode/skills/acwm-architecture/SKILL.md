---
name: acwm-architecture
description: Overall ACWM 8-stage architecture, boundaries, and entry points
---
# ACWM Architecture
- Pipeline: Query Analysis -> Budget Estimation -> Candidate Retrieval (k=20) -> Hybrid Ranking -> MMR Diversity Selection -> Budget Check -> Conditional Extractive Compression -> Document-Order Assembly & Generation.
- Keep ACWM model-agnostic and decoupled from embedding, vector store, and LLM providers.
- Preserve entry points: `app.backend.main:app` (port 8000), `app/frontend/dashboard.py` (port 8501), `python run.py test`.
- Centralize config via `.env.example` and Pydantic settings; avoid magic numbers.
