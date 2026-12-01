## 10. Locked ACWM technical contract (from IEEE paper & existing codebase)

### Core 8-stage pipeline
1. **Query Analysis:** Classify each query into one of five types: `factual`, `comparative`, `multi-hop`, `summarization`, or `multi-section`.
2. **Adaptive Context Budget:** Compute $B(q) = B_{\min} + f(q)$, bounded by `BUDGET_MIN_TOKENS` (256) and `BUDGET_MAX_TOKENS` (2048).
3. **Over-Provisioned Retrieval:** Retrieve candidate pool $P$ of size `CANDIDATE_POOL_SIZE` (default 20, with $k \gg B(q)$).
4. **Hybrid Relevance Ranking:**
   $S(p, q) = \alpha \cdot \text{Sim}_{\text{sem}}(p, q) + \beta \cdot \text{Lex}(p, q) + \gamma \cdot \text{Info}(p, q)$
   with $\alpha + \beta + \gamma = 1$ (defaults: `ALPHA=0.5`, `BETA=0.3`, `GAMMA=0.2`).
5. **Diversity-Aware Selection (MMR):**
   $M(p) = S(p, q) - \lambda \max_{p' \in C} \text{Sim}(p, p')$
   with $\lambda \in [0, 1]$ (default: `MMR_LAMBDA=0.5`).
6. **Budget Check:** Iteratively add passages to $C$ until reaching $B(q)$.
7. **Conditional Extractive Compression:** Run query-guided sentence-level extractive compression **only** when selected context exceeds $B(q)$. Never compress if context already fits within $B(q)$.
8. **Context Assembly & Generation:** Reorder retained passages back into original document order, assemble prompt with query, and pass to the pluggable LLM provider.

### Existing entry points and stack constraints (preserve these)
- **Backend entry point:** `app.backend.main:app` (FastAPI + Uvicorn on port 8000)
- **Frontend entry point:** `app/frontend/dashboard.py` (Streamlit + Plotly on port 8501)
- **Tests:** `tests/` executed via `python run.py test` (`pytest`)
- **Defaults:** `CHUNK_SIZE=512`, `CHUNK_OVERLAP=64`, `EMBEDDING_MODEL=all-MiniLM-L6-v2` (dim 384), `VECTOR_STORE_TYPE=faiss`, `LLM_PROVIDER=mock`
- **Pluggable LLM providers:** `mock`, `openai`, `google`, `local` (use `mock` for all automated tests and local smoke runs)

### Evaluation baselines & metrics
- **Baselines:** Fixed Top-k RAG, Full-Context Input, Re-ranked Retrieval, Fixed-Context Compression, and ACWM.
- **Metrics:** Answer Relevance, Faithfulness, Evidence Coverage, Recall@5, Context Tokens, Latency (ms), and Token Reduction (%):
  $\text{Token Reduction (\%)} = \frac{T_{\text{base}} - T_{\text{ACWM}}}{T_{\text{base}}} \times 100$
- **Benchmark dataset:** QASPER (512-token chunks, 64-token overlap). Never download the full dataset without user approval; build evaluation code to run on small local fixtures first.

### Skills & token-efficiency rules
- Before editing code in any domain, inspect the matching `.opencode/skills/<skill>/SKILL.md` file.
- Work strictly one stage at a time. Delegate at most 1–2 subagents per stage to conserve token quota.
- Keep handoff reports concise (changed paths, interface signatures, exact test results only—no long file dumps).