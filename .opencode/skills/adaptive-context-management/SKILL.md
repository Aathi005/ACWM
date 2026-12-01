---
name: adaptive-context-management
description: Exact ACWM formulas for budgeting, hybrid scoring, MMR, and conditional compression
---
# Adaptive Context Management Rules
- Query types: `factual`, `comparative`, `multi-hop`, `summarization`, `multi-section`.
- Budget: `B(q) = B_min + f(q)`, bounded by `BUDGET_MIN_TOKENS=256` and `BUDGET_MAX_TOKENS=2048`. Multi-section/comparative queries get larger budgets than narrow factual queries.
- Hybrid relevance: `S(p,q) = alpha*Sim_sem(p,q) + beta*Lex(p,q) + gamma*Info(p,q)` with `alpha + beta + gamma = 1` (defaults: `ALPHA=0.5`, `BETA=0.3`, `GAMMA=0.2`). Validate weights sum to 1.
- Diversity (MMR): `M(p) = S(p,q) - lambda * max_{p' in C} Sim(p, p')` (`MMR_LAMBDA=0.5`, lambda in [0, 1]).
- Conditional compression: Run query-guided sentence-level extractive compression ONLY when selected context tokens exceed `B(q)`. Never compress when already within budget.
