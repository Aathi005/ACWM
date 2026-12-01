---
name: testing-quality
description: Pytest conventions, mock LLM testing, and verification discipline
---
# Testing & Quality Rules
- Run tests via `python run.py test` (`pytest tests/ -v --tb=short`) with `LLM_PROVIDER=mock`.
- Test chunking sizes/overlap, query-dependent budget scaling, weight validation (`alpha+beta+gamma=1`), MMR redundancy penalty, conditional compression trigger/skip, and FastAPI error handling.
- Never claim a test passed without actually running it and showing observed output.
