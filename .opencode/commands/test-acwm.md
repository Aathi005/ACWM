description: Run ACWM test suite and verify entry points with mock LLM
1. Ensure `LLM_PROVIDER=mock` is active for tests.
2. Run `python run.py test` (pytest on `tests/`).
3. Verify FastAPI app import (`app.backend.main:app`) and Streamlit entry point (`app/frontend/dashboard.py`).
4. Report exact pass/fail counts, file names, and tracebacks.
5. Do not edit unrelated files or claim tests passed without running them.
