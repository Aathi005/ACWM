---
name: fastapi-development
description: FastAPI routing, Pydantic schemas, pluggable LLMs, and security
---
# FastAPI Development Rules
- App entry point: `app.backend.main:app` on port 8000.
- Keep business logic outside route handlers; validate all payloads with Pydantic v2 schemas.
- Support pluggable LLM providers (`mock`, `openai`, `google`, `local`), defaulting to `LLM_PROVIDER=mock`.
- Validate file uploads (allowed extensions, size limits, safe filenames) and never leak stack traces or API keys in responses.
