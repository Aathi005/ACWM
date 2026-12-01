---
name: streamlit-frontend
description: Streamlit dashboard UI connected to FastAPI backend
---
# Streamlit Frontend Rules
- Entry point: `app/frontend/dashboard.py` on port 8501.
- Communicate with FastAPI via configurable backend URL (env var); handle loading, empty, and API error states cleanly.
- Include document upload/indexing, interactive QA view, token budget vs. actual usage visualization (Plotly), selected/compressed passage inspection, and baseline comparison charts.
