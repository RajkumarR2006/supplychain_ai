# SareeSense AI — Intelligent Inventory & Procurement Decision Support

A full-stack, deployable inventory intelligence and procurement decision-support application built for small saree retailers and women-led saree collectives.

## Key Capabilities
- **Relational Data Layer (PostgreSQL + SQLAlchemy):** Idempotent CSV/Excel ingestion, Pydantic row validation, append-only inventory movement ledgers, and full AI agent audit trails.
- **Leak-Free Demand Forecasting (LightGBM + SHAP):** Chronologically validated multi-step forecasting benchmarked against a Seasonal Naive baseline (**30.89% WAPE reduction** on simulated retail demand) with per-SKU SHAP feature attributions.
- **Deterministic Replenishment Engine:** Computes lead-time stockout risks, slow-mover working-capital flags, Safety Stock ($z \cdot \sigma \cdot \sqrt{L}$), Reorder Points (ROP), MOQ adjustments, and urgency-ranked budget allocation.
- **Counterfactual Policy Backtesting:** Simulates Reactive, Static ROP, and Forecast-Informed policies under identical budget and lead-time constraints.
- **Grounded Agentic Assistant (Gemini Tool Calling + HITL):** Uses native function calling over deterministic business tools—never inventing numbers—and enforces explicit human approval (`DRAFT -> APPROVED | REJECTED`) on all Purchase Orders.

## Architecture
`PostgreSQL (SQLAlchemy)` $\rightarrow$ `LightGBM + SHAP Forecaster` $\rightarrow$ `Deterministic Replenishment Engine` $\rightarrow$ `FastAPI REST API` $\rightarrow$ `Tool-Calling AI Assistant & 4-Page Streamlit UI`

## Quickstart (Local)
```bash
# 1. Start PostgreSQL
docker compose up -d db

# 2. Install dependencies
pip install -e ".[dev]"

# 3. Run FastAPI backend
uvicorn api.main:app --reload --port 8000

# 4. Run Streamlit frontend (in a second terminal)
streamlit run app/streamlit_app.py