# Engineering Log — Day 8: FastAPI REST Backend & Pydantic Service Contracts

## 1. Objective
Expose all data ingestion, demand forecasting, inventory intelligence, budget replenishment, and Human-in-the-Loop (HITL) purchase order workflows through a strictly typed FastAPI REST interface.

## 2. Key Architectural Decisions
- **Decoupled Schema Contracts (`api/schemas.py`):** Separated Pydantic v2 request/response DTOs (`ReplenishmentRequest`, `PODraftCreateRequest`, `POReviewRequest`, `PODraftResponse`) from SQLAlchemy ORM models to enforce boundary validation (`gt=0`, `Literal["APPROVED", "REJECTED"]`) and prevent schema leakage.
- **Thin Controller Pattern (`api/main.py`):** Kept FastAPI route handlers free of raw SQL and business calculations; routes inject `InventoryRepository` via `Depends(get_repo)`, delegate to domain modules, and map `ValueError` exceptions cleanly to HTTP `400` responses.
- **HITL State Enforcement via REST:** Exposed `POST /procurement/po-drafts` (creates `DRAFT` records only) and `POST /procurement/po-drafts/{po_id}/review` (transitions state to `APPROVED` or `REJECTED` and appends `InventoryMovement` audit entries upon approval).

## 3. API Endpoint Surface
- `GET /health` — Service liveness check
- `POST /data/seed` & `POST /data/upload/{entity_type}` — Synthetic seeding and validated CSV/Excel ingestion
- `POST /forecast/train` & `GET /forecast/predict` — LightGBM evaluation and recursive multi-step forecasting
- `GET /inventory/status` & `GET /inventory/slow-movers` — Lead-time stockout risk and slow-mover capital alerts
- `POST /procurement/recommendations` & `POST /procurement/backtest` — Budget-constrained replenishment and counterfactual backtesting
- `POST /procurement/po-drafts`, `GET /procurement/po-drafts`, `POST /procurement/po-drafts/{po_id}/review` — PO draft lifecycle

## 4. Verification & Quality Checks
- Verified OpenAPI schema generation and live endpoint responses via `uvicorn api.main:app` at `/docs`.
- Formatted and linted codebase cleanly with `ruff format .` and `ruff check . --fix`.