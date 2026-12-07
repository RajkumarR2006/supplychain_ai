from contextlib import asynccontextmanager
from io import BytesIO
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from agent.assistant import run_business_assistant
from api.schemas import (
    AssistantChatRequest,
    AssistantChatResponse,
    HealthResponse,
    PODraftCreateRequest,
    PODraftResponse,
    POReviewRequest,
    ReplenishmentRequest,
)
from config import settings
from data.csv_loader import ingest_products_file, ingest_sales_file, ingest_suppliers_file
from data.simulator import seed_database
from database.connection import get_db, init_db
from database.repository import InventoryRepository
from forecasting.predict import generate_demand_forecasts
from forecasting.train import train_and_evaluate_forecaster
from inventory.backtest import run_policy_backtest
from inventory.replenishment import generate_replenishment_plan
from inventory.slow_movers import identify_slow_movers
from inventory.stock_risk import assess_stock_risk


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="REST API for SareeSense AI Inventory & Procurement Decision Support",
    lifespan=lifespan,
)


def get_repo(db: Session = Depends(get_db)) -> InventoryRepository:
    return InventoryRepository(db)


# -----------------------------------------------------------------------------
# System & Data Ingestion Endpoints
# -----------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.environment,
    )


@app.post("/data/seed", tags=["Data Ingestion"])
def seed_sample_business(
    seed: int = Query(default=42, ge=1),
    history_days: int = Query(default=365, ge=60, le=1095),
    repo: InventoryRepository = Depends(get_repo),
) -> dict:
    """Populate PostgreSQL with reproducible synthetic saree business records."""
    return seed_database(repo, seed=seed, history_days=history_days)


@app.post("/data/upload/{entity_type}", tags=["Data Ingestion"])
async def upload_business_csv(
    entity_type: Literal["suppliers", "products", "sales"],
    file: UploadFile = File(...),
    repo: InventoryRepository = Depends(get_repo),
) -> dict:
    """Upload and validate CSV/Excel files for suppliers, products, or sales."""
    content = await file.read()
    buffer = BytesIO(content)
    try:
        if entity_type == "suppliers":
            count = ingest_suppliers_file(repo, buffer, filename=file.filename)
        elif entity_type == "products":
            count = ingest_products_file(repo, buffer, filename=file.filename)
        else:
            count = ingest_sales_file(repo, buffer, filename=file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"entity": entity_type, "records_upserted": count, "filename": file.filename}


# -----------------------------------------------------------------------------
# Demand Forecasting Endpoints
# -----------------------------------------------------------------------------
@app.post("/forecast/train", tags=["Forecasting"])
def trigger_model_training(
    test_days: int = Query(default=28, ge=7, le=90),
    repo: InventoryRepository = Depends(get_repo),
) -> dict:
    """Train LightGBM demand forecaster and benchmark against Seasonal Naive."""
    try:
        return train_and_evaluate_forecaster(repo, test_days=test_days)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/forecast/predict", tags=["Forecasting"])
def get_demand_forecasts(
    horizon_days: int = Query(default=14, ge=1, le=30),
    product_id: str | None = Query(default=None),
    repo: InventoryRepository = Depends(get_repo),
) -> list[dict]:
    """Retrieve recursive multi-step demand forecasts and SHAP drivers."""
    return generate_demand_forecasts(repo, horizon_days=horizon_days, product_id=product_id)


# -----------------------------------------------------------------------------
# Inventory Intelligence & Replenishment Endpoints
# -----------------------------------------------------------------------------
@app.get("/inventory/status", tags=["Inventory Intelligence"])
def get_inventory_risk_status(repo: InventoryRepository = Depends(get_repo)) -> list[dict]:
    """Return current stock levels, days of cover, and lead-time stockout risk."""
    return assess_stock_risk(repo)


@app.get("/inventory/slow-movers", tags=["Inventory Intelligence"])
def get_slow_moving_items(
    lookback_days: int = Query(default=30, ge=7, le=180),
    repo: InventoryRepository = Depends(get_repo),
) -> list[dict]:
    """Return slow-moving SKUs tying up working capital."""
    return identify_slow_movers(repo, lookback_days=lookback_days)


@app.post("/procurement/recommendations", tags=["Procurement"])
def compute_replenishment_plan(
    payload: ReplenishmentRequest,
    repo: InventoryRepository = Depends(get_repo),
) -> dict:
    """Generate urgency-ranked, budget-constrained replenishment recommendations."""
    return generate_replenishment_plan(
        repo,
        budget=payload.budget,
        service_level_z=payload.service_level_z,
        review_period_days=payload.review_period_days,
    )


@app.post("/procurement/backtest", tags=["Procurement"])
def execute_policy_backtest(
    eval_days: int = Query(default=60, ge=14, le=180),
    cycle_budget_inr: float = Query(default=45000.0, gt=0),
    repo: InventoryRepository = Depends(get_repo),
) -> dict:
    """Run counterfactual backtest comparing Reactive, Static ROP, and Forecast-Informed policies."""
    try:
        return run_policy_backtest(repo, eval_days=eval_days, cycle_budget_inr=cycle_budget_inr)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# -----------------------------------------------------------------------------
# Human-in-the-Loop (HITL) Purchase Order Endpoints
# -----------------------------------------------------------------------------
@app.post("/procurement/po-drafts", response_model=PODraftResponse, tags=["Purchase Orders"])
def create_purchase_order_draft(
    payload: PODraftCreateRequest,
    repo: InventoryRepository = Depends(get_repo),
) -> PODraftResponse:
    """Create a Purchase Order in DRAFT status awaiting explicit human approval."""
    items_dicts = [item.model_dump() for item in payload.items]
    total_cost = round(sum(item["line_total"] for item in items_dicts), 2)
    po_id = f"PO-{uuid4().hex[:8].upper()}"

    draft = repo.create_po_draft(
        po_id=po_id,
        supplier_id=payload.supplier_id,
        total_estimated_cost=total_cost,
        items_json=items_dicts,
        rationale=payload.rationale,
        created_by=payload.created_by,
    )
    return PODraftResponse.model_validate(draft)


@app.get("/procurement/po-drafts", response_model=list[PODraftResponse], tags=["Purchase Orders"])
def list_purchase_order_drafts(
    status: Literal["DRAFT", "APPROVED", "REJECTED"] | None = Query(default=None),
    repo: InventoryRepository = Depends(get_repo),
) -> list[PODraftResponse]:
    """List Purchase Orders filtered by lifecycle status."""
    drafts = repo.get_po_drafts(status=status)
    return [PODraftResponse.model_validate(d) for d in drafts]


@app.post(
    "/procurement/po-drafts/{po_id}/review",
    response_model=PODraftResponse,
    tags=["Purchase Orders"],
)
def review_purchase_order_draft(
    po_id: str,
    payload: POReviewRequest,
    repo: InventoryRepository = Depends(get_repo),
) -> PODraftResponse:
    """Approve or reject a pending PO draft; logs InventoryMovement on approval."""
    try:
        reviewed = repo.review_po_draft(
            po_id=po_id, decision=payload.decision, reviewer=payload.reviewer
        )
        return PODraftResponse.model_validate(reviewed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# -----------------------------------------------------------------------------
# AI Business Assistant Endpoint
# -----------------------------------------------------------------------------
@app.post("/assistant/chat", response_model=AssistantChatResponse, tags=["AI Business Assistant"])
def chat_with_business_assistant(
    payload: AssistantChatRequest,
    repo: InventoryRepository = Depends(get_repo),
) -> AssistantChatResponse:
    """Query the deterministic tool-calling AI assistant for explanations and PO drafts."""
    result = run_business_assistant(
        repo=repo,
        user_query=payload.query,
        session_id=payload.session_id,
    )
    return AssistantChatResponse(**result)
