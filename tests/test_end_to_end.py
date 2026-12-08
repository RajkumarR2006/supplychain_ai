from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app, get_repo
from database.connection import Base
from database.repository import InventoryRepository

# Isolated in-memory SQLite engine for fast, deterministic CI testing
TEST_ENGINE = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=TEST_ENGINE)


def override_get_repo():
    Base.metadata.create_all(bind=TEST_ENGINE)
    db = TestingSessionLocal()
    try:
        yield InventoryRepository(db)
    finally:
        db.close()


app.dependency_overrides[get_repo] = override_get_repo
client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_full_supply_chain_pipeline():
    # 1. Seed synthetic saree business data (90 days for fast test execution)
    seed_resp = client.post("/data/seed", params={"seed": 42, "history_days": 90})
    assert seed_resp.status_code == 200
    assert seed_resp.json()["products_loaded"] == 12

    # 2. Train & evaluate LightGBM forecaster
    train_resp = client.post("/forecast/train", params={"test_days": 14})
    assert train_resp.status_code == 200
    assert "lightgbm_metrics" in train_resp.json()

    # 3. Verify inventory risk & slow movers
    risk_resp = client.get("/inventory/status")
    assert risk_resp.status_code == 200
    assert len(risk_resp.json()) == 12

    slow_resp = client.get("/inventory/slow-movers")
    assert slow_resp.status_code == 200

    # 4. Generate budget-constrained replenishment plan
    rec_resp = client.post(
        "/procurement/recommendations",
        json={"budget": 80000.0, "service_level_z": 1.65, "review_period_days": 7},
    )
    assert rec_resp.status_code == 200
    plan = rec_resp.json()
    assert plan["total_allocated_cost"] <= 80000.0

    # 5. Test HITL Purchase Order Draft -> Approval lifecycle
    po_resp = client.post(
        "/procurement/po-drafts",
        json={
            "supplier_id": "SUP-001",
            "items": [
                {
                    "product_id": "SKU-101",
                    "product_name": "Kanjivaram Bridal Zari Silk",
                    "order_qty": 5,
                    "unit_cost": 6500.0,
                    "line_total": 32500.0,
                }
            ],
            "rationale": "Automated test replenishment draft",
        },
    )
    assert po_resp.status_code == 200
    po_data = po_resp.json()
    assert po_data["status"] == "DRAFT"

    review_resp = client.post(
        f"/procurement/po-drafts/{po_data['po_id']}/review",
        json={"decision": "APPROVED", "reviewer": "TEST_OWNER"},
    )
    assert review_resp.status_code == 200
    assert review_resp.json()["status"] == "APPROVED"

    # Attempting to re-approve an already approved PO must fail cleanly
    dup_resp = client.post(
        f"/procurement/po-drafts/{po_data['po_id']}/review",
        json={"decision": "APPROVED", "reviewer": "TEST_OWNER"},
    )
    assert dup_resp.status_code == 400
