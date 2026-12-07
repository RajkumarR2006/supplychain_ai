from collections import defaultdict
from uuid import uuid4

from database.repository import InventoryRepository
from forecasting.predict import generate_demand_forecasts
from inventory.replenishment import generate_replenishment_plan
from inventory.slow_movers import identify_slow_movers
from inventory.stock_risk import assess_stock_risk


class SareeSenseToolset:
    """Deterministic business tools exposed to the LLM assistant."""

    def __init__(self, repo: InventoryRepository) -> None:
        self.repo = repo

    def get_inventory_status(self, only_at_risk: bool = False) -> dict:
        """Retrieve current stock levels, lead-time stockout risks, and slow-moving stock alerts.

        Args:
            only_at_risk: If True, filter stock report to CRITICAL and LOW risk SKUs only.
        """
        risk_items = assess_stock_risk(self.repo)
        if only_at_risk:
            risk_items = [r for r in risk_items if r["risk_level"] in {"CRITICAL", "LOW"}]

        slow_movers = identify_slow_movers(self.repo)
        return {
            "total_skus_returned": len(risk_items),
            "inventory_risks": risk_items,
            "slow_moving_alerts": slow_movers,
        }

    def get_demand_forecast(self, horizon_days: int = 14, product_id: str | None = None) -> dict:
        """Retrieve LightGBM demand forecasts and top SHAP feature drivers for saree SKUs.

        Args:
            horizon_days: Number of future days to forecast (between 1 and 30).
            product_id: Optional SKU identifier such as 'SKU-101'. Omit to fetch all SKUs.
        """
        safe_horizon = max(1, min(30, int(horizon_days)))
        forecasts = generate_demand_forecasts(
            self.repo, horizon_days=safe_horizon, product_id=product_id
        )
        # Strip daily array to keep LLM context compact and focused on summary + SHAP drivers
        compact = [
            {
                "product_id": f["product_id"],
                "product_name": f["product_name"],
                "category": f["category"],
                "current_stock": f["current_stock"],
                "horizon_days": f["horizon_days"],
                "total_forecast_qty": f["total_forecast_qty"],
                "avg_daily_forecast": f["avg_daily_forecast"],
                "top_shap_drivers": f["top_shap_drivers"],
            }
            for f in forecasts
        ]
        return {"horizon_days": safe_horizon, "forecasts": compact}

    def get_reorder_recommendations(
        self,
        budget: float = 150000.0,
        create_draft_po: bool = False,
    ) -> dict:
        """Calculate urgency-ranked replenishment quantities within a purchasing budget.

        Args:
            budget: Available working-capital budget in INR for procurement.
            create_draft_po: If True, create supplier Purchase Order drafts in DRAFT status
                for human owner approval. Never auto-approves orders.
        """
        plan = generate_replenishment_plan(self.repo, budget=float(budget))
        created_drafts: list[dict] = []

        if create_draft_po:
            funded_items = [
                item
                for item in plan["recommendations"]
                if item["allocation_status"] in {"FUNDED", "PARTIAL_BUDGET"}
                and item["approved_qty"] > 0
            ]
            by_supplier: dict[str, list[dict]] = defaultdict(list)
            for item in funded_items:
                by_supplier[item["supplier_id"]].append(
                    {
                        "product_id": item["product_id"],
                        "product_name": item["product_name"],
                        "order_qty": item["approved_qty"],
                        "unit_cost": item["unit_cost"],
                        "line_total": item["allocated_cost"],
                    }
                )

            for supplier_id, items in by_supplier.items():
                po_id = f"PO-{uuid4().hex[:8].upper()}"
                total_cost = round(sum(i["line_total"] for i in items), 2)
                draft = self.repo.create_po_draft(
                    po_id=po_id,
                    supplier_id=supplier_id,
                    total_estimated_cost=total_cost,
                    items_json=items,
                    rationale=(
                        f"AI-recommended replenishment within INR {budget:,.2f} budget; "
                        "awaiting explicit human approval."
                    ),
                    created_by="AI_ASSISTANT",
                )
                created_drafts.append(
                    {
                        "po_id": draft.po_id,
                        "supplier_id": draft.supplier_id,
                        "status": draft.status,
                        "total_estimated_cost": draft.total_estimated_cost,
                        "item_count": len(items),
                    }
                )

        plan["draft_purchase_orders_created"] = created_drafts
        return plan

    def as_callable_list(self) -> list:
        """Return bound tool callables for Gemini function declaration."""
        return [
            self.get_inventory_status,
            self.get_demand_forecast,
            self.get_reorder_recommendations,
        ]
