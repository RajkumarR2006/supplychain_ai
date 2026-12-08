from datetime import UTC, date, datetime

import pandas as pd
from sqlalchemy import select

# Replace `from sqlalchemy.dialects.postgresql import insert as pg_insert` with:
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, joinedload

from database.models import (
    AgentAuditLog,
    InventoryMovement,
    Product,
    PurchaseOrderDraft,
    SalesRecord,
    Supplier,
)


class InventoryRepository:
    """Data Access Layer isolating all PostgreSQL queries and state mutations."""

    def __init__(self, db: Session) -> None:
        self.db = db

    # -------------------------------------------------------------------------
    # Suppliers & Products (Idempotent Upserts)
    # -------------------------------------------------------------------------

    def _dialect_insert(self, table):
        if self.db.bind and self.db.bind.dialect.name == "sqlite":
            return sqlite_insert(table)
        return pg_insert(table)

    def upsert_suppliers(self, suppliers_data: list[dict]) -> int:
        if not suppliers_data:
            return 0
        stmt = pg_insert(Supplier).values(suppliers_data)
        stmt = stmt.on_conflict_do_update(
            index_elements=["supplier_id"],
            set_={
                "supplier_name": stmt.excluded.supplier_name,
                "lead_time_days": stmt.excluded.lead_time_days,
                "moq": stmt.excluded.moq,
                "contact_info": stmt.excluded.contact_info,
            },
        )
        self.db.execute(stmt)
        self.db.commit()
        return len(suppliers_data)

    def upsert_products(self, products_data: list[dict]) -> int:
        if not products_data:
            return 0
        stmt = pg_insert(Product).values(products_data)
        stmt = stmt.on_conflict_do_update(
            index_elements=["product_id"],
            set_={
                "product_name": stmt.excluded.product_name,
                "category": stmt.excluded.category,
                "current_stock": stmt.excluded.current_stock,
                "unit_cost": stmt.excluded.unit_cost,
                "selling_price": stmt.excluded.selling_price,
                "supplier_id": stmt.excluded.supplier_id,
            },
        )
        self.db.execute(stmt)
        self.db.commit()
        return len(products_data)

    def bulk_upsert_sales(self, sales_data: list[dict]) -> int:
        """Idempotent bulk upsert keyed on (sale_date, product_id)."""
        if not sales_data:
            return 0
        # Batch in chunks of 1000 to avoid Postgres parameter limits
        chunk_size = 1000
        for i in range(0, len(sales_data), chunk_size):
            chunk = sales_data[i : i + chunk_size]
            stmt = pg_insert(SalesRecord).values(chunk)
            stmt = stmt.on_conflict_do_update(
                constraint="uq_sales_date_product",
                set_={
                    "quantity_sold": stmt.excluded.quantity_sold,
                    "selling_price": stmt.excluded.selling_price,
                    "is_festival": stmt.excluded.is_festival,
                },
            )
            self.db.execute(stmt)
        self.db.commit()
        return len(sales_data)

    # -------------------------------------------------------------------------
    # Read Queries (Used by Forecasting, Decision Engine & AI Agent Tools)
    # -------------------------------------------------------------------------
    def get_all_products(self) -> list[Product]:
        stmt = select(Product).options(joinedload(Product.supplier)).order_by(Product.product_id)
        return list(self.db.scalars(stmt).all())

    def get_product_by_id(self, product_id: str) -> Product | None:
        stmt = (
            select(Product)
            .options(joinedload(Product.supplier))
            .where(Product.product_id == product_id)
        )
        return self.db.scalar(stmt)

    def get_sales_dataframe(self, start_date: date | None = None) -> pd.DataFrame:
        """Return historical sales joined with product metadata as a clean DataFrame."""
        stmt = (
            select(
                SalesRecord.sale_date,
                SalesRecord.product_id,
                Product.product_name,
                Product.category,
                SalesRecord.quantity_sold,
                SalesRecord.selling_price,
                SalesRecord.is_festival,
            )
            .join(Product, SalesRecord.product_id == Product.product_id)
            .order_by(SalesRecord.sale_date, SalesRecord.product_id)
        )
        if start_date:
            stmt = stmt.where(SalesRecord.sale_date >= start_date)

        rows = self.db.execute(stmt).all()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "sale_date",
                    "product_id",
                    "product_name",
                    "category",
                    "quantity_sold",
                    "selling_price",
                    "is_festival",
                ]
            )
        return pd.DataFrame(rows)

    # -------------------------------------------------------------------------
    # Human-in-the-Loop (HITL) Purchase Orders & Audit Logging
    # -------------------------------------------------------------------------
    def create_po_draft(
        self,
        po_id: str,
        supplier_id: str,
        total_estimated_cost: float,
        items_json: list[dict],
        rationale: str,
        created_by: str = "AI_ASSISTANT",
    ) -> PurchaseOrderDraft:
        draft = PurchaseOrderDraft(
            po_id=po_id,
            supplier_id=supplier_id,
            status="DRAFT",
            total_estimated_cost=total_estimated_cost,
            items_json=items_json,
            rationale=rationale,
            created_by=created_by,
        )
        self.db.add(draft)
        self.db.commit()
        self.db.refresh(draft)
        return draft

    def get_po_drafts(self, status: str | None = None) -> list[PurchaseOrderDraft]:
        stmt = select(PurchaseOrderDraft).order_by(PurchaseOrderDraft.created_at.desc())
        if status:
            stmt = stmt.where(PurchaseOrderDraft.status == status)
        return list(self.db.scalars(stmt).all())

    def review_po_draft(
        self, po_id: str, decision: str, reviewer: str = "STORE_OWNER"
    ) -> PurchaseOrderDraft:
        """Transition a PO draft to APPROVED or REJECTED; log movement if approved."""
        if decision not in {"APPROVED", "REJECTED"}:
            raise ValueError("Decision must be 'APPROVED' or 'REJECTED'.")

        draft = self.db.get(PurchaseOrderDraft, po_id)
        if not draft:
            raise ValueError(f"Purchase order '{po_id}' not found.")
        if draft.status != "DRAFT":
            raise ValueError(f"Purchase order '{po_id}' is already {draft.status}.")

        draft.status = decision
        draft.reviewed_by = reviewer
        draft.reviewed_at = datetime.now(UTC)

        if decision == "APPROVED":
            for item in draft.items_json:
                movement = InventoryMovement(
                    product_id=item["product_id"],
                    change_qty=item["order_qty"],
                    reason="PO_APPROVED_ON_ORDER",
                    reference_id=po_id,
                )
                self.db.add(movement)

        self.db.commit()
        self.db.refresh(draft)
        return draft

    def log_agent_action(
        self,
        session_id: str,
        user_query: str,
        assistant_response: str,
        tool_name: str | None = None,
        tool_args: dict | None = None,
        tool_output_summary: str | None = None,
    ) -> None:
        log = AgentAuditLog(
            session_id=session_id,
            user_query=user_query,
            tool_name=tool_name,
            tool_args=tool_args,
            tool_output_summary=tool_output_summary,
            assistant_response=assistant_response,
        )
        self.db.add(log)
        self.db.commit()
