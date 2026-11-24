# Engineering Log — Days 1 & 2: Architecture Scaffolding & Relational Database Layer

## 1. Objective
Establish a production-grade Python project structure, containerized PostgreSQL environment, and a strictly typed SQLAlchemy persistence layer supporting idempotent data ingestion, Human-in-the-Loop (HITL) purchase orders, and AI agent audit logging.

## 2. Key Architectural Decisions
- **Modular Package Separation:** Separated `data/`, `database/`, `forecasting/`, `inventory/`, `agent/`, `api/`, and `app/` so ML logic, deterministic procurement rules, and LLM orchestration remain decoupled and independently testable.
- **Repository Pattern (`database/repository.py`):** Isolated all SQLAlchemy queries and PostgreSQL `ON CONFLICT DO UPDATE` (upsert) operations inside `InventoryRepository`. Neither FastAPI endpoints nor AI agent tools execute raw SQL directly.
- **Idempotent Data Ingestion:** Added a composite unique constraint (`uq_sales_date_product`) on `sales_records` so re-uploading overlapping CSV/Excel sheets updates existing records cleanly instead of duplicating sales volume.
- **HITL State Machine (`PurchaseOrderDraft`):** Enforced an explicit `DRAFT -> APPROVED | REJECTED` workflow. An AI assistant can only create `DRAFT` orders; stock movements (`InventoryMovement`) are only recorded upon explicit human approval.
- **Agent Observability (`AgentAuditLog`):** Added an audit table to capture every user query, selected tool, validated arguments, tool output summary, and final response for full AI governance and debugging.

## 3. Database Schema Summary
| Table | Purpose | Key Constraints / Notes |
| :--- | :--- | :--- |
| `suppliers` | Vendor metadata, lead times, MOQs | Primary key `supplier_id` |
| `products` | Saree SKU catalog, stock, cost & price | Foreign key `supplier_id` |
| `sales_records` | Historical daily demand & festival flags | Unique constraint on `(sale_date, product_id)` |
| `inventory_movements` | Append-only audit ledger of stock changes | Tracks CSV imports and approved POs |
| `purchase_order_drafts` | Procurement recommendations awaiting sign-off | Enforces `DRAFT` status before approval |
| `agent_audit_logs` | Traceability log for LLM tool calls | Indexed by `session_id` |

## 4. Verification & Quality Checks
- Formatted and linted codebase with `Ruff` (`E`, `F`, `I`, `UP`, `B`, `SIM`).
- Verified PostgreSQL 16 container health via `docker compose up -d db`.
- Confirmed schema creation via `init_db()` and repository read query execution.