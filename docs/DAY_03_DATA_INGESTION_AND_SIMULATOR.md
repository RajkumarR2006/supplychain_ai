# Engineering Log — Day 3: Seeded Saree Business Simulator & Validated Ingestion Pipeline

## 1. Objective
Build a reproducible domain data simulator and a strict CSV/Excel ingestion pipeline so the system can be developed, tested, and demonstrated with realistic retail demand patterns as well as real store exports.

## 2. Key Architectural Decisions
- **Seeded Domain Simulator (`data/simulator.py`):** Used NumPy's deterministic `default_rng(seed=42)` to generate 365 days of historical demand across 12 saree SKUs (Silk, Cotton, Georgette, Designer) and 4 suppliers with varying lead times (5–14 days) and MOQs.
- **Explicit Modeling Assumptions:** Encoded configurable festival/wedding uplift windows (Pongal, Onam, Navratri, Diwali, Wedding Season) and weekend footfall multipliers as explicit `FestivalWindow` parameters rather than hidden magic numbers. Included deliberate slow-moving SKUs (`SKU-111`, `SKU-112`) to test dead-stock detection rules.
- **Two-Stage Input Validation (`data/csv_loader.py`):**
  1. **Structural & Deduplication Layer (pandas):** Normalizes column headers, verifies required schema columns, and deduplicates composite keys (`sale_date + product_id`) before row parsing.
  2. **Record-Level Contract (Pydantic v2):** Validates data types, positive prices, non-negative stock/quantities, and date parsing, returning actionable row-level error messages (capped at 10 errors for clean UI feedback) before database writes occur.

## 3. Artifacts Generated
- `data/sample_data/suppliers.csv` (4 suppliers)
- `data/sample_data/products.csv` (12 saree SKUs)
- `data/sample_data/sales.csv` (4,380 daily sales records)

## 4. Verification & Quality Checks
- Executed `seed_database()` against PostgreSQL and verified idempotent upsert behavior (re-running updates rows without duplicating records).
- Verified linting and formatting with `ruff check .` and `ruff format .`.