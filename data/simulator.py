from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from database.repository import InventoryRepository


@dataclass(frozen=True)
class FestivalWindow:
    name: str
    month: int
    day_start: int
    day_end: int
    multiplier: float


# Configurable domain assumptions for Indian festive/wedding retail cycles
DEFAULT_FESTIVALS: list[FestivalWindow] = [
    FestivalWindow("Pongal / Sankranti", month=1, day_start=10, day_end=18, multiplier=1.85),
    FestivalWindow("Tamil New Year / Vishu", month=4, day_start=10, day_end=18, multiplier=1.50),
    FestivalWindow("Onam", month=8, day_start=20, day_end=31, multiplier=1.75),
    FestivalWindow("Navratri / Dussehra", month=10, day_start=1, day_end=12, multiplier=1.90),
    FestivalWindow("Diwali", month=11, day_start=1, day_end=15, multiplier=2.40),
    FestivalWindow("Wedding Season Peak", month=12, day_start=1, day_end=20, multiplier=1.65),
]


def _get_festival_info(current_date: date, festivals: list[FestivalWindow]) -> tuple[bool, float]:
    """Check if a date falls inside a configured festival/wedding uplift window."""
    for fest in festivals:
        if current_date.month == fest.month and fest.day_start <= current_date.day <= fest.day_end:
            return True, fest.multiplier
    return False, 1.0


def generate_saree_business_data(
    seed: int = 42,
    history_days: int = 365,
    end_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate reproducible suppliers, saree SKUs, and daily sales history."""
    rng = np.random.default_rng(seed)
    end_dt = end_date or date.today()
    start_dt = end_dt - timedelta(days=history_days - 1)

    suppliers = [
        {
            "supplier_id": "SUP-001",
            "supplier_name": "Kanchi Handloom Weavers Co-op",
            "lead_time_days": 10,
            "moq": 5,
            "contact_info": "orders@kanchiweavers.example",
        },
        {
            "supplier_id": "SUP-002",
            "supplier_name": "Coimbatore Cotton Mills Collective",
            "lead_time_days": 5,
            "moq": 15,
            "contact_info": "supply@kovaimills.example",
        },
        {
            "supplier_id": "SUP-003",
            "supplier_name": "Surat Wholesale Silk & Georgette",
            "lead_time_days": 7,
            "moq": 10,
            "contact_info": "dispatch@suratsarees.example",
        },
        {
            "supplier_id": "SUP-004",
            "supplier_name": "Varanasi Heritage Looms",
            "lead_time_days": 14,
            "moq": 4,
            "contact_info": "trade@varanasilooms.example",
        },
    ]

    # Realistic SKU mix: high-velocity staples, seasonal silks, and deliberate slow movers
    catalog = [
        # (id, name, category, stock, unit_cost, selling_price, supplier_id, base_daily_demand, silk_sensitive)
        ("SKU-101", "Kanjivaram Bridal Zari Silk", "Silk", 8, 6500.0, 9200.0, "SUP-001", 0.9, True),
        (
            "SKU-102",
            "Kanchi Korvai Temple Border Silk",
            "Silk",
            4,
            4800.0,
            6900.0,
            "SUP-001",
            1.1,
            True,
        ),
        (
            "SKU-103",
            "Soft Silk Pastel Festive Saree",
            "Silk",
            14,
            3200.0,
            4600.0,
            "SUP-001",
            1.5,
            True,
        ),
        (
            "SKU-104",
            "Chettinad Pure Cotton Daily Wear",
            "Cotton",
            42,
            650.0,
            990.0,
            "SUP-002",
            4.2,
            False,
        ),
        (
            "SKU-105",
            "Negamam Handloom Cotton Saree",
            "Cotton",
            12,
            850.0,
            1290.0,
            "SUP-002",
            3.5,
            False,
        ),
        (
            "SKU-106",
            "Sungudi Tie-Dye Cotton Saree",
            "Cotton",
            55,
            550.0,
            850.0,
            "SUP-002",
            2.8,
            False,
        ),
        (
            "SKU-107",
            "Floral Printed Daily Georgette",
            "Georgette",
            18,
            750.0,
            1150.0,
            "SUP-003",
            3.1,
            False,
        ),
        (
            "SKU-108",
            "Embroidered Party Georgette",
            "Georgette",
            9,
            1400.0,
            2100.0,
            "SUP-003",
            1.8,
            True,
        ),
        (
            "SKU-109",
            "Banarasi Organza Tissue Saree",
            "Silk",
            6,
            3800.0,
            5400.0,
            "SUP-004",
            0.8,
            True,
        ),
        (
            "SKU-110",
            "Banarasi Katran Brocade Silk",
            "Silk",
            15,
            5200.0,
            7500.0,
            "SUP-004",
            0.6,
            True,
        ),
        # Deliberate slow movers / overstocked items to test inventory risk rules
        (
            "SKU-111",
            "Heavy Velvet Stone-Work Saree",
            "Designer",
            34,
            4200.0,
            6100.0,
            "SUP-003",
            0.08,
            False,
        ),
        (
            "SKU-112",
            "Neon Synthetic Sequence Saree",
            "Georgette",
            48,
            900.0,
            1350.0,
            "SUP-003",
            0.12,
            False,
        ),
    ]

    products_rows = []
    sales_rows = []

    for (
        pid,
        name,
        category,
        stock,
        unit_cost,
        selling_price,
        supplier_id,
        base_demand,
        silk_sensitive,
    ) in catalog:
        products_rows.append(
            {
                "product_id": pid,
                "product_name": name,
                "category": category,
                "current_stock": stock,
                "unit_cost": unit_cost,
                "selling_price": selling_price,
                "supplier_id": supplier_id,
            }
        )

        for offset in range(history_days):
            curr_date = start_dt + timedelta(days=offset)
            is_fest, fest_mult = _get_festival_info(curr_date, DEFAULT_FESTIVALS)

            # Weekend boost (Fri-Sun retail footfall)
            weekend_mult = 1.30 if curr_date.weekday() in {4, 5, 6} else 0.90

            # Silk categories surge stronger during festivals than daily-wear cotton
            effective_fest_mult = (
                fest_mult if (is_fest and silk_sensitive) else (1.25 if is_fest else 1.0)
            )

            expected_lambda = base_demand * weekend_mult * effective_fest_mult
            qty_sold = int(rng.poisson(lam=expected_lambda))

            # Subtle promotional discount (5%) on high-volume non-festival weekends
            effective_price = (
                round(selling_price * 0.95, 2)
                if (not is_fest and curr_date.weekday() == 6 and qty_sold >= 4)
                else selling_price
            )

            sales_rows.append(
                {
                    "sale_date": curr_date,
                    "product_id": pid,
                    "quantity_sold": qty_sold,
                    "selling_price": effective_price,
                    "is_festival": is_fest,
                }
            )

    return {
        "suppliers": pd.DataFrame(suppliers),
        "products": pd.DataFrame(products_rows),
        "sales": pd.DataFrame(sales_rows),
    }


def seed_database(
    repo: InventoryRepository, seed: int = 42, history_days: int = 365
) -> dict[str, int]:
    """Generate synthetic data, persist sample CSVs, and load into PostgreSQL idempotently."""
    datasets = generate_saree_business_data(seed=seed, history_days=history_days)

    # Save sample CSVs for user inspection and upload testing
    datasets["suppliers"].to_csv("data/sample_data/suppliers.csv", index=False)
    datasets["products"].to_csv("data/sample_data/products.csv", index=False)
    datasets["sales"].to_csv("data/sample_data/sales.csv", index=False)

    sup_count = repo.upsert_suppliers(datasets["suppliers"].to_dict(orient="records"))
    prod_count = repo.upsert_products(datasets["products"].to_dict(orient="records"))
    sales_count = repo.bulk_upsert_sales(datasets["sales"].to_dict(orient="records"))

    return {
        "suppliers_loaded": sup_count,
        "products_loaded": prod_count,
        "sales_records_loaded": sales_count,
    }
