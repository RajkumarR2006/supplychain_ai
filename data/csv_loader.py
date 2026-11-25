from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from database.repository import InventoryRepository


class SupplierRowSchema(BaseModel):
    supplier_id: str = Field(min_length=1, max_length=50)
    supplier_name: str = Field(min_length=1, max_length=150)
    lead_time_days: int = Field(ge=1, le=180)
    moq: int = Field(ge=1)
    contact_info: str | None = None


class ProductRowSchema(BaseModel):
    product_id: str = Field(min_length=1, max_length=50)
    product_name: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=80)
    current_stock: int = Field(ge=0)
    unit_cost: float = Field(gt=0)
    selling_price: float = Field(gt=0)
    supplier_id: str = Field(min_length=1, max_length=50)


class SalesRowSchema(BaseModel):
    sale_date: date
    product_id: str = Field(min_length=1, max_length=50)
    quantity_sold: int = Field(ge=0)
    selling_price: float = Field(gt=0)
    is_festival: bool = False


def read_tabular_file(
    file_source: str | Path | BytesIO, filename: str | None = None
) -> pd.DataFrame:
    """Read CSV or Excel (.xlsx/.xls) into a normalized pandas DataFrame."""
    name = filename or str(file_source)
    if name.lower().endswith(".csv"):
        df = pd.read_csv(file_source)
    elif name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(file_source)
    else:
        raise ValueError("Unsupported file format. Upload a .csv or .xlsx file.")

    df.columns = [str(col).strip().lower() for col in df.columns]
    return df


def _validate_dataframe(
    df: pd.DataFrame, schema: type[BaseModel], required_cols: set[str]
) -> list[dict]:
    """Check required columns and validate every row against a Pydantic v2 schema."""
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    if df.empty:
        raise ValueError("Uploaded file contains zero rows.")

    clean_df = df.where(pd.notnull(df), None)
    validated_records: list[dict] = []
    errors: list[str] = []

    for idx, row in enumerate(clean_df.to_dict(orient="records"), start=2):
        try:
            validated = schema.model_validate(row)
            validated_records.append(validated.model_dump())
        except ValidationError as exc:
            first_err = exc.errors()[0]
            field = ".".join(str(x) for x in first_err["loc"])
            errors.append(f"Row {idx} [{field}]: {first_err['msg']}")
            if len(errors) >= 10:
                break

    if errors:
        raise ValueError("Data validation failed:\n" + "\n".join(errors))

    return validated_records


def ingest_suppliers_file(
    repo: InventoryRepository, file_source: str | Path | BytesIO, filename: str | None = None
) -> int:
    df = read_tabular_file(file_source, filename)
    df = df.drop_duplicates(subset=["supplier_id"], keep="last")
    records = _validate_dataframe(
        df, SupplierRowSchema, {"supplier_id", "supplier_name", "lead_time_days", "moq"}
    )
    return repo.upsert_suppliers(records)


def ingest_products_file(
    repo: InventoryRepository, file_source: str | Path | BytesIO, filename: str | None = None
) -> int:
    df = read_tabular_file(file_source, filename)
    df = df.drop_duplicates(subset=["product_id"], keep="last")
    records = _validate_dataframe(
        df,
        ProductRowSchema,
        {
            "product_id",
            "product_name",
            "category",
            "current_stock",
            "unit_cost",
            "selling_price",
            "supplier_id",
        },
    )
    return repo.upsert_products(records)


def ingest_sales_file(
    repo: InventoryRepository, file_source: str | Path | BytesIO, filename: str | None = None
) -> int:
    df = read_tabular_file(file_source, filename)
    if "is_festival" not in df.columns:
        df["is_festival"] = False
    df = df.drop_duplicates(subset=["sale_date", "product_id"], keep="last")
    records = _validate_dataframe(
        df, SalesRowSchema, {"sale_date", "product_id", "quantity_sold", "selling_price"}
    )
    return repo.bulk_upsert_sales(records)
