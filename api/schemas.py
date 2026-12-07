from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str


class ReplenishmentRequest(BaseModel):
    budget: float = Field(default=150000.0, gt=0, description="Available procurement budget in INR")
    service_level_z: float = Field(
        default=1.65, ge=0.5, le=3.5, description="Safety stock z-score (1.65 ≈ 95% service level)"
    )
    review_period_days: int = Field(default=7, ge=1, le=60)


class POItemPayload(BaseModel):
    product_id: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    order_qty: int = Field(gt=0)
    unit_cost: float = Field(gt=0)
    line_total: float = Field(gt=0)


class PODraftCreateRequest(BaseModel):
    supplier_id: str = Field(min_length=1)
    items: list[POItemPayload] = Field(min_length=1)
    rationale: str = Field(min_length=5)
    created_by: str = Field(default="STORE_OWNER")


class POReviewRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    reviewer: str = Field(default="STORE_OWNER", min_length=1)


class PODraftResponse(BaseModel):
    po_id: str
    supplier_id: str
    status: str
    total_estimated_cost: float
    items_json: list[dict]
    rationale: str | None
    created_by: str
    reviewed_by: str | None
    created_at: datetime
    reviewed_at: datetime | None

    model_config = {"from_attributes": True}


class AssistantChatRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    session_id: str | None = None


class AssistantChatResponse(BaseModel):
    session_id: str
    response: str
    tools_invoked: list[dict]
