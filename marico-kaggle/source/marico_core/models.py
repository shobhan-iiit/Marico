"""Typed models shared by tools, dialogue manager and order writer (pydantic v2)."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class UnitConversion(BaseModel):
    retailer_said: Optional[str] = None
    assumed_factor: Optional[float] = None
    source: Optional[Literal["retailer_stated", "catalogue_rule"]] = None


class DraftLine(BaseModel):
    sku_id: str
    quantity_units: int = Field(gt=0)
    source: Literal["retailer_request", "agent_recommendation", "cross_sell", "oos_alternative"] = "retailer_request"
    available_at_add: int = 0
    unit_conversion: UnitConversion = Field(default_factory=UnitConversion)

    @field_validator("sku_id")
    @classmethod
    def _sku(cls, v: str) -> str:
        if not (len(v) == 4 and v[0] == "P" and v[1:].isdigit()):
            raise ValueError(f"bad sku_id {v}")
        return v


class DraftOrder(BaseModel):
    call_id: str
    retailer_id: str
    order_version: int = Field(ge=1)
    lines: List[DraftLine]
    languages_used: List[str] = Field(default_factory=list)
    cross_sell_offered: Optional[str] = None
    cross_sell_accepted: Optional[bool] = None
    flags: List[str] = Field(default_factory=list)
    follow_ups: dict = Field(default_factory=dict)
    audit: dict = Field(default_factory=dict)


class Confirmation(BaseModel):
    """Version-bound confirmation. `create_order` refuses anything else (invariant S4)."""
    status: Literal["CONFIRMED", "NOT_CONFIRMED"]
    call_id: str
    readback_version: int = Field(ge=1)
    confirmed_at_ist: str
    retailer_utterance: str

    def binds(self, draft: DraftOrder) -> bool:
        return (self.status == "CONFIRMED" and self.call_id == draft.call_id
                and self.readback_version == draft.order_version)
