"""Pydantic request and response schemas for the fraud API."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    """A transaction payload that excludes identifiers and the target."""

    timestamp: Optional[str] = None
    amount: float = Field(gt=0)
    customer_id: str = Field(default="unknown", min_length=1)
    merchant_id: str = Field(default="unknown", min_length=1)
    payment_channel: str = Field(default="unknown", min_length=1)
    device_type: str = "unknown"
    ip_country: str = "unknown"
    old_balance: Optional[float] = None
    new_balance: Optional[float] = None


class Factor(BaseModel):
    name: str
    contribution: float
    explanation: Optional[str] = None


class PredictionResponse(BaseModel):
    fraud_probability: float
    risk_tier: str
    threshold_used: float
    top_features: List[Factor]


class ExplainResponse(BaseModel):
    fraud_probability: float
    top_features: List[Factor]


class BatchResult(BaseModel):
    row: int
    fraud_probability: float
    risk_tier: str
    threshold_used: float

