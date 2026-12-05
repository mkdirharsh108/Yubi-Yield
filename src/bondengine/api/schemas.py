"""FastAPI request and response schemas."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from bondengine.batch import BatchMode
from bondengine.daycount import DayCountConventionName
from bondengine.models import (
    BondTermSheet,
    CurveInstrumentQuote,
    ElasticityFitResult,
    ElasticityObservation,
    MarketData,
    OptimalPriceResult,
    PricingResult,
)


class PriceRequest(BaseModel):
    """Single-bond pricing request."""

    model_config = ConfigDict(extra="forbid")

    term_sheet: BondTermSheet
    market_data: MarketData


class BatchPriceRequest(BaseModel):
    """Batch pricing request."""

    model_config = ConfigDict(extra="forbid")

    items: list[PriceRequest] = Field(min_length=1)
    mode: BatchMode = "auto"
    workers: int = Field(default=1, ge=1, le=16)


class BatchSummarySchema(BaseModel):
    """Compact batch output record."""

    bond_id: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    yield_to_maturity: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal


class BatchPriceResponse(BaseModel):
    """Batch pricing response."""

    count: int
    mode: BatchMode
    results: list[BatchSummarySchema]


class CurveBootstrapRequest(BaseModel):
    """Zero-curve bootstrapping request."""

    model_config = ConfigDict(extra="forbid")

    valuation_date: date
    quotes: list[CurveInstrumentQuote] = Field(min_length=1)
    curve_day_count: DayCountConventionName = DayCountConventionName.ACT_365F


class CurvePillarResponse(BaseModel):
    """Bootstrapped zero-curve node."""

    tenor_years: Decimal
    discount_factor: Decimal
    zero_rate: Decimal


class CurveBootstrapResponse(BaseModel):
    """Bootstrapped zero-curve response."""

    valuation_date: date
    day_count: DayCountConventionName
    pillars: list[CurvePillarResponse]


class ElasticityRequest(BaseModel):
    """Demand elasticity fit and optional price optimization request."""

    model_config = ConfigDict(extra="forbid")

    observations: list[ElasticityObservation] = Field(min_length=1)
    target_fill: Decimal | None = None
    unit_cost: Decimal | None = None
    min_price: Decimal | None = None
    term_sheet: BondTermSheet | None = None
    market_data: MarketData | None = None


class ElasticityResponse(BaseModel):
    """Combined elasticity fit and optional optimal price/yield output."""

    fit: ElasticityFitResult
    optimal: OptimalPriceResult | None = None
    error_detail: str | None = None


__all__ = [
    "BatchPriceRequest",
    "BatchPriceResponse",
    "BatchSummarySchema",
    "CurveBootstrapRequest",
    "CurveBootstrapResponse",
    "CurvePillarResponse",
    "ElasticityRequest",
    "ElasticityResponse",
    "PriceRequest",
    "PricingResult",
]
