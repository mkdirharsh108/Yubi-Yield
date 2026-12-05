"""Typed output models for pricing, schedules, curves, and elasticity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from bondengine.models.enums import OptionType


class CashFlowItem(BaseModel):
    """Single deterministic bond cash flow and its discounted present value."""

    model_config = ConfigDict(frozen=True)

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ex_coupon_date: date | None
    is_ex_coupon: bool
    is_stub: bool
    coupon_rate: Decimal
    accrual_factor: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cash_flow: Decimal
    discount_factor: Decimal
    pv: Decimal


class ExerciseYieldResult(BaseModel):
    """Yield-to-call or yield-to-put result for an embedded option date."""

    model_config = ConfigDict(frozen=True)

    exercise_date: date
    option_type: OptionType
    strike_price_pct: Decimal
    yield_to_exercise: Decimal


class PricingResult(BaseModel):
    """Complete deterministic pricing and risk output for a single bond."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    settlement_date: date
    remaining_notional: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    clean_price_pct: Decimal
    dirty_price_pct: Decimal
    yield_to_maturity: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    z_spread: Decimal | None = None
    yield_to_worst: Decimal | None = None
    worst_exercise_date: date | None = None
    worst_option_type: OptionType | None = None
    exercise_yields: tuple[ExerciseYieldResult, ...] = ()
    cash_flows: tuple[CashFlowItem, ...]


class ElasticityObservation(BaseModel):
    """Single observed order/trade data point for demand elasticity estimation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    price: Decimal
    quantity: Decimal


class ElasticityFitResult(BaseModel):
    """OLS fit result for ln(Q) = a + e * ln(P)."""

    model_config = ConfigDict(frozen=True)

    n_observations: int
    intercept: Decimal
    elasticity: Decimal
    std_error: Decimal
    ci_lower_95: Decimal
    ci_upper_95: Decimal
    r_squared: Decimal
    revenue_max_defined: bool
    note: str


class OptimalPriceResult(BaseModel):
    """Revenue-maximizing or target-fill price/yield recommendation."""

    model_config = ConfigDict(frozen=True)

    objective: str
    optimal_price: Decimal
    implied_yield: Decimal | None
    expected_quantity: Decimal
    expected_revenue: Decimal
    elasticity: Decimal
