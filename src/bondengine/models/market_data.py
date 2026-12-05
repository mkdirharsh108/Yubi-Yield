"""Market data and zero-curve input models."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bondengine.daycount import DayCountConventionName, get_day_count
from bondengine.models.enums import Frequency
from bondengine.precision import ZERO, to_decimal


class QuoteType(StrEnum):
    """Market instrument types used to bootstrap a zero-coupon curve."""

    DEPOSIT = "deposit"
    ZERO = "zero"
    PAR_SWAP = "par_swap"
    PAR_BOND = "par_bond"


class CurveInstrumentQuote(BaseModel):
    """Single market quote for zero-curve bootstrapping."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    maturity_date: date
    rate: Decimal
    quote_type: QuoteType = QuoteType.PAR_BOND
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConventionName = DayCountConventionName.ACT_365F

    @field_validator("rate", mode="before")
    @classmethod
    def _coerce_rate(cls, v: Any) -> Decimal:
        return to_decimal(v)

    @field_validator("day_count", mode="before")
    @classmethod
    def _parse_dc(cls, v: Any) -> DayCountConventionName:
        if isinstance(v, DayCountConventionName):
            return v
        return get_day_count(str(v)).name


class ZeroCurvePoint(BaseModel):
    """Explicit zero-curve pillar (time in years and discount factor or zero rate)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenor_years: Decimal = Field(gt=ZERO)
    discount_factor: Decimal | None = Field(default=None, gt=ZERO)
    zero_rate: Decimal | None = None

    @field_validator("tenor_years", mode="before")
    @classmethod
    def _coerce_tenor(cls, v: Any) -> Decimal:
        return to_decimal(v)

    @field_validator("discount_factor", "zero_rate", mode="before")
    @classmethod
    def _coerce_opt_dec(cls, v: Any) -> Decimal | None:
        if v is None:
            return None
        return to_decimal(v)

    @model_validator(mode="after")
    def _check_one_present(self) -> ZeroCurvePoint:
        if self.discount_factor is None and self.zero_rate is None:
            raise ValueError("ZeroCurvePoint requires either discount_factor or zero_rate")
        return self


class MarketData(BaseModel):
    """Market inputs for pricing a bond or portfolio."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valuation_date: date
    yield_to_maturity: Decimal | None = None
    clean_price: Decimal | None = Field(default=None, gt=ZERO)
    dirty_price: Decimal | None = Field(default=None, gt=ZERO)
    floating_index_rate: Decimal | None = None
    z_spread: Decimal | None = None
    curve_quotes: tuple[CurveInstrumentQuote, ...] = ()
    zero_points: tuple[ZeroCurvePoint, ...] = ()
    curve_day_count: DayCountConventionName = DayCountConventionName.ACT_365F

    @field_validator(
        "yield_to_maturity",
        "clean_price",
        "dirty_price",
        "floating_index_rate",
        "z_spread",
        mode="before",
    )
    @classmethod
    def _coerce_opt_dec(cls, v: Any) -> Decimal | None:
        if v is None:
            return None
        return to_decimal(v)

    @field_validator("curve_day_count", mode="before")
    @classmethod
    def _parse_dc(cls, v: Any) -> DayCountConventionName:
        if isinstance(v, DayCountConventionName):
            return v
        return get_day_count(str(v)).name
