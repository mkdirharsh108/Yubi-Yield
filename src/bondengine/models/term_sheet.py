"""Strict Pydantic v2 models for bond term sheets."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bondengine.calendars import BusinessDayConvention, parse_business_day_convention
from bondengine.daycount import DayCountConventionName, get_day_count
from bondengine.models.enums import BondType, Frequency, OptionType, StubType
from bondengine.precision import ONE, ZERO, to_decimal

_FREQ_ALIASES: dict[str | int, Frequency] = {
    0: Frequency.ZERO,
    "0": Frequency.ZERO,
    "zero": Frequency.ZERO,
    "none": Frequency.ZERO,
    1: Frequency.ANNUAL,
    "1": Frequency.ANNUAL,
    "annual": Frequency.ANNUAL,
    "annually": Frequency.ANNUAL,
    2: Frequency.SEMI_ANNUAL,
    "2": Frequency.SEMI_ANNUAL,
    "semi": Frequency.SEMI_ANNUAL,
    "semi_annual": Frequency.SEMI_ANNUAL,
    "semi-annual": Frequency.SEMI_ANNUAL,
    "semiannual": Frequency.SEMI_ANNUAL,
    4: Frequency.QUARTERLY,
    "4": Frequency.QUARTERLY,
    "quarterly": Frequency.QUARTERLY,
    12: Frequency.MONTHLY,
    "12": Frequency.MONTHLY,
    "monthly": Frequency.MONTHLY,
}


def _parse_decimal(val: Any) -> Decimal:
    return to_decimal(val)


DecimalField = Annotated[Decimal, ...]


class StepUpCoupon(BaseModel):
    """Step-up coupon schedule entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_date: date
    coupon_rate: Decimal = Field(ge=ZERO)

    @field_validator("coupon_rate", mode="before")
    @classmethod
    def _coerce_rate(cls, v: Any) -> Decimal:
        return _parse_decimal(v)


class AmortizationStep(BaseModel):
    """Scheduled principal amortization step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    payment_date: date
    principal_amount: Decimal = Field(gt=ZERO)

    @field_validator("principal_amount", mode="before")
    @classmethod
    def _coerce_amount(cls, v: Any) -> Decimal:
        return _parse_decimal(v)


class CallPutScheduleItem(BaseModel):
    """Embedded call or put exercise point."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exercise_date: date
    option_type: OptionType
    strike_price_pct: Decimal = Field(default=Decimal("100"), gt=ZERO)

    @field_validator("strike_price_pct", mode="before")
    @classmethod
    def _coerce_strike(cls, v: Any) -> Decimal:
        return _parse_decimal(v)


class BondTermSheet(BaseModel):
    """Validated term sheet for a fixed-income bond instrument."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str = Field(default="BOND-1", min_length=1, max_length=128)
    bond_type: BondType = BondType.FIXED
    notional: Decimal = Field(default=Decimal("100"), gt=ZERO)
    currency: str = Field(default="USD", min_length=3, max_length=3)

    issue_date: date
    maturity_date: date
    trade_date: date | None = None
    settlement_date: date | None = None
    settlement_lag: int = Field(default=2, ge=0, le=30)

    coupon_rate: Decimal = Field(default=ZERO, ge=ZERO)
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConventionName = DayCountConventionName.THIRTY_360_US
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar_name: str = Field(default="WEEKEND", min_length=1)
    holidays: tuple[date, ...] = ()

    stub_type: StubType = StubType.SHORT_FIRST
    eom: bool = False
    adjust_accrual_periods: bool = False
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    ex_coupon_days: int = Field(default=0, ge=0, le=30)

    # Instrument-specific fields
    step_up_schedule: tuple[StepUpCoupon, ...] = ()
    amortization_schedule: tuple[AmortizationStep, ...] = ()
    floating_spread: Decimal = Field(default=ZERO)
    floating_floor: Decimal | None = None
    floating_cap: Decimal | None = None
    call_put_schedule: tuple[CallPutScheduleItem, ...] = ()

    @field_validator("notional", "coupon_rate", "floating_spread", mode="before")
    @classmethod
    def _coerce_decimal_fields(cls, v: Any) -> Decimal:
        return _parse_decimal(v)

    @field_validator("floating_floor", "floating_cap", mode="before")
    @classmethod
    def _coerce_optional_decimal(cls, v: Any) -> Decimal | None:
        if v is None:
            return None
        return _parse_decimal(v)

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_currency(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise TypeError("currency must be a 3-letter ISO code string")
        cleaned = v.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError(f"currency must be a 3-letter alphabetic code, got {v!r}")
        return cleaned

    @field_validator("frequency", mode="before")
    @classmethod
    def _parse_frequency(cls, v: Any) -> Frequency:
        if isinstance(v, Frequency):
            return v
        key: str | int = v.strip().lower() if isinstance(v, str) else v
        if key in _FREQ_ALIASES:
            return _FREQ_ALIASES[key]
        raise ValueError(f"Unsupported coupon frequency: {v!r}")

    @field_validator("day_count", mode="before")
    @classmethod
    def _parse_day_count(cls, v: Any) -> DayCountConventionName:
        if isinstance(v, DayCountConventionName):
            return v
        if isinstance(v, str):
            return get_day_count(v).name
        raise ValueError(f"Invalid day_count: {v!r}")

    @field_validator("business_day_convention", mode="before")
    @classmethod
    def _parse_bdc(cls, v: Any) -> BusinessDayConvention:
        if isinstance(v, BusinessDayConvention):
            return v
        if isinstance(v, str):
            return parse_business_day_convention(v)
        raise ValueError(f"Invalid business_day_convention: {v!r}")

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> BondTermSheet:
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after "
                f"issue_date ({self.issue_date})"
            )

        if self.settlement_date is not None:
            if self.settlement_date < self.issue_date:
                raise ValueError(
                    f"settlement_date ({self.settlement_date}) cannot precede "
                    f"issue_date ({self.issue_date})"
                )
            if self.settlement_date >= self.maturity_date:
                raise ValueError(
                    f"settlement_date ({self.settlement_date}) must be strictly before "
                    f"maturity_date ({self.maturity_date})"
                )

        if self.trade_date is not None and self.trade_date >= self.maturity_date:
            raise ValueError(
                f"trade_date ({self.trade_date}) must be strictly before "
                f"maturity_date ({self.maturity_date})"
            )

        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise ValueError("first_coupon_date must lie in (issue_date, maturity_date]")

        if self.penultimate_coupon_date is not None and not (
            self.issue_date <= self.penultimate_coupon_date < self.maturity_date
        ):
            raise ValueError("penultimate_coupon_date must lie in [issue_date, maturity_date)")

        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValueError("first_coupon_date cannot be after penultimate_coupon_date")

        if self.bond_type == BondType.ZERO_COUPON:
            if self.coupon_rate != ZERO:
                raise ValueError("Zero-coupon bond must have coupon_rate == 0")
            if self.frequency != Frequency.ZERO:
                raise ValueError("Zero-coupon bond must have frequency == ZERO (0)")
        elif self.frequency == Frequency.ZERO and self.coupon_rate != ZERO:
            raise ValueError("Coupon-bearing bond cannot have frequency == ZERO")

        if self.bond_type == BondType.STEP_UP:
            if not self.step_up_schedule:
                raise ValueError("Step-up bond requires a non-empty step_up_schedule")
            prev_date: date | None = None
            for step in self.step_up_schedule:
                if (
                    step.effective_date <= self.issue_date
                    or step.effective_date > self.maturity_date
                ):
                    raise ValueError(
                        "step_up_schedule dates must lie in (issue_date, maturity_date]"
                    )
                if prev_date is not None and step.effective_date <= prev_date:
                    raise ValueError("step_up_schedule dates must be strictly increasing")
                prev_date = step.effective_date

        if self.amortization_schedule:
            total_amort = ZERO
            prev_amort_date: date | None = None
            for amort in self.amortization_schedule:
                if amort.payment_date <= self.issue_date or amort.payment_date > self.maturity_date:
                    raise ValueError(
                        "amortization_schedule payment_date must lie in (issue_date, maturity_date]"
                    )
                if prev_amort_date is not None and amort.payment_date <= prev_amort_date:
                    raise ValueError("amortization_schedule dates must be strictly increasing")
                prev_amort_date = amort.payment_date
                total_amort += amort.principal_amount
            if total_amort > self.notional:
                raise ValueError(
                    f"Total scheduled amortization ({total_amort}) exceeds "
                    f"notional ({self.notional})"
                )

        if (
            self.floating_floor is not None
            and self.floating_cap is not None
            and self.floating_floor > self.floating_cap
        ):
            raise ValueError("floating_floor cannot exceed floating_cap")

        if self.call_put_schedule:
            seen_opts: set[tuple[date, OptionType]] = set()
            for opt in self.call_put_schedule:
                if opt.exercise_date <= self.issue_date or opt.exercise_date >= self.maturity_date:
                    raise ValueError(
                        "call_put_schedule exercise_date must lie strictly in "
                        "(issue_date, maturity_date)"
                    )
                key = (opt.exercise_date, opt.option_type)
                if key in seen_opts:
                    raise ValueError(f"Duplicate option entry at {key}")
                seen_opts.add(key)

        if self.coupon_rate > ONE * Decimal("10"):
            raise ValueError(
                "coupon_rate exceeds 1000% sanity threshold; pass decimal rate (0.05 = 5%)"
            )

        return self
