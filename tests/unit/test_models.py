"""Validation tests for strict Pydantic term sheet and market data models."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from bondengine.models import (
    AmortizationStep,
    BondTermSheet,
    BondType,
    CallPutScheduleItem,
    Frequency,
    OptionType,
    StepUpCoupon,
)


def test_rejects_bad_notional_and_dates() -> None:
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            notional=Decimal("0"),
        )
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            notional=Decimal("-100"),
        )
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2025, 1, 1),
        )
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            settlement_date=date(2030, 1, 1),
        )


def test_rejects_unknown_conventions_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        BondTermSheet.model_validate(
            {
                "issue_date": date(2025, 1, 1),
                "maturity_date": date(2030, 1, 1),
                "day_count": "INVALID/DC",
            }
        )
    with pytest.raises(ValidationError):
        BondTermSheet.model_validate(
            {
                "issue_date": date(2025, 1, 1),
                "maturity_date": date(2030, 1, 1),
                "unknown_field": 123,
            }
        )


def test_rejects_invalid_instrument_schedules() -> None:
    # Zero coupon with non-zero coupon rate
    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_type=BondType.ZERO_COUPON,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            frequency=Frequency.ZERO,
            coupon_rate=Decimal("0.05"),
        )
    # Step-up without schedule
    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_type=BondType.STEP_UP,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
        )
    # Non-increasing step-up dates
    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_type=BondType.STEP_UP,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            step_up_schedule=(
                StepUpCoupon(effective_date=date(2027, 1, 1), coupon_rate=Decimal("0.05")),
                StepUpCoupon(effective_date=date(2026, 1, 1), coupon_rate=Decimal("0.06")),
            ),
        )
    # Over-amortization
    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_type=BondType.AMORTIZING,
            notional=Decimal("100"),
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            amortization_schedule=(
                AmortizationStep(payment_date=date(2027, 1, 1), principal_amount=Decimal("60")),
                AmortizationStep(payment_date=date(2028, 1, 1), principal_amount=Decimal("50")),
            ),
        )
    # Call date at maturity rejected
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            call_put_schedule=(
                CallPutScheduleItem(
                    exercise_date=date(2030, 1, 1),
                    option_type=OptionType.CALL,
                    strike_price_pct=Decimal("100"),
                ),
            ),
        )
