"""Edge-case tests for bond pricing and yield solver."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCountConventionName
from bondengine.errors import SolverError, ValidationError
from bondengine.models import BondTermSheet, BondType, Frequency, MarketData
from bondengine.pricing import price_bond, yield_from_dirty_price
from bondengine.pricing.cashflows import project_cash_flows
from bondengine.schedule import generate_schedule


def test_one_remaining_cashflow_and_settlement_on_coupon_date() -> None:
    ts = BondTermSheet(
        bond_id="EDGE-ONE-CF",
        notional=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        settlement_date=date(2025, 7, 15),  # Exact coupon date with 1 coupon left
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res = price_bond(
        ts, MarketData(valuation_date=date(2025, 7, 15), yield_to_maturity=Decimal("0.06"))
    )
    assert len(res.cash_flows) == 1
    assert res.accrued_interest == Decimal("0.00000000")
    assert res.clean_price == Decimal("100.00000000")


def test_ex_coupon_negative_accrued_and_excluded_coupon() -> None:
    ts = BondTermSheet(
        bond_id="EDGE-EX-COUPON",
        notional=Decimal("1000"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2026, 1, 15),
        settlement_date=date(2025, 7, 11),  # Inside 5-biz-day ex-coupon window before 2025-07-15
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        ex_coupon_days=5,
    )
    res = price_bond(
        ts, MarketData(valuation_date=date(2025, 7, 11), yield_to_maturity=Decimal("0.06"))
    )
    assert res.accrued_interest < Decimal("0")
    assert res.cash_flows[0].is_ex_coupon is True
    assert res.cash_flows[0].coupon_amount == Decimal("0.00000000")
    assert res.dirty_price == res.clean_price + res.accrued_interest


def test_negative_yield_very_long_maturity_and_high_yield() -> None:
    # Negative yield (-1.5%)
    ts_neg = BondTermSheet(
        bond_id="EDGE-NEG-YIELD",
        notional=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.01"),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res_neg = price_bond(
        ts_neg, MarketData(valuation_date=date(2025, 1, 1), yield_to_maturity=Decimal("-0.015"))
    )
    assert res_neg.clean_price > Decimal("100")
    res_rt = price_bond(
        ts_neg, MarketData(valuation_date=date(2025, 1, 1), clean_price=res_neg.clean_price)
    )
    assert abs(res_rt.yield_to_maturity - Decimal("-0.015")) < Decimal("1e-7")

    # Very long maturity (50 years) and very high yield (150%)
    ts_50y = BondTermSheet(
        bond_id="EDGE-50Y-HIGH-YIELD",
        notional=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2075, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res_high = price_bond(
        ts_50y, MarketData(valuation_date=date(2025, 1, 1), yield_to_maturity=Decimal("1.50"))
    )
    assert res_high.clean_price > Decimal("0")
    assert res_high.macaulay_duration > Decimal("0")
    res_high_rt = price_bond(
        ts_50y, MarketData(valuation_date=date(2025, 1, 1), clean_price=res_high.clean_price)
    )
    assert abs(res_high_rt.yield_to_maturity - Decimal("1.50")) < Decimal("1e-6")


def test_solver_non_convergence_raises_and_invalid_yield_rejected() -> None:
    ts = BondTermSheet(
        bond_id="EDGE-SOLVER",
        bond_type=BondType.FIXED,
        notional=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2035, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
    )
    sched = generate_schedule(ts)
    proj = project_cash_flows(ts, sched)
    with pytest.raises(SolverError):
        yield_from_dirty_price(
            proj,
            target_dirty_price=Decimal("40"),
            initial_guess=Decimal("0.05"),
            max_iter=1,
        )

    with pytest.raises(ValidationError):
        price_bond(
            ts, MarketData(valuation_date=date(2025, 1, 1), yield_to_maturity=Decimal("-2.0"))
        )
