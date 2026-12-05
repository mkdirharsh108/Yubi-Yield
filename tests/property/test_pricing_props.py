"""Property-based tests for core pricing mathematical invariants."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCountConventionName
from bondengine.models import BondTermSheet, Frequency, MarketData
from bondengine.pricing import price_bond


@given(
    coupon_bps=st.integers(min_value=0, max_value=1500),
    ytm_bps=st.integers(min_value=-100, max_value=2000),
    years=st.integers(min_value=1, max_value=30),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    notional=st.sampled_from([Decimal("100"), Decimal("1000"), Decimal("100000")]),
)
@settings(max_examples=80)
def test_round_trip_monotonicity_and_identities(
    coupon_bps: int,
    ytm_bps: int,
    years: int,
    freq: Frequency,
    notional: Decimal,
) -> None:
    coupon = Decimal(coupon_bps) / Decimal("10000")
    ytm = Decimal(ytm_bps) / Decimal("10000")
    issue = date(2025, 1, 15)
    maturity = date(2025 + years, 1, 15)
    settlement = issue + timedelta(days=45)

    ts = BondTermSheet(
        bond_id="PROP-1",
        notional=notional,
        issue_date=issue,
        maturity_date=maturity,
        settlement_date=settlement,
        coupon_rate=coupon,
        frequency=freq,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res1 = price_bond(ts, MarketData(valuation_date=settlement, yield_to_maturity=ytm))

    # 1. dirty == clean + accrued
    assert res1.dirty_price == res1.clean_price + res1.accrued_interest
    # 2. sum(PV) == dirty within rounding bound
    pv_sum = sum((cf.pv for cf in res1.cash_flows), Decimal("0"))
    assert abs(pv_sum - res1.dirty_price) <= Decimal("1e-5")
    # 3. duration > 0 and convexity > 0
    assert res1.macaulay_duration > Decimal("0")
    assert res1.modified_duration > Decimal("0")
    assert res1.convexity > Decimal("0")
    assert res1.dv01 > Decimal("0")

    # 4. price(yield(price)) == price and yield(price(yield)) == yield
    res_rt = price_bond(
        ts, MarketData(valuation_date=settlement, dirty_price=res1.dirty_price)
    )
    assert abs(res_rt.yield_to_maturity - ytm) <= Decimal("1e-6")
    assert abs(res_rt.clean_price - res1.clean_price) <= Decimal("1e-5")

    # 5. strict monotonicity: higher yield => lower price
    res_up = price_bond(
        ts, MarketData(valuation_date=settlement, yield_to_maturity=ytm + Decimal("0.005"))
    )
    assert res_up.dirty_price < res1.dirty_price


@given(
    coupon_bps=st.integers(min_value=50, max_value=1200),
    years=st.integers(min_value=1, max_value=20),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    dc=st.sampled_from([DayCountConventionName.THIRTY_360_US, DayCountConventionName.THIRTY_E_360]),
)
@settings(max_examples=50)
def test_yield_equals_coupon_implies_par_on_coupon_date(
    coupon_bps: int,
    years: int,
    freq: Frequency,
    dc: DayCountConventionName,
) -> None:
    rate = Decimal(coupon_bps) / Decimal("10000")
    issue = date(2025, 1, 15)
    maturity = date(2025 + years, 1, 15)
    ts = BondTermSheet(
        bond_id="PROP-PAR",
        notional=Decimal("1000"),
        issue_date=issue,
        maturity_date=maturity,
        settlement_date=issue,
        coupon_rate=rate,
        frequency=freq,
        day_count=dc,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res = price_bond(ts, MarketData(valuation_date=issue, yield_to_maturity=rate))
    assert res.accrued_interest == Decimal("0.00000000")
    assert res.clean_price == Decimal("1000.00000000")
