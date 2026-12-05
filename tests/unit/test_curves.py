"""Unit, invariant, and integration tests for zero curves, bootstrapping, Z-spread, and FRNs."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.calendars import BusinessDayConvention
from bondengine.curves import ZeroCurve, bootstrap_zero_curve
from bondengine.daycount import DayCountConventionName
from bondengine.errors import CurveError
from bondengine.models import (
    BondTermSheet,
    BondType,
    CurveInstrumentQuote,
    Frequency,
    MarketData,
    QuoteType,
    ZeroCurvePoint,
)
from bondengine.pricing import price_bond


def test_log_linear_df_interpolation_and_extrapolation() -> None:
    val_date = date(2025, 1, 1)
    curve = ZeroCurve(
        valuation_date=val_date,
        nodes=[
            (Decimal("1"), Decimal("0.95")),
            (Decimal("3"), Decimal("0.85")),
        ],
        day_count=DayCountConventionName.ACT_365F,
    )
    # t=0 => DF=1
    assert curve.discount_factor(val_date) == Decimal("1")
    # t=2 is exact midpoint in log(DF) => sqrt(0.95 * 0.85)
    df_mid = curve.discount_factor_at_time(Decimal("2"))
    expected_mid = (Decimal("0.95") * Decimal("0.85")).sqrt()
    assert abs(df_mid - expected_mid) < Decimal("1e-12")
    # Extrapolation beyond 3Y preserves flat zero rate
    z_3 = -Decimal("0.85").ln() / Decimal("3")
    df_5 = curve.discount_factor_at_time(Decimal("5"))
    assert abs(df_5 - (-z_3 * Decimal("5")).exp()) < Decimal("1e-12")


def test_bootstrap_recovers_par_bonds_exactly() -> None:
    val_date = date(2025, 1, 1)
    quotes = [
        CurveInstrumentQuote(
            maturity_date=date(2025, 7, 1),
            rate=Decimal("0.04"),
            quote_type=QuoteType.DEPOSIT,
            day_count=DayCountConventionName.ACT_365F,
        ),
        CurveInstrumentQuote(
            maturity_date=date(2026, 1, 1),
            rate=Decimal("0.045"),
            quote_type=QuoteType.PAR_BOND,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConventionName.THIRTY_360_US,
        ),
        CurveInstrumentQuote(
            maturity_date=date(2027, 1, 1),
            rate=Decimal("0.05"),
            quote_type=QuoteType.PAR_BOND,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConventionName.THIRTY_360_US,
        ),
    ]
    curve = bootstrap_zero_curve(val_date, quotes)
    assert len(curve.nodes) == 3

    # Pricing the 2Y 5% par bond off this bootstrapped curve must yield par (100.00)
    ts_2y = BondTermSheet(
        bond_id="PAR-2Y",
        notional=Decimal("100"),
        issue_date=val_date,
        maturity_date=date(2027, 1, 1),
        settlement_date=val_date,
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res = price_bond(ts_2y, MarketData(valuation_date=val_date, curve_quotes=tuple(quotes)))
    assert abs(res.clean_price - Decimal("100")) < Decimal("1e-5")
    assert res.z_spread == Decimal("0.00000000")


def test_z_spread_round_trip_and_floating_rate_bond() -> None:
    val_date = date(2025, 1, 15)
    pts = (
        ZeroCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.04")),
        ZeroCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("0.045")),
        ZeroCurvePoint(tenor_years=Decimal("5"), zero_rate=Decimal("0.05")),
    )
    ts = BondTermSheet(
        bond_id="ZSPREAD-BOND",
        notional=Decimal("1000"),
        issue_date=val_date,
        maturity_date=date(2028, 1, 15),
        settlement_date=val_date,
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    # Price with Z-spread = 120 bps
    res_z = price_bond(
        ts,
        MarketData(valuation_date=val_date, zero_points=pts, z_spread=Decimal("0.012")),
    )
    # Now pass that clean price back with the same curve and verify Z-spread is recovered
    res_solve = price_bond(
        ts,
        MarketData(valuation_date=val_date, zero_points=pts, clean_price=res_z.clean_price),
    )
    assert res_solve.z_spread is not None
    assert abs(res_solve.z_spread - Decimal("0.012")) < Decimal("1e-7")

    # Floating rate note projected off the curve + 50 bps spread
    frn = BondTermSheet(
        bond_id="FRN-3Y",
        bond_type=BondType.FLOATING,
        notional=Decimal("1000"),
        issue_date=val_date,
        maturity_date=date(2028, 1, 15),
        settlement_date=val_date,
        coupon_rate=Decimal("0.04"),
        floating_spread=Decimal("0.005"),
        floating_floor=Decimal("0.01"),
        floating_cap=Decimal("0.10"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res_frn = price_bond(
        frn,
        MarketData(
            valuation_date=val_date,
            zero_points=pts,
            floating_index_rate=Decimal("0.042"),
        ),
    )
    assert res_frn.dirty_price > Decimal("950")
    assert res_frn.cash_flows[0].coupon_rate == Decimal("0.04700000")
    assert res_frn.cash_flows[-1].coupon_rate != res_frn.cash_flows[0].coupon_rate


def test_curve_validation_errors() -> None:
    with pytest.raises(CurveError):
        ZeroCurve(date(2025, 1, 1), [])
    with pytest.raises(CurveError):
        ZeroCurve(date(2025, 1, 1), [(Decimal("1"), Decimal("-0.9"))])
    with pytest.raises(CurveError):
        bootstrap_zero_curve(date(2025, 1, 1), [])
