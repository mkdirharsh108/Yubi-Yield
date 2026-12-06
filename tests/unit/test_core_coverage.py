"""Targeted unit tests for core branch coverage across bondengine."""

from __future__ import annotations

import logging
from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from pydantic import ValidationError

from bondengine.batch.vectorized import price_bonds_vectorized
from bondengine.calendars import BusinessDayConvention, resolve_calendar
from bondengine.curves import ZeroCurve, bootstrap_zero_curve
from bondengine.daycount import DayCountConventionName
from bondengine.elasticity import (
    find_optimal_price,
    fit_demand_elasticity,
    predict_quantity,
    student_t_critical_95,
)
from bondengine.errors import (
    CurveError,
    ElasticityError,
    InvalidDateRangeError,
    ScheduleError,
    SolverError,
)
from bondengine.errors import (
    ValidationError as DomainValidationError,
)
from bondengine.logging_utils import StructuredFormatter, get_logger
from bondengine.models import (
    BondTermSheet,
    BondType,
    CallPutScheduleItem,
    CurveInstrumentQuote,
    ElasticityObservation,
    Frequency,
    MarketData,
    OptionType,
    QuoteType,
)
from bondengine.precision import to_decimal
from bondengine.pricing import price_bond, solve_monotone_root
from bondengine.schedule import generate_schedule


def test_precision_and_logging() -> None:
    assert to_decimal(5) == Decimal("5")
    assert to_decimal(0.25) == Decimal("0.25")
    with pytest.raises(ValueError):
        to_decimal(float("nan"))
    with pytest.raises(ValueError):
        to_decimal(Decimal("Infinity"))
    with pytest.raises(TypeError):
        to_decimal([1, 2])  # type: ignore[arg-type]

    get_logger("bondengine.test")
    rec = logging.LogRecord(
        name="bondengine.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="priced",
        args=(),
        exc_info=None,
    )
    rec.structured = {"bond_id": "X1", "price": "100"}
    formatted = StructuredFormatter().format(rec)
    assert '"bond_id": "X1"' in formatted


def test_term_sheet_and_schedule_additional_branches() -> None:
    # Explicit first_coupon_date & penultimate_coupon_date & adjust_accrual_periods
    ts = BondTermSheet(
        bond_id="EXPLICIT-STUBS",
        issue_date=date(2025, 1, 10),
        maturity_date=date(2027, 2, 10),
        settlement_date=date(2025, 1, 15),
        first_coupon_date=date(2025, 6, 1),
        penultimate_coupon_date=date(2026, 12, 1),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        adjust_accrual_periods=True,
        holidays=(date(2025, 6, 2),),
    )
    sched = generate_schedule(ts)
    assert sched.periods[0].is_stub is True
    assert sched.periods[-1].is_stub is True

    # NONE calendar with custom holidays
    cal = resolve_calendar("NONE", extra_holidays=[date(2025, 5, 1)])
    assert cal.is_holiday(date(2025, 5, 1))
    assert resolve_calendar("MY_CUSTOM", extra_holidays=[date(2025, 5, 1)]).is_holiday(
        date(2025, 5, 1)
    )

    with pytest.raises(ValidationError):
        BondTermSheet(issue_date=date(2025, 1, 1), maturity_date=date(2026, 1, 1), currency="US1")
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            floating_floor=Decimal("0.05"),
            floating_cap=Decimal("0.03"),
        )
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_rate=Decimal("15"),
        )
    with pytest.raises(InvalidDateRangeError):
        ts_bad = BondTermSheet(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2025, 1, 10),
            settlement_lag=10,
        )
        generate_schedule(ts_bad, valuation_date=date(2025, 1, 8))

    # Collision check in ScheduleError when adjust_accrual_periods collapses tiny stub
    with pytest.raises(ScheduleError):
        ts_col = BondTermSheet(
            issue_date=date(2025, 1, 3),
            maturity_date=date(2025, 1, 5),
            settlement_date=date(2025, 1, 3),
            first_coupon_date=date(2025, 1, 4),  # Sat -> Following Mon collides with maturity
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.ANNUAL,
            business_day_convention=BusinessDayConvention.FOLLOWING,
        )
        generate_schedule(ts_col)


def test_curves_zero_quote_and_error_branches() -> None:
    val = date(2025, 1, 1)
    curve = bootstrap_zero_curve(
        val,
        [
            CurveInstrumentQuote(
                maturity_date=date(2026, 1, 1),
                rate=Decimal("0.045"),
                quote_type=QuoteType.ZERO,
            )
        ],
    )
    assert curve.zero_rate(val) == Decimal("0")
    assert abs(curve.zero_rate(date(2026, 1, 1)) - Decimal("0.045")) < Decimal("1e-7")
    with pytest.raises(CurveError):
        curve.forward_rate(date(2026, 1, 1), date(2025, 6, 1), Decimal("0.5"))
    with pytest.raises(CurveError):
        ZeroCurve(val, [(Decimal("1"), Decimal("0.95")), (Decimal("1"), Decimal("0.94"))])


def test_pricing_floating_puttable_and_vectorized_yield_solve() -> None:
    # Floating bond without curve (uses floating_index_rate + spread, clamped by cap)
    frn = BondTermSheet(
        bond_id="FRN-FLAT",
        bond_type=BondType.FLOATING,
        notional=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.04"),
        floating_spread=Decimal("0.02"),
        floating_cap=Decimal("0.055"),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res_frn = price_bond(
        frn,
        MarketData(
            valuation_date=date(2025, 1, 1),
            floating_index_rate=Decimal("0.05"),
            yield_to_maturity=Decimal("0.055"),
        ),
    )
    assert res_frn.cash_flows[0].coupon_rate == Decimal("0.05500000")
    assert res_frn.clean_price == Decimal("100.00000000")

    # Puttable bond exercise yields
    put_ts = BondTermSheet(
        bond_id="PUT-BOND",
        notional=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.04"),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        call_put_schedule=(
            CallPutScheduleItem(
                exercise_date=date(2026, 1, 1),
                option_type=OptionType.PUT,
                strike_price_pct=Decimal("100"),
            ),
        ),
    )
    res_put = price_bond(
        put_ts, MarketData(valuation_date=date(2025, 1, 1), clean_price=Decimal("95"))
    )
    assert len(res_put.exercise_yields) == 1
    assert res_put.yield_to_worst == res_put.yield_to_maturity

    with pytest.raises(DomainValidationError):
        price_bond(put_ts, MarketData(valuation_date=date(2025, 1, 1)))
    with pytest.raises(SolverError):
        solve_monotone_root(
            lambda x: (Decimal("10"), Decimal("-1")),
            Decimal("0"),
            Decimal("0"),
            Decimal("1"),
        )

    # Vectorized near-zero yield & target_dirty_price solver
    v_res = price_bonds_vectorized(
        notional=np.array([100.0, 100.0]),
        coupon_cash=np.array([2.5, 0.0]),
        accrued_interest=np.array([0.0, 0.0]),
        n_periods=np.array([4, 1]),
        w_frac=np.array([1.0, 4.0]),
        freq=np.array([2.0, 2.0]),
        is_zero=np.array([False, True]),
        ytm=np.array([0.000001, 0.05]),
    )
    v_rt = price_bonds_vectorized(
        notional=np.array([100.0, 100.0]),
        coupon_cash=np.array([2.5, 0.0]),
        accrued_interest=np.array([0.0, 0.0]),
        n_periods=np.array([4, 1]),
        w_frac=np.array([1.0, 4.0]),
        freq=np.array([2.0, 2.0]),
        is_zero=np.array([False, True]),
        target_dirty_price=v_res.dirty_price,
    )
    assert np.allclose(v_rt.yield_to_maturity, np.array([0.000001, 0.05]), atol=1e-7)


def test_elasticity_additional_branches() -> None:
    assert student_t_critical_95(3000) == Decimal("1.95996398")
    with pytest.raises(ElasticityError):
        student_t_critical_95(0)
    obs = [
        ElasticityObservation(price=Decimal("95"), quantity=Decimal("1500")),
        ElasticityObservation(price=Decimal("100"), quantity=Decimal("1300")),
        ElasticityObservation(price=Decimal("105"), quantity=Decimal("1120")),
    ]
    fit = fit_demand_elasticity(obs)
    with pytest.raises(ElasticityError):
        predict_quantity(fit, Decimal("0"))
    clamped = find_optimal_price(fit, unit_cost=Decimal("60"), min_price=Decimal("105"))
    assert clamped.optimal_price == Decimal("105.00000000")
    bounded = find_optimal_price(fit, min_price=Decimal("98"))
    assert bounded.optimal_price == Decimal("98.00000000")
