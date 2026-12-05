"""Unit and edge tests for log-linear demand elasticity and optimal pricing."""

from __future__ import annotations

import math
import random
from datetime import date
from decimal import Decimal

import pytest

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCountConventionName
from bondengine.elasticity import find_optimal_price, fit_demand_elasticity
from bondengine.errors import ElasticityError
from bondengine.models import BondTermSheet, ElasticityObservation, Frequency


def test_elasticity_recovers_known_slope_and_optimal_price() -> None:
    # Exact noise-free log-linear data: ln(Q) = 16.0 - 2.5 * ln(P)
    a_true = 16.0
    e_true = -2.5
    obs = [
        ElasticityObservation(
            price=Decimal(str(p)),
            quantity=Decimal(f"{math.exp(a_true + e_true * math.log(p)):.10f}"),
        )
        for p in (95, 97, 99, 101, 103, 105)
    ]
    fit = fit_demand_elasticity(obs)
    assert abs(fit.elasticity - Decimal("-2.5")) < Decimal("1e-6")
    assert abs(fit.intercept - Decimal("16.0")) < Decimal("1e-5")
    assert fit.std_error < Decimal("1e-5")
    assert fit.r_squared > Decimal("0.99999")
    assert fit.revenue_max_defined is True

    # Net-revenue optimum with unit_cost = 60 -> P* = (-2.5 / -1.5) * 60 = 100
    ts = BondTermSheet(
        bond_id="ELAST-BOND",
        notional=Decimal("100"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        settlement_date=date(2025, 1, 15),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    opt = find_optimal_price(fit, unit_cost=Decimal("60"), term_sheet=ts)
    assert abs(opt.optimal_price - Decimal("100")) < Decimal("1e-5")
    assert opt.implied_yield is not None
    assert abs(opt.implied_yield - Decimal("0.06")) < Decimal("1e-6")

    # Target fill check
    target_q = Decimal("200")
    opt_fill = find_optimal_price(fit, target_fill=target_q)
    assert abs(opt_fill.expected_quantity - target_q) < Decimal("1e-3")


def test_elasticity_noisy_synthetic_ci_contains_true_e() -> None:
    rng = random.Random(2025)
    a_true = 14.0
    e_true = -1.8
    obs: list[ElasticityObservation] = []
    for p in range(90, 115):
        noise = rng.gauss(0.0, 0.03)
        q = math.exp(a_true + e_true * math.log(p) + noise)
        obs.append(ElasticityObservation(price=Decimal(p), quantity=Decimal(f"{q:.6f}")))

    fit = fit_demand_elasticity(obs)
    assert fit.ci_lower_95 <= Decimal(str(e_true)) <= fit.ci_upper_95
    assert fit.std_error > Decimal("0")


def test_elasticity_inelastic_and_error_cases() -> None:
    # Inelastic demand: e = -0.5 > -1 => revenue_max_defined is False
    obs_inelastic = [
        ElasticityObservation(
            price=Decimal(str(p)),
            quantity=Decimal(f"{math.exp(8.0 - 0.5 * math.log(p)):.8f}"),
        )
        for p in (96, 98, 100, 102, 104)
    ]
    fit = fit_demand_elasticity(obs_inelastic)
    assert abs(fit.elasticity - Decimal("-0.5")) < Decimal("1e-6")
    assert fit.revenue_max_defined is False

    with pytest.raises(ElasticityError):
        find_optimal_price(fit, unit_cost=Decimal("80"))
    with pytest.raises(ElasticityError):
        find_optimal_price(fit)

    # Target fill still works for inelastic demand
    fill_res = find_optimal_price(fit, target_fill=Decimal("300"))
    assert fill_res.optimal_price > Decimal("0")

    # Too few observations (< 3)
    with pytest.raises(ElasticityError):
        fit_demand_elasticity(obs_inelastic[:2])

    # Collinear prices
    collinear = [
        ElasticityObservation(price=Decimal("100"), quantity=Decimal("10")),
        ElasticityObservation(price=Decimal("100"), quantity=Decimal("12")),
        ElasticityObservation(price=Decimal("100"), quantity=Decimal("15")),
    ]
    with pytest.raises(ElasticityError):
        fit_demand_elasticity(collinear)

    # Non-positive inputs
    with pytest.raises(ElasticityError):
        fit_demand_elasticity(
            [
                ElasticityObservation(price=Decimal("0"), quantity=Decimal("10")),
                ElasticityObservation(price=Decimal("100"), quantity=Decimal("10")),
                ElasticityObservation(price=Decimal("101"), quantity=Decimal("9")),
            ]
        )
