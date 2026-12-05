"""High-level bond pricing, yield solver, Z-spread, and option-adjusted yield API."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.errors import SolverError, ValidationError
from bondengine.models.enums import OptionType
from bondengine.models.results import CashFlowItem, ExerciseYieldResult, PricingResult
from bondengine.precision import (
    HUNDRED,
    ONE,
    ZERO,
    decimal_context,
    round_df,
    round_metric,
    round_money,
    round_rate,
)
from bondengine.pricing.cashflows import ProjectedSchedule, project_cash_flows
from bondengine.pricing.risk import compute_risk_metrics, price_and_deriv_from_yield
from bondengine.pricing.solver import solve_monotone_root
from bondengine.schedule import generate_schedule

if TYPE_CHECKING:
    from datetime import date

    from bondengine.calendars import HolidayCalendar
    from bondengine.models.market_data import MarketData
    from bondengine.models.term_sheet import BondTermSheet
    from bondengine.pricing.protocol import DiscountCurve


def _yield_lower_bound(freq: int) -> Decimal:
    """Strictly valid lower bound y > -freq so (1 + y/freq) > 0."""
    return Decimal(-freq) + Decimal("0.000001")


def yield_from_dirty_price(
    projected: ProjectedSchedule,
    target_dirty_price: Decimal,
    initial_guess: Decimal = Decimal("0.05"),
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> Decimal:
    """Solve for yield-to-maturity (or exercise) given a projected schedule and dirty price."""
    if not projected.cash_flows:
        raise ValidationError("Cannot solve yield for bond with no remaining cash flows")
    if target_dirty_price <= ZERO:
        raise ValidationError(f"Target dirty price must be positive, got {target_dirty_price}")

    freq = projected.compounding_freq
    lower = _yield_lower_bound(freq)
    scale_tol = tol * max(ONE, target_dirty_price)

    def _fn(y: Decimal) -> tuple[Decimal, Decimal]:
        p, dp, _, _ = price_and_deriv_from_yield(projected.cash_flows, y, freq)
        return p - target_dirty_price, dp

    return solve_monotone_root(
        fn_and_deriv=_fn,
        initial_guess=initial_guess,
        lower_bound=lower,
        tol=scale_tol,
        max_iter=max_iter,
    )


def solve_z_spread(
    projected: ProjectedSchedule,
    curve: DiscountCurve,
    target_dirty_price: Decimal,
    initial_guess: Decimal = ZERO,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> Decimal:
    """Solve for constant continuously compounded Z-spread over a zero curve.

    Formula:
        DF_spread(t_j) = DF_curve(payment_date_j) * exp(-z * t_j)
        sum_j CF_j * DF_spread(t_j) == target_dirty_price
    """
    if target_dirty_price <= ZERO:
        raise ValidationError(f"Target dirty price must be positive, got {target_dirty_price}")

    scale_tol = tol * max(ONE, target_dirty_price)
    base_dfs = [curve.discount_factor(cf.payment_date) for cf in projected.cash_flows]

    def _fn(z: Decimal) -> tuple[Decimal, Decimal]:
        with decimal_context():
            pv_sum = ZERO
            dpv_dz = ZERO
            for cf, df0 in zip(projected.cash_flows, base_dfs, strict=True):
                exp_factor = (-z * cf.time_years).exp()
                pv = cf.total_cash_flow * df0 * exp_factor
                pv_sum += pv
                dpv_dz -= cf.time_years * pv
            return pv_sum - target_dirty_price, dpv_dz

    return solve_monotone_root(
        fn_and_deriv=_fn,
        initial_guess=initial_guess,
        lower_bound=Decimal("-0.99"),
        upper_bound=Decimal("5.0"),
        tol=scale_tol,
        max_iter=max_iter,
    )


def _price_from_curve(
    projected: ProjectedSchedule,
    curve: DiscountCurve,
    z_spread: Decimal,
) -> tuple[Decimal, tuple[Decimal, ...], tuple[Decimal, ...]]:
    """Discount cash flows off a zero curve plus optional continuous Z-spread."""
    with decimal_context():
        dirty = ZERO
        dfs: list[Decimal] = []
        pvs: list[Decimal] = []
        for cf in projected.cash_flows:
            df0 = curve.discount_factor(cf.payment_date)
            df = df0 * ((-z_spread * cf.time_years).exp()) if z_spread != ZERO else df0
            pv = cf.total_cash_flow * df
            dirty += pv
            dfs.append(df)
            pvs.append(pv)
        return dirty, tuple(dfs), tuple(pvs)


def _compute_exercise_yields(
    term_sheet: BondTermSheet,
    schedule_calendar: HolidayCalendar | None,
    valuation_date: date | None,
    curve: DiscountCurve | None,
    floating_index_rate: Decimal | None,
    dirty_price: Decimal,
    ytm: Decimal,
    tol: Decimal,
    max_iter: int,
) -> tuple[
    tuple[ExerciseYieldResult, ...],
    Decimal | None,
    date | None,
    OptionType | None,
]:
    """Compute YTC / YTP for all future exercise dates and derive Yield to Worst."""
    from bondengine.schedule import generate_schedule

    sched = generate_schedule(term_sheet, valuation_date=valuation_date, calendar=schedule_calendar)
    results: list[ExerciseYieldResult] = []
    for opt in term_sheet.call_put_schedule:
        if opt.exercise_date <= sched.settlement_date:
            continue
        opt_proj = project_cash_flows(
            term_sheet=term_sheet,
            schedule=sched,
            curve=curve,
            floating_index_rate=floating_index_rate,
            truncate_date=opt.exercise_date,
            redemption_price_pct=opt.strike_price_pct,
        )
        y_ex = yield_from_dirty_price(
            opt_proj,
            target_dirty_price=dirty_price,
            initial_guess=ytm,
            tol=tol,
            max_iter=max_iter,
        )
        results.append(
            ExerciseYieldResult(
                exercise_date=opt.exercise_date,
                option_type=opt.option_type,
                strike_price_pct=opt.strike_price_pct,
                yield_to_exercise=round_rate(y_ex),
            )
        )

    if not results:
        return (), None, None, None

    # Yield-to-Worst: lowest yield among YTM and issuer-callable exercise yields.
    # For pure puttable bonds without calls, YTM is the baseline worst yield unless
    # calls exist (buyer holds the put option).
    worst_y = round_rate(ytm)
    worst_date: date | None = term_sheet.maturity_date
    worst_type: OptionType | None = None

    for item in results:
        if item.option_type == OptionType.CALL and item.yield_to_exercise < worst_y:
            worst_y = item.yield_to_exercise
            worst_date = item.exercise_date
            worst_type = item.option_type

    return tuple(results), worst_y, worst_date, worst_type


def price_bond(
    term_sheet: BondTermSheet,
    market_data: MarketData,
    curve: DiscountCurve | None = None,
    calendar: HolidayCalendar | None = None,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> PricingResult:
    """Price a bond deterministically from its term sheet and market data.

    Pricing precedence:
        1. If ``market_data.yield_to_maturity`` is provided, price off that YTM
           (and solve Z-spread if ``curve`` is also provided).
        2. Else if ``market_data.clean_price`` or ``market_data.dirty_price`` is provided,
           solve YTM (and Z-spread if ``curve`` is provided).
        3. Else if ``curve`` is provided, discount directly off the zero curve + optional
           ``market_data.z_spread`` and imply YTM from the resulting dirty price.
    """
    if curve is None and (market_data.curve_quotes or market_data.zero_points):
        from bondengine.curves import build_zero_curve

        curve = build_zero_curve(market_data)

    sched = generate_schedule(
        term_sheet, valuation_date=market_data.valuation_date, calendar=calendar
    )
    projected = project_cash_flows(
        term_sheet=term_sheet,
        schedule=sched,
        curve=curve,
        floating_index_rate=market_data.floating_index_rate,
    )

    if not projected.cash_flows:
        raise ValidationError("Bond has no cash flows remaining after settlement date")

    freq = projected.compounding_freq
    accrued_raw = projected.accrued_interest
    accrued_out = round_money(accrued_raw)

    z_spread_out: Decimal | None = None
    initial_guess = term_sheet.coupon_rate if term_sheet.coupon_rate > ZERO else Decimal("0.05")

    if market_data.yield_to_maturity is not None:
        ytm_raw = market_data.yield_to_maturity
        if ONE + ytm_raw / Decimal(freq) <= ZERO:
            raise ValidationError(
                f"Yield {ytm_raw} violates 1 + y/freq > 0 for frequency {freq}"
            )
        dirty_raw, _, dfs_raw, pvs_raw = price_and_deriv_from_yield(
            projected.cash_flows, ytm_raw, freq
        )
        dirty_out = round_money(dirty_raw)
        clean_out = dirty_out - accrued_out
        if curve is not None:
            z_spread_out = round_rate(
                solve_z_spread(projected, curve, dirty_raw, tol=tol, max_iter=max_iter)
            )
    elif market_data.dirty_price is not None or market_data.clean_price is not None:
        if market_data.dirty_price is not None:
            dirty_raw = market_data.dirty_price
            dirty_out = round_money(dirty_raw)
            clean_out = dirty_out - accrued_out
        else:
            assert market_data.clean_price is not None
            clean_out = round_money(market_data.clean_price)
            dirty_out = clean_out + accrued_out
            dirty_raw = market_data.clean_price + accrued_raw

        if dirty_raw <= ZERO:
            raise ValidationError(f"Implied dirty price must be positive, got {dirty_raw}")

        ytm_raw = yield_from_dirty_price(
            projected, dirty_raw, initial_guess=initial_guess, tol=tol, max_iter=max_iter
        )
        _, _, dfs_raw, pvs_raw = price_and_deriv_from_yield(projected.cash_flows, ytm_raw, freq)
        if curve is not None:
            z_spread_out = round_rate(
                solve_z_spread(projected, curve, dirty_raw, tol=tol, max_iter=max_iter)
            )
    elif curve is not None:
        z_in = market_data.z_spread if market_data.z_spread is not None else ZERO
        dirty_raw, dfs_raw, pvs_raw = _price_from_curve(projected, curve, z_in)
        dirty_out = round_money(dirty_raw)
        clean_out = dirty_out - accrued_out
        ytm_raw = yield_from_dirty_price(
            projected, dirty_raw, initial_guess=initial_guess, tol=tol, max_iter=max_iter
        )
        z_spread_out = round_rate(z_in)
    else:
        raise ValidationError(
            "MarketData must supply yield_to_maturity, clean_price, dirty_price, or a zero curve"
        )

    risk = compute_risk_metrics(projected.cash_flows, ytm_raw, freq, dirty_raw, pvs_raw)

    with decimal_context():
        rem_notional = projected.remaining_notional
        clean_pct = round_money(clean_out * HUNDRED / rem_notional)
        dirty_pct = round_money(dirty_out * HUNDRED / rem_notional)

    cf_items = tuple(
        CashFlowItem(
            period_index=cf.period_index,
            accrual_start=cf.accrual_start,
            accrual_end=cf.accrual_end,
            payment_date=cf.payment_date,
            ex_coupon_date=cf.ex_coupon_date,
            is_ex_coupon=cf.is_ex_coupon,
            is_stub=cf.is_stub,
            coupon_rate=round_rate(cf.coupon_rate),
            accrual_factor=round_rate(cf.accrual_factor),
            coupon_amount=round_money(cf.coupon_amount),
            principal_amount=round_money(cf.principal_amount),
            total_cash_flow=round_money(cf.total_cash_flow),
            discount_factor=round_df(df),
            pv=round_money(pv),
        )
        for cf, df, pv in zip(projected.cash_flows, dfs_raw, pvs_raw, strict=True)
    )

    if not term_sheet.call_put_schedule:
        ex_yields: tuple[ExerciseYieldResult, ...] = ()
        ytw: Decimal | None = None
        worst_date: date | None = None
        worst_type: OptionType | None = None
    else:
        ex_yields, ytw, worst_date, worst_type = _compute_exercise_yields(
            term_sheet=term_sheet,
            schedule_calendar=calendar,
            valuation_date=market_data.valuation_date,
            curve=curve,
            floating_index_rate=market_data.floating_index_rate,
            dirty_price=dirty_raw,
            ytm=ytm_raw,
            tol=tol,
            max_iter=max_iter,
        )

    return PricingResult(
        bond_id=term_sheet.bond_id,
        settlement_date=projected.settlement_date,
        remaining_notional=round_money(projected.remaining_notional),
        clean_price=clean_out,
        dirty_price=dirty_out,
        accrued_interest=accrued_out,
        clean_price_pct=clean_pct,
        dirty_price_pct=dirty_pct,
        yield_to_maturity=round_rate(ytm_raw),
        macaulay_duration=round_metric(risk.macaulay_duration),
        modified_duration=round_metric(risk.modified_duration),
        convexity=round_metric(risk.convexity),
        dv01=round_metric(risk.dv01),
        z_spread=z_spread_out,
        yield_to_worst=ytw,
        worst_exercise_date=worst_date,
        worst_option_type=worst_type,
        exercise_yields=ex_yields,
        cash_flows=cf_items,
    )


__all__ = [
    "SolverError",
    "price_bond",
    "solve_z_spread",
    "yield_from_dirty_price",
]
