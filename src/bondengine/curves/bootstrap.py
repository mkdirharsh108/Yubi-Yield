"""Zero-curve bootstrapping from market deposit, zero, par-swap, and par-bond quotes."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.curves.zero_curve import ZeroCurve
from bondengine.daycount import DayCountConventionName, get_day_count
from bondengine.errors import CurveError
from bondengine.models.enums import Frequency
from bondengine.models.market_data import CurveInstrumentQuote, MarketData, QuoteType
from bondengine.precision import ONE, ZERO, decimal_context
from bondengine.pricing.solver import solve_monotone_root
from bondengine.schedule.generator import add_months

if TYPE_CHECKING:
    from collections.abc import Sequence


def _par_coupon_dates(
    valuation_date: date,
    maturity_date: date,
    frequency: Frequency,
) -> list[date]:
    """Generate unadjusted coupon dates backward from maturity to valuation_date."""
    if frequency == Frequency.ZERO:
        return [maturity_date]
    step = 12 // int(frequency)
    dates: list[date] = [maturity_date]
    k = 1
    while True:
        prev_d = add_months(maturity_date, -k * step, eom=False)
        if prev_d <= valuation_date:
            break
        dates.append(prev_d)
        k += 1
    dates.reverse()
    return dates


def _solve_par_pillar_df(
    valuation_date: date,
    existing_pillars: list[tuple[Decimal, Decimal]],
    target_t_curve: Decimal,
    pay_dates: list[date],
    coupon_rate: Decimal,
    q_dc_name: DayCountConventionName,
    curve_dc_name: DayCountConventionName,
) -> Decimal:
    """Solve for DF(T) so a par bond/swap prices to 1.0 under log-linear DF interpolation."""
    q_dc = get_day_count(q_dc_name)
    curve_dc = get_day_count(curve_dc_name)

    prev_curve = (
        ZeroCurve(valuation_date, existing_pillars, day_count=curve_dc_name)
        if existing_pillars
        else None
    )
    prev_t = existing_pillars[-1][0] if existing_pillars else ZERO
    prev_log_df = existing_pillars[-1][1].ln() if existing_pillars else ZERO

    # Precompute coupon cash flows and curve tenors
    flows: list[tuple[Decimal, Decimal]] = []
    prev_d = valuation_date
    for idx, c_date in enumerate(pay_dates):
        alpha_i = q_dc.year_fraction(prev_d, c_date)
        cf_i = coupon_rate * alpha_i + (ONE if idx == len(pay_dates) - 1 else ZERO)
        t_i = curve_dc.year_fraction(valuation_date, c_date)
        flows.append((t_i, cf_i))
        prev_d = c_date

    # Separate fixed PVs (t_i <= prev_t) from PVs depending on DF(T) (prev_t < t_i <= T)
    fixed_pv = ZERO
    var_flows: list[tuple[Decimal, Decimal]] = []  # (weight in [0, 1], cf)
    for t_i, cf_i in flows:
        if prev_curve is not None and t_i <= prev_t:
            fixed_pv += cf_i * prev_curve.discount_factor_at_time(t_i)
        else:
            span = target_t_curve - prev_t
            w = (t_i - prev_t) / span if span > ZERO else ONE
            var_flows.append((w, cf_i))

    def _pv_minus_par_and_deriv(z: Decimal) -> tuple[Decimal, Decimal]:
        with decimal_context():
            log_df_t = -z * target_t_curve
            pv_sum = fixed_pv
            dpv_dz = ZERO
            for w, cf_i in var_flows:
                log_df_i = prev_log_df + w * (log_df_t - prev_log_df)
                pv_i = cf_i * log_df_i.exp()
                pv_sum += pv_i
                dpv_dz += pv_i * (-w * target_t_curve)
            return pv_sum - ONE, dpv_dz

    z_star = solve_monotone_root(
        fn_and_deriv=_pv_minus_par_and_deriv,
        initial_guess=coupon_rate if coupon_rate > ZERO else Decimal("0.04"),
        lower_bound=Decimal("-0.50"),
        upper_bound=Decimal("2.00"),
        tol=Decimal("1e-14"),
        max_iter=100,
    )
    with decimal_context():
        return (-z_star * target_t_curve).exp()


def bootstrap_zero_curve(
    valuation_date: date,
    quotes: Sequence[CurveInstrumentQuote],
    curve_day_count: DayCountConventionName = DayCountConventionName.ACT_365F,
) -> ZeroCurve:
    """Bootstrap a deterministic ZeroCurve from sorted market quotes.

    Formulas:
        - DEPOSIT:  DF(T) = 1 / (1 + r * alpha(t_0, T))
        - ZERO:     DF(T) = exp(-r * alpha(t_0, T))
        - PAR_BOND / PAR_SWAP:
            Solves self-consistently for DF(T) under log-linear DF interpolation so
            sum_i (r * alpha_i * DF(t_i)) + DF(T) == 1.
    """
    if not quotes:
        raise CurveError("Cannot bootstrap zero curve from empty quote sequence")

    curve_dc = get_day_count(curve_day_count)
    sorted_quotes = sorted(quotes, key=lambda q: q.maturity_date)

    pillars: list[tuple[Decimal, Decimal]] = []

    with decimal_context():
        for q in sorted_quotes:
            if q.maturity_date <= valuation_date:
                raise CurveError(
                    f"Quote maturity {q.maturity_date} must follow valuation_date {valuation_date}"
                )
            t_curve = curve_dc.year_fraction(valuation_date, q.maturity_date)
            q_dc = get_day_count(q.day_count)

            if q.quote_type == QuoteType.DEPOSIT:
                alpha = q_dc.year_fraction(valuation_date, q.maturity_date)
                denom = ONE + q.rate * alpha
                if denom <= ZERO:
                    raise CurveError(f"Non-positive deposit denominator at {q.maturity_date}")
                df = ONE / denom
            elif q.quote_type == QuoteType.ZERO:
                alpha = q_dc.year_fraction(valuation_date, q.maturity_date)
                df = (-q.rate * alpha).exp()
            elif q.quote_type in (QuoteType.PAR_BOND, QuoteType.PAR_SWAP):
                pay_dates = _par_coupon_dates(valuation_date, q.maturity_date, q.frequency)
                df = _solve_par_pillar_df(
                    valuation_date=valuation_date,
                    existing_pillars=pillars,
                    target_t_curve=t_curve,
                    pay_dates=pay_dates,
                    coupon_rate=q.rate,
                    q_dc_name=q.day_count,
                    curve_dc_name=curve_day_count,
                )
            else:
                raise CurveError(f"Unsupported quote_type: {q.quote_type!r}")

            if df <= ZERO:
                raise CurveError(f"Bootstrapped non-positive DF={df} at {q.maturity_date}")
            pillars.append((t_curve, df))

    return ZeroCurve(valuation_date=valuation_date, nodes=pillars, day_count=curve_day_count)


def build_zero_curve(market_data: MarketData) -> ZeroCurve | None:
    """Build a ZeroCurve from explicit zero_points or bootstrapped curve_quotes, if present."""
    if market_data.zero_points:
        with decimal_context():
            nodes: list[tuple[Decimal, Decimal]] = []
            for pt in market_data.zero_points:
                if pt.discount_factor is not None:
                    df = pt.discount_factor
                else:
                    assert pt.zero_rate is not None
                    df = (-pt.zero_rate * pt.tenor_years).exp()
                nodes.append((pt.tenor_years, df))
            return ZeroCurve(
                valuation_date=market_data.valuation_date,
                nodes=nodes,
                day_count=market_data.curve_day_count,
            )

    if market_data.curve_quotes:
        return bootstrap_zero_curve(
            valuation_date=market_data.valuation_date,
            quotes=market_data.curve_quotes,
            curve_day_count=market_data.curve_day_count,
        )

    return None
