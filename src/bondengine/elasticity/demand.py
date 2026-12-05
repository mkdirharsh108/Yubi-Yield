"""Log-linear demand elasticity estimation (OLS) and optimal price/yield solver."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.errors import ElasticityError
from bondengine.models.market_data import MarketData
from bondengine.models.results import (
    ElasticityFitResult,
    ElasticityObservation,
    OptimalPriceResult,
)
from bondengine.precision import ONE, ZERO, decimal_context, round_metric, round_money, round_rate
from bondengine.pricing import price_bond

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bondengine.models.term_sheet import BondTermSheet


def _student_t_pdf(t: float, df: int) -> float:
    c = math.exp(math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df)) / math.sqrt(df * math.pi)
    return float(c * ((1.0 + (t * t) / df) ** (-0.5 * (df + 1))))


def _student_t_cdf_0_to_x(x: float, df: int, steps: int = 200) -> float:
    """Integrate symmetric Student-t PDF from 0 to x using composite Simpson's rule."""
    if x <= 0.0:
        return 0.5
    h = x / steps
    total = _student_t_pdf(0.0, df) + _student_t_pdf(x, df)
    for i in range(1, steps):
        coeff = 4.0 if (i % 2 == 1) else 2.0
        total += coeff * _student_t_pdf(i * h, df)
    return 0.5 + (h / 3.0) * total


def student_t_critical_95(df: int) -> Decimal:
    """Compute exact two-sided 95% Student-t critical value t_{0.975, df}."""
    if df <= 0:
        raise ElasticityError(f"Degrees of freedom must be positive, got {df}")
    if df > 2000:
        return Decimal("1.95996398")
    lo, hi = 1.9, 13.0
    target = 0.975
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf_0_to_x(mid, df) < target:
            lo = mid
        else:
            hi = mid
    return Decimal(str(0.5 * (lo + hi)))


def fit_demand_elasticity(observations: Sequence[ElasticityObservation]) -> ElasticityFitResult:
    """Fit log-linear demand ``ln(Q) = a + e * ln(P)`` via deterministic OLS.

    Returns intercept ``a``, price elasticity ``e``, OLS standard error of ``e``,
    two-sided 95% Student-t confidence interval, and R^2.
    Handles ``e >= -1`` gracefully by flagging ``revenue_max_defined = False``.
    Raises ``ElasticityError`` on insufficient data (< 3 points), non-positive P/Q,
    or collinear price inputs (zero variance in ln(P)).
    """
    n = len(observations)
    if n < 3:
        raise ElasticityError(
            f"Insufficient data: at least 3 observations are required for OLS with CI, got {n}"
        )

    # Sort deterministically so summation order never depends on input permutation
    sorted_obs = sorted(observations, key=lambda obs: (obs.price, obs.quantity))

    with decimal_context():
        xs: list[Decimal] = []
        ys: list[Decimal] = []
        for obs in sorted_obs:
            if obs.price <= ZERO or obs.quantity <= ZERO:
                raise ElasticityError(
                    f"Price and quantity must be strictly positive, got "
                    f"P={obs.price}, Q={obs.quantity}"
                )
            xs.append(obs.price.ln())
            ys.append(obs.quantity.ln())

        n_dec = Decimal(n)
        x_mean = sum(xs, ZERO) / n_dec
        y_mean = sum(ys, ZERO) / n_dec

        s_xx = ZERO
        s_xy = ZERO
        s_yy = ZERO
        for x_i, y_i in zip(xs, ys, strict=True):
            dx = x_i - x_mean
            dy = y_i - y_mean
            s_xx += dx * dx
            s_xy += dx * dy
            s_yy += dy * dy

        if s_xx <= Decimal("1e-18"):
            raise ElasticityError(
                "Collinear price observations: variance of ln(P) is zero; "
                "cannot identify elasticity"
            )

        elasticity = s_xy / s_xx
        intercept = y_mean - elasticity * x_mean

        rss = ZERO
        for x_i, y_i in zip(xs, ys, strict=True):
            resid = y_i - (intercept + elasticity * x_i)
            rss += resid * resid

        df = n - 2
        s2 = rss / Decimal(df)
        std_err = (s2 / s_xx).sqrt()
        t_crit = student_t_critical_95(df)
        margin = t_crit * std_err
        ci_lo = elasticity - margin
        ci_hi = elasticity + margin

        r_sq = ONE if s_yy <= Decimal("1e-24") else ONE - (rss / s_yy)
        r_sq = max(ZERO, min(ONE, r_sq))

        rev_max_defined = elasticity < Decimal("-1")
        if rev_max_defined:
            note = "Elastic demand (e < -1): interior profit/net-revenue optimum is defined."
        else:
            note = (
                "Inelastic or unit-elastic demand (e >= -1): unconstrained revenue maximization "
                "is undefined because revenue R(P) = P*Q(P) grows monotonically with price."
            )

        return ElasticityFitResult(
            n_observations=n,
            intercept=round_metric(intercept),
            elasticity=round_metric(elasticity),
            std_error=round_metric(std_err),
            ci_lower_95=round_metric(ci_lo),
            ci_upper_95=round_metric(ci_hi),
            r_squared=round_metric(r_sq),
            revenue_max_defined=rev_max_defined,
            note=note,
        )


def predict_quantity(fit: ElasticityFitResult, price: Decimal) -> Decimal:
    """Predict expected fill quantity Q(P) = exp(a + e * ln(P))."""
    if price <= ZERO:
        raise ElasticityError(f"Price must be positive, got {price}")
    with decimal_context():
        return (fit.intercept + fit.elasticity * price.ln()).exp()


def find_optimal_price(
    fit: ElasticityFitResult,
    target_fill: Decimal | None = None,
    unit_cost: Decimal | None = None,
    min_price: Decimal | None = None,
    max_price: Decimal | None = None,
    term_sheet: BondTermSheet | None = None,
    market_data: MarketData | None = None,
) -> OptimalPriceResult:
    """Compute optimal price (and implied bond yield if term_sheet is supplied).

    Modes:
        1. ``target_fill`` provided: solves ``ln(Q_target) = a + e * ln(P)`` for ``P``.
        2. ``unit_cost`` provided (net-revenue / markup maximization ``(P - C) * Q(P)``):
           Requires ``e < -1``; exact analytical optimum ``P* = (e / (e + 1)) * C``,
           clamped to ``[min_price, max_price]`` if supplied.
        3. Gross revenue maximization ``R(P) = P * Q(P)`` over ``[min_price, max_price]``:
           When ``e >= -1``, raises ``ElasticityError`` if unconstrained (or if ``e >= -1``
           is flagged undefined); when ``e < -1`` and ``min_price`` is given, returns
           ``min_price``.
    """
    e = fit.elasticity
    a = fit.intercept

    with decimal_context():
        if target_fill is not None:
            if target_fill <= ZERO:
                raise ElasticityError(f"target_fill must be positive, got {target_fill}")
            if abs(e) <= Decimal("1e-12"):
                raise ElasticityError("Cannot solve target_fill when elasticity e is 0")
            ln_p = (target_fill.ln() - a) / e
            opt_p = ln_p.exp()
            objective = "target_fill"
        elif unit_cost is not None:
            if unit_cost <= ZERO:
                raise ElasticityError(f"unit_cost must be positive, got {unit_cost}")
            if e >= Decimal("-1"):
                raise ElasticityError(
                    f"Revenue/margin-maximizing price is undefined for elasticity e={e} >= -1"
                )
            opt_p = (e / (e + ONE)) * unit_cost
            if min_price is not None and opt_p < min_price:
                opt_p = min_price
            if max_price is not None and opt_p > max_price:
                opt_p = max_price
            objective = "max_net_revenue"
        else:
            if e >= Decimal("-1"):
                raise ElasticityError(
                    f"Revenue-maximizing price is undefined when elasticity e={e} >= -1"
                )
            if min_price is None:
                raise ElasticityError(
                    "For gross revenue R(P)=exp(a)*P^(e+1) with e < -1, specify either "
                    "unit_cost (for interior optimum (e/(e+1))*C) or min_price bound"
                )
            opt_p = min_price
            objective = "max_gross_revenue_bounded"

        exp_q = predict_quantity(fit, opt_p)
        exp_rev = opt_p * exp_q

        implied_ytm: Decimal | None = None
        if term_sheet is not None:
            val_date = (
                market_data.valuation_date
                if market_data is not None
                else (term_sheet.settlement_date or term_sheet.issue_date)
            )
            priced = price_bond(
                term_sheet,
                MarketData(valuation_date=val_date, clean_price=opt_p),
            )
            implied_ytm = round_rate(priced.yield_to_maturity)

        return OptimalPriceResult(
            objective=objective,
            optimal_price=round_money(opt_p),
            implied_yield=implied_ytm,
            expected_quantity=round_money(exp_q),
            expected_revenue=round_money(exp_rev),
            elasticity=e,
        )
