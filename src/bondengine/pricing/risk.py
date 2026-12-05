"""Analytical fixed-income risk metrics (duration, convexity, DV01)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.precision import ONE, ZERO, decimal_context

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bondengine.pricing.cashflows import ProjectedCashFlow


@dataclass(frozen=True, slots=True)
class RiskMetrics:
    """Analytical risk sensitivities for a bond at a given yield."""

    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal


def price_and_deriv_from_yield(
    cash_flows: Sequence[ProjectedCashFlow],
    ytm: Decimal,
    freq: int,
) -> tuple[Decimal, Decimal, tuple[Decimal, ...], tuple[Decimal, ...]]:
    """Compute dirty price, dP/dy, discount factors, and PVs for a yield ``ytm``.

    Formula:
        DF_j = (1 + y / f) ** (-tau_j)
        P    = sum_j CF_j * DF_j
        dP/dy = -1 / (1 + y / f) * sum_j t_j * CF_j * DF_j
    """
    with decimal_context():
        freq_dec = Decimal(freq)
        base = ONE + ytm / freq_dec
        if base <= ZERO:
            raise ValueError(f"1 + y/freq must be positive, got {base} for y={ytm}, freq={freq}")

        v = ONE / base
        dirty = ZERO
        weighted_t_pv = ZERO
        dfs: list[Decimal] = []
        pvs: list[Decimal] = []
        tau_prev = ZERO
        df_prev = ONE

        for cf in cash_flows:
            delta_tau = cf.tau_periods - tau_prev
            df = df_prev * v if delta_tau == ONE else base ** (-cf.tau_periods)
            df_prev = df
            tau_prev = cf.tau_periods
            pv = cf.total_cash_flow * df
            dirty += pv
            weighted_t_pv += cf.time_years * pv
            dfs.append(df)
            pvs.append(pv)

        dp_dy = -weighted_t_pv / base
        return dirty, dp_dy, tuple(dfs), tuple(pvs)


def compute_risk_metrics(
    cash_flows: Sequence[ProjectedCashFlow],
    ytm: Decimal,
    freq: int,
    dirty_price: Decimal,
    pvs: Sequence[Decimal],
) -> RiskMetrics:
    """Compute Macaulay duration, modified duration, convexity, and DV01.

    Formulas:
        D_Mac = (1 / P) * sum_j (t_j * PV_j)
        D_Mod = D_Mac / (1 + y / f)
        Conv  = (1 / (P * (1 + y / f)^2)) * sum_j (t_j * (t_j + 1/f) * PV_j)
        DV01  = (P(y - 1bp) - P(y + 1bp)) / 2
    """
    if dirty_price <= ZERO or not cash_flows:
        return RiskMetrics(ZERO, ZERO, ZERO, ZERO)

    with decimal_context():
        freq_dec = Decimal(freq)
        base = ONE + ytm / freq_dec
        inv_f = ONE / freq_dec

        sum_t_pv = ZERO
        sum_conv = ZERO
        for cf, pv in zip(cash_flows, pvs, strict=True):
            t = cf.time_years
            sum_t_pv += t * pv
            sum_conv += t * (t + inv_f) * pv

        mac_dur = sum_t_pv / dirty_price
        mod_dur = mac_dur / base
        convexity = sum_conv / (dirty_price * base * base)

        bp = Decimal("0.0001")
        if ONE + (ytm - bp) / freq_dec > ZERO:
            p_down, _, _, _ = price_and_deriv_from_yield(cash_flows, ytm - bp, freq)
            p_up, _, _, _ = price_and_deriv_from_yield(cash_flows, ytm + bp, freq)
            dv01 = (p_down - p_up) / Decimal("2")
        else:
            dv01 = mod_dur * dirty_price * bp

        return RiskMetrics(
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            convexity=convexity,
            dv01=dv01,
        )
