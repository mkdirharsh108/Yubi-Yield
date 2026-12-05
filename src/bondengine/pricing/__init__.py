"""Bond pricing, yield solver, risk sensitivities, and spread package."""

from __future__ import annotations

from bondengine.pricing.cashflows import ProjectedCashFlow, ProjectedSchedule, project_cash_flows
from bondengine.pricing.engine import price_bond, solve_z_spread, yield_from_dirty_price
from bondengine.pricing.protocol import DiscountCurve
from bondengine.pricing.risk import RiskMetrics, compute_risk_metrics, price_and_deriv_from_yield
from bondengine.pricing.solver import solve_monotone_root

__all__ = [
    "DiscountCurve",
    "ProjectedCashFlow",
    "ProjectedSchedule",
    "RiskMetrics",
    "compute_risk_metrics",
    "price_and_deriv_from_yield",
    "price_bond",
    "project_cash_flows",
    "solve_monotone_root",
    "solve_z_spread",
    "yield_from_dirty_price",
]
