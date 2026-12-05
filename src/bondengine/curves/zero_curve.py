"""Zero-coupon discount curve with log-linear discount-factor interpolation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.daycount import DayCountConventionName, get_day_count
from bondengine.errors import CurveError
from bondengine.precision import ONE, ZERO, decimal_context

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class CurveNode:
    """Single pillar in a zero-coupon discount curve."""

    tenor_years: Decimal
    discount_factor: Decimal
    log_df: Decimal


class ZeroCurve:
    """Deterministic zero-coupon curve using log-linear discount-factor interpolation.

    Interpolation Formula (for t_k <= t <= t_{k+1}):
        ln DF(t) = ln DF(t_k) + ((t - t_k) / (t_{k+1} - t_k)) * (ln DF(t_{k+1}) - ln DF(t_k))
        DF(t)    = exp(ln DF(t))

    Extrapolation beyond the final pillar uses flat continuously compounded zero rate:
        z_max = -ln DF(t_max) / t_max,  DF(t) = exp(-z_max * t)
    """

    def __init__(
        self,
        valuation_date: date,
        nodes: Sequence[tuple[Decimal, Decimal]],
        day_count: DayCountConventionName = DayCountConventionName.ACT_365F,
    ) -> None:
        if not nodes:
            raise CurveError("ZeroCurve requires at least one pillar node")
        self._valuation_date = valuation_date
        self._day_count_name = day_count
        self._dc = get_day_count(day_count)

        sorted_nodes = sorted(nodes, key=lambda pair: pair[0])
        built: list[CurveNode] = []
        with decimal_context():
            prev_t = ZERO
            for t, df in sorted_nodes:
                if t <= ZERO:
                    raise CurveError(f"Curve tenor must be strictly positive, got {t}")
                if t <= prev_t:
                    raise CurveError(f"Duplicate or non-increasing curve tenor: {t}")
                if df <= ZERO:
                    raise CurveError(f"Discount factor must be positive, got {df} at t={t}")
                built.append(CurveNode(tenor_years=t, discount_factor=df, log_df=df.ln()))
                prev_t = t

        self._nodes: tuple[CurveNode, ...] = tuple(built)

    @property
    def valuation_date(self) -> date:
        """Curve anchor valuation date."""
        return self._valuation_date

    @property
    def day_count(self) -> DayCountConventionName:
        """Day-count convention used to map dates to year tenors."""
        return self._day_count_name

    @property
    def nodes(self) -> tuple[CurveNode, ...]:
        """Immutable ordered curve pillars."""
        return self._nodes

    def time_from_date(self, target_date: date) -> Decimal:
        """Convert a date to curve year fraction from valuation_date."""
        if target_date <= self._valuation_date:
            return ZERO
        return self._dc.year_fraction(self._valuation_date, target_date)

    def discount_factor_at_time(self, t: Decimal) -> Decimal:
        """Interpolate discount factor at year tenor ``t`` using log-linear DF."""
        if t <= ZERO:
            return ONE

        with decimal_context():
            first = self._nodes[0]
            if t <= first.tenor_years:
                # Log-linear between (0, ln(1)=0) and (t_0, ln(DF_0))
                log_df = (t / first.tenor_years) * first.log_df
                return log_df.exp()

            last = self._nodes[-1]
            if t >= last.tenor_years:
                # Flat zero-rate extrapolation
                z_last = -last.log_df / last.tenor_years
                return (-z_last * t).exp()

            # Binary search for bracketing interval [lo_node, hi_node]
            lo_idx = 0
            hi_idx = len(self._nodes) - 1
            while hi_idx - lo_idx > 1:
                mid = (lo_idx + hi_idx) // 2
                if self._nodes[mid].tenor_years <= t:
                    lo_idx = mid
                else:
                    hi_idx = mid

            n0 = self._nodes[lo_idx]
            n1 = self._nodes[hi_idx]
            weight = (t - n0.tenor_years) / (n1.tenor_years - n0.tenor_years)
            log_df = n0.log_df + weight * (n1.log_df - n0.log_df)
            return log_df.exp()

    def discount_factor(self, target_date: date) -> Decimal:
        """Return DF(valuation_date, target_date)."""
        return self.discount_factor_at_time(self.time_from_date(target_date))

    def zero_rate(self, target_date: date) -> Decimal:
        """Return continuously compounded zero rate to ``target_date``."""
        t = self.time_from_date(target_date)
        if t <= ZERO:
            return ZERO
        with decimal_context():
            df = self.discount_factor_at_time(t)
            return -df.ln() / t

    def forward_rate(self, start_date: date, end_date: date, year_fraction: Decimal) -> Decimal:
        """Return simply compounded forward rate over [start_date, end_date]."""
        if end_date <= start_date or year_fraction <= ZERO:
            raise CurveError(
                f"Invalid forward interval [{start_date}, {end_date}] with yf={year_fraction}"
            )
        with decimal_context():
            df_start = self.discount_factor(start_date)
            df_end = self.discount_factor(end_date)
            return ((df_start / df_end) - ONE) / year_fraction
