"""ACT/365F (Fixed, ISDA 2006 Section 4.16(d)) day-count convention."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.daycount.base import DayCountConvention, DayCountConventionName
from bondengine.precision import ZERO, decimal_context

if TYPE_CHECKING:
    from datetime import date

_DAYS_365 = Decimal(365)


class Actual365F(DayCountConvention):
    """ACT/365 Fixed (ISDA 2006 4.16(d)) convention.

    Formula:
        days = (end - start).days
        year_fraction = days / 365
    """

    name = DayCountConventionName.ACT_365F

    def day_count(self, start: date, end: date) -> int:
        self.validate_dates(start, end)
        return (end - start).days

    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
    ) -> Decimal:
        del ref_start, ref_end
        days = self.day_count(start, end)
        if days == 0:
            return ZERO
        with decimal_context():
            return Decimal(days) / _DAYS_365
