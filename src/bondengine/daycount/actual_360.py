"""ACT/360 (ISDA 2006 Section 4.16(e)) day-count convention."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.daycount.base import DayCountConvention, DayCountConventionName
from bondengine.precision import ZERO, decimal_context

if TYPE_CHECKING:
    from datetime import date

_DAYS_360 = Decimal(360)


class Actual360(DayCountConvention):
    """ACT/360 (Money Market / ISDA 2006 4.16(e)) convention.

    Formula:
        days = (end - start).days
        year_fraction = days / 360
    """

    name = DayCountConventionName.ACT_360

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
            return Decimal(days) / _DAYS_360
