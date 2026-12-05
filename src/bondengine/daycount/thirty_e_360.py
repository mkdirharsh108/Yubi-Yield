"""30E/360 (Eurobond Basis, ISDA 2006 Section 4.16(g)) day-count convention."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.daycount.base import DayCountConvention, DayCountConventionName
from bondengine.precision import ZERO, decimal_context

if TYPE_CHECKING:
    from datetime import date

_DAYS_360 = Decimal(360)


class ThirtyE360(DayCountConvention):
    """30E/360 (Eurobond Basis / ISDA 2006 4.16(g)) convention.

    Formula:
        1. If d1 == 31, d1 = 30.
        2. If d2 == 31, d2 = 30.
        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        year_fraction = days / 360
    """

    name = DayCountConventionName.THIRTY_E_360

    def day_count(self, start: date, end: date) -> int:
        self.validate_dates(start, end)
        if start == end:
            return 0
        d1 = 30 if start.day == 31 else start.day
        d2 = 30 if end.day == 31 else end.day
        return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)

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
