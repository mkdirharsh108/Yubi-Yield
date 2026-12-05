"""30/360 US (SIA / Bond Basis) day-count convention."""

from __future__ import annotations

import calendar
from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.daycount.base import DayCountConvention, DayCountConventionName
from bondengine.precision import ZERO, decimal_context

if TYPE_CHECKING:
    from datetime import date

_DAYS_360 = Decimal(360)


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


class Thirty360US(DayCountConvention):
    """30/360 US (SIA / Bond Basis) convention.

    Formula (SIA / US Corporate & Agency standard):
        1. If start is the last day of February and end is the last day of February, d2 = 30.
        2. If start is the last day of February, d1 = 30.
        3. If d2 == 31 and d1 in (30, 31), d2 = 30.
        4. If d1 == 31, d1 = 30.
        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        year_fraction = days / 360
    """

    name = DayCountConventionName.THIRTY_360_US

    def day_count(self, start: date, end: date) -> int:
        self.validate_dates(start, end)
        if start == end:
            return 0
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year

        start_feb_eom = _is_last_day_of_feb(start)
        end_feb_eom = _is_last_day_of_feb(end)

        if start_feb_eom and end_feb_eom:
            d2 = 30
        if start_feb_eom:
            d1 = 30
        if d2 == 31 and d1 in (30, 31):
            d2 = 30
        if d1 == 31:
            d1 = 30

        return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)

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
