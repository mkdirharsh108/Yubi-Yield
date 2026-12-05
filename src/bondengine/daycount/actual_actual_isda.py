"""ACT/ACT ISDA (ISDA 2006 Section 4.16(b)) day-count convention."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal

from bondengine.daycount.base import DayCountConvention, DayCountConventionName
from bondengine.precision import ZERO, decimal_context

_DAYS_365 = Decimal(365)
_DAYS_366 = Decimal(366)


def _year_basis(year: int) -> Decimal:
    return _DAYS_366 if calendar.isleap(year) else _DAYS_365


class ActualActualISDA(DayCountConvention):
    """ACT/ACT ISDA (ISDA 2006 Section 4.16(b)) convention.

    Formula:
        year_fraction = sum_{y in years} (days_in_year_y / basis_y)
        where basis_y is 366 if y is a leap year else 365.
    """

    name = DayCountConventionName.ACT_ACT_ISDA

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
        self.validate_dates(start, end)
        if start == end:
            return ZERO

        with decimal_context():
            if start.year == end.year:
                days = (end - start).days
                return Decimal(days) / _year_basis(start.year)

            total = ZERO
            # First partial year: [start, Jan 1 of start.year + 1)
            first_year_end = date(start.year + 1, 1, 1)
            total += Decimal((first_year_end - start).days) / _year_basis(start.year)

            # Full intermediate years contribute exactly 1.0 each
            full_years = end.year - start.year - 1
            if full_years > 0:
                total += Decimal(full_years)

            # Final partial year: [Jan 1 of end.year, end)
            last_year_start = date(end.year, 1, 1)
            if end > last_year_start:
                total += Decimal((end - last_year_start).days) / _year_basis(end.year)

            return total
