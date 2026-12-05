"""Day-count convention interface and shared helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import TYPE_CHECKING

from bondengine.errors import InvalidDateRangeError

if TYPE_CHECKING:
    from datetime import date
    from decimal import Decimal


class DayCountConventionName(StrEnum):
    """Supported day-count convention identifiers."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"


class DayCountConvention(ABC):
    """Abstract base class for fixed-income day-count conventions."""

    name: DayCountConventionName

    @staticmethod
    def validate_dates(start: date, end: date) -> None:
        """Ensure start <= end; raise InvalidDateRangeError otherwise."""
        if end < start:
            raise InvalidDateRangeError(
                f"End date {end.isoformat()} cannot precede start date {start.isoformat()}"
            )

    @abstractmethod
    def day_count(self, start: date, end: date) -> int:
        """Return the number of accrued days between start (inclusive) and end (exclusive)."""

    @abstractmethod
    def year_fraction(
        self,
        start: date,
        end: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
    ) -> Decimal:
        """Return the year fraction between start and end as a Decimal."""
