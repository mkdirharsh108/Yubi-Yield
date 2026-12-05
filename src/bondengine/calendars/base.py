"""Pluggable holiday calendars and business-day date adjustment conventions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING

from bondengine.errors import UnknownConventionError, ValidationError

if TYPE_CHECKING:
    from collections.abc import Iterable


class BusinessDayConvention(StrEnum):
    """Supported business-day adjustment conventions (ISDA 2006 Section 4.12)."""

    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"
    UNADJUSTED = "Unadjusted"


class HolidayCalendar(ABC):
    """Abstract base class for pluggable business-day calendars."""

    name: str

    @abstractmethod
    def is_business_day(self, d: date) -> bool:
        """Return True if d is a valid business day in this calendar."""

    def is_holiday(self, d: date) -> bool:
        """Return True if d is not a business day."""
        return not self.is_business_day(d)


class WeekendCalendar(HolidayCalendar):
    """Calendar treating only weekends (default Saturday/Sunday) as non-business days."""

    def __init__(
        self,
        name: str = "WEEKEND",
        weekend_weekdays: frozenset[int] = frozenset({5, 6}),
    ) -> None:
        self.name = name
        self._weekend_weekdays = weekend_weekdays

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self._weekend_weekdays


class CustomHolidayCalendar(HolidayCalendar):
    """Immutable holiday calendar combining weekends with explicit holiday dates."""

    def __init__(
        self,
        name: str,
        holidays: Iterable[date] = (),
        weekend_weekdays: frozenset[int] = frozenset({5, 6}),
    ) -> None:
        self.name = name
        self._holidays: frozenset[date] = frozenset(holidays)
        self._weekend_weekdays = weekend_weekdays

    @property
    def holidays(self) -> frozenset[date]:
        """Return the immutable set of explicit holiday dates."""
        return self._holidays

    def is_business_day(self, d: date) -> bool:
        if d.weekday() in self._weekend_weekdays:
            return False
        return d not in self._holidays


class CompositeCalendar(HolidayCalendar):
    """Joint calendar where a date is a business day only if valid in all sub-calendars."""

    def __init__(self, calendars: Iterable[HolidayCalendar], name: str | None = None) -> None:
        cal_tuple = tuple(calendars)
        if not cal_tuple:
            raise ValidationError("CompositeCalendar requires at least one calendar")
        self._calendars = cal_tuple
        self.name = name or "+".join(c.name for c in cal_tuple)

    def is_business_day(self, d: date) -> bool:
        return all(cal.is_business_day(d) for cal in self._calendars)


def adjust_date(
    d: date,
    convention: BusinessDayConvention,
    calendar: HolidayCalendar,
) -> date:
    """Adjust a date according to the given business-day convention and calendar.

    Conventions (ISDA 2006 Section 4.12):
        - Unadjusted: return d unchanged.
        - Following: advance forward to the first business day.
        - Preceding: move backward to the first preceding business day.
        - Modified Following: Following, unless that crosses into the next calendar
          month, in which case use Preceding.
    """
    if convention == BusinessDayConvention.UNADJUSTED:
        return d

    if calendar.is_business_day(d):
        return d

    if convention == BusinessDayConvention.FOLLOWING:
        cur = d
        while not calendar.is_business_day(cur):
            cur += timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.PRECEDING:
        cur = d
        while not calendar.is_business_day(cur):
            cur -= timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        cur = d
        while not calendar.is_business_day(cur):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d
            while not calendar.is_business_day(cur):
                cur -= timedelta(days=1)
        return cur

    raise UnknownConventionError(f"Unsupported business-day convention: {convention!r}")


def add_business_days(
    d: date,
    offset: int,
    calendar: HolidayCalendar,
) -> date:
    """Shift date by ``offset`` business days (positive forward, negative backward)."""
    if offset == 0:
        return d
    step = 1 if offset > 0 else -1
    remaining = abs(offset)
    cur = d
    while remaining > 0:
        cur += timedelta(days=step)
        if calendar.is_business_day(cur):
            remaining -= 1
    return cur
