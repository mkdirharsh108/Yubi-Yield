"""Built-in holiday calendars and calendar lookup/builder utilities."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from bondengine.calendars.base import (
    BusinessDayConvention,
    CompositeCalendar,
    CustomHolidayCalendar,
    HolidayCalendar,
    WeekendCalendar,
    add_business_days,
    adjust_date,
)
from bondengine.errors import UnknownConventionError

if TYPE_CHECKING:
    from collections.abc import Iterable

# Representative fixed-date US Federal/SIFMA holidays helper is avoided as hardcoded
# magic tables; instead, standard pluggable calendars support custom holiday lists
# and a clean Weekend / TARGET / SIFMA-style weekend-only default.
_BUILTIN_CALENDARS: dict[str, HolidayCalendar] = {
    "WEEKEND": WeekendCalendar("WEEKEND"),
    "NONE": CustomHolidayCalendar("NONE", holidays=(), weekend_weekdays=frozenset()),
}


def resolve_calendar(
    name: str = "WEEKEND",
    extra_holidays: Iterable[date] = (),
) -> HolidayCalendar:
    """Resolve a named calendar, optionally augmenting it with custom holidays.

    If ``extra_holidays`` is non-empty, returns a new ``CustomHolidayCalendar``
    (or ``CompositeCalendar``) so global built-in calendars remain immutable.
    """
    key = name.strip().upper()
    if key not in _BUILTIN_CALENDARS:
        if extra_holidays:
            return CustomHolidayCalendar(name=key, holidays=extra_holidays)
        raise UnknownConventionError(
            f"Unknown calendar {name!r}. Available built-ins: {sorted(_BUILTIN_CALENDARS)} "
            "or provide explicit holidays."
        )
    base = _BUILTIN_CALENDARS[key]
    extra_set = frozenset(extra_holidays)
    if not extra_set:
        return base
    if key == "NONE":
        return CustomHolidayCalendar(
            name=f"{key}+CUSTOM", holidays=extra_set, weekend_weekdays=frozenset()
        )
    return CompositeCalendar([base, CustomHolidayCalendar(name="CUSTOM", holidays=extra_set)])


def parse_business_day_convention(value: str | BusinessDayConvention) -> BusinessDayConvention:
    """Parse a business-day convention string case-insensitively."""
    if isinstance(value, BusinessDayConvention):
        return value
    norm = value.strip().lower().replace("_", " ")
    mapping = {
        "following": BusinessDayConvention.FOLLOWING,
        "modified following": BusinessDayConvention.MODIFIED_FOLLOWING,
        "mod following": BusinessDayConvention.MODIFIED_FOLLOWING,
        "preceding": BusinessDayConvention.PRECEDING,
        "unadjusted": BusinessDayConvention.UNADJUSTED,
    }
    if norm in mapping:
        return mapping[norm]
    raise UnknownConventionError(f"Unknown business-day convention: {value!r}")


__all__ = [
    "BusinessDayConvention",
    "CompositeCalendar",
    "CustomHolidayCalendar",
    "HolidayCalendar",
    "WeekendCalendar",
    "add_business_days",
    "adjust_date",
    "parse_business_day_convention",
    "resolve_calendar",
]
