"""Unit and edge tests for calendars and business-day adjustments."""

from __future__ import annotations

from datetime import date

import pytest

from bondengine.calendars import (
    BusinessDayConvention,
    CompositeCalendar,
    CustomHolidayCalendar,
    WeekendCalendar,
    add_business_days,
    adjust_date,
    resolve_calendar,
)
from bondengine.errors import UnknownConventionError, ValidationError


def test_following_preceding_modified_following() -> None:
    cal = WeekendCalendar()
    # 2025-05-31 is Saturday (month-end)
    sat_eom = date(2025, 5, 31)
    assert adjust_date(sat_eom, BusinessDayConvention.UNADJUSTED, cal) == sat_eom
    assert adjust_date(sat_eom, BusinessDayConvention.FOLLOWING, cal) == date(2025, 6, 2)
    assert adjust_date(sat_eom, BusinessDayConvention.PRECEDING, cal) == date(2025, 5, 30)
    # Modified Following rolls back into May when Following crosses into June
    assert adjust_date(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING, cal) == date(2025, 5, 30)


def test_holiday_rolling_across_year_end() -> None:
    # 2025-12-31 Wed, 2026-01-01 Thu (holiday), 2026-01-02 Fri
    cal = CustomHolidayCalendar("TEST", holidays=[date(2025, 12, 31), date(2026, 1, 1)])
    assert adjust_date(date(2025, 12, 31), BusinessDayConvention.FOLLOWING, cal) == date(2026, 1, 2)
    assert adjust_date(date(2025, 12, 31), BusinessDayConvention.MODIFIED_FOLLOWING, cal) == date(
        2025, 12, 30
    )
    assert adjust_date(date(2026, 1, 1), BusinessDayConvention.PRECEDING, cal) == date(2025, 12, 30)


def test_add_business_days_positive_and_negative() -> None:
    cal = CustomHolidayCalendar("TEST", holidays=[date(2025, 1, 1)])
    # 2024-12-31 Tue + 2 biz days -> skip Jan 1 (Wed) -> Jan 2 (Thu), Jan 3 (Fri)
    assert add_business_days(date(2024, 12, 31), 2, cal) == date(2025, 1, 3)
    # Negative for ex-coupon: 2025-01-06 Mon - 2 biz days -> Jan 3 Fri, Jan 2 Thu
    assert add_business_days(date(2025, 1, 6), -2, cal) == date(2025, 1, 2)
    assert add_business_days(date(2025, 1, 6), 0, cal) == date(2025, 1, 6)


def test_composite_and_resolve_calendar() -> None:
    c1 = CustomHolidayCalendar("C1", holidays=[date(2025, 7, 4)])
    c2 = CustomHolidayCalendar("C2", holidays=[date(2025, 7, 3)])
    comp = CompositeCalendar([c1, c2])
    assert not comp.is_business_day(date(2025, 7, 3))
    assert not comp.is_business_day(date(2025, 7, 4))
    assert comp.is_business_day(date(2025, 7, 2))

    resolved = resolve_calendar("WEEKEND", extra_holidays=[date(2025, 12, 25)])
    assert resolved.is_holiday(date(2025, 12, 25))
    assert resolve_calendar("NONE").is_business_day(date(2025, 5, 31))

    with pytest.raises(UnknownConventionError):
        resolve_calendar("NONEXISTENT_CAL")
    with pytest.raises(ValidationError):
        CompositeCalendar([])
