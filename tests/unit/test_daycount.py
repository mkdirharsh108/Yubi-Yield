"""Unit and edge tests for all five day-count conventions."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.daycount import (
    Actual360,
    Actual365F,
    ActualActualISDA,
    DayCountConventionName,
    Thirty360US,
    ThirtyE360,
    get_day_count,
)
from bondengine.errors import InvalidDateRangeError, UnknownConventionError


def test_registry_lookup_and_aliases() -> None:
    assert isinstance(get_day_count("30/360 US"), Thirty360US)
    assert isinstance(get_day_count("30/360"), Thirty360US)
    assert isinstance(get_day_count("30E/360"), ThirtyE360)
    assert isinstance(get_day_count("ACT/360"), Actual360)
    assert isinstance(get_day_count("ACT/365F"), Actual365F)
    assert isinstance(get_day_count("ACT/ACT ISDA"), ActualActualISDA)
    assert isinstance(get_day_count(DayCountConventionName.ACT_ACT_ISDA), ActualActualISDA)

    with pytest.raises(UnknownConventionError):
        get_day_count("UNKNOWN/365")


def test_thirty_360_us_rules() -> None:
    dc = Thirty360US()
    # Standard full year
    assert dc.day_count(date(2025, 1, 15), date(2026, 1, 15)) == 360
    assert dc.year_fraction(date(2025, 1, 15), date(2026, 1, 15)) == Decimal("1")

    # 31st day clamping
    assert dc.day_count(date(2025, 1, 31), date(2025, 3, 31)) == 60
    assert dc.day_count(date(2025, 1, 30), date(2025, 3, 31)) == 60
    # When d1 < 30, d2 = 31 stays 31!
    assert dc.day_count(date(2025, 1, 15), date(2025, 3, 31)) == 76

    # Feb EOM rule (non-leap and leap)
    assert dc.day_count(date(2025, 2, 28), date(2025, 3, 31)) == 30
    assert dc.day_count(date(2024, 2, 29), date(2024, 3, 31)) == 30
    assert dc.day_count(date(2024, 2, 29), date(2025, 2, 28)) == 360


def test_thirty_e_360_rules() -> None:
    dc = ThirtyE360()
    # Both 31s clamp to 30 independently
    assert dc.day_count(date(2025, 1, 15), date(2025, 3, 31)) == 75
    assert dc.day_count(date(2025, 1, 31), date(2025, 3, 31)) == 60
    # Feb is NOT special in 30E/360
    assert dc.day_count(date(2025, 2, 28), date(2025, 3, 31)) == 32


def test_actual_360_and_365f() -> None:
    dc360 = Actual360()
    dc365 = Actual365F()
    start, end = date(2024, 1, 1), date(2025, 1, 1)  # 2024 is leap year -> 366 days
    assert dc360.day_count(start, end) == 366
    assert dc360.year_fraction(start, end) == Decimal("366") / Decimal("360")
    assert dc365.day_count(start, end) == 366
    assert dc365.year_fraction(start, end) == Decimal("366") / Decimal("365")


def test_actual_actual_isda_leap_boundary() -> None:
    dc = ActualActualISDA()
    # Full leap year 2024
    assert dc.year_fraction(date(2024, 1, 1), date(2025, 1, 1)) == Decimal("1")
    # Crossing 2024 (leap) -> 2025 (non-leap)
    yf = dc.year_fraction(date(2024, 7, 1), date(2025, 7, 1))
    # 2024-07-01 to 2025-01-01 = 184 days / 366; 2025-01-01 to 2025-07-01 = 181 days / 365
    expected = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
    assert yf == expected

    # Multi-year span including full intermediate year
    yf_multi = dc.year_fraction(date(2023, 7, 1), date(2025, 7, 1))
    expected_multi = Decimal(184) / Decimal(365) + Decimal(1) + Decimal(181) / Decimal(365)
    assert yf_multi == expected_multi


def test_daycount_zero_and_invalid_order() -> None:
    for name in DayCountConventionName:
        dc = get_day_count(name)
        assert dc.year_fraction(date(2025, 5, 1), date(2025, 5, 1)) == Decimal("0")
        with pytest.raises(InvalidDateRangeError):
            dc.year_fraction(date(2025, 5, 2), date(2025, 5, 1))
