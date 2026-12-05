"""Unit and edge tests for schedule generation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.calendars import BusinessDayConvention
from bondengine.errors import ScheduleError
from bondengine.models import BondTermSheet, Frequency, StubType
from bondengine.schedule import add_months, generate_schedule


def test_eom_and_leap_year_stepping() -> None:
    # Jan 31 with EOM=True -> Feb 29 (leap), Mar 31, Apr 30
    assert add_months(date(2024, 1, 31), 1, eom=True) == date(2024, 2, 29)
    assert add_months(date(2024, 1, 31), 2, eom=True) == date(2024, 3, 31)
    assert add_months(date(2024, 1, 31), 3, eom=True) == date(2024, 4, 30)

    # Feb 28 (non-leap EOM) -> Feb 29 (leap) when EOM=True
    assert add_months(date(2023, 2, 28), 12, eom=True) == date(2024, 2, 29)
    # Without EOM, Feb 28 stays 28
    assert add_months(date(2023, 2, 28), 12, eom=False) == date(2024, 2, 28)


def test_semi_annual_regular_and_eom_schedule() -> None:
    ts = BondTermSheet(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2026, 2, 28),
        settlement_date=date(2024, 3, 4),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        eom=True,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sched = generate_schedule(ts)
    ends = [p.accrual_end for p in sched.periods]
    assert ends == [
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
        date(2026, 2, 28),
    ]
    assert all(not p.is_stub for p in sched.periods)


@pytest.mark.parametrize(
    ("stub_type", "expected_dates"),
    [
        (
            StubType.SHORT_FIRST,
            [date(2025, 2, 1), date(2025, 6, 1), date(2025, 12, 1), date(2026, 6, 1)],
        ),
        (
            StubType.LONG_FIRST,
            [date(2025, 2, 1), date(2025, 12, 1), date(2026, 6, 1)],
        ),
        (
            StubType.SHORT_LAST,
            [date(2025, 2, 1), date(2025, 8, 1), date(2026, 2, 1), date(2026, 6, 1)],
        ),
        (
            StubType.LONG_LAST,
            [date(2025, 2, 1), date(2025, 8, 1), date(2026, 6, 1)],
        ),
    ],
)
def test_stub_variants(stub_type: StubType, expected_dates: list[date]) -> None:
    ts = BondTermSheet(
        issue_date=date(2025, 2, 1),
        maturity_date=date(2026, 6, 1),
        settlement_date=date(2025, 2, 3),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        stub_type=stub_type,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sched = generate_schedule(ts)
    boundaries = [sched.periods[0].accrual_start] + [p.accrual_end for p in sched.periods]
    assert boundaries == expected_dates


def test_stub_none_raises_on_unaligned_dates() -> None:
    ts = BondTermSheet(
        issue_date=date(2025, 2, 1),
        maturity_date=date(2026, 6, 1),
        settlement_date=date(2025, 2, 3),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        stub_type=StubType.NONE,
    )
    with pytest.raises(ScheduleError):
        generate_schedule(ts)


def test_ex_coupon_and_settlement_lag() -> None:
    ts = BondTermSheet(
        issue_date=date(2025, 1, 15),
        maturity_date=date(2026, 1, 15),
        trade_date=date(2025, 7, 10),  # Thu + T+2 biz days -> Mon 2025-07-14
        settlement_lag=2,
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        ex_coupon_days=5,
        business_day_convention=BusinessDayConvention.FOLLOWING,
    )
    sched = generate_schedule(ts)
    assert sched.settlement_date == date(2025, 7, 14)
    assert sched.periods[0].payment_date == date(2025, 7, 15)
    assert sched.periods[0].ex_coupon_date == date(2025, 7, 8)
    assert sched.settlement_date >= sched.periods[0].ex_coupon_date
