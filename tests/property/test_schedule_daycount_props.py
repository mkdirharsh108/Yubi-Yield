"""Property-based tests for day-count conventions and schedules."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCountConventionName, get_day_count
from bondengine.models import BondTermSheet, Frequency, StubType
from bondengine.schedule import generate_schedule


@given(
    start=st.dates(min_value=date(1990, 1, 1), max_value=date(2050, 1, 1)),
    days=st.integers(min_value=1, max_value=3650),
    dc_name=st.sampled_from(list(DayCountConventionName)),
)
@settings(max_examples=100)
def test_daycount_monotonic_and_positive(
    start: date, days: int, dc_name: DayCountConventionName
) -> None:
    dc = get_day_count(dc_name)
    end = start + timedelta(days=days)
    yf = dc.year_fraction(start, end)
    assert yf > Decimal("0")
    yf_longer = dc.year_fraction(start, end + timedelta(days=32))
    assert yf_longer > yf


@given(
    issue=st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 1, 1)),
    months_to_mat=st.integers(min_value=2, max_value=360),
    freq=st.sampled_from(
        [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
    ),
    eom=st.booleans(),
    stub=st.sampled_from(
        [StubType.SHORT_FIRST, StubType.LONG_FIRST, StubType.SHORT_LAST, StubType.LONG_LAST]
    ),
    bdc=st.sampled_from(list(BusinessDayConvention)),
)
@settings(max_examples=120)
def test_schedule_strictly_increasing_and_ends_at_maturity(
    issue: date,
    months_to_mat: int,
    freq: Frequency,
    eom: bool,
    stub: StubType,
    bdc: BusinessDayConvention,
) -> None:
    maturity = issue + timedelta(days=months_to_mat * 30)
    if maturity <= issue:
        return
    ts = BondTermSheet(
        issue_date=issue,
        maturity_date=maturity,
        settlement_date=issue,
        coupon_rate=Decimal("0.05"),
        frequency=freq,
        eom=eom,
        stub_type=stub,
        business_day_convention=bdc,
    )
    sched = generate_schedule(ts)
    assert len(sched.periods) >= 1
    assert sched.periods[0].accrual_start == issue
    assert sched.periods[-1].accrual_end == maturity
    for i, p in enumerate(sched.periods):
        assert p.accrual_start < p.accrual_end
        if i > 0:
            assert sched.periods[i - 1].accrual_end == p.accrual_start
            assert sched.periods[i - 1].payment_date < p.payment_date
