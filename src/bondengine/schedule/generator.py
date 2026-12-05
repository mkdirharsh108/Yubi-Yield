"""Deterministic cash-flow schedule generator with stub, EOM, and calendar support."""

from __future__ import annotations

import calendar as py_calendar
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from bondengine.calendars import (
    BusinessDayConvention,
    HolidayCalendar,
    add_business_days,
    adjust_date,
    resolve_calendar,
)
from bondengine.errors import InvalidDateRangeError, ScheduleError
from bondengine.models.enums import Frequency, StubType

if TYPE_CHECKING:
    from bondengine.models.term_sheet import BondTermSheet


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    """Single accrual and payment period in a bond schedule."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ex_coupon_date: date | None
    is_stub: bool
    ref_start: date
    ref_end: date


@dataclass(frozen=True, slots=True)
class BondSchedule:
    """Complete deterministic schedule for a bond term sheet."""

    settlement_date: date
    periods: tuple[CouponPeriod, ...]


def add_months(anchor: date, delta_months: int, eom: bool = False) -> date:
    """Shift an anchor date by ``delta_months`` respecting end-of-month clamping.

    Stepping directly from ``anchor`` rather than chaining 1-period shifts prevents
    day-of-month clamping drift (e.g., Jan 31 -> Feb 28 -> Mar 28).
    """
    total_months = anchor.year * 12 + (anchor.month - 1) + delta_months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    last_dom = py_calendar.monthrange(target_year, target_month)[1]
    anchor_last_dom = py_calendar.monthrange(anchor.year, anchor.month)[1]
    target_day = last_dom if eom and anchor.day == anchor_last_dom else min(anchor.day, last_dom)
    return date(target_year, target_month, target_day)


def resolve_settlement_date(
    term_sheet: BondTermSheet,
    valuation_date: date | None = None,
    calendar: HolidayCalendar | None = None,
) -> date:
    """Resolve effective settlement date using explicit settlement or T+n lag."""
    cal = calendar or resolve_calendar(term_sheet.calendar_name, term_sheet.holidays)
    if term_sheet.settlement_date is not None:
        settled = term_sheet.settlement_date
    else:
        anchor = term_sheet.trade_date or valuation_date or term_sheet.issue_date
        settled = add_business_days(anchor, term_sheet.settlement_lag, cal)
        if settled < term_sheet.issue_date:
            settled = term_sheet.issue_date

    if settled < term_sheet.issue_date:
        raise InvalidDateRangeError(
            f"Settlement date {settled} precedes issue date {term_sheet.issue_date}"
        )
    if settled >= term_sheet.maturity_date:
        raise InvalidDateRangeError(
            f"Settlement date {settled} must be strictly before maturity {term_sheet.maturity_date}"
        )
    return settled


def _build_unadjusted_dates(term_sheet: BondTermSheet) -> tuple[list[date], bool, bool]:
    """Build unadjusted coupon boundary dates and stub flags (first_is_stub, last_is_stub)."""
    issue = term_sheet.issue_date
    maturity = term_sheet.maturity_date
    freq = term_sheet.frequency
    eom = term_sheet.eom
    stub = term_sheet.stub_type

    if freq == Frequency.ZERO:
        return [issue, maturity], False, False

    step = 12 // int(freq)

    # Explicit first and/or penultimate coupon date overrides
    if term_sheet.first_coupon_date is not None or term_sheet.penultimate_coupon_date is not None:
        start_anchor = term_sheet.first_coupon_date or issue
        end_anchor = term_sheet.penultimate_coupon_date or maturity
        interior: list[date] = [end_anchor]
        k = 1
        while True:
            prev_d = add_months(end_anchor, -k * step, eom)
            if prev_d <= start_anchor:
                break
            interior.append(prev_d)
            k += 1
        interior.reverse()
        dates = [issue]
        if start_anchor != issue and start_anchor not in interior:
            dates.append(start_anchor)
        dates.extend(interior)
        if end_anchor != maturity and maturity not in dates:
            dates.append(maturity)

        first_is_stub = term_sheet.first_coupon_date is not None and (
            add_months(dates[1], -step, eom) != dates[0]
        )
        last_is_stub = term_sheet.penultimate_coupon_date is not None and (
            add_months(dates[-2], step, eom) != dates[-1]
        )
        return dates, first_is_stub, last_is_stub

    # Forward generation for trailing stubs
    if stub in (StubType.SHORT_LAST, StubType.LONG_LAST):
        fwd: list[date] = [issue]
        k = 1
        while True:
            nxt = add_months(issue, k * step, eom)
            if nxt >= maturity:
                if nxt == maturity:
                    fwd.append(maturity)
                    return fwd, False, False
                break
            fwd.append(nxt)
            k += 1

        if stub == StubType.LONG_LAST and len(fwd) >= 2:
            fwd.pop()
        fwd.append(maturity)
        return fwd, False, True

    # Backward generation (default: NONE, SHORT_FIRST, LONG_FIRST)
    bwd: list[date] = [maturity]
    k = 1
    while True:
        prev_d = add_months(maturity, -k * step, eom)
        if prev_d <= issue:
            if prev_d == issue:
                bwd.append(issue)
                bwd.reverse()
                return bwd, False, False
            break
        bwd.append(prev_d)
        k += 1

    if stub == StubType.NONE:
        raise ScheduleError(
            f"Dates {issue.isoformat()} to {maturity.isoformat()} do not align with "
            f"frequency={freq.name} and stub_type=NONE"
        )

    bwd.reverse()
    if stub == StubType.LONG_FIRST and len(bwd) >= 2:
        bwd.pop(0)
    dates = [issue, *bwd]
    return dates, True, False


def generate_schedule(
    term_sheet: BondTermSheet,
    valuation_date: date | None = None,
    calendar: HolidayCalendar | None = None,
) -> BondSchedule:
    """Generate the complete deterministic coupon schedule for a bond."""
    cal = calendar or resolve_calendar(term_sheet.calendar_name, term_sheet.holidays)
    settlement = resolve_settlement_date(term_sheet, valuation_date=valuation_date, calendar=cal)

    unadj_dates, first_is_stub, last_is_stub = _build_unadjusted_dates(term_sheet)
    if len(unadj_dates) < 2:
        raise ScheduleError("Schedule must contain at least one period")

    bdc = term_sheet.business_day_convention
    step = 12 // int(term_sheet.frequency) if term_sheet.frequency != Frequency.ZERO else 0
    periods: list[CouponPeriod] = []
    num_periods = len(unadj_dates) - 1

    for idx in range(num_periods):
        raw_start = unadj_dates[idx]
        raw_end = unadj_dates[idx + 1]

        if term_sheet.adjust_accrual_periods:
            acc_start = (
                raw_start if idx == 0 else adjust_date(raw_start, bdc, cal)
            )
            acc_end = adjust_date(raw_end, bdc, cal)
        else:
            acc_start = raw_start
            acc_end = raw_end

        if acc_end <= acc_start:
            raise ScheduleError(
                f"Non-increasing accrual period [{acc_start}, {acc_end}] at index {idx}"
            )

        # Payment date is adjusted unless UNADJUSTED
        pay_date = (
            raw_end
            if bdc == BusinessDayConvention.UNADJUSTED
            else adjust_date(raw_end, bdc, cal)
        )
        if periods and pay_date <= periods[-1].payment_date:
            raise ScheduleError(
                f"Payment dates not strictly increasing: {periods[-1].payment_date} -> {pay_date}"
            )

        ex_date = (
            add_business_days(pay_date, -term_sheet.ex_coupon_days, cal)
            if term_sheet.ex_coupon_days > 0
            else None
        )

        is_stub = (idx == 0 and first_is_stub) or (idx == num_periods - 1 and last_is_stub)

        # Quasi-regular reference dates for stub periods (ICMA / ACT/ACT)
        if is_stub and step > 0:
            if idx == 0 and first_is_stub:
                ref_start = add_months(raw_end, -step, term_sheet.eom)
                ref_end = raw_end
            else:
                ref_start = raw_start
                ref_end = add_months(raw_start, step, term_sheet.eom)
        else:
            ref_start = acc_start
            ref_end = acc_end

        periods.append(
            CouponPeriod(
                period_index=idx + 1,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                ex_coupon_date=ex_date,
                is_stub=is_stub,
                ref_start=ref_start,
                ref_end=ref_end,
            )
        )

    if (
        not term_sheet.adjust_accrual_periods
        and periods[-1].accrual_end != term_sheet.maturity_date
    ):
        raise ScheduleError("Final accrual_end must equal maturity_date")

    return BondSchedule(settlement_date=settlement, periods=tuple(periods))
