"""Cash-flow projection and accrued interest calculations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.daycount import get_day_count
from bondengine.models.enums import BondType, Frequency
from bondengine.precision import ONE, ZERO, decimal_context

if TYPE_CHECKING:
    from bondengine.models.term_sheet import BondTermSheet
    from bondengine.pricing.protocol import DiscountCurve
    from bondengine.schedule import BondSchedule, CouponPeriod


@dataclass(frozen=True, slots=True)
class ProjectedCashFlow:
    """Internal high-precision cash flow prior to output rounding."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ex_coupon_date: date | None
    is_ex_coupon: bool
    is_stub: bool
    coupon_rate: Decimal
    accrual_factor: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cash_flow: Decimal
    tau_periods: Decimal
    time_years: Decimal


@dataclass(frozen=True, slots=True)
class ProjectedSchedule:
    """Projected future cash flows, accrued interest, and remaining notional."""

    settlement_date: date
    remaining_notional: Decimal
    accrued_interest: Decimal
    compounding_freq: int
    cash_flows: tuple[ProjectedCashFlow, ...]


def _resolve_coupon_rate(
    term_sheet: BondTermSheet,
    period: CouponPeriod,
    settlement_date: date,
    accrual_factor: Decimal,
    curve: DiscountCurve | None,
    floating_index_rate: Decimal | None,
) -> Decimal:
    """Determine the annualized coupon rate for a given period."""
    btype = term_sheet.bond_type
    if btype == BondType.ZERO_COUPON:
        return ZERO

    if btype == BondType.STEP_UP:
        rate = term_sheet.coupon_rate
        for step in term_sheet.step_up_schedule:
            if step.effective_date <= period.accrual_start:
                rate = step.coupon_rate
            else:
                break
        return rate

    if btype == BondType.FLOATING:
        is_current = period.accrual_start <= settlement_date < period.accrual_end
        if is_current and floating_index_rate is not None:
            index_rate = floating_index_rate
        elif curve is not None and period.accrual_start >= curve.valuation_date:
            index_rate = curve.forward_rate(
                period.accrual_start, period.accrual_end, accrual_factor
            )
        elif floating_index_rate is not None:
            index_rate = floating_index_rate
        else:
            index_rate = term_sheet.coupon_rate

        rate = index_rate + term_sheet.floating_spread
        if term_sheet.floating_floor is not None and rate < term_sheet.floating_floor:
            rate = term_sheet.floating_floor
        if term_sheet.floating_cap is not None and rate > term_sheet.floating_cap:
            rate = term_sheet.floating_cap
        return rate

    return term_sheet.coupon_rate


def _period_amortization(term_sheet: BondTermSheet, period: CouponPeriod) -> Decimal:
    """Sum scheduled amortization payments falling inside (accrual_start, accrual_end]."""
    if not term_sheet.amortization_schedule:
        return ZERO
    total = ZERO
    for step in term_sheet.amortization_schedule:
        if period.accrual_start < step.payment_date <= period.accrual_end:
            total += step.principal_amount
    return total


def project_cash_flows(
    term_sheet: BondTermSheet,
    schedule: BondSchedule,
    curve: DiscountCurve | None = None,
    floating_index_rate: Decimal | None = None,
    truncate_date: date | None = None,
    redemption_price_pct: Decimal | None = None,
) -> ProjectedSchedule:
    """Project remaining cash flows, quasi-period times, and accrued interest.

    Street Conventions:
        - Compounding frequency is ``term_sheet.frequency`` (or 2 for zero-coupon bonds,
          matching US/SIA semi-annual zero-coupon YTM convention).
        - Accrued interest:
            AI = notional_in_period * coupon_rate * dc.year_fraction(accrual_start, settlement)
          If settlement is in the ex-coupon window [ex_coupon_date, payment_date),
          AI = -notional_in_period * coupon_rate * dc.year_fraction(settlement, accrual_end)
          and the current period's coupon is excluded from the buyer's cash flows.
    """
    dc = get_day_count(term_sheet.day_count)
    settlement = schedule.settlement_date
    freq = (
        2
        if term_sheet.frequency == Frequency.ZERO
        else int(term_sheet.frequency)
    )

    with decimal_context():
        freq_dec = Decimal(freq)
        outstanding = term_sheet.notional

        # Track remaining notional as of settlement and identify active period
        active_idx: int | None = None
        for idx, p in enumerate(schedule.periods):
            if p.accrual_end <= settlement:
                outstanding -= _period_amortization(term_sheet, p)
            elif p.accrual_start <= settlement < p.accrual_end:
                active_idx = idx
                break
            else:
                # Settlement before first period (not normally possible after schedule validation)
                active_idx = idx
                break

        remaining_notional = outstanding
        accrued = ZERO
        projected: list[ProjectedCashFlow] = []
        cum_tau = ZERO

        effective_end = truncate_date or term_sheet.maturity_date
        last_period_idx = len(schedule.periods) - 1

        if active_idx is None:
            return ProjectedSchedule(
                settlement_date=settlement,
                remaining_notional=remaining_notional,
                accrued_interest=ZERO,
                compounding_freq=freq,
                cash_flows=(),
            )

        for idx in range(active_idx, len(schedule.periods)):
            p = schedule.periods[idx]
            if p.accrual_start >= effective_end:
                break

            period_end = min(p.accrual_end, effective_end)
            is_truncated_end = truncate_date is not None and period_end == effective_end and (
                effective_end < p.accrual_end
            )

            alpha = dc.year_fraction(p.accrual_start, period_end, p.ref_start, p.ref_end)
            rate = _resolve_coupon_rate(
                term_sheet, p, settlement, alpha, curve, floating_index_rate
            )
            coupon_amt = outstanding * rate * alpha

            is_ex = (
                p.ex_coupon_date is not None
                and settlement >= p.ex_coupon_date
                and settlement < p.payment_date
            )

            # Accrued interest applies only to the period containing settlement
            if idx == active_idx and settlement > p.accrual_start:
                if is_ex:
                    rem_yf = dc.year_fraction(settlement, p.accrual_end, p.ref_start, p.ref_end)
                    accrued = -(outstanding * rate * rem_yf)
                else:
                    acc_yf = dc.year_fraction(p.accrual_start, settlement, p.ref_start, p.ref_end)
                    accrued = outstanding * rate * acc_yf

            # Compute compounding period increment delta_tau
            if term_sheet.frequency == Frequency.ZERO:
                span_start = settlement if idx == active_idx else p.accrual_start
                delta_tau = dc.year_fraction(span_start, period_end) * freq_dec
            elif idx == active_idx:
                if p.is_stub or is_truncated_end:
                    ref_yf = dc.year_fraction(p.ref_start, p.ref_end)
                    rem_yf = dc.year_fraction(settlement, period_end, p.ref_start, p.ref_end)
                    delta_tau = rem_yf / ref_yf if ref_yf > ZERO else rem_yf * freq_dec
                else:
                    full_yf = dc.year_fraction(p.accrual_start, p.accrual_end)
                    rem_yf = dc.year_fraction(settlement, period_end)
                    delta_tau = rem_yf / full_yf if full_yf > ZERO else ONE
            else:
                if p.is_stub or is_truncated_end:
                    ref_yf = dc.year_fraction(p.ref_start, p.ref_end)
                    per_yf = dc.year_fraction(p.accrual_start, period_end, p.ref_start, p.ref_end)
                    delta_tau = per_yf / ref_yf if ref_yf > ZERO else per_yf * freq_dec
                else:
                    delta_tau = ONE

            cum_tau += delta_tau
            t_years = cum_tau / freq_dec

            is_final = (
                (truncate_date is None and idx == last_period_idx)
                or (truncate_date is not None and period_end == effective_end)
                or (
                    truncate_date is not None
                    and idx + 1 < len(schedule.periods)
                    and schedule.periods[idx + 1].accrual_start >= effective_end
                )
            )

            if is_final:
                if redemption_price_pct is not None:
                    principal_amt = outstanding * (redemption_price_pct / Decimal("100"))
                else:
                    principal_amt = outstanding
            else:
                principal_amt = _period_amortization(term_sheet, p)

            # Buyer does not receive the coupon of the active period if settling ex-coupon
            effective_coupon = ZERO if (idx == active_idx and is_ex) else coupon_amt
            total_cf = effective_coupon + principal_amt

            projected.append(
                ProjectedCashFlow(
                    period_index=p.period_index,
                    accrual_start=p.accrual_start,
                    accrual_end=period_end,
                    payment_date=effective_end if is_truncated_end else p.payment_date,
                    ex_coupon_date=p.ex_coupon_date,
                    is_ex_coupon=idx == active_idx and is_ex,
                    is_stub=p.is_stub or is_truncated_end,
                    coupon_rate=rate,
                    accrual_factor=alpha,
                    coupon_amount=effective_coupon,
                    principal_amount=principal_amt,
                    total_cash_flow=total_cf,
                    tau_periods=cum_tau,
                    time_years=t_years,
                )
            )

            outstanding -= principal_amt if redemption_price_pct is None else ZERO
            if is_final:
                break

        return ProjectedSchedule(
            settlement_date=settlement,
            remaining_notional=remaining_notional,
            accrued_interest=accrued,
            compounding_freq=freq,
            cash_flows=tuple(projected),
        )
