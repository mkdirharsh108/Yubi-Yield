"""Hand-verified golden test cases cited against textbook and ISDA/ICMA standards."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCountConventionName
from bondengine.models import (
    AmortizationStep,
    BondTermSheet,
    BondType,
    CallPutScheduleItem,
    Frequency,
    MarketData,
    OptionType,
    StepUpCoupon,
)
from bondengine.pricing import price_bond


def test_golden_tuckman_fixed_bond_discount_and_par() -> None:
    """Golden Case 1: Tuckman & Serrat, Fixed Income Securities (Ch. 1 & 4).

    5-year 6% semi-annual bond, 30/360 US, notional = 1000, settling on issue date.
    At YTM = 6%: Clean = Dirty = 1000.00000000.
    At YTM = 8% (r = 4% per period, N = 10):
        P = 30 * (1 - 1.04^-10) / 0.04 + 1000 * 1.04^-10
          = 30 * 8.110895779355051 + 675.5641688257980
          = 918.8910422064495 -> 918.89104221
    """
    ts = BondTermSheet(
        bond_id="GOLD-TUCKMAN-5Y",
        bond_type=BondType.FIXED,
        notional=Decimal("1000"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        settlement_date=date(2025, 1, 15),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res_par = price_bond(
        ts, MarketData(valuation_date=date(2025, 1, 15), yield_to_maturity=Decimal("0.06"))
    )
    assert res_par.clean_price == Decimal("1000.00000000")
    assert res_par.dirty_price == Decimal("1000.00000000")
    assert res_par.accrued_interest == Decimal("0.00000000")

    res_disc = price_bond(
        ts, MarketData(valuation_date=date(2025, 1, 15), yield_to_maturity=Decimal("0.08"))
    )
    expected_price = (
        Decimal("30") * (Decimal("1") - Decimal("1.04") ** -10) / Decimal("0.04")
        + Decimal("1000") * (Decimal("1.04") ** -10)
    )
    assert abs(res_disc.clean_price - expected_price) < Decimal("1e-7")
    assert res_disc.macaulay_duration > Decimal("4.3")
    assert res_disc.macaulay_duration < Decimal("4.5")
    assert abs(
        res_disc.modified_duration - res_disc.macaulay_duration / Decimal("1.04")
    ) < Decimal("1e-7")


def test_golden_fabozzi_accrued_interest_and_dirty_clean() -> None:
    """Golden Case 2: Fabozzi, Bond Markets, Analysis and Strategies (Ch. 2).

    2-year 5% semi-annual bond, 30/360 US, notional = 1000, issue 2025-01-15,
    settled 2025-04-15 (exact 90/360 = 0.25 years accrued).
    Accrued Interest = 1000 * 0.05 * (90 / 360) = 12.50.
    At YTM = 5%:
        w = 90 / 180 = 0.5 periods to first coupon (2025-07-15).
        Dirty = 1000 * 1.025^0.5 = 1012.42283656...
        Clean = Dirty - 12.50 = 999.92283656...
    """
    ts = BondTermSheet(
        bond_id="GOLD-FABOZZI-AI",
        notional=Decimal("1000"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        settlement_date=date(2025, 4, 15),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res = price_bond(
        ts, MarketData(valuation_date=date(2025, 4, 15), yield_to_maturity=Decimal("0.05"))
    )
    assert res.accrued_interest == Decimal("12.50000000")
    assert res.dirty_price == res.clean_price + res.accrued_interest
    expected_dirty = Decimal("1000") * (Decimal("1.025") ** Decimal("0.5"))
    assert abs(res.dirty_price - expected_dirty) < Decimal("1e-7")


def test_golden_zero_coupon_sia_convention() -> None:
    """Golden Case 3: SIA / CFA Zero-Coupon Semi-Annual Compounding Convention.

    10-year zero-coupon bond (exact 3650 days under ACT/365F -> T = 10.0),
    notional = 1000, YTM = 5% semi-annual:
        P = 1000 * (1 + 0.025)^(-20) = 610.27094286...
        Macaulay Duration = 10.00000000 years
        Modified Duration = 10 / 1.025 = 9.75609756 years
    """
    ts = BondTermSheet(
        bond_id="GOLD-ZERO-10Y",
        bond_type=BondType.ZERO_COUPON,
        notional=Decimal("1000"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2034, 12, 30),  # 3650 days (2028, 2032 leap years -> exact 10*365)
        settlement_date=date(2025, 1, 1),
        coupon_rate=Decimal("0"),
        frequency=Frequency.ZERO,
        day_count=DayCountConventionName.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res = price_bond(
        ts, MarketData(valuation_date=date(2025, 1, 1), yield_to_maturity=Decimal("0.05"))
    )
    expected_p = Decimal("1000") * (Decimal("1.025") ** -20)
    assert abs(res.clean_price - expected_p) < Decimal("1e-7")
    assert res.macaulay_duration == Decimal("10.00000000")
    assert abs(res.modified_duration - Decimal("10") / Decimal("1.025")) < Decimal("1e-7")


def test_golden_step_up_amortizing_and_callable() -> None:
    """Golden Case 4: Step-up, amortizing, and callable yield-to-worst verification."""
    # Step-up annual bond: Year 1 coupon 4%, Year 2 coupon 6%
    step_ts = BondTermSheet(
        bond_id="GOLD-STEPUP",
        bond_type=BondType.STEP_UP,
        notional=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.04"),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        step_up_schedule=(
            StepUpCoupon(effective_date=date(2026, 1, 1), coupon_rate=Decimal("0.06")),
        ),
    )
    res_step = price_bond(
        step_ts, MarketData(valuation_date=date(2025, 1, 1), yield_to_maturity=Decimal("0.05"))
    )
    # PV = 4 / 1.05 + 106 / 1.05^2 = 3.80952381 + 96.14512472 = 99.95464853
    expected_step = Decimal("4") / Decimal("1.05") + Decimal("106") / (Decimal("1.05") ** 2)
    assert abs(res_step.clean_price - expected_step) < Decimal("1e-7")

    # Amortizing annual bond: 50 repaid year 1, 50 year 2, 10% coupon
    amort_ts = BondTermSheet(
        bond_id="GOLD-AMORT",
        bond_type=BondType.AMORTIZING,
        notional=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.10"),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        amortization_schedule=(
            AmortizationStep(payment_date=date(2026, 1, 1), principal_amount=Decimal("50")),
        ),
    )
    res_amort = price_bond(
        amort_ts, MarketData(valuation_date=date(2025, 1, 1), yield_to_maturity=Decimal("0.10"))
    )
    # Year 1: 10 coupon + 50 principal = 60; Year 2: 5 coupon + 50 principal = 55; at y=10% => par
    assert res_amort.clean_price == Decimal("100.00000000")

    # Callable premium bond: 8% annual 3Y priced at 105, callable at 101 in 1Y -> YTC < YTM
    call_ts = BondTermSheet(
        bond_id="GOLD-CALL",
        notional=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        settlement_date=date(2025, 1, 1),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConventionName.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        call_put_schedule=(
            CallPutScheduleItem(
                exercise_date=date(2026, 1, 1),
                option_type=OptionType.CALL,
                strike_price_pct=Decimal("101"),
            ),
        ),
    )
    res_call = price_bond(
        call_ts, MarketData(valuation_date=date(2025, 1, 1), clean_price=Decimal("105"))
    )
    assert res_call.yield_to_worst is not None
    assert res_call.yield_to_worst < res_call.yield_to_maturity
    assert res_call.worst_option_type == OptionType.CALL
    assert res_call.worst_exercise_date == date(2026, 1, 1)
