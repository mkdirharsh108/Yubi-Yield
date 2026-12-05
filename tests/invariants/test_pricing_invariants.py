"""Structural financial invariants and determinism tests for bond pricing."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from datetime import date, timedelta
from decimal import Decimal

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCountConventionName
from bondengine.models import BondTermSheet, Frequency, MarketData
from bondengine.pricing import price_bond


def test_pull_to_par_and_accrued_reset_on_coupon_date() -> None:
    def _make_ts(settle: date) -> BondTermSheet:
        return BondTermSheet(
            bond_id="INV-PTP",
            notional=Decimal("1000"),
            issue_date=date(2025, 1, 15),
            maturity_date=date(2028, 1, 15),
            settlement_date=settle,
            coupon_rate=Decimal("0.04"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConventionName.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )

    ytm = Decimal("0.07")  # Discount bond -> clean price rises toward 1000

    # Just before coupon date 2026-01-15, on coupon date, and near maturity
    dates = [
        date(2025, 1, 15),
        date(2025, 7, 14),
        date(2025, 7, 15),
        date(2026, 7, 15),
        date(2027, 7, 15),
        date(2028, 1, 10),
    ]
    clean_prices: list[Decimal] = []
    for d in dates:
        ts = _make_ts(d)
        res = price_bond(ts, MarketData(valuation_date=d, yield_to_maturity=ytm))
        clean_prices.append(res.clean_price)
        assert res.dirty_price == res.clean_price + res.accrued_interest
        pv_sum = sum((cf.pv for cf in res.cash_flows), Decimal("0"))
        assert abs(pv_sum - res.dirty_price) < Decimal("1e-5")

    # Coupon date 2025-07-15 resets accrued to 0 after 2025-07-14
    res_before = price_bond(
        _make_ts(date(2025, 7, 14)),
        MarketData(valuation_date=date(2025, 7, 14), yield_to_maturity=ytm),
    )
    res_on = price_bond(
        _make_ts(date(2025, 7, 15)),
        MarketData(valuation_date=date(2025, 7, 15), yield_to_maturity=ytm),
    )
    assert res_before.accrued_interest > Decimal("19")
    assert res_on.accrued_interest == Decimal("0.00000000")

    # Clean price moves monotonically toward par (1000) across coupon dates
    assert clean_prices[0] < clean_prices[2] < clean_prices[3] < clean_prices[4] < clean_prices[5]
    assert clean_prices[-1] > Decimal("998")
    assert clean_prices[-1] < Decimal("1000")


def test_determinism_identical_sha256_hash() -> None:
    ts = BondTermSheet(
        bond_id="DET-1",
        notional=Decimal("100000"),
        issue_date=date(2023, 3, 15),
        maturity_date=date(2033, 3, 15),
        settlement_date=date(2025, 5, 19) + timedelta(days=2),
        coupon_rate=Decimal("0.0525"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConventionName.ACT_ACT_ISDA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    md = MarketData(valuation_date=date(2025, 5, 19), yield_to_maturity=Decimal("0.0485"))
    r1 = price_bond(ts, md).model_dump_json()
    r2 = price_bond(ts, md).model_dump_json()
    h1 = hashlib.sha256(r1.encode("utf-8")).hexdigest()
    h2 = hashlib.sha256(r2.encode("utf-8")).hexdigest()
    assert h1 == h2
    assert r1 == r2


def test_determinism_across_subprocesses() -> None:
    snippet = (
        "import hashlib; from datetime import date; from decimal import Decimal; "
        "from bondengine.models import BondTermSheet, Frequency, MarketData; "
        "from bondengine.pricing import price_bond; "
        "ts = BondTermSheet(bond_id='SUBPROC', notional=Decimal('1000'), "
        "issue_date=date(2025, 1, 15), maturity_date=date(2030, 1, 15), "
        "settlement_date=date(2025, 4, 15), coupon_rate=Decimal('0.055'), "
        "frequency=Frequency.SEMI_ANNUAL); "
        "md = MarketData(valuation_date=date(2025, 4, 15), yield_to_maturity=Decimal('0.05')); "
        "out = price_bond(ts, md).model_dump_json(); "
        "print(hashlib.sha256(out.encode()).hexdigest())"
    )
    p1 = subprocess.check_output([sys.executable, "-c", snippet], text=True).strip()
    p2 = subprocess.check_output([sys.executable, "-c", snippet], text=True).strip()
    assert len(p1) == 64
    assert p1 == p2
