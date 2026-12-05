"""Batch runner, vectorized equivalence (100k bonds), multiprocess, and streaming tests."""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

import pytest

from bondengine.batch import (
    BatchItem,
    run_batch,
    stream_price_ndjson,
)
from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCountConventionName
from bondengine.models import BondTermSheet, BondType, Frequency, MarketData

if TYPE_CHECKING:
    from pathlib import Path


def _generate_random_items(count: int, seed: int = 42) -> list[BatchItem]:
    rng = random.Random(seed)
    items: list[BatchItem] = []
    base_issue = date(2024, 1, 15)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
    dcs = [DayCountConventionName.THIRTY_360_US, DayCountConventionName.THIRTY_E_360]
    notionals = [Decimal("100"), Decimal("1000"), Decimal("10000")]

    for i in range(count):
        is_zero = (i % 10) == 0
        years = rng.randint(1, 20)
        settle_offset = rng.randint(0, 180)
        settle = base_issue + timedelta(days=settle_offset)
        maturity = date(2024 + years, 1, 15)
        ytm = Decimal(rng.randint(100, 1200)) / Decimal("10000")
        notional = notionals[i % len(notionals)]
        if is_zero:
            ts = BondTermSheet(
                bond_id=f"B-{i}",
                bond_type=BondType.ZERO_COUPON,
                notional=notional,
                issue_date=base_issue,
                maturity_date=maturity,
                settlement_date=settle,
                coupon_rate=Decimal("0"),
                frequency=Frequency.ZERO,
                day_count=DayCountConventionName.ACT_365F,
                business_day_convention=BusinessDayConvention.UNADJUSTED,
            )
        else:
            coupon = Decimal(rng.randint(100, 1000)) / Decimal("10000")
            ts = BondTermSheet(
                bond_id=f"B-{i}",
                bond_type=BondType.FIXED,
                notional=notional,
                issue_date=base_issue,
                maturity_date=maturity,
                settlement_date=settle,
                coupon_rate=coupon,
                frequency=freqs[i % len(freqs)],
                day_count=dcs[i % len(dcs)],
                business_day_convention=BusinessDayConvention.UNADJUSTED,
            )
        md = MarketData(valuation_date=settle, yield_to_maturity=ytm)
        items.append(BatchItem(term_sheet=ts, market_data=md))
    return items


def test_batch_multiprocess_order_and_streaming(tmp_path: Path) -> None:
    items = _generate_random_items(200, seed=7)
    single_res = run_batch(items, mode="decimal", workers=1)
    mp_res = run_batch(items, mode="auto", workers=2, chunk_size=50)
    assert [r.bond_id for r in single_res] == [r.bond_id for r in mp_res]
    for d, v in zip(single_res, mp_res, strict=True):
        assert abs(d.clean_price - v.clean_price) <= Decimal("1e-5")
        assert abs(d.modified_duration - v.modified_duration) <= Decimal("1e-6")

    # Streaming NDJSON I/O path
    in_file = tmp_path / "bonds.ndjson"
    out_file = tmp_path / "priced.ndjson"
    with in_file.open("w", encoding="utf-8") as fh:
        for item in items:
            row = {
                "term_sheet": item.term_sheet.model_dump(mode="json"),
                "market_data": item.market_data.model_dump(mode="json"),
            }
            fh.write(json.dumps(row) + "\n")

    written = stream_price_ndjson(in_file, out_file, mode="auto", workers=1, chunk_size=60)
    assert written == 200
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 200
    first_out = json.loads(lines[0])
    assert first_out["bond_id"] == "B-0"
    assert Decimal(first_out["clean_price"]) == mp_res[0].clean_price


@pytest.mark.slow
def test_batch_100k_equivalence_decimal_vs_vectorized() -> None:
    items = _generate_random_items(100_000, seed=12345)
    dec_res = run_batch(items, mode="decimal", workers=4, chunk_size=12_500)
    vec_res = run_batch(items, mode="vectorized", workers=4, chunk_size=25_000)
    assert len(dec_res) == 100_000
    assert len(vec_res) == 100_000

    for item, d, v in zip(items, dec_res, vec_res, strict=True):
        tol_money = Decimal("1e-4") * (item.term_sheet.notional / Decimal("100"))
        assert abs(d.clean_price - v.clean_price) <= tol_money
        assert abs(d.dirty_price - v.dirty_price) <= tol_money
        assert abs(d.macaulay_duration - v.macaulay_duration) <= Decimal("1e-5")
        assert abs(d.convexity - v.convexity) <= Decimal("1e-4")
