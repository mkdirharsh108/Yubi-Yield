"""High-throughput batch pricing runner (Decimal, vectorized, and multiprocessing)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

import numpy as np

from bondengine.batch.vectorized import VectorizedBatchResult, price_bonds_vectorized
from bondengine.daycount import DayCountConventionName, get_day_count
from bondengine.models.enums import BondType, Frequency
from bondengine.precision import HUNDRED, ZERO, round_metric, round_money, round_rate
from bondengine.pricing import price_bond
from bondengine.schedule import BondSchedule, generate_schedule

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bondengine.models.market_data import MarketData
    from bondengine.models.results import PricingResult
    from bondengine.models.term_sheet import BondTermSheet

BatchMode = Literal["auto", "decimal", "vectorized"]


@dataclass(frozen=True, slots=True)
class BatchItem:
    """Pair of validated term sheet and market data for batch pricing."""

    term_sheet: BondTermSheet
    market_data: MarketData


@dataclass(frozen=True, slots=True)
class BatchSummaryItem:
    """Compact deterministic pricing summary produced by both Decimal and vectorized paths."""

    bond_id: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    yield_to_maturity: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal


def _price_decimal_chunk(chunk: Sequence[BatchItem]) -> list[PricingResult]:
    """Worker-safe pure function to price a chunk using the exact Decimal engine."""
    return [price_bond(item.term_sheet, item.market_data) for item in chunk]


def _price_decimal_summary_chunk(chunk: Sequence[BatchItem]) -> list[BatchSummaryItem]:
    """Worker-safe Decimal pricer returning compact summaries to minimize IPC serialization."""
    return [_to_summary_decimal(price_bond(item.term_sheet, item.market_data)) for item in chunk]


def _is_vectorizable(ts: BondTermSheet, md: MarketData) -> bool:
    """Check whether a bond is eligible for the closed-form O(1) vectorized kernel."""
    if ts.bond_type not in (BondType.FIXED, BondType.ZERO_COUPON):
        return False
    if ts.call_put_schedule or ts.step_up_schedule or ts.amortization_schedule:
        return False
    if ts.ex_coupon_days > 0:
        return False
    if md.curve_quotes or md.zero_points or md.z_spread is not None:
        return False
    return (
        md.yield_to_maturity is not None
        or md.clean_price is not None
        or md.dirty_price is not None
    )


def _schedule_key(
    ts: BondTermSheet, val_date: date
) -> tuple[date, date, date | None, date | None, int, Frequency, str, str, str, bool, bool, int]:
    return (
        ts.issue_date,
        ts.maturity_date,
        ts.trade_date,
        ts.settlement_date,
        ts.settlement_lag,
        ts.frequency,
        ts.stub_type.value,
        ts.business_day_convention.value,
        ts.calendar_name,
        ts.eom,
        ts.adjust_accrual_periods,
        val_date.toordinal(),
    )


def _extract_vector_params(
    items: Sequence[BatchItem],
) -> tuple[
    list[int],
    list[date],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[int],
]:
    """Extract vectorized parameters for regular fixed/zero bonds, with Decimal fallback indices."""
    vec_indices: list[int] = []
    vec_settle_dates: list[date] = []
    fallback_indices: list[int] = []

    notional_l: list[float] = []
    coupon_cash_l: list[float] = []
    accrued_l: list[float] = []
    n_periods_l: list[int] = []
    w_frac_l: list[float] = []
    freq_l: list[float] = []
    is_zero_l: list[bool] = []
    ytm_l: list[float] = []

    # Local per-call schedule cache (no global mutable state!)
    sched_cache: dict[tuple[object, ...], BondSchedule] = {}

    for idx, item in enumerate(items):
        ts = item.term_sheet
        md = item.market_data
        if not _is_vectorizable(ts, md):
            fallback_indices.append(idx)
            continue

        key = _schedule_key(ts, md.valuation_date) + (ts.holidays,)
        sched = sched_cache.get(key)
        if sched is None:
            sched = generate_schedule(ts, valuation_date=md.valuation_date)
            sched_cache[key] = sched

        # Check regular period uniformity required by O(1) closed-form geometric kernel:
        # must have non-stub regular periods and uniform accrual factor across periods
        if ts.bond_type != BondType.ZERO_COUPON and any(p.is_stub for p in sched.periods):
            fallback_indices.append(idx)
            continue

        dc = get_day_count(ts.day_count)
        settlement = sched.settlement_date
        active_idx = 0
        for p_i, p in enumerate(sched.periods):
            if p.accrual_start <= settlement < p.accrual_end:
                active_idx = p_i
                break

        rem_periods = sched.periods[active_idx:]
        if not rem_periods:
            fallback_indices.append(idx)
            continue

        if ts.bond_type == BondType.ZERO_COUPON:
            freq_val = 2.0
            yf = float(dc.year_fraction(settlement, ts.maturity_date))
            w_val = yf * freq_val
            acc_val = 0.0
            c_cash = 0.0
            n_rem = 1
            z_flag = True
        else:
            # Verify uniform period accrual factor (e.g., 30/360 US or 30E/360)
            p0 = rem_periods[0]
            alpha0 = dc.year_fraction(p0.accrual_start, p0.accrual_end, p0.ref_start, p0.ref_end)
            if ts.day_count not in (
                DayCountConventionName.THIRTY_360_US,
                DayCountConventionName.THIRTY_E_360,
            ) and len(rem_periods) > 1:
                fallback_indices.append(idx)
                continue

            freq_val = float(int(ts.frequency))
            n_val = float(ts.notional)
            r_val = float(ts.coupon_rate)
            c_cash = n_val * r_val * float(alpha0)
            full_yf = float(alpha0)
            rem_yf = float(dc.year_fraction(settlement, p0.accrual_end))
            w_val = rem_yf / full_yf if full_yf > 0.0 else 1.0
            acc_yf = (
                float(dc.year_fraction(p0.accrual_start, settlement))
                if settlement > p0.accrual_start
                else 0.0
            )
            acc_val = n_val * r_val * acc_yf
            n_rem = len(rem_periods)
            z_flag = False

        if md.yield_to_maturity is None:
            fallback_indices.append(idx)
            continue

        vec_indices.append(idx)
        vec_settle_dates.append(settlement)
        notional_l.append(float(ts.notional))
        coupon_cash_l.append(c_cash)
        accrued_l.append(acc_val)
        n_periods_l.append(n_rem)
        w_frac_l.append(w_val)
        freq_l.append(freq_val)
        is_zero_l.append(z_flag)
        ytm_l.append(float(md.yield_to_maturity))

    return (
        vec_indices,
        vec_settle_dates,
        np.array(notional_l, dtype=np.float64),
        np.array(coupon_cash_l, dtype=np.float64),
        np.array(accrued_l, dtype=np.float64),
        np.array(n_periods_l, dtype=np.int64),
        np.array(w_frac_l, dtype=np.float64),
        np.array(freq_l, dtype=np.float64),
        np.array(is_zero_l, dtype=np.bool_),
        np.array(ytm_l, dtype=np.float64),
        fallback_indices,
    )


def _to_summary_decimal(res: PricingResult) -> BatchSummaryItem:
    return BatchSummaryItem(
        bond_id=res.bond_id,
        settlement_date=res.settlement_date,
        clean_price=res.clean_price,
        dirty_price=res.dirty_price,
        accrued_interest=res.accrued_interest,
        yield_to_maturity=res.yield_to_maturity,
        macaulay_duration=res.macaulay_duration,
        modified_duration=res.modified_duration,
        convexity=res.convexity,
        dv01=res.dv01,
    )


def _price_auto_chunk(chunk: Sequence[BatchItem]) -> list[BatchSummaryItem]:
    """Price a chunk using vectorized NumPy for regular bonds and Decimal fallback for others."""
    (
        vec_idx,
        vec_settle_dates,
        notional,
        coupon_cash,
        accrued,
        n_periods,
        w_frac,
        freq,
        is_zero,
        ytm,
        fallback_idx,
    ) = _extract_vector_params(chunk)

    out: list[BatchSummaryItem | None] = [None] * len(chunk)

    if vec_idx:
        vec_res: VectorizedBatchResult = price_bonds_vectorized(
            notional=notional,
            coupon_cash=coupon_cash,
            accrued_interest=accrued,
            n_periods=n_periods,
            w_frac=w_frac,
            freq=freq,
            is_zero=is_zero,
            ytm=ytm,
        )
        for pos, orig_idx in enumerate(vec_idx):
            item = chunk[orig_idx]
            acc_d = round_money(Decimal(str(vec_res.accrued_interest[pos])))
            dirty_d = round_money(Decimal(str(vec_res.dirty_price[pos])))
            clean_d = dirty_d - acc_d
            out[orig_idx] = BatchSummaryItem(
                bond_id=item.term_sheet.bond_id,
                settlement_date=vec_settle_dates[pos],
                clean_price=clean_d,
                dirty_price=dirty_d,
                accrued_interest=acc_d,
                yield_to_maturity=round_rate(Decimal(str(vec_res.yield_to_maturity[pos]))),
                macaulay_duration=round_metric(Decimal(str(vec_res.macaulay_duration[pos]))),
                modified_duration=round_metric(Decimal(str(vec_res.modified_duration[pos]))),
                convexity=round_metric(Decimal(str(vec_res.convexity[pos]))),
                dv01=round_metric(Decimal(str(vec_res.dv01[pos]))),
            )

    for orig_idx in fallback_idx:
        item = chunk[orig_idx]
        out[orig_idx] = _to_summary_decimal(price_bond(item.term_sheet, item.market_data))

    return [r for r in out if r is not None]


def run_batch_decimal(
    items: Sequence[BatchItem],
    workers: int = 1,
    chunk_size: int = 2000,
) -> list[PricingResult]:
    """Price all bonds with the full Decimal engine, preserving deterministic input order."""
    if not items:
        return []
    if workers <= 1 or len(items) <= chunk_size:
        return _price_decimal_chunk(items)

    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    results: list[PricingResult] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk_out in pool.map(_price_decimal_chunk, chunks):
            results.extend(chunk_out)
    return results


def run_batch(
    items: Sequence[BatchItem],
    mode: BatchMode = "auto",
    workers: int = 1,
    chunk_size: int = 10000,
) -> list[BatchSummaryItem]:
    """Price a batch of bonds deterministically using Decimal, vectorized, or auto hybrid mode."""
    if not items:
        return []

    if mode == "decimal":
        if workers <= 1 or len(items) <= chunk_size:
            return _price_decimal_summary_chunk(items)
        chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
        results_dec: list[BatchSummaryItem] = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk_out in pool.map(_price_decimal_summary_chunk, chunks):
                results_dec.extend(chunk_out)
        return results_dec

    if workers <= 1 or len(items) <= chunk_size:
        return _price_auto_chunk(items)

    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    results: list[BatchSummaryItem] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk_out in pool.map(_price_auto_chunk, chunks):
            results.extend(chunk_out)
    return results


def summarize_decimal_vs_vectorized_diff(
    items: Sequence[BatchItem],
) -> tuple[Decimal, Decimal]:
    """Compare Decimal and vectorized batch outputs; return (max_clean_diff, max_ytm_diff)."""
    dec_res = run_batch_decimal(items, workers=1)
    vec_res = run_batch(items, mode="vectorized", workers=1)
    max_clean = ZERO
    max_ytm = ZERO
    for d, v in zip(dec_res, vec_res, strict=True):
        scale = max(Decimal("1"), d.remaining_notional / HUNDRED)
        cd = abs(d.clean_price - v.clean_price) / scale
        yd = abs(d.yield_to_maturity - v.yield_to_maturity)
        if cd > max_clean:
            max_clean = cd
        if yd > max_ytm:
            max_ytm = yd
    return max_clean, max_ytm
