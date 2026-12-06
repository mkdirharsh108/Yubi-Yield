"""Benchmark suite for latency, throughput (1k / 100k / 1M), multiprocess speedup, and memory."""

from __future__ import annotations

import os
import platform
import sys
import time
import tracemalloc
from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from bondengine.batch import BatchItem, run_batch
from bondengine.batch.vectorized import price_bonds_vectorized
from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCountConventionName
from bondengine.models import BondTermSheet, Frequency, MarketData
from bondengine.pricing import price_bond
from bondengine.pricing.risk import price_and_deriv_from_yield
from bondengine.pricing.cashflows import project_cash_flows
from bondengine.schedule import generate_schedule


def _make_items(count: int) -> list[BatchItem]:
    items: list[BatchItem] = []
    issue = date(2024, 1, 15)
    for i in range(count):
        years = 2 + (i % 15)
        settle = issue + timedelta(days=(i % 90))
        ts = BondTermSheet(
            bond_id=f"BENCH-{i}",
            notional=Decimal("1000"),
            issue_date=issue,
            maturity_date=date(2024 + years, 1, 15),
            settlement_date=settle,
            coupon_rate=Decimal("0.04") + Decimal(i % 40) / Decimal("10000"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConventionName.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        md = MarketData(
            valuation_date=settle,
            yield_to_maturity=Decimal("0.05") + Decimal(i % 30) / Decimal("10000"),
        )
        items.append(BatchItem(term_sheet=ts, market_data=md))
    return items


def _legacy_pow_price_and_deriv(ts: BondTermSheet, md: MarketData) -> Decimal:
    """Baseline unoptimized Decimal path using transcendental base**(-tau) per cash flow."""
    sched = generate_schedule(ts, valuation_date=md.valuation_date)
    proj = project_cash_flows(ts, sched)
    assert md.yield_to_maturity is not None
    freq_dec = Decimal(proj.compounding_freq)
    base = Decimal("1") + md.yield_to_maturity / freq_dec
    dirty = Decimal("0")
    for cf in proj.cash_flows:
        dirty += cf.total_cash_flow * (base ** (-cf.tau_periods))
    return dirty


def main() -> None:
    print("=== Hardware & Environment ===")
    print(f"OS: {platform.platform()}")
    print(f"CPU count: {os.cpu_count()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy: {np.__version__}")

    # 1. Single-bond Decimal latency distribution (1,000 bonds)
    items_1k = _make_items(1000)
    latencies_ms: list[float] = []
    tracemalloc.start()
    t0 = time.perf_counter()
    for it in items_1k:
        s0 = time.perf_counter()
        price_bond(it.term_sheet, it.market_data)
        latencies_ms.append((time.perf_counter() - s0) * 1000.0)
    t_1k_single = time.perf_counter() - t0
    _, peak_1k = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    lat_arr = np.array(latencies_ms)
    print("\n=== Single-Bond Decimal Latency (1k bonds) ===")
    print(
        f"p50={np.percentile(lat_arr, 50):.3f} ms | "
        f"p95={np.percentile(lat_arr, 95):.3f} ms | "
        f"p99={np.percentile(lat_arr, 99):.3f} ms | "
        f"throughput={1000 / t_1k_single:,.1f} bonds/s | peak_mem={peak_1k / 1e6:.2f} MB"
    )

    # 2. Measured Optimization: transcendental base**(-tau) vs incremental df *= v
    ts_opt = items_1k[0].term_sheet
    md_opt = items_1k[0].market_data
    sched_opt = generate_schedule(ts_opt, valuation_date=md_opt.valuation_date)
    proj_opt = project_cash_flows(ts_opt, sched_opt)
    ytm_opt = md_opt.yield_to_maturity
    assert ytm_opt is not None

    t_b0 = time.perf_counter()
    for _ in range(500):
        _legacy_pow_price_and_deriv(ts_opt, md_opt)
    t_before = time.perf_counter() - t_b0

    t_a0 = time.perf_counter()
    for _ in range(500):
        price_and_deriv_from_yield(proj_opt.cash_flows, ytm_opt, proj_opt.compounding_freq)
    t_after = time.perf_counter() - t_a0
    print("\n=== Measured Optimization (500 evals) ===")
    print(f"Before (base**(-tau) per CF): {t_before:.4f}s")
    print(f"After  (incremental df*=v):   {t_after:.4f}s | Speedup: {t_before / t_after:.2f}x")

    # 3. Single vs Multi-Process Decimal Batch (10k bonds)
    items_10k = _make_items(10_000)
    t_s0 = time.perf_counter()
    run_batch(items_10k, mode="decimal", workers=1)
    t_sp = time.perf_counter() - t_s0

    workers = min(4, os.cpu_count() or 1)
    t_m0 = time.perf_counter()
    run_batch(items_10k, mode="decimal", workers=workers, chunk_size=2500)
    t_mp = time.perf_counter() - t_m0
    print(f"\n=== Decimal Batch 10k (1 worker vs {workers} workers) ===")
    print(
        f"1-worker: {t_sp:.3f}s ({10_000 / t_sp:,.0f} bonds/s) | "
        f"{workers}-workers: {t_mp:.3f}s ({10_000 / t_mp:,.0f} bonds/s) | "
        f"Speedup: {t_sp / t_mp:.2f}x"
    )

    # 4. Vectorized NumPy Kernel Throughput at 1k / 100k / 1M bonds
    print("\n=== Vectorized NumPy Kernel (1k / 100k / 1M bonds) ===")
    for n in (1_000, 100_000, 1_000_000):
        notional = np.full(n, 1000.0, dtype=np.float64)
        coupon_cash = np.full(n, 25.0, dtype=np.float64)
        accrued = np.full(n, 8.33, dtype=np.float64)
        n_periods = np.full(n, 20, dtype=np.int64)
        w_frac = np.full(n, 0.667, dtype=np.float64)
        freq = np.full(n, 2.0, dtype=np.float64)
        is_zero = np.zeros(n, dtype=bool)
        ytm = np.linspace(0.02, 0.09, n, dtype=np.float64)

        tracemalloc.start()
        tv0 = time.perf_counter()
        price_bonds_vectorized(notional, coupon_cash, accrued, n_periods, w_frac, freq, is_zero, ytm=ytm)
        dt = time.perf_counter() - tv0
        _, peak_v = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(
            f"N={n:>9,d}: elapsed={dt:.4f}s | throughput={n / dt:,.0f} bonds/s | "
            f"peak_py_mem={peak_v / 1e6:.2f} MB"
        )


if __name__ == "__main__":
    main()
