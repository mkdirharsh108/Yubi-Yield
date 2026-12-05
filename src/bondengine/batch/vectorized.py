"""High-throughput O(1)-per-bond vectorized NumPy pricing kernel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class VectorizedBatchResult:
    """Columnar float64 pricing and risk outputs matching Decimal PricingResult fields."""

    clean_price: FloatArray
    dirty_price: FloatArray
    accrued_interest: FloatArray
    yield_to_maturity: FloatArray
    macaulay_duration: FloatArray
    modified_duration: FloatArray
    convexity: FloatArray
    dv01: FloatArray


def _evaluate_price_and_moments(
    notional: FloatArray,
    coupon_cash: FloatArray,
    n_periods: IntArray,
    w_frac: FloatArray,
    freq: FloatArray,
    ytm: FloatArray,
    is_zero: npt.NDArray[np.bool_],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute dirty price, dP/dy, and second-moment sum in O(1) vectorized NumPy.

    For coupon-bearing regular schedules with cash flow ``c`` at period times
    ``tau_k = (w - 1) + k`` for ``k = 1..n``, uses exact closed-form geometric
    series sums S0, S1, S2 with a safe Taylor-like fallback when ``|y / f| < 1e-5``.
    """
    r = ytm / freq
    base = 1.0 + r
    if np.any(base <= 0.0):
        raise ValueError("Invalid yield: 1 + y/freq must be strictly positive")

    v = 1.0 / base
    n_f = n_periods.astype(np.float64)

    # Default closed-form sums for |r| >= 1e-5
    safe = np.abs(r) >= 1e-5
    v_safe = np.where(safe, v, 0.5)
    one_minus_v = 1.0 - v_safe
    v_n = np.power(v_safe, n_f)
    v_np1 = v_n * v_safe

    s0_cf = v_safe * (1.0 - v_n) / one_minus_v
    s1_cf = v_safe * (1.0 - (n_f + 1.0) * v_n + n_f * v_np1) / (one_minus_v ** 2)
    s2_cf = (
        v_safe * (1.0 + v_safe)
        - v_np1
        * (
            (n_f + 1.0) ** 2
            - (2.0 * n_f * n_f + 2.0 * n_f - 1.0) * v_safe
            + (n_f ** 2) * v_safe * v_safe
        )
    ) / (one_minus_v ** 3)

    # Near-zero yield fallback using direct polynomial/Faulhaber approximation (exact at r->0)
    # Using exact finite sum for small |r| via log/exp or loop over the small masked subset
    s0 = np.empty_like(r)
    s1 = np.empty_like(r)
    s2 = np.empty_like(r)
    s0[safe] = s0_cf[safe]
    s1[safe] = s1_cf[safe]
    s2[safe] = s2_cf[safe]

    if np.any(~safe):
        idx_ns = np.flatnonzero(~safe)
        for idx in idx_ns:
            ni = int(n_periods[idx])
            vi = float(v[idx])
            ks = np.arange(1, ni + 1, dtype=np.float64)
            vp = np.power(vi, ks)
            s0[idx] = float(np.sum(vp))
            s1[idx] = float(np.sum(ks * vp))
            s2[idx] = float(np.sum((ks * ks) * vp))

    v_wm1 = np.power(v, w_frac - 1.0)
    v_last = np.power(v, w_frac + n_f - 1.0)

    # For zero-coupon bonds: only final principal at tau = w_frac (with n_periods == 1)
    tau_zero = w_frac
    v_zero = np.power(v, tau_zero)

    dirty_coupon = v_wm1 * (coupon_cash * s0) + notional * v_last
    dirty_zero = notional * v_zero
    dirty = np.where(is_zero, dirty_zero, dirty_coupon)

    # First moment M1 = sum(tau * CF * DF)
    m1_coupon = (
        v_wm1 * coupon_cash * ((w_frac - 1.0) * s0 + s1)
        + notional * (w_frac + n_f - 1.0) * v_last
    )
    m1_zero = notional * tau_zero * v_zero
    m1 = np.where(is_zero, m1_zero, m1_coupon)

    # Second moment M2 = sum(tau * (tau + 1) * CF * DF)
    m2_coupon = (
        v_wm1 * coupon_cash * ((w_frac - 1.0) * w_frac * s0 + (2.0 * w_frac - 1.0) * s1 + s2)
        + notional * (w_frac + n_f - 1.0) * (w_frac + n_f) * v_last
    )
    m2_zero = notional * tau_zero * (tau_zero + 1.0) * v_zero
    m2 = np.where(is_zero, m2_zero, m2_coupon)

    return dirty, m1, m2


def price_bonds_vectorized(
    notional: FloatArray,
    coupon_cash: FloatArray,
    accrued_interest: FloatArray,
    n_periods: IntArray,
    w_frac: FloatArray,
    freq: FloatArray,
    is_zero: npt.NDArray[np.bool_],
    ytm: FloatArray | None = None,
    target_dirty_price: FloatArray | None = None,
    max_iter: int = 30,
    tol: float = 1e-12,
) -> VectorizedBatchResult:
    """Price a homogeneous-schema batch of regular fixed or zero-coupon bonds via NumPy.

    Supports either pricing from ``ytm`` or solving ``ytm`` from ``target_dirty_price``
    via vectorized safeguarded Newton-Raphson.
    """
    n_bonds = len(notional)
    if n_bonds == 0:
        empty = np.empty(0, dtype=np.float64)
        return VectorizedBatchResult(empty, empty, empty, empty, empty, empty, empty, empty)

    if ytm is None:
        if target_dirty_price is None:
            raise ValueError("Either ytm or target_dirty_price must be provided")
        # Vectorized bracketed Newton-Raphson for YTM
        y = np.where(notional > 0.0, (coupon_cash * freq) / notional, 0.05)
        y = np.maximum(y, -freq + 1e-4)
        lo = np.full(n_bonds, -freq + 1e-4, dtype=np.float64)
        hi = np.full(n_bonds, 2.0, dtype=np.float64)

        for _ in range(max_iter):
            dirty_cur, m1_cur, _ = _evaluate_price_and_moments(
                notional, coupon_cash, n_periods, w_frac, freq, y, is_zero
            )
            diff = dirty_cur - target_dirty_price
            if np.all(np.abs(diff) <= tol * np.maximum(1.0, target_dirty_price)):
                break
            lo = np.where(diff > 0.0, y, lo)
            hi = np.where(diff < 0.0, y, hi)
            dp_dy = -m1_cur / (freq * (1.0 + y / freq))
            cand = np.where(np.abs(dp_dy) > 1e-18, y - diff / dp_dy, 0.5 * (lo + hi))
            in_bracket = (cand > lo) & (cand < hi)
            y = np.where(in_bracket, cand, 0.5 * (lo + hi))
        ytm_arr = y
    else:
        ytm_arr = np.asarray(ytm, dtype=np.float64)

    dirty, m1, m2 = _evaluate_price_and_moments(
        notional, coupon_cash, n_periods, w_frac, freq, ytm_arr, is_zero
    )
    clean = dirty - accrued_interest
    base = 1.0 + ytm_arr / freq
    mac_dur = m1 / (freq * dirty)
    mod_dur = mac_dur / base
    convexity = m2 / ((freq ** 2) * (base ** 2) * dirty)

    bp = 1e-4
    can_bump = (1.0 + (ytm_arr - bp) / freq) > 0.0
    y_dn = np.where(can_bump, ytm_arr - bp, ytm_arr)
    y_up = ytm_arr + bp
    p_dn, _, _ = _evaluate_price_and_moments(
        notional, coupon_cash, n_periods, w_frac, freq, y_dn, is_zero
    )
    p_up, _, _ = _evaluate_price_and_moments(
        notional, coupon_cash, n_periods, w_frac, freq, y_up, is_zero
    )
    dv01 = np.where(can_bump, 0.5 * (p_dn - p_up), mod_dur * dirty * bp)

    return VectorizedBatchResult(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued_interest,
        yield_to_maturity=ytm_arr,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )
