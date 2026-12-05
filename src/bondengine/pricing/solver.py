"""Safeguarded Newton-Raphson + bisection root-finder for yield and spread solving."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from bondengine.errors import SolverError
from bondengine.precision import TWO, ZERO, decimal_context

if TYPE_CHECKING:
    from collections.abc import Callable


def solve_monotone_root(
    fn_and_deriv: Callable[[Decimal], tuple[Decimal, Decimal]],
    initial_guess: Decimal,
    lower_bound: Decimal,
    upper_bound: Decimal = Decimal("50"),
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> Decimal:
    """Solve ``f(x) = 0`` for a strictly decreasing function with bracketed Newton-Raphson.

    Combines Newton-Raphson quadratic steps with automatic bisection fallback whenever
    a Newton step jumps outside the active bracket or encounters a flat derivative.
    Raises ``SolverError`` if bracketing or convergence fails.
    """
    if max_iter <= 0:
        raise SolverError(f"max_iter must be positive, got {max_iter}")
    if tol <= ZERO:
        raise SolverError(f"tol must be positive, got {tol}")

    with decimal_context():
        # Step 1: Establish a valid sign-changing bracket [lo, hi]
        x0 = max(lower_bound, min(upper_bound, initial_guess))
        f0, _ = fn_and_deriv(x0)
        if abs(f0) <= tol:
            return x0

        # Probe downward toward lower_bound and upward toward upper_bound
        lo = x0
        hi = x0
        f_lo = f0
        f_hi = f0

        if f0 < ZERO:
            # Need f_lo > 0 -> move lower toward lower_bound
            step = Decimal("0.05")
            for _ in range(40):
                cand = max(lower_bound, lo - step)
                fc, _ = fn_and_deriv(cand)
                lo = cand
                f_lo = fc
                if f_lo >= ZERO:
                    break
                if cand == lower_bound:
                    break
                step *= TWO
        else:
            # Need f_hi < 0 -> move higher toward upper_bound
            step = Decimal("0.05")
            for _ in range(40):
                cand = min(upper_bound, hi + step)
                fc, _ = fn_and_deriv(cand)
                hi = cand
                f_hi = fc
                if f_hi <= ZERO:
                    break
                if cand == upper_bound:
                    break
                step *= TWO

        if abs(f_lo) <= tol:
            return lo
        if abs(f_hi) <= tol:
            return hi
        if f_lo * f_hi > ZERO:
            raise SolverError(
                f"Failed to bracket root in [{lower_bound}, {upper_bound}]: "
                f"f({lo})={f_lo}, f({hi})={f_hi}"
            )

        # Ensure lo has f_lo >= 0 and hi has f_hi <= 0
        if f_lo < ZERO:
            lo, hi = hi, lo
            f_lo, f_hi = f_hi, f_lo

        # Step 2: Safeguarded Newton-Raphson with bisection fallback
        x = (lo + hi) / TWO
        if lo <= x0 <= hi or hi <= x0 <= lo:
            x = x0

        for _ in range(max_iter):
            fx, dfx = fn_and_deriv(x)
            if abs(fx) <= tol:
                return x

            if fx > ZERO:
                lo = x
                f_lo = fx
            else:
                hi = x
                f_hi = fx

            if abs(hi - lo) <= tol:
                return (lo + hi) / TWO

            # Candidate Newton step
            newton_valid = False
            x_newton = ZERO
            if abs(dfx) > Decimal("1e-20"):
                x_newton = x - fx / dfx
                low_min, high_max = (lo, hi) if lo < hi else (hi, lo)
                if low_min < x_newton < high_max:
                    newton_valid = True

            x = x_newton if newton_valid else (lo + hi) / TWO

        raise SolverError(
            f"Root-finder failed to converge within {max_iter} iterations (tol={tol}); "
            f"final bracket=[{lo}, {hi}]"
        )
