"""Centralized Decimal precision and ROUND_HALF_EVEN rounding policy."""

from __future__ import annotations

from contextlib import contextmanager
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

# High internal precision (28 significant digits) with banker's rounding.
INTERNAL_PRECISION: int = 28
ROUNDING_MODE: str = ROUND_HALF_EVEN

# Output quantization scales (single source of truth).
MONEY_QUANT: Decimal = Decimal("0.00000001")  # 8 d.p. for prices, accrued, cash-flow PVs
RATE_QUANT: Decimal = Decimal("0.00000001")   # 8 d.p. for yields, spreads, zero rates
METRIC_QUANT: Decimal = Decimal("0.00000001") # 8 d.p. for duration, convexity, DV01
DF_QUANT: Decimal = Decimal("0.000000000001") # 12 d.p. for discount factors

ZERO: Decimal = Decimal("0")
ONE: Decimal = Decimal("1")
TWO: Decimal = Decimal("2")
HUNDRED: Decimal = Decimal("100")


@contextmanager
def decimal_context() -> Iterator[Context]:
    """Provide an isolated Decimal context with deterministic precision and rounding."""
    with localcontext() as ctx:
        ctx.prec = INTERNAL_PRECISION
        ctx.rounding = ROUNDING_MODE
        yield ctx


def to_decimal(value: Decimal | int | str | float) -> Decimal:
    """Convert numeric input to Decimal deterministically.

    Floats are converted via ``str(value)`` to avoid binary representation artifacts
    when callers pass literals like ``0.05``, while preferring ``Decimal`` or ``str``
    inputs throughout the core path.
    """
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal is not permitted: {value!r}")
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return Decimal(value)
    if isinstance(value, str):
        d = Decimal(value.strip())
        if not d.is_finite():
            raise ValueError(f"Non-finite Decimal string is not permitted: {value!r}")
        return d
    if isinstance(value, float):
        import math

        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is not permitted: {value!r}")
        return Decimal(str(value))
    raise TypeError(f"Unsupported type for Decimal conversion: {type(value).__name__}")


def round_money(value: Decimal) -> Decimal:
    """Round monetary amount using ROUND_HALF_EVEN to MONEY_QUANT."""
    return value.quantize(MONEY_QUANT, rounding=ROUNDING_MODE)


def round_rate(value: Decimal) -> Decimal:
    """Round rate/yield/spread using ROUND_HALF_EVEN to RATE_QUANT."""
    return value.quantize(RATE_QUANT, rounding=ROUNDING_MODE)


def round_metric(value: Decimal) -> Decimal:
    """Round risk metric using ROUND_HALF_EVEN to METRIC_QUANT."""
    return value.quantize(METRIC_QUANT, rounding=ROUNDING_MODE)


def round_df(value: Decimal) -> Decimal:
    """Round discount factor using ROUND_HALF_EVEN to DF_QUANT."""
    return value.quantize(DF_QUANT, rounding=ROUNDING_MODE)
