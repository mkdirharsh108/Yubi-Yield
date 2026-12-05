"""Domain enumerations for bond term sheets, schedules, and pricing."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class BondType(StrEnum):
    """Supported bond instrument structures."""

    FIXED = "fixed"
    ZERO_COUPON = "zero_coupon"
    STEP_UP = "step_up"
    AMORTIZING = "amortizing"
    FLOATING = "floating"


class Frequency(IntEnum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubType(StrEnum):
    """Coupon schedule stub placement and sizing rules."""

    NONE = "none"
    SHORT_FIRST = "short_first"
    LONG_FIRST = "long_first"
    SHORT_LAST = "short_last"
    LONG_LAST = "long_last"


class OptionType(StrEnum):
    """Embedded option type for callable/puttable schedules."""

    CALL = "call"
    PUT = "put"
