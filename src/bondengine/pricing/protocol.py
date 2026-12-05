"""Discount-curve protocol shared between pricing and curve modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from datetime import date
    from decimal import Decimal


class DiscountCurve(Protocol):
    """Protocol for deterministic zero-coupon discount curves."""

    @property
    def valuation_date(self) -> date:
        """Curve anchor valuation date."""

    def discount_factor(self, target_date: date) -> Decimal:
        """Return the discount factor DF(valuation_date, target_date)."""

    def zero_rate(self, target_date: date) -> Decimal:
        """Return the continuously compounded zero rate to target_date."""

    def forward_rate(self, start_date: date, end_date: date, year_fraction: Decimal) -> Decimal:
        """Return the simply compounded forward rate over [start_date, end_date]."""
