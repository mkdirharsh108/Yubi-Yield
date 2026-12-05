"""Typed domain exceptions for the Bond Pricing Engine."""

from __future__ import annotations


class BondEngineError(Exception):
    """Base exception for all bond engine domain errors."""


class ValidationError(BondEngineError, ValueError):
    """Raised when term sheet, market data, or convention validation fails."""


class UnknownConventionError(ValidationError):
    """Raised when an unsupported day-count, frequency, or business-day convention is requested."""


class InvalidDateRangeError(ValidationError):
    """Raised when dates violate ordering invariants (e.g., maturity <= settlement)."""


class ScheduleError(BondEngineError):
    """Raised when cash-flow schedule generation fails or encounters inconsistent stubs."""


class SolverError(BondEngineError):
    """Raised when root-finding (YTM, YTC, YTP, Z-spread) fails to converge or bracket."""


class CurveError(BondEngineError):
    """Raised when zero-curve bootstrapping or interpolation fails."""


class ElasticityError(BondEngineError):
    """Raised when OLS demand estimation or revenue optimization encounters invalid inputs."""
