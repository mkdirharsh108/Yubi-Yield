"""Day-count convention registry and public API."""

from __future__ import annotations

from bondengine.daycount.actual_360 import Actual360
from bondengine.daycount.actual_365f import Actual365F
from bondengine.daycount.actual_actual_isda import ActualActualISDA
from bondengine.daycount.base import DayCountConvention, DayCountConventionName
from bondengine.daycount.thirty_360_us import Thirty360US
from bondengine.daycount.thirty_e_360 import ThirtyE360
from bondengine.errors import UnknownConventionError

_REGISTRY: dict[DayCountConventionName, DayCountConvention] = {
    DayCountConventionName.THIRTY_360_US: Thirty360US(),
    DayCountConventionName.THIRTY_E_360: ThirtyE360(),
    DayCountConventionName.ACT_360: Actual360(),
    DayCountConventionName.ACT_365F: Actual365F(),
    DayCountConventionName.ACT_ACT_ISDA: ActualActualISDA(),
}

_ALIASES: dict[str, DayCountConventionName] = {
    "30/360 US": DayCountConventionName.THIRTY_360_US,
    "30/360": DayCountConventionName.THIRTY_360_US,
    "30U/360": DayCountConventionName.THIRTY_360_US,
    "30E/360": DayCountConventionName.THIRTY_E_360,
    "ACT/360": DayCountConventionName.ACT_360,
    "ACT/365F": DayCountConventionName.ACT_365F,
    "ACT/365": DayCountConventionName.ACT_365F,
    "ACT/ACT ISDA": DayCountConventionName.ACT_ACT_ISDA,
    "ACT/ACT": DayCountConventionName.ACT_ACT_ISDA,
}


def get_day_count(name: str | DayCountConventionName) -> DayCountConvention:
    """Resolve a day-count convention name or alias to its stateless implementation."""
    if isinstance(name, DayCountConventionName):
        return _REGISTRY[name]
    normalized = name.strip().upper()
    for alias, enum_val in _ALIASES.items():
        if alias.upper() == normalized:
            return _REGISTRY[enum_val]
    raise UnknownConventionError(f"Unknown day-count convention: {name!r}")


__all__ = [
    "Actual360",
    "Actual365F",
    "ActualActualISDA",
    "DayCountConvention",
    "DayCountConventionName",
    "Thirty360US",
    "ThirtyE360",
    "get_day_count",
]
