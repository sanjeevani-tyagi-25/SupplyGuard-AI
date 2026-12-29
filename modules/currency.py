"""Centralized INR currency configuration and Indian numbering formatter for SupplyGuard AI."""

from __future__ import annotations

import math
from typing import Any


# Single source of truth for demo dataset conversion from original USD figures
USD_TO_INR: float = 92.86
CURRENCY_SYMBOL: str = "₹"
CURRENCY_CODE: str = "INR"

DEFAULT_BUDGET_INR: float = round(1200.0 * USD_TO_INR, 2)  # ₹1,11,432.00
DEFAULT_TRANSFER_COST_PER_UNIT_INR: float = round(0.25 * USD_TO_INR, 2)  # ₹23.22


def usd_to_inr(amount_usd: float) -> float:
    """Convert an original USD demo amount to INR using the centralized rate."""
    return round(float(amount_usd) * USD_TO_INR, 2)


def _group_indian_digits(digits: str) -> str:
    """Group integer digits using Indian lakh/crore placement (##,##,###)."""
    if len(digits) <= 3:
        return digits
    last3 = digits[-3:]
    rest = digits[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return ",".join(reversed(groups)) + "," + last3


def format_inr(amount: Any, decimals: int = 0, include_symbol: bool = True) -> str:
    """Format a numeric amount in INR with Indian lakh/crore separators (e.g., ₹7,16,778)."""
    try:
        val = float(amount)
    except (TypeError, ValueError):
        val = 0.0

    if math.isnan(val) or math.isinf(val):
        val = 0.0

    sign = "-" if val < 0 else ""
    abs_val = abs(val)

    if decimals <= 0:
        rounded_int = int(round(abs_val))
        formatted = _group_indian_digits(str(rounded_int))
    else:
        fixed = f"{abs_val:.{decimals}f}"
        int_part, frac_part = fixed.split(".")
        formatted = f"{_group_indian_digits(int_part)}.{frac_part}"

    prefix = CURRENCY_SYMBOL if include_symbol else ""
    return f"{sign}{prefix}{formatted}"
