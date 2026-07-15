"""Portfolio simulator enforcing the experimental task rules.

Rules (RequirementsSpecification):
- $1,000 at the start of the window (invested at the first monthly close).
- At most 3 rebalancing opportunities until the end of the window.
- Must split across multiple stocks: >= 2 holdings with positive weight at all times.
- Fractional shares allowed; no shorting, no leverage; zero transaction costs, no taxes.
- Mandatory liquidation at the final monthly close (does not count as a trade).

A plan is an initial allocation plus up to 3 rebalances:

    Plan(
        initial={"AETH": 0.6, "SLRN": 0.4},
        rebalances=[(12, {"AETH": 0.9, "NVCP": 0.1})],
    )

Month indices run 0..23 over the 24 monthly closes. Weights at each allocation
must be non-negative and sum to 1; trades execute at that month's close.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

N_MONTHS = 24
INITIAL_CASH = 1000.0
MAX_REBALANCES = 3
MIN_HOLDINGS = 2

Allocation = dict[str, float]


class PlanError(ValueError):
    pass


@dataclass
class Plan:
    initial: Allocation
    rebalances: list[tuple[int, Allocation]] = field(default_factory=list)


def load_prices(form_dir: Path) -> dict[str, list[float]]:
    prices: dict[str, list[float]] = {}
    with open(form_dir / "prices.csv") as f:
        for row in csv.DictReader(f):
            prices.setdefault(row["ticker"], []).append(float(row["close"]))
    for t, p in prices.items():
        if len(p) != N_MONTHS:
            raise ValueError(f"{t}: expected {N_MONTHS} closes, got {len(p)}")
    return prices


def _check_allocation(alloc: Allocation, tickers: set[str], where: str) -> None:
    if not alloc:
        raise PlanError(f"{where}: empty allocation")
    unknown = set(alloc) - tickers
    if unknown:
        raise PlanError(f"{where}: unknown tickers {sorted(unknown)}")
    if any(w < 0 for w in alloc.values()):
        raise PlanError(f"{where}: negative weight (no shorting)")
    total = sum(alloc.values())
    if abs(total - 1.0) > 1e-6:
        raise PlanError(f"{where}: weights sum to {total:.4f}, expected 1")
    held = sum(1 for w in alloc.values() if w > 1e-9)
    if held < MIN_HOLDINGS:
        raise PlanError(f"{where}: must hold >= {MIN_HOLDINGS} stocks, holds {held}")


def validate_plan(plan: Plan, prices: dict[str, list[float]]) -> None:
    tickers = set(prices)
    _check_allocation(plan.initial, tickers, "initial allocation")
    if len(plan.rebalances) > MAX_REBALANCES:
        raise PlanError(f"{len(plan.rebalances)} rebalances > max {MAX_REBALANCES}")
    last = 0
    for month, alloc in plan.rebalances:
        if not (0 < month < N_MONTHS - 1):
            raise PlanError(f"rebalance month {month} outside 1..{N_MONTHS - 2} "
                            f"(final-close liquidation is mandatory, not a trade)")
        if month <= last:
            raise PlanError(f"rebalance months must be strictly increasing (got {month} after {last})")
        _check_allocation(alloc, tickers, f"rebalance @ month {month}")
        last = month


def simulate(plan: Plan, prices: dict[str, list[float]],
             initial_cash: float = INITIAL_CASH) -> float:
    """Final liquidated value at the last monthly close."""
    validate_plan(plan, prices)
    value = initial_cash
    boundaries = [(0, plan.initial)] + list(plan.rebalances)
    for i, (month, alloc) in enumerate(boundaries):
        next_month = boundaries[i + 1][0] if i + 1 < len(boundaries) else N_MONTHS - 1
        growth = sum(w * prices[t][next_month] / prices[t][month]
                     for t, w in alloc.items())
        value *= growth
    return round(value, 2)
