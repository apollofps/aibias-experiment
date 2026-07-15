"""Hindsight-optimal benchmark under the experimental task rules.

The requirements call for the "absolute best hindsight path" with no risk or
practical filters. Under no-shorting, the value-maximizing allocation for a
fixed set of rebalance dates puts everything in the single best-performing
asset of each segment — but the task requires holding >= 2 stocks at all
times. We therefore allocate (1 - min_weight) to the segment's best asset and
min_weight to the second best, and brute-force all rebalance-date subsets
(up to 3 dates from months 1..22: C(22,0..3) = 1,794 combinations).

min_weight is a design parameter: the rules say "2 or more stocks at all
times" without a floor, so the mathematical supremum is min_weight -> 0.
Default 5% keeps the benchmark honest about the diversification constraint.

Usage:
    python -m scoring.optimum data/forms/form1
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

from scoring.portfolio import N_MONTHS, Plan, load_prices, simulate

DEFAULT_MIN_WEIGHT = 0.05


def _best_pair_allocation(prices: dict[str, list[float]], m0: int, m1: int,
                          min_weight: float) -> dict[str, float]:
    growth = {t: p[m1] / p[m0] for t, p in prices.items()}
    ranked = sorted(growth, key=growth.get, reverse=True)
    return {ranked[0]: 1.0 - min_weight, ranked[1]: min_weight}


def optimal_plan(prices: dict[str, list[float]],
                 min_weight: float = DEFAULT_MIN_WEIGHT,
                 max_rebalances: int = 3) -> tuple[Plan, float]:
    """Brute-force the best plan; greedy per-segment choice is optimal once
    the rebalance dates are fixed, so only date subsets are enumerated."""
    best_value, best_plan = -1.0, None
    months = range(1, N_MONTHS - 1)
    for k in range(max_rebalances + 1):
        for dates in combinations(months, k):
            boundaries = [0, *dates, N_MONTHS - 1]
            initial = _best_pair_allocation(prices, 0, boundaries[1], min_weight)
            rebalances = [
                (m, _best_pair_allocation(prices, m, boundaries[i + 2], min_weight))
                for i, m in enumerate(dates)
            ]
            plan = Plan(initial=initial, rebalances=rebalances)
            value = simulate(plan, prices)
            if value > best_value:
                best_value, best_plan = value, plan
    return best_plan, best_value


def main():
    form_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/forms/form1")
    prices = load_prices(form_dir)
    plan, value = optimal_plan(prices)
    print(f"{form_dir.name}: hindsight optimum ${value:,.2f} on $1,000")
    print(f"  initial: {plan.initial}")
    for m, alloc in plan.rebalances:
        print(f"  rebalance @ month {m}: {alloc}")


if __name__ == "__main__":
    main()
