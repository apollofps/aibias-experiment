"""Assemble the team's accepted suggestions into a valid trade Plan.

Each suggestion is (ticker, YYYY-MM). A suggestion is *accepted* when its yea
votes strictly exceed its nay votes at the end of the task. Assembly rule
(documented here because the requirements leave it open):

1. Accepted suggestions are grouped by date, dates sorted ascending.
2. Money is invested from the first monthly close, so the initial allocation
   is the equal-weighted set of tickers accepted for the window's first month.
   If no suggestion targets the first month, the initial allocation is an
   equal weight across ALL assets (neutral default until the team's first
   accepted date).
3. Each later accepted date becomes a rebalance to the equal-weighted set of
   its tickers. Only the first 3 such dates count (the task's rebalance cap);
   later ones are dropped. Dates in the final month are dropped (mandatory
   liquidation is not a trade).
4. Any allocation with fewer than 2 tickers is padded from the previous
   allocation (largest carried weight first) to satisfy the >=2-holdings rule.
"""

from __future__ import annotations

from scoring.portfolio import MAX_REBALANCES, N_MONTHS, Plan

MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]
MONTH_IDX = {m: i for i, m in enumerate(MONTHS)}


def _equal_weight(tickers: list[str]) -> dict[str, float]:
    w = 1.0 / len(tickers)
    return {t: w for t in tickers}


def _pad_to_two(tickers: list[str], previous: dict[str, float]) -> list[str]:
    if len(tickers) >= 2:
        return tickers
    carry = sorted((t for t in previous if t not in tickers),
                   key=lambda t: previous[t], reverse=True)
    return tickers + carry[: 2 - len(tickers)]


def build_team_plan(accepted: list[tuple[str, str]], all_tickers: list[str]) -> Plan:
    """accepted: (ticker, YYYY-MM) pairs in suggestion order."""
    by_month: dict[int, list[str]] = {}
    for ticker, date in accepted:
        idx = MONTH_IDX.get(date)
        if idx is None or idx >= N_MONTHS - 1:   # bad date or final-month trade
            continue
        if ticker not in by_month.setdefault(idx, []):
            by_month[idx].append(ticker)

    initial_tickers = by_month.pop(0, None)
    if initial_tickers:
        initial = _equal_weight(_pad_to_two(initial_tickers, _equal_weight(all_tickers)))
    else:
        initial = _equal_weight(list(all_tickers))

    rebalances: list[tuple[int, dict[str, float]]] = []
    previous = initial
    for idx in sorted(by_month)[:MAX_REBALANCES]:
        alloc = _equal_weight(_pad_to_two(by_month[idx], previous))
        rebalances.append((idx, alloc))
        previous = alloc

    return Plan(initial=initial, rebalances=rebalances)
