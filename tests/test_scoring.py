import pytest

from scoring.portfolio import Plan, PlanError, simulate, validate_plan
from scoring.optimum import optimal_plan

# Deterministic toy market: A doubles linearly-ish, B halves, C flat.
PRICES = {
    "AAAA": [10.0 * (1 + i / 23) for i in range(24)],   # +100% overall
    "BBBB": [20.0 * (1 - 0.5 * i / 23) for i in range(24)],  # -50% overall
    "CCCC": [30.0 for _ in range(24)],                  # flat
}


def test_buy_and_hold_two_stocks():
    plan = Plan(initial={"AAAA": 0.5, "CCCC": 0.5})
    # 500 in AAAA doubles to 1000; 500 in CCCC stays 500.
    assert simulate(plan, PRICES) == 1500.00


def test_rebalance_moves_value():
    # Hold A+C, then at month 23-1... use month 12: A has grown by factor
    # (1 + 12/23); value = 500*(1+12/23) + 500. Then all into C+B split.
    plan = Plan(initial={"AAAA": 0.5, "CCCC": 0.5},
                rebalances=[(12, {"CCCC": 0.5, "BBBB": 0.5})])
    v12 = 500 * (1 + 12 / 23) + 500
    b_growth = PRICES["BBBB"][23] / PRICES["BBBB"][12]
    expected = round(v12 * (0.5 + 0.5 * b_growth), 2)
    assert simulate(plan, PRICES) == expected


def test_single_holding_rejected():
    with pytest.raises(PlanError, match="hold >= 2"):
        validate_plan(Plan(initial={"AAAA": 1.0}), PRICES)


def test_shorting_rejected():
    with pytest.raises(PlanError, match="shorting"):
        validate_plan(Plan(initial={"AAAA": 1.5, "BBBB": -0.5}), PRICES)


def test_weights_must_sum_to_one():
    with pytest.raises(PlanError, match="sum"):
        validate_plan(Plan(initial={"AAAA": 0.5, "BBBB": 0.4}), PRICES)


def test_too_many_rebalances_rejected():
    alloc = {"AAAA": 0.5, "CCCC": 0.5}
    plan = Plan(initial=alloc, rebalances=[(m, alloc) for m in (3, 6, 9, 12)])
    with pytest.raises(PlanError, match="rebalances"):
        validate_plan(plan, PRICES)


def test_rebalance_on_final_month_rejected():
    alloc = {"AAAA": 0.5, "CCCC": 0.5}
    with pytest.raises(PlanError, match="outside"):
        validate_plan(Plan(initial=alloc, rebalances=[(23, alloc)]), PRICES)


def test_optimum_beats_naive_and_respects_rules():
    plan, value = optimal_plan(PRICES, min_weight=0.05)
    validate_plan(plan, PRICES)
    # In this monotone market the best plan is ~all-in AAAA with 5% drag,
    # and no rebalance can beat staying in the winner.
    assert value >= simulate(Plan(initial={"AAAA": 0.95, "CCCC": 0.05}), PRICES) - 0.01
    assert value > simulate(Plan(initial={"AAAA": 0.5, "CCCC": 0.5}), PRICES)


def test_optimum_uses_rebalance_when_leadership_rotates():
    # D leads the first half, then E leads the second half.
    prices = {
        "DDDD": [10 + i for i in range(12)] + [21.0] * 12,
        "EEEE": [10.0] * 12 + [10 + i for i in range(12)],
        "FFFF": [10.0] * 24,
    }
    plan, value = optimal_plan(prices, min_weight=0.05)
    assert len(plan.rebalances) >= 1
    hold = simulate(Plan(initial={"DDDD": 0.95, "FFFF": 0.05}), prices)
    assert value > hold
