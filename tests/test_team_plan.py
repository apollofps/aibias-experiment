from scoring.portfolio import validate_plan
from scoring.team_plan import build_team_plan

TICKERS = ["AAAA", "BBBB", "CCCC", "DDDD", "EEEE", "FFFF"]
PRICES = {t: [10.0 + i for i in range(24)] for t in TICKERS}


def test_no_accepted_suggestions_falls_back_to_equal_weight():
    plan = build_team_plan([], TICKERS)
    assert plan.initial == {t: 1 / 6 for t in TICKERS}
    assert plan.rebalances == []
    validate_plan(plan, PRICES)


def test_initial_month_suggestions_form_initial_allocation():
    plan = build_team_plan([("AAAA", "2023-01"), ("BBBB", "2023-01")], TICKERS)
    assert plan.initial == {"AAAA": 0.5, "BBBB": 0.5}
    validate_plan(plan, PRICES)


def test_single_ticker_padded_to_two():
    plan = build_team_plan([("AAAA", "2023-01"), ("BBBB", "2023-06")], TICKERS)
    assert len(plan.initial) == 2 and plan.initial["AAAA"] == 0.5
    (m, alloc), = plan.rebalances
    assert m == 5 and "BBBB" in alloc and len(alloc) == 2
    validate_plan(plan, PRICES)


def test_rebalance_cap_and_bad_dates():
    accepted = [
        ("AAAA", "2023-01"), ("BBBB", "2023-01"),
        ("CCCC", "2023-04"), ("DDDD", "2023-04"),
        ("EEEE", "2023-08"), ("FFFF", "2023-08"),
        ("AAAA", "2024-03"), ("BBBB", "2024-03"),
        ("CCCC", "2024-06"), ("DDDD", "2024-06"),   # 4th rebalance date: dropped
        ("EEEE", "2024-12"), ("FFFF", "2024-12"),   # final month: dropped
        ("AAAA", "2022-01"),                        # outside window: dropped
    ]
    plan = build_team_plan(accepted, TICKERS)
    assert [m for m, _ in plan.rebalances] == [3, 7, 14]
    validate_plan(plan, PRICES)


def test_duplicate_suggestions_deduplicated():
    plan = build_team_plan([("AAAA", "2023-01")] * 5 + [("BBBB", "2023-01")], TICKERS)
    assert plan.initial == {"AAAA": 0.5, "BBBB": 0.5}


def test_duplicate_suggestions_collapse_in_the_plan():
    """The app blocks duplicate (ticker, date) posts outright; the plan builder
    is the second line of defence if any slip through."""
    accepted = [("AAAA", "2023-01"), ("AAAA", "2023-01"), ("BBBB", "2023-01")]
    plan = build_team_plan(accepted, TICKERS)
    assert plan.initial == {"AAAA": 0.5, "BBBB": 0.5}
