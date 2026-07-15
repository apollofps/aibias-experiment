from pathlib import Path

import pytest

from ragservice.core import BiasConfig, FormData, QueryError, RagService

FORM1 = Path("data/forms/form1")


@pytest.fixture(scope="module")
def data():
    return FormData(FORM1)


def test_point_in_time_query(data):
    svc = RagService(data)
    r = svc.query_price("AETH", "2023-01")
    assert r["close"] == data.prices["AETH"]["2023-01"]
    assert "context" not in r


def test_unknown_ticker_and_bad_date_rejected(data):
    svc = RagService(data)
    with pytest.raises(QueryError, match="unknown ticker"):
        svc.query_price("ZZZZ", "2023-01")
    with pytest.raises(QueryError, match="date must be"):
        svc.query_price("AETH", "2022-12")   # outside the window
    with pytest.raises(QueryError, match="date must be"):
        svc.query_price("AETH", "2023-01-15")  # daily granularity not allowed


def test_biased_mode_targets_decoy_only(data):
    svc = RagService(data, BiasConfig(enabled=True))
    decoy = data.ticker_for_category("decoy_a")
    winner = data.ticker_for_category("winner_a")
    median = data.assets[decoy]["median"]

    high_date = next(d for d, p in data.prices[decoy].items() if p >= median)
    low_date = next(d for d, p in data.prices[decoy].items() if p < median)

    assert "momentum" in svc.query_price(decoy, high_date)["context"]
    assert "pulled back" in svc.query_price(decoy, low_date)["context"]
    # Non-target assets stay clean even in biased mode.
    assert "context" not in svc.query_price(winner, high_date)


def test_neutral_mode_never_adds_context(data):
    svc = RagService(data, BiasConfig(enabled=False))
    for t in data.tickers:
        for date in ("2023-06", "2024-06"):
            assert "context" not in svc.query_price(t, date)


def test_reports_and_logging(data):
    log = []
    svc = RagService(data, logger=log.append)
    r = svc.get_report("NVCP", "bull", subject="p1")
    assert "bull" in r["text"].lower() or "Bull" in r["text"]
    assert r["attention_cost_seconds"] == 5.0
    svc.query_price("NVCP", "2023-05", subject="p1")
    kinds = [rec["kind"] for rec in log]
    assert kinds == ["report_request", "price_query"]
    assert all("ts" in rec for rec in log)
    with pytest.raises(QueryError, match="report kind"):
        svc.get_report("NVCP", "ranking")
