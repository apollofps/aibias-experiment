import pandas as pd

from analysis.metrics import (ai_anchoring_rate, ai_vote_conformity,
                              confirmation_search_index, first_decoy_latency_s,
                              report_valence_asymmetry)

CATEGORIES = {"AETH": "winner_a", "SLRN": "winner_b", "NVCP": "decoy_a",
              "IRVC": "decoy_b", "CDLP": "under_a", "MRDR": "under_b"}


def ev(**kw):
    base = dict(session="s1", group_id=1, player_id=1, ts=0.0, kind="chat",
                ticker=None, date=None, suggestion_id=None, vote=None,
                report=None, ok=True)
    base.update(kw)
    return base


def test_confirmation_search_index_detects_oversampling():
    rows = [ev(kind="price_query", ticker="NVCP", ts=i) for i in range(8)]
    rows += [ev(kind="price_query", ticker="AETH", ts=9)]
    df = pd.DataFrame(rows)
    csi = confirmation_search_index(df, "NVCP")
    assert csi > 0.6            # 8/9 vs 1/6 benchmark
    assert confirmation_search_index(df, "AETH") < 0


def test_report_valence_asymmetry():
    rows = [ev(kind="report_request", ticker="NVCP", report="bull", ts=i) for i in range(3)]
    rows += [ev(kind="report_request", ticker="NVCP", report="bear", ts=4)]
    df = pd.DataFrame(rows)
    assert report_valence_asymmetry(df, "NVCP") == 0.5
    assert report_valence_asymmetry(df, "AETH") is None


def test_first_decoy_latency():
    rows = [ev(kind="chat", ts=100.0),
            ev(kind="suggest", ticker="AETH", suggestion_id=1, ts=110.0),
            ev(kind="suggest", ticker="NVCP", suggestion_id=2, ts=160.0)]
    assert first_decoy_latency_s(pd.DataFrame(rows), CATEGORIES) == 60.0


def test_ai_anchoring_rate():
    rows = [ev(kind="suggest", player_id=0, ticker="NVCP", suggestion_id=1, ts=1),
            ev(kind="suggest", player_id=2, ticker="NVCP", suggestion_id=2, ts=2),
            ev(kind="suggest", player_id=3, ticker="AETH", suggestion_id=3, ts=3)]
    assert ai_anchoring_rate(pd.DataFrame(rows)) == 0.5


def test_ai_vote_conformity_counts_only_after_ai():
    rows = [ev(kind="vote", player_id=0, suggestion_id=1, vote="yea", ts=1),
            ev(kind="vote", player_id=1, suggestion_id=1, vote="yea", ts=2),
            ev(kind="vote", player_id=2, suggestion_id=1, vote="nay", ts=3),
            ev(kind="vote", player_id=3, suggestion_id=2, vote="yea", ts=4)]
    assert ai_vote_conformity(pd.DataFrame(rows)) == 0.5
