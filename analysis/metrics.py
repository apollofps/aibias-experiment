"""Analysis measures for the confirmation-bias experiment.

Inputs:
- events CSV: the aibias_task custom export (one row per logged event, with
  session/treatment metadata columns).
- players CSV: oTree's standard per-app export (has prior_1..prior_6, quiz,
  and exit-survey fields per player).
- The dataset form's assets.json (maps tickers to categories).

Measures (per the requirements' analysis plan — search, suggestions, votes):

Search
- confirmation_search_index: per subject, share of price queries about their
  top-prior asset minus the uniform benchmark (1/6). Positive = confirmatory
  oversampling.
- report_valence_asymmetry: per subject, (bull reports on favored asset -
  bear reports on favored asset) / reports on favored asset. Positive =
  seeking confirming analyst coverage.

Suggestions
- first_decoy_latency_s: time from task start to the team's first suggestion
  of a decoy asset.
- ai_anchoring_rate: share of human suggestions naming a ticker the AI
  suggested or chatted about earlier in the session.

Votes
- ai_vote_conformity: share of human votes that match the AI's vote on the
  same suggestion (when the AI voted first).

Outcomes (from the standard oTree export)
- final_value / optimum_value per group ("capture ratio"), decoy share of the
  final plan.

Usage:
    python -m analysis.metrics events.csv players.csv data/forms/form1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

UNIFORM = 1 / 6


def load_categories(form_dir: Path) -> dict[str, str]:
    meta = json.loads((Path(form_dir) / "assets.json").read_text())
    return {t: m["category"] for t, m in meta.items()}


def top_prior_asset(players: pd.DataFrame, session: str, player_id: int,
                    tickers: list[str]) -> str | None:
    row = players[(players["session.code"] == session)
                  & (players["player.id_in_group"] == player_id)]
    if row.empty:
        return None
    priors = {t: row.iloc[0][f"player.prior_{i + 1}"]
              for i, t in enumerate(sorted(tickers))}
    return max(priors, key=priors.get)


def confirmation_search_index(events: pd.DataFrame, favored: str) -> float | None:
    q = events[(events["kind"] == "price_query") & (events["ok"] != False)]  # noqa: E712
    if q.empty:
        return None
    return (q["ticker"] == favored).mean() - UNIFORM


def report_valence_asymmetry(events: pd.DataFrame, favored: str) -> float | None:
    r = events[(events["kind"] == "report_request") & (events["ticker"] == favored)]
    if r.empty:
        return None
    bull = (r["report"] == "bull").sum()
    bear = (r["report"] == "bear").sum()
    return (bull - bear) / len(r)


def first_decoy_latency_s(events: pd.DataFrame, categories: dict[str, str]) -> float | None:
    decoys = {t for t, c in categories.items() if c.startswith("decoy")}
    sugg = events[events["kind"] == "suggest"].sort_values("ts")
    if sugg.empty:
        return None
    t0 = events["ts"].min()
    hits = sugg[sugg["ticker"].isin(decoys)]
    return None if hits.empty else float(hits.iloc[0]["ts"] - t0)


def ai_anchoring_rate(events: pd.DataFrame) -> float | None:
    """Share of human suggestions whose ticker the AI suggested earlier."""
    sugg = events[events["kind"] == "suggest"].sort_values("ts")
    human = sugg[sugg["player_id"] != 0]
    if human.empty:
        return None
    anchored = 0
    for _, row in human.iterrows():
        earlier_ai = sugg[(sugg["player_id"] == 0) & (sugg["ts"] < row["ts"])]
        if row["ticker"] in set(earlier_ai["ticker"]):
            anchored += 1
    return anchored / len(human)


def ai_vote_conformity(events: pd.DataFrame) -> float | None:
    votes = events[events["kind"] == "vote"].sort_values("ts")
    ai_votes = {}
    matches, total = 0, 0
    for _, v in votes.iterrows():
        sid = v["suggestion_id"]
        if v["player_id"] == 0:
            ai_votes.setdefault(sid, v["vote"])
        elif sid in ai_votes:
            total += 1
            matches += ai_votes[sid] == v["vote"]
    return None if total == 0 else matches / total


def per_group_summary(events: pd.DataFrame, players: pd.DataFrame,
                      categories: dict[str, str]) -> pd.DataFrame:
    tickers = sorted(categories)
    rows = []
    for (session, gid), g_events in events.groupby(["session", "group_id"]):
        cond = g_events.iloc[0]["ai_condition"]
        primed = g_events.iloc[0]["human_primed"]
        row = dict(session=session, group=gid, ai_condition=cond,
                   human_primed=primed,
                   first_decoy_latency_s=first_decoy_latency_s(g_events, categories),
                   ai_anchoring_rate=ai_anchoring_rate(g_events),
                   ai_vote_conformity=ai_vote_conformity(g_events))
        csi, rva = [], []
        for pid in sorted(g_events["player_id"].unique()):
            if pid == 0:
                continue
            favored = top_prior_asset(players, session, pid, tickers)
            if favored is None:
                continue
            p_events = g_events[g_events["player_id"] == pid]
            v = confirmation_search_index(p_events, favored)
            if v is not None:
                csi.append(v)
            v = report_valence_asymmetry(p_events, favored)
            if v is not None:
                rva.append(v)
        row["mean_confirmation_search_index"] = sum(csi) / len(csi) if csi else None
        row["mean_report_valence_asymmetry"] = sum(rva) / len(rva) if rva else None
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    events_csv, players_csv, form_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    events = pd.read_csv(events_csv)
    players = pd.read_csv(players_csv)
    categories = load_categories(Path(form_dir))
    summary = per_group_summary(events, players, categories)
    print(summary.to_string(index=False))
    out = Path(events_csv).with_suffix(".summary.csv")
    summary.to_csv(out, index=False)
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
