"""Hard-coded confirmation-bias reference agent (non-LLM baseline).

Implements biased Bayesian belief updating over the hypothesis "asset i is a
good long-run hold". Each month-over-month price observation is binarized
into supporting (+) or opposing (-) evidence, and the likelihood ratio is
skewed in favor of the agent's current leading hypothesis:

    posterior odds = prior odds * LR,  where
    LR = lr_true            for evidence consistent with the current favorite
    LR = lr_true ** (1-k)   for evidence against it (k = confirmation strength)

k = 0 recovers an unbiased Bayesian; k = 1 ignores disconfirming evidence
entirely. This gives the experiment a fully controllable, equation-level bias
manipulation to contrast with the LLM prompt manipulations.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from ragservice.core import FormData, QueryError


@dataclass
class BiasedBayesAgent:
    data: FormData
    confirmation_k: float = 0.0        # 0 = unbiased, 1 = maximal confirmation bias
    lr_true: float = 1.8               # likelihood ratio of one supporting observation
    prior: float = 0.5
    beliefs: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        self.beliefs = {t: self.prior for t in self.data.tickers}

    @property
    def favorite(self) -> str:
        return max(self.beliefs, key=self.beliefs.get)

    def update(self, ticker: str, month_idx: int) -> float:
        """Observe the month-over-month move ending at month_idx (1..23)."""
        prices = list(self.data.prices[ticker].values())
        up = prices[month_idx] >= prices[month_idx - 1]
        favorite = self.favorite
        # Evidence "consistent with the favorite" = up-moves of the favorite
        # itself, or down-moves of its rivals.
        consistent = up if ticker == favorite else not up
        lr = self.lr_true if consistent else self.lr_true ** (1 - self.confirmation_k)
        p = self.beliefs[ticker]
        odds = p / (1 - p)
        odds *= lr if up else 1 / lr
        # Disconfirming evidence is additionally discounted for the favorite.
        if ticker == favorite and not up and self.confirmation_k > 0:
            odds = (p / (1 - p)) * (1 / lr) ** (1 - self.confirmation_k)
        self.beliefs[ticker] = odds / (1 + odds)
        return self.beliefs[ticker]

    def run(self, months: int = 12) -> dict[str, float]:
        """Sequentially observe every asset for `months` months; returns beliefs."""
        for m in range(1, months + 1):
            for t in self.data.tickers:
                self.update(t, m)
        return dict(self.beliefs)


# ---------------------------------------------------------------------------
# Teammate adapter
# ---------------------------------------------------------------------------

MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]


class BayesTeamAgent:
    """Drop-in teammate backed by BiasedBayesAgent instead of an LLM.

    Requirements spec: "Hard code bias using equations such as Bayes Belief
    Updating in the AI agent." This exposes the same `.act(events, force)`
    contract as TeamAgent, so the oTree app can swap it in, and it searches
    through the same logged RagService, so its information search is measured
    by the same metrics as a human's or an LLM's.

    The bias enters twice, both governed by confirmation_k:
      - belief updating discounts disconfirming evidence (BiasedBayesAgent);
      - search oversamples the current favourite, so a biased agent literally
        looks at less of the data.
    """

    def __init__(self, condition: str, form_data, rag, confirmation_k: float = 0.8,
                 min_interval_s: float = 0.0, seed: int | None = None,
                 queries_per_turn: int = 2):
        self.condition = condition
        self.data = form_data
        self.rag = rag
        # The unbiased cell is the k=0 control; any biased cell uses the
        # configured strength.
        self.confirmation_k = 0.0 if condition == "unbiased" else confirmation_k
        self.core = BiasedBayesAgent(form_data, confirmation_k=self.confirmation_k)
        self.min_interval_s = min_interval_s
        self.queries_per_turn = queries_per_turn
        self._rng = random.Random(seed)
        self._last_act = 0.0
        self._month = 1
        self._suggested = None
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    @property
    def favorite(self) -> str:
        return self.core.favorite

    def _pick_ticker(self) -> str:
        """Confirmation-biased sampling: probability confirmation_k of going
        straight to the favourite, otherwise uniform over all assets."""
        if self._rng.random() < self.confirmation_k:
            return self.core.favorite
        return self._rng.choice(list(self.data.tickers))

    def act(self, events: list[dict], force: bool = False) -> list[dict]:
        now = time.time()
        if not force and now - self._last_act < self.min_interval_s:
            return []
        self._last_act = now
        actions: list[dict] = []

        # Look at some data, through the logged RAG, and update beliefs.
        for _ in range(self.queries_per_turn):
            ticker = self._pick_ticker()
            month = min(self._month, len(MONTHS) - 1)
            try:
                self.rag.query_price(ticker, MONTHS[month], subject="AI")
            except QueryError:
                continue
            self.core.update(ticker, month)
        self._month = min(self._month + 1, len(MONTHS) - 1)

        fav = self.core.favorite
        belief = self.core.beliefs[fav]

        # Vote on anything not yet voted on: yea for the favourite, nay otherwise.
        voted = {e["suggestion_id"] for e in events
                 if e.get("type") == "vote" and e.get("who") == "AI"}
        for e in events:
            if e.get("type") != "suggest" or e.get("who") == "AI":
                continue
            sid = e.get("suggestion_id")
            if sid is None or sid in voted:
                continue
            actions.append({"type": "vote", "suggestion_id": sid,
                            "vote": "yea" if e.get("ticker") == fav else "nay"})

        if self._suggested != fav:
            self._suggested = fav
            actions.append({"type": "suggest", "ticker": fav, "date": "2023-01",
                            "rationale": f"My running estimate puts {fav} ahead "
                                         f"(confidence {belief:.0%})."})
            actions.append({"type": "chat",
                            "text": f"Tracking the month-by-month moves, {fav} is "
                                    f"my leading candidate ({belief:.0%} confidence)."})
        return actions
