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

from dataclasses import dataclass, field

from ragservice.core import FormData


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
