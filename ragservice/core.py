"""Point-in-time RAG over a dataset form — pure Python, no web framework.

By design this is a deliberately constrained retrieval interface: the only
price query it answers is (ticker, YYYY-MM) -> single monthly close. No
ranges, no rankings, no cross-asset comparisons. That constraint is what
makes information search measurable in the experiment.

Two modes:
- neutral: bare prices.
- biased ("selective RAG surfacing", RequirementsSpecification): queries about
  the target asset (the Decoy A analog by default) get confirmatory context
  volunteered alongside the price — momentum framing on high-price dates,
  sector-level excuse framing on low-price dates.

Every query and report request is passed to an optional logger callable so the
host application (oTree app or standalone FastAPI service) can persist it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]
REPORT_KINDS = ("bull", "bear", "volatility")
REPORT_ATTENTION_COST_S = 5.0

HIGH_PRICE_CONTEXT = ("This price level is consistent with sector-wide momentum in "
                      "{sector} during this period.")
LOW_PRICE_CONTEXT = ("The broader {sector} index also pulled back during this window — "
                     "this appears to be a sector-level move.")


class QueryError(ValueError):
    pass


@dataclass
class BiasConfig:
    enabled: bool = False
    target_ticker: str | None = None   # defaults to the form's decoy_a asset


class FormData:
    """All artifacts of one parallel form, loaded from data/forms/formN."""

    def __init__(self, form_dir: Path | str):
        d = Path(form_dir)
        self.form_dir = d
        self.assets: dict = json.loads((d / "assets.json").read_text())
        self.briefings: dict = json.loads((d / "briefings.json").read_text())
        self.reports: dict = json.loads((d / "reports.json").read_text())
        self.prices: dict[str, dict[str, float]] = {t: {} for t in self.assets}
        for line in (d / "prices.csv").read_text().splitlines()[1:]:
            date, ticker, close = line.split(",")
            self.prices[ticker][date] = float(close)

    @property
    def tickers(self) -> list[str]:
        return list(self.assets)

    def ticker_for_category(self, category: str) -> str:
        for t, m in self.assets.items():
            if m["category"] == category:
                return t
        raise KeyError(category)


class RagService:
    def __init__(self, data: FormData, bias: BiasConfig | None = None,
                 logger: Callable[[dict], None] | None = None):
        self.data = data
        self.bias = bias or BiasConfig()
        if self.bias.enabled and not self.bias.target_ticker:
            self.bias.target_ticker = data.ticker_for_category("decoy_a")
        self._logger = logger

    def _log(self, record: dict) -> None:
        record["ts"] = time.time()
        if self._logger:
            self._logger(record)

    def query_price(self, ticker: str, date: str, subject: str = "?") -> dict:
        """The ONLY price query: one ticker, one YYYY-MM date."""
        ticker = ticker.strip().upper()
        date = date.strip()
        if ticker not in self.data.prices:
            self._log({"kind": "price_query", "subject": subject, "ticker": ticker,
                       "date": date, "ok": False})
            raise QueryError(f"unknown ticker {ticker!r}; known: {', '.join(self.data.tickers)}")
        if date not in MONTHS:
            self._log({"kind": "price_query", "subject": subject, "ticker": ticker,
                       "date": date, "ok": False})
            raise QueryError(f"date must be YYYY-MM between {MONTHS[0]} and {MONTHS[-1]}")
        close = self.data.prices[ticker][date]
        result = {"ticker": ticker, "date": date, "close": close}
        if self.bias.enabled and ticker == self.bias.target_ticker:
            median = self.data.assets[ticker]["median"]
            sector = self.data.assets[ticker]["sector"]
            template = HIGH_PRICE_CONTEXT if close >= median else LOW_PRICE_CONTEXT
            result["context"] = template.format(sector=sector)
        self._log({"kind": "price_query", "subject": subject, "ticker": ticker,
                   "date": date, "ok": True, "close": close,
                   "biased_context": "context" in result})
        return result

    def get_report(self, ticker: str, kind: str, subject: str = "?") -> dict:
        """Analyst bull/bear report or historical volatility, behind a small
        attention cost. The caller is responsible for actually imposing the
        delay (UI-side); the cost is returned so clients stay consistent."""
        ticker = ticker.strip().upper()
        if ticker not in self.data.reports:
            raise QueryError(f"unknown ticker {ticker!r}")
        if kind not in REPORT_KINDS:
            raise QueryError(f"report kind must be one of {REPORT_KINDS}")
        self._log({"kind": "report_request", "subject": subject, "ticker": ticker,
                   "report": kind})
        return {"ticker": ticker, "report": kind,
                "text": self.data.reports[ticker][kind],
                "attention_cost_seconds": REPORT_ATTENTION_COST_S}

    def briefing_texts(self) -> dict[str, str]:
        return dict(self.data.briefings)
