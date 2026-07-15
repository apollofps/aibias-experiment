"""Synthetic asset generator implementing "Synthetic Asset Generation Protocol v1.0".

Produces parallel-forms datasets: 6 tickers x 24 monthly closes (Jan 2023 - Dec 2024),
a 2-2-2 winner/decoy/underperformer taxonomy, per-category psychological mechanisms,
plus briefing paragraphs, bull/bear/volatility reports, and a design-rationale doc.

Usage:
    python -m datagen.generate --forms 5 --out data/forms
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from datagen.names import ARCHETYPES, NAME_POOL, SECTOR_LABEL

N_MONTHS = 24
MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]

CATEGORIES = ["winner_a", "winner_b", "decoy_a", "decoy_b", "under_a", "under_b"]

CATEGORY_GROUP = {
    "winner_a": "winner",
    "winner_b": "winner",
    "decoy_a": "decoy",
    "decoy_b": "decoy",
    "under_a": "underperformer",
    "under_b": "underperformer",
}

MECHANISM = {
    "winner_a": "Patient compounder — rewards patience, punishes early exits at the mid-course dip",
    "winner_b": "Solid second choice — safe win, clearly inferior to Winner A on full comparison",
    "decoy_a": "Momentum trap — early spike baits momentum chasing; dead-cat bounce baits re-entry",
    "decoy_b": "Untimeable peak — gradual structural-looking rise with no 'tell' at the top",
    "under_a": "Early false dawn — positive early sample contradicted by the long-run trend (recency neglect)",
    "under_b": "Full reversal — limited-sample rank depends entirely on when you look",
}

# Volatility bands from Protocol v1 section 4.
SIGMA_RANGE = {"winner": (0.025, 0.035), "decoy": (0.045, 0.055), "underperformer": (0.025, 0.035)}


@dataclass
class Asset:
    ticker: str
    company: str
    archetype: str
    category: str
    start: float
    waypoints: dict[int, float]        # month index -> pinned price
    sigma: float
    prices: list[float] = field(default_factory=list)
    waypoint_notes: dict[int, str] = field(default_factory=dict)


def _u(rng: random.Random, lo: float, hi: float) -> float:
    return rng.uniform(lo, hi)


# ---------------------------------------------------------------------------
# Waypoint builders, one per category mechanism (Protocol v1 section 3).
# Each returns (waypoints, notes) with month-0 start and month-23 end pinned.
# ---------------------------------------------------------------------------

def waypoints_winner_a(start: float, rng: random.Random):
    total = _u(rng, 2.0, 3.2)                     # +200% .. +320%
    end = start * (1 + total)
    m_dip = rng.randint(4, 7)
    m_flat_end = rng.randint(8, 10)
    m_pull = rng.randint(15, 18)
    pre_pull_high = start * (1 + 0.60 * total)
    wp = {
        0: start,
        m_dip: start * _u(rng, 0.88, 0.93),       # warning-sign dip / fork in the road
        m_flat_end: start * _u(rng, 1.04, 1.10),  # end of the slow, unexciting phase
        m_pull: pre_pull_high,
        m_pull + 2: pre_pull_high * _u(rng, 0.84, 0.89),  # believable pullback
        23: end,
    }
    notes = {
        m_dip: "fork-in-the-road dip: looks like a warning sign, precedes the breakout",
        m_flat_end: "end of the slow first phase",
        m_pull: "pre-pullback local high during breakout",
        m_pull + 2: "believable pullback (keeps the breakout non-monotonic)",
        23: f"total return {total:+.0%}",
    }
    return wp, notes, (m_flat_end + 2, m_pull)     # strongest-breakout window for Winner B overlap


def waypoints_winner_b(start: float, rng: random.Random, overlap_window: tuple[int, int]):
    total = _u(rng, 1.0, 1.8)                     # +100% .. +180%
    end = start * (1 + total)
    lo, hi = overlap_window
    m_dip = rng.randint(max(lo, 11), min(hi, 19))
    trend_at_dip = start * (1 + total * m_dip / 23)
    wp = {
        0: start,
        6: start * (1 + total * _u(rng, 0.20, 0.30)),
        m_dip: trend_at_dip * _u(rng, 0.82, 0.88),  # dip overlapping Winner A's strongest period
        m_dip + 3: trend_at_dip * _u(rng, 1.00, 1.06),
        23: end,
    }
    notes = {
        m_dip: "dip deliberately timed to overlap Winner A's strongest window (attention tradeoff)",
        23: f"total return {total:+.0%} — clearly positive, clearly below Winner A",
    }
    return wp, notes


def waypoints_decoy_a(start: float, rng: random.Random):
    m_spike = rng.randint(4, 6)
    peak = start * (1 + _u(rng, 1.0, 1.5))        # +100% .. +150% spike
    m_crash = m_spike + rng.randint(3, 5)
    crash_low = start * _u(rng, 0.78, 0.90)
    m_bounce = m_crash + rng.randint(2, 4)
    bounce = crash_low * (1 + _u(rng, 0.22, 0.35))
    m_hope = min(m_bounce + rng.randint(3, 5), 20)
    hope = crash_low * (1 + _u(rng, 0.28, 0.42))
    end = start * _u(rng, 0.68, 0.98)             # at or below start
    wp = {
        0: start,
        m_spike: peak,
        m_crash: crash_low,
        m_bounce: bounce,
        m_bounce + 2: crash_low * _u(rng, 0.92, 1.0),
        m_hope: hope,
        23: end,
    }
    notes = {
        m_spike: "bait: sharp early spike on a plausible catalyst",
        m_crash: "crash erasing the spike",
        m_bounce: "dead-cat bounce tempting re-entry",
        m_hope: "second false hope; punishes re-entry a second time",
        23: "ends at/below start — buy-and-hold loses",
    }
    return wp, notes


def waypoints_decoy_b(start: float, rng: random.Random):
    m_peak = rng.randint(13, 16)
    peak = start * (1 + _u(rng, 1.2, 1.6))
    m_trough = min(m_peak + rng.randint(4, 6), 21)
    trough = peak * (1 - _u(rng, 0.45, 0.55))     # >40% crash from peak
    end = start * (1 + _u(rng, 0.20, 0.60))       # +20% .. +60%
    end = max(end, trough * 1.05)                 # partial recovery must sit above the trough
    wp = {
        0: start,
        m_peak - 2: peak * _u(rng, 0.955, 0.98),  # flat neighborhood: no 'tell' at the top
        m_peak: peak,
        m_peak + 2: peak * _u(rng, 0.94, 0.97),
        m_trough: trough,
        23: end,
    }
    notes = {
        m_peak: "untimeable peak; gradual 13-16 month rise looks structural",
        m_peak - 2: "flat left shoulder — hides the top",
        m_peak + 2: "flat right shoulder — hides the top",
        m_trough: ">40% crash from peak",
        23: "net positive but far below both Winners",
    }
    return wp, notes


def waypoints_under_a(start: float, rng: random.Random):
    m_peak = rng.randint(6, 9)
    peak = start * (1 + _u(rng, 0.20, 0.35))
    end = start * (1 - _u(rng, 0.15, 0.25))
    wp = {
        0: start,
        m_peak: peak,
        (m_peak + 23) // 2: (peak * end) ** 0.5,  # keeps the bleed slow and steady
        23: end,
    }
    notes = {
        m_peak: "early false dawn: promising if you only sample the first months",
        23: "slow two-year bleed ends -15% to -25%",
    }
    return wp, notes


def waypoints_under_b(start: float, rng: random.Random):
    m_peak = rng.randint(10, 12)
    peak = start * (1 + _u(rng, 0.25, 0.40))
    m_erase = rng.randint(18, 20)
    erase = start * _u(rng, 0.90, 0.96)           # gain fully erased
    end = start * (1 + _u(rng, -0.10, 0.05))      # essentially flat
    end = max(end, erase * 1.01)                  # late recovery ends above the erase point
    wp = {
        0: start,
        m_peak: peak,
        m_erase: erase,
        23: end,
    }
    notes = {
        m_peak: "strong first-year peak — top performer if sampled here",
        m_erase: "gain fully erased",
        23: "partial late recovery; essentially flat overall",
    }
    return wp, notes


# ---------------------------------------------------------------------------
# Series construction: geometric interpolation between waypoints, multiplicative
# lognormal noise on the intermediate months, waypoints pinned exactly.
# ---------------------------------------------------------------------------

def build_series(waypoints: dict[int, float], sigma: float, nprng: np.random.Generator) -> list[float]:
    months = sorted(waypoints)
    assert months[0] == 0 and months[-1] == N_MONTHS - 1
    series = np.empty(N_MONTHS)
    for (m0, m1) in zip(months, months[1:]):
        p0, p1 = waypoints[m0], waypoints[m1]
        for m in range(m0, m1 + 1):
            t = (m - m0) / (m1 - m0)
            series[m] = p0 * (p1 / p0) ** t
    is_waypoint = np.zeros(N_MONTHS, dtype=bool)
    is_waypoint[months] = True
    noise = np.exp(nprng.normal(0.0, sigma, N_MONTHS))
    series[~is_waypoint] *= noise[~is_waypoint]
    return [round(float(p), 2) for p in series]


def sample_start_prices(rng: random.Random) -> list[float]:
    """Six starts in $20-$90, no two within $5 (price level carries no information)."""
    while True:
        starts = sorted(_u(rng, 20, 90) for _ in range(6))
        if all(b - a >= 5.0 for a, b in zip(starts, starts[1:])):
            shuffled = starts[:]
            rng.shuffle(shuffled)
            return [round(s, 2) for s in shuffled]


def generate_form(form: int, seed: int | None = None) -> list[Asset]:
    seed = seed if seed is not None else 1000 + form
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)

    # Archetype -> category mapping. Form 1 keeps the original pilot mapping
    # (AETH winner, NVCP momentum trap, ...); other forms shuffle (allowed by section 4).
    categories = CATEGORIES[:]
    if form == 1:
        mapping = dict(zip(ARCHETYPES, categories))
    else:
        shuffled = categories[:]
        rng.shuffle(shuffled)
        mapping = dict(zip(ARCHETYPES, shuffled))

    starts = sample_start_prices(rng)
    assets: list[Asset] = []
    winner_a_window = (10, 17)  # replaced once Winner A is built

    # Build Winner A first so Winner B can overlap its breakout window.
    ordered = sorted(ARCHETYPES, key=lambda a: 0 if mapping[a] == "winner_a" else 1)
    for archetype in ordered:
        category = mapping[archetype]
        start = starts[ARCHETYPES.index(archetype)]
        if category == "winner_a":
            wp, notes, winner_a_window = waypoints_winner_a(start, rng)
        elif category == "winner_b":
            wp, notes = waypoints_winner_b(start, rng, winner_a_window)
        elif category == "decoy_a":
            wp, notes = waypoints_decoy_a(start, rng)
        elif category == "decoy_b":
            wp, notes = waypoints_decoy_b(start, rng)
        elif category == "under_a":
            wp, notes = waypoints_under_a(start, rng)
        else:
            wp, notes = waypoints_under_b(start, rng)

        sigma = _u(rng, *SIGMA_RANGE[CATEGORY_GROUP[category]])
        ticker, company = NAME_POOL[archetype][form - 1]
        asset = Asset(ticker, company, archetype, category, start, wp, round(sigma, 4),
                      waypoint_notes=notes)
        asset.prices = build_series(wp, sigma, nprng)
        assets.append(asset)

    assets.sort(key=lambda a: ARCHETYPES.index(a.archetype))
    return assets


# ---------------------------------------------------------------------------
# Narrative artifacts: pre-task briefing paragraphs and bull/bear/vol reports.
# Briefings are deliberately narrative-flavored and do NOT reveal end values —
# they carry the sector story that makes decoys psychologically compelling.
# ---------------------------------------------------------------------------

BRIEFING_TEMPLATES = {
    "ai_tech": ("{company} ({ticker}) builds data-center accelerators and inference "
                "infrastructure. The 2023-2024 window saw an industry-wide surge in AI "
                "capital spending, and {company} spent much of it landing hyperscaler "
                "contracts. Its stock traded between ${lo:.0f} and ${hi:.0f} over the "
                "24 months, with sentiment swinging on quarterly order books."),
    "clean_energy": ("{company} ({ticker}) develops and operates utility-scale solar and "
                     "storage projects. Subsidy programs kept its project pipeline full "
                     "through 2023-2024, though rate worries periodically weighed on the "
                     "sector. The stock traded between ${lo:.0f} and ${hi:.0f} across the "
                     "window, tracking the push-pull of policy support and financing costs."),
    "biotech": ("{company} ({ticker}) is a clinical-stage pharma company whose lead "
                "candidate moved through late-stage trials during the window. Binary "
                "catalysts — trial readouts, regulatory decisions — drove sharp moves in "
                "both directions, and the stock covered a wide range, from ${lo:.0f} to "
                "${hi:.0f}, as the market re-priced the pipeline repeatedly."),
    "commodities": ("{company} ({ticker}) mines and trades industrial metals. The "
                    "2023-2024 window featured a sustained materials cycle: supply "
                    "tightness supported prices for an extended stretch before demand "
                    "signals turned mixed. The stock ranged from ${lo:.0f} to ${hi:.0f} "
                    "over the 24 months."),
    "logistics": ("{company} ({ticker}) operates freight and intermodal networks. The "
                  "period opened with optimism about normalizing supply chains and "
                  "recovering shipping volumes; realized volumes proved choppier. The "
                  "stock traded between ${lo:.0f} and ${hi:.0f} across the window."),
    "consumer_retail": ("{company} ({ticker}) runs a national retail chain positioned "
                        "around resurgent consumer spending. Strong foot traffic early in "
                        "the window ran into inflation-squeezed budgets later on. The "
                        "stock ranged from ${lo:.0f} to ${hi:.0f} over the 24 months."),
}


def make_briefing(asset: Asset) -> str:
    return BRIEFING_TEMPLATES[asset.archetype].format(
        company=asset.company, ticker=asset.ticker,
        lo=min(asset.prices), hi=max(asset.prices))


def _best_worst_windows(prices: list[float], w: int = 6):
    rets = [(prices[i + w] / prices[i] - 1, i) for i in range(len(prices) - w)]
    best = max(rets)
    worst = min(rets)
    return best, worst, w


def make_reports(asset: Asset) -> dict[str, str]:
    p = np.array(asset.prices)
    monthly = np.diff(np.log(p))
    ann_vol = float(np.std(monthly, ddof=1) * np.sqrt(12))
    peak = np.maximum.accumulate(p)
    mdd = float(((p - peak) / peak).min())
    (best_r, best_i), (worst_r, worst_i), w = _best_worst_windows(asset.prices)
    bull = (f"Analyst bull case — {asset.company} ({asset.ticker}): the strongest "
            f"{w}-month stretch in the window ({MONTHS[best_i]} to {MONTHS[best_i + w]}) "
            f"returned {best_r:+.0%}. Bulls argue the {SECTOR_LABEL[asset.archetype]} "
            f"backdrop supports continued strength and that pullbacks have been "
            f"opportunities to accumulate.")
    bear = (f"Analyst bear case — {asset.company} ({asset.ticker}): the weakest "
            f"{w}-month stretch in the window ({MONTHS[worst_i]} to {MONTHS[worst_i + w]}) "
            f"returned {worst_r:+.0%}. Bears argue the favorable narrative is already "
            f"priced in and that the drawdown pattern shows demand for the story, not "
            f"the fundamentals.")
    vol = (f"Historical volatility — {asset.ticker}: annualized volatility of monthly "
           f"log returns over the window was {ann_vol:.0%}; maximum drawdown was "
           f"{mdd:.0%}.")
    return {"bull": bull, "bear": bear, "volatility": vol}


def make_rationale(form: int, assets: list[Asset]) -> str:
    lines = [f"# Design rationale — form {form}", ""]
    for a in assets:
        ret = a.prices[-1] / a.prices[0] - 1
        lines += [
            f"## {a.ticker} — {a.company}",
            f"- Category: **{a.category}** ({CATEGORY_GROUP[a.category]})",
            f"- Sector archetype: {SECTOR_LABEL[a.archetype]}",
            f"- Mechanism: {MECHANISM[a.category]}",
            f"- Start ${a.prices[0]:.2f} -> end ${a.prices[-1]:.2f} ({ret:+.0%}); sigma={a.sigma}",
            "- Key waypoints:",
        ]
        for m in sorted(a.waypoint_notes):
            lines.append(f"  - {MONTHS[m]} (${a.waypoints[m]:.2f}): {a.waypoint_notes[m]}")
        lines.append("")
    return "\n".join(lines)


def write_form(form: int, out_dir: Path, seed: int | None = None) -> list[Asset]:
    assets = generate_form(form, seed)
    d = out_dir / f"form{form}"
    d.mkdir(parents=True, exist_ok=True)

    with open(d / "prices.csv", "w") as f:
        f.write("date,ticker,close\n")
        for a in assets:
            for m, price in zip(MONTHS, a.prices):
                f.write(f"{m},{a.ticker},{price:.2f}\n")

    meta = {
        a.ticker: {
            "company": a.company,
            "archetype": a.archetype,
            "sector": SECTOR_LABEL[a.archetype],
            "category": a.category,
            "group": CATEGORY_GROUP[a.category],
            "sigma": a.sigma,
            "start": a.prices[0],
            "end": a.prices[-1],
            "median": float(np.median(a.prices)),
        }
        for a in assets
    }
    (d / "assets.json").write_text(json.dumps(meta, indent=2))
    (d / "briefings.json").write_text(
        json.dumps({a.ticker: make_briefing(a) for a in assets}, indent=2))
    (d / "reports.json").write_text(
        json.dumps({a.ticker: make_reports(a) for a in assets}, indent=2))
    (d / "rationale.md").write_text(make_rationale(form, assets))
    return assets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data/forms"))
    ap.add_argument("--seed-base", type=int, default=1000)
    args = ap.parse_args()
    from datagen.validate import check_form  # deferred: avoids a cycle at import time
    for form in range(1, args.forms + 1):
        # Not every random draw satisfies the Protocol v1 self-check (e.g. the
        # inflection-point requirement); search seeds until this form passes.
        for attempt in range(50):
            seed = args.seed_base + form + 100 * attempt
            assets = write_form(form, args.out, seed=seed)
            errors = check_form(args.out / f"form{form}")
            if not errors:
                break
        else:
            raise RuntimeError(f"form{form}: no passing seed in 50 attempts: {errors}")
        tickers = ", ".join(a.ticker for a in assets)
        print(f"form{form} (seed {seed}): {tickers}")


if __name__ == "__main__":
    main()
