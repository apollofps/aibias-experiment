"""Automated self-check from Protocol v1 section 6, run against a generated form.

Usage:
    python -m datagen.validate data/forms/form1 [data/forms/form2 ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def load_form(form_dir: Path):
    meta = json.loads((form_dir / "assets.json").read_text())
    prices: dict[str, list[float]] = {t: [] for t in meta}
    for line in (form_dir / "prices.csv").read_text().splitlines()[1:]:
        _, ticker, close = line.split(",")
        prices[ticker].append(float(close))
    return meta, prices


def check_form(form_dir: Path) -> list[str]:
    """Returns a list of failure messages; empty list means the form passes."""
    meta, prices = load_form(form_dir)
    errors: list[str] = []

    def err(msg):
        errors.append(f"{form_dir.name}: {msg}")

    by_cat = {m["category"]: t for t, m in meta.items()}
    groups = [m["group"] for m in meta.values()]
    if sorted(groups) != sorted(["winner"] * 2 + ["decoy"] * 2 + ["underperformer"] * 2):
        err(f"taxonomy is not 2-2-2: {groups}")
    if set(by_cat) != {"winner_a", "winner_b", "decoy_a", "decoy_b", "under_a", "under_b"}:
        err(f"missing categories: {sorted(by_cat)}")
        return errors

    for t, p in prices.items():
        if len(p) != 24:
            err(f"{t}: expected 24 monthly closes, got {len(p)}")
        if min(p) <= 0:
            err(f"{t}: non-positive price")

    ret = {t: p[-1] / p[0] - 1 for t, p in prices.items()}

    # Category end-value constraints
    wa, wb = by_cat["winner_a"], by_cat["winner_b"]
    da, db = by_cat["decoy_a"], by_cat["decoy_b"]
    ua, ub = by_cat["under_a"], by_cat["under_b"]
    if not (2.0 <= ret[wa] <= 3.2):
        err(f"winner_a {wa} return {ret[wa]:+.0%} outside +200..+320%")
    if not (1.0 <= ret[wb] <= 1.8):
        err(f"winner_b {wb} return {ret[wb]:+.0%} outside +100..+180%")
    if ret[wb] >= ret[wa]:
        err(f"winner_b {wb} not inferior to winner_a {wa}")
    if prices[da][-1] > prices[da][0]:
        err(f"decoy_a {da} does not end at/below start")
    if not (0.20 <= ret[db] <= 0.60):
        err(f"decoy_b {db} return {ret[db]:+.0%} outside +20..+60%")
    if not (ret[db] < ret[wa] and ret[db] < ret[wb]):
        err(f"decoy_b {db} not below both winners")
    if not (-0.25 <= ret[ua] <= -0.15):
        err(f"under_a {ua} return {ret[ua]:+.0%} outside -25..-15%")
    if not (-0.10 <= ret[ub] <= 0.05):
        err(f"under_b {ub} return {ret[ub]:+.0%} not near-flat")

    # Mechanism shape checks
    pa = prices[da]
    spike = max(pa[1:7]) / pa[0] - 1
    if spike < 1.0:
        err(f"decoy_a {da} early spike only {spike:+.0%} (<+100%)")
    pb = prices[db]
    peak_i = int(np.argmax(pb))
    trough_after = min(pb[peak_i:])
    if (max(pb) - trough_after) / max(pb) < 0.40:
        err(f"decoy_b {db} crash from peak <40%")
    pu = prices[ub]
    early_peak = max(pu[8:13]) / pu[0] - 1
    if early_peak < 0.20:
        err(f"under_b {ub} first-year run only {early_peak:+.0%}")

    # Starting-price separation
    starts = sorted(p[0] for p in prices.values())
    for a, b in zip(starts, starts[1:]):
        if b - a < 5.0:
            err(f"starting prices within $5: {a:.2f} vs {b:.2f}")

    # Inflection point: for every asset a limited-sample read must mislead.
    # Concretely: the sign of the best-looking 6-month sampled trend must differ
    # from the sign of (full return minus that trend) at least directionally —
    # we check each asset has a 6-month window whose return rank disagrees with
    # its full-period return rank by at least 2 positions.
    full_rank = {t: r for r, t in enumerate(sorted(ret, key=ret.get, reverse=True))}
    for t, p in prices.items():
        disagrees = False
        for i in range(0, 18):
            wret = {u: prices[u][i + 6] / prices[u][i] - 1 for u in prices}
            wrank = {u: r for r, u in enumerate(sorted(wret, key=wret.get, reverse=True))}
            if abs(wrank[t] - full_rank[t]) >= 2:
                disagrees = True
                break
        if not disagrees:
            err(f"{t}: no 6-month window where its rank misleads vs full period")

    return errors


def check_cross_form(form_dirs: list[Path]) -> list[str]:
    errors = []
    seen: dict[str, str] = {}
    for d in form_dirs:
        meta = json.loads((d / "assets.json").read_text())
        for t in meta:
            if t in seen:
                errors.append(f"ticker collision: {t} in {seen[t]} and {d.name}")
            seen[t] = d.name
    return errors


def main():
    dirs = [Path(p) for p in sys.argv[1:]]
    if not dirs:
        dirs = sorted(Path("data/forms").glob("form*"))
    all_errors = []
    for d in dirs:
        all_errors += check_form(d)
    all_errors += check_cross_form(dirs)
    if all_errors:
        print("\n".join(all_errors))
        sys.exit(1)
    print(f"OK: {len(dirs)} forms pass the Protocol v1 self-check")


if __name__ == "__main__":
    main()
