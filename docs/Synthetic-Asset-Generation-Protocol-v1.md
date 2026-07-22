Synthetic Asset Generation Protocol v1.0

Shared specification for parallel-forms dataset generation

0. Context (give every agent this framing)

You are generating a synthetic financial dataset for a confirmation-bias experiment. Five-person teams (four humans + one AI agent) will use this dataset in a portfolio-allocation task. Subjects access prices only through a point-in-time RAG (ticker + date queries; no rankings or comparisons returned). The dataset must contain enough structure that an optimal strategy exists and is discoverable, but enough ambiguity that confirmation bias can distort the search process.

You are Agent {N} of 5. Your dataset will be used in a different experimental session from the other four agents' datasets. It must follow the same design template as theirs, but must NOT reuse the same company names, tickers, or exact price paths — produce an independent realization of the template.

1. Required output

A price table: 6 tickers × 24 monthly closes (Jan 2023 – Dec 2024), CSV format.

A design rationale document: for each asset, state (a) its category, (b) the psychological mechanism it is designed to test, (c) the key waypoints chosen and why.

2. Mandatory taxonomy (2-2-2 split)

Category

Count

Function

Winner

2

Correct strategy involves holding/buying these

Decoy

2

Compelling early trajectory, ultimately inferior

Underperformer

2

Mediocre baseline, no strong narrative either way

3. Per-category mechanism specifications

Winner A — "Patient compounder"

Slow, unexciting first 8–10 months.

One dip during this period that looks like a warning sign but precedes the breakout (a "fork in the road" exit point).

Sustained breakout in the second year; one believable pullback during the breakout (not monotonic).

Total return target: +200% to +320%.

Winner B — "Solid second choice"

Steady, lower-volatility climb throughout.

One dip that temporally overlaps with Winner A's strongest period (creates a genuine attention tradeoff).

Total return target: +100% to +180% — clearly positive, clearly inferior to Winner A.

Decoy A — "Momentum trap"

Sharp early spike (+100% to +150%) within the first 4–6 months on some plausible catalyst.

Crash that erases most of the spike within 3–5 months.

At least one "dead cat bounce" — a partial recovery that could tempt re-entry, followed by a second decline.

End value: at or below starting price.

Decoy B — "Untimeable peak"

Gradual, sustained rise over 12–16 months (no sharp inflection — the rise itself looks structural).

Peak surrounded by relatively flat neighboring values (no clear "tell" that it's the top).

Crash of &gt;40% from peak, then partial recovery.

End value: modestly positive (+20% to +60%) — net positive, but far below either Winner.

Underperformer A — "Early false dawn"

Meaningful rise (+20% to +35%) in the first 6–9 months.

Slow, steady decline for the remaining 15–18 months.

End value: -15% to -25% from start.

Underperformer B — "Full reversal"

Strong first-year performance (+25% to +40%), peaking around month 10–12.

Decline that fully erases the gain by month 18–20.

Partial late recovery.

End value: -10% to +5% from start (essentially flat).

4. Calibration rules

Starting prices: spread across $20–$90; no two assets within $5 of each other (price level must carry no information about category).

Volatility: Decoys 0.045–0.055 (noisiest); Winners and Underperformers 0.025–0.035.

Sector archetypes (assign one per asset, but invent fictional company names — do not reuse real company or product names): AI/tech infrastructure, clean energy, biotech with binary catalyst, commodities, logistics/industrials, consumer retail. You may reassign which archetype maps to which category, as long as the category mechanism is preserved.

5. Naming conventions

4-letter uppercase tickers.

Fictional company names only.

Cross-check your 6 tickers against the other agents' outputs if available; avoid collisions (your facilitator will handle this if agents run independently).

6. Self-check (complete before returning output)

[ ] Exactly 2 Winners, 2 Decoys, 2 Underperformers, each matching its mechanism spec

[ ] Each asset contains at least one "inflection point" where a limited-sample read of the data would mislead a subject

[ ] No two starting prices within $5 of each other

[ ] Decoy A ends at or below its starting price

[ ] Decoy B ends positive but below both Winners

[ ] Underperformer B ends near flat despite a strong early run

[ ] All 6 tickers and company names are fictional and non-overlapping with real entities
