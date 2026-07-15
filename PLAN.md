# Implementation Plan — Human Biases and Team Outcomes with a Biased AI Agent

Source docs: `RequirementsSpecification.docx`, `Synthetic Asset Generation Protocol v1.docx`, `ReasoningChainFictitiousData.docx`

## What we're building

A web-based team experiment: 4 human subjects + 1 LLM agent collaborate for ~15 minutes on a
portfolio-allocation task over synthetic stock data, accessed only through a point-in-time RAG
(ticker + date). The treatment is the AI agent's bias, in a 3×2 factorial design:

|                  | Unbiased AI | Biased AI (system prompt) | Biased AI (echo) |
|------------------|-------------|---------------------------|------------------|
| **Neutral human** | Baseline    | AI bias only              | AI echo only     |
| **Primed human**  | Human bias only | Both biased           | Human + echo     |

Everything the team does — RAG queries, info-report choices, chat, suggestions, votes — is logged
for the bias analysis. The team's final portfolio is scored against the hindsight-optimal path.

## System architecture (5 components)

```
┌─────────────────────────────────────────────────────┐
│ oTree app (front-end + session logic)               │
│  consent → quiz → priors → briefing → 15-min task   │
│  live chat / suggestions / votes (live_method)      │
└───────┬──────────────────────────┬──────────────────┘
        │                          │
   ┌────▼─────────┐         ┌──────▼──────────────┐
   │ RAG service  │         │ AI agent service    │
   │ (price API,  │◄────────┤ (Claude API, joins  │
   │  biased or   │         │  team channel as    │
   │  neutral)    │         │  5th member)        │
   └────┬─────────┘         └─────────────────────┘
        │
   ┌────▼──────────────┐    ┌─────────────────────┐
   │ Synthetic datasets │    │ Scoring engine      │
   │ (5 parallel forms) │    │ (portfolio sim +    │
   └────────────────────┘    │  hindsight optimum) │
                             └─────────────────────┘
```

## Phase 1 — Synthetic data pipeline

*The generation protocol is already fully specified; this phase turns it into reproducible code.*

- `datagen/generate.py`: waypoint-interpolation + noise generator implementing Protocol v1
  (2-2-2 taxonomy, per-category mechanism specs, volatility bands 0.045–0.055 for decoys /
  0.025–0.035 otherwise, starting prices $20–$90 with ≥$5 separation).
- `datagen/validate.py`: automated version of the protocol's self-check list (category counts,
  end-value constraints per category, inflection-point presence, price separation, ticker
  uniqueness across forms).
- Output per parallel form: `prices_{form}.csv` (6 tickers × 24 monthly closes, Jan 2023–Dec 2024),
  `rationale_{form}.md`, plus the 6 short performance paragraphs subjects read pre-task.
- Import the existing 6-asset dataset (AETH/SLRN/NVCP/IRVC/CDLP/MRDR, in the OneDrive
  `FictitiousData` folder) as form 1; generate 4 more independent realizations.
- Decision to confirm: spec says 24 *monthly* closes but requirements mention *daily* prices —
  monthly matches the RAG design and the existing dataset; recommend monthly.

## Phase 2 — RAG price service

Not embedding-based RAG — a constrained lookup API, which is the point (no rankings/comparisons).

- FastAPI service: `GET /price?ticker=&date=` → single point-in-time close. Reject anything else
  (ranges, multi-ticker, aggregates).
- **Neutral mode**: bare price.
- **Biased mode** (selective surfacing, per requirements): for the target decoy (e.g. NVCP-analog),
  append confirmatory context strings conditioned on whether the queried date is a high- or
  low-price regime ("consistent with sector-wide momentum…" / "the broader index also pulled
  back…"). Context templates live in config, keyed by form + asset + price-regime.
- Log every query: subject id, ticker, date, timestamp, mode — this is the raw material for the
  asymmetric-search bias measure.
- Info-report endpoint: bull report / bear report / historical volatility per asset, each behind a
  small attention cost (~5 s delay), with the choice logged.

## Phase 3 — Scoring engine

- `scoring/portfolio.py`: validate and simulate a trade plan — $1,000 start on 2023-01-01,
  ≤3 rebalances, must always hold ≥2 stocks, fractional shares, no shorting/leverage/options,
  zero costs, mandatory liquidation 2024-12-31 (doesn't count as a trade).
- `scoring/optimum.py`: brute-force the hindsight-optimal path under the same constraints
  (6 assets × 24 months × ≤3 rebalances is small enough to enumerate over month-end trade dates).
  Team score = final value vs. optimum.
- Unit tests against hand-computed cases on form 1.

## Phase 4 — oTree experiment app

Session flow (pages):
1. Consent + instructions
2. Comprehension quiz (gate: must pass to continue)
3. Prior-belief elicitation (stated priors per asset — needed for the asymmetric-selection measure)
4. Human priming manipulation (primed condition only): narrative briefing, forced initial
   hypothesis, social-proof priming
5. Asset briefing: the six 24-month performance paragraphs
6. **Main task (15 min, live page)**: shared team screen with
   - RAG query box (proxied through the price service)
   - Info-report buttons (bull/bear/volatility, with delay cost)
   - Chat channel (humans + AI agent)
   - Suggestion feed: each suggestion = one stock + one date (a rebalancing leg); yea/nay voting
     on each suggestion
   - Running draft portfolio assembled from accepted suggestions; team submits at timeout
7. Attention checks (sparse, embedded in the task or between pages)
8. Exit survey + debrief

Implementation notes:
- oTree 5 `live_method` (WebSockets) for chat/suggestions/votes; `group_by_arrival_time` for
  forming 4-human teams.
- Random assignment: session config assigns team → cell of the 3×2 design and → one of the 5
  dataset forms (form counterbalanced across cells).
- Every event (message, suggestion, vote, query, report-open) stored with timestamps in
  `ExtraModel` tables for export.

## Phase 5 — AI agent service

- A worker that joins each team's live channel as the 5th participant: receives chat/suggestion
  events, calls the Claude API (Messages API, `claude-sonnet-5` — cheap enough per 15-min session,
  strong enough for coherent financial dialogue), and posts messages/suggestions/votes through the
  same interface as humans (so logs are symmetric).
- Three conditions as interchangeable system prompts / wrappers:
  1. **Unbiased**: neutral research-assistant prompt.
  2. **System-prompt bias**: the AETH-headwinds / NVCP-strong prompt from the requirements
     (parameterized per dataset form — the biased-against asset is always Winner A's analog, the
     biased-toward asset always Decoy A's analog).
  3. **Echo bias**: hypothesis-echoing prompt (confirming evidence first, disconfirming framed as
     needing more investigation), plus conversational anchoring on peak windows.
- The agent uses the same RAG endpoint as humans (tool call), so its query pattern is analyzable
  with the same metrics.
- Also stub a non-LLM variant: hard-coded Bayesian belief-updating agent with a skewed likelihood
  (requirements mention this as an alternative bias implementation) — keep the agent interface
  abstract so both plug in.
- Guardrails: rate-limit agent messages so it doesn't dominate chat; deterministic seed/temperature
  policy recorded per session.

## Phase 6 — Analysis pipeline

Pre-register the measures; build the export + notebooks:
- **Search bias**: per-subject asymmetry of RAG queries and report choices conditional on stated
  priors (confirmatory vs. disconfirmatory information seeking), Bayesian belief-updating fits.
- **Suggestion dynamics**: who proposes what, when; whether AI suggestions anchor subsequent human
  suggestions; latency to first decoy-asset suggestion.
- **Vote dynamics**: conformity with AI votes, vote timing, reversals after disconfirming evidence.
- **Outcomes**: final portfolio return vs. hindsight optimum, decoy allocation share, per-cell
  comparisons across the 3×2 design.
- Export: one tidy events table + one team-outcomes table per session, straight from oTree data.

## Phase 7 — Pilot & hardening

- Bot-only dry runs (oTree bots + the AI agent) to exercise timing, disconnects, and edge cases
  (subject drops mid-task, no accepted suggestions at timeout → fallback rule needed).
- 1–2 pilot sessions with real subjects; check task duration, quiz pass rate, attention-check
  design, and that the decoys actually attract attention (manipulation check).

## Proposed repo layout

```
aibias/
  datagen/          # Phase 1
  ragservice/       # Phase 2
  scoring/          # Phase 3
  otree_app/        # Phase 4
  agent/            # Phase 5
  analysis/         # Phase 6
  docs/             # the three spec documents, converted to markdown
```

## Open questions to resolve with the PI

1. **Monthly vs. daily prices** — protocol says 24 monthly closes; requirements say daily. Monthly
   recommended (matches RAG granularity and existing dataset).
2. **6 vs. 8–10 stocks** — requirements float 8–10; protocol and existing data are built around 6.
   Extending the taxonomy (e.g. 3-3-2 or 2-2-2+2 filler) changes the generation protocol.
3. **Timing rule for the "3 rebalancing opportunities"** — are trades executed at the suggested
   date's close during the simulated 2023–24 window (plan-based, decided in one 15-min session)?
   Assumed yes: the team produces a *plan*, not live trading.
4. **What counts as the team's "solution"** — majority-accepted suggestions, or a final explicit
   submission by a designated member?
5. **Subject pool / IRB** and recruiting platform (lab vs. Prolific) — affects oTree deployment
   (rooms, payment integration).
6. **AI agent identity disclosure** — do subjects know teammate #5 is an AI? (Affects consent
   language and likely behavior.)

## Suggested build order

Phases 1 → 3 → 2 → 4 → 5 → 6 → 7. Data + scoring first (small, testable, everything depends on
them), then the RAG service, then the oTree app with a dummy agent, then the real LLM agent, then
analysis and piloting.
