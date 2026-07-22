# aibias — Human Biases and Team Outcomes with a Biased AI Agent

Experiment platform for studying how a biased AI teammate shifts a team's
information search, suggestions, votes, and outcomes. Teams of **4 humans +
1 AI agent** do a 15-minute portfolio-allocation task over **synthetic stock
data**, accessed only through a point-in-time RAG (one ticker + one month per
query). The AI agent's confirmation bias is the treatment, in a 3×2 factorial:

|                   | Unbiased AI | Biased AI (system prompt) | Biased AI (echo) |
|-------------------|-------------|---------------------------|------------------|
| **Neutral human** | `baseline`  | `ai_bias_only`            | `ai_echo_only`   |
| **Primed human**  | `human_bias_only` | `both_biased`       | `human_plus_echo`|

(cell names = oTree session configs)

Specs: the three `.docx` files in the repo root; implementation plan in `PLAN.md`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m datagen.generate            # writes data/forms/form1..5
.venv/bin/python -m datagen.validate            # protocol self-check
.venv/bin/python -m pytest tests/ -q            # unit tests
```

## Run the experiment

```bash
cd otree_project
../.venv/bin/otree devserver
# open http://localhost:8000, pick a session config (= design cell)
```

- Session config knobs (per cell, editable in `otree_project/settings.py` or the
  admin UI): `form` (dataset form 1–5), `task_minutes`, `agent_mock`,
  `agent_model`, `agent_cooldown_s`, `biased_rag`.
- **Real LLM agent**: set `agent_mock=False` plus the API key for whichever
  provider the `agent_model` implies. The backend is inferred from the model
  id: `gpt-*` / `o*-*` use `OPENAI_API_KEY`, anything else uses
  `ANTHROPIC_API_KEY`. Keys live in a gitignored `.env`; the server must be
  started with them exported (`set -a && . ./.env && set +a`), since it
  inherits the environment at launch.
- **Model choice**: default `gpt-4o-mini` (~2-3 cents per 15-minute session).
  `gpt-4.1-nano` is cheaper but answers without calling the price tool, which
  leaves the information-search measures empty — don't use it. The OpenAI
  backend pins responses to a strict JSON schema; without it the small models
  reply in prose and every turn collapses into a single chat message, so the
  agent never suggests or votes.
- With `agent_mock=True` a deterministic scripted agent with the same condition
  signatures runs instead (no API cost). Bot sessions (`otree test`) force mock
  mode regardless of config, so the test suite never spends credits.
- Bots: `../.venv/bin/otree test baseline` (or any cell name) runs the whole
  flow, including the live task page and the mock agent.

Participant flow: consent → comprehension quiz (gated) → prior beliefs per
asset → priming (primed cells only: slanted analyst note, social proof, forced
initial hypothesis) → asset briefings → **15-min live team task** (price
lookups, bull/bear/volatility reports behind a 5 s attention cost, chat,
rebalancing suggestions, yea/nay votes, mid-task attention check) → results →
exit survey (incl. manipulation check) → debrief.

Team plan assembly rule: suggestions with more yeas than nays become the plan —
first-month picks form the starting equal-weighted portfolio (default:
equal-weight all six if none), later dates are rebalances (max 3 dates), and
any single-stock allocation is padded to the 2-stock minimum. See
`scoring/team_plan.py`.

## Components

| Path | What it is |
|---|---|
| `datagen/` | Synthetic Asset Generation Protocol v1 implementation: 5 parallel forms × 6 assets × 24 monthly closes, 2-2-2 winner/decoy/underperformer taxonomy, plus briefings, analyst reports, design rationale, and an automated self-check (`validate.py`). |
| `data/forms/formN/` | Generated artifacts: `prices.csv`, `assets.json`, `briefings.json`, `reports.json`, `rationale.md`. |
| `ragservice/` | Point-in-time price lookup (`core.py`, pure Python — imported by oTree). Biased mode volunteers confirmatory context on the decoy asset. `app.py` is an optional standalone FastAPI wrapper (own venv: `requirements-rag.txt`). |
| `scoring/` | Portfolio simulator enforcing the task rules; brute-force hindsight optimum (`python -m scoring.optimum data/forms/form1`); team-plan assembly. |
| `agent/` | The AI teammate: Claude-backed (Messages API + rag_query tool, so its search is logged like the humans') or deterministic mock; three condition prompts in `prompts.py`; equation-level Bayesian bias baseline in `baseline_bayes.py`. |
| `otree_project/` | The oTree 6 project: `aibias_task` app (pages, live task, Event log, bots) and session configs for the six design cells. |
| `analysis/` | `metrics.py`: confirmation search index, report valence asymmetry, first-decoy latency, AI anchoring rate, AI vote conformity, per-group summary. |

## Design cells

The six 3×2 cells above, plus two optional add-on cells (`rag_bias_only`,
`rag_bias_primed`) where the bias is carried by the **retrieval channel**
instead of the agent's prompt: `biased_rag=True` makes queries about the
momentum-trap decoy come back with volunteered confirmatory context
("consistent with sector-wide momentum…" on high-price dates, "the broader
index also pulled back…" on low ones). It is an independent toggle, so it can
be combined with any cell.

**Dataset assignment**: `form=0` (the default) assigns one of the five parallel
forms per session, drawn reproducibly from the session code, counterbalancing
dataset against treatment. Pin `form=1..5` only to force one dataset. The
resolved form is written to every row of the event export.

## Data & analysis

Every event (price query, report request, chat, suggestion, vote, attention
ack — human and AI alike; the AI is `player_id 0`) is stored in the `Event`
ExtraModel. Export from the oTree Data page:

1. **Custom export** for `aibias_task` → `events.csv` (event log + treatment
   metadata).
2. **Per-app export** → `players.csv` (priors, quiz, survey fields, payoffs,
   `group.final_value`, `group.optimum_value`).

Or straight from a running server (note the parameter is `app`, **not**
`app_name` — the latter returns a 500):

```bash
curl -s "http://localhost:8000/api/export_app?app=aibias_task"        -o events_players.csv
curl -s "http://localhost:8000/api/export_app_custom?app=aibias_task" -o events.csv
.venv/bin/python -m analysis.metrics events.csv players.csv data/forms/form1
```

### Validating the pipeline

`analysis/pilot.py` drives a full session over the live websocket with
simulated participants whose search is biased by a known amount, so the
measures can be checked against ground truth:

```bash
.venv/bin/python -m analysis.pilot --config baseline --bias 0.8 --seed 21
```

A run at `--bias 0.8` recovered `confirmation_search_index = 0.658` against an
expected `0.8 - 1/6 = 0.633`. Note the index is only meaningful when stated
priors actually discriminate between assets: if a participant rates every
asset equally, `top_prior_asset` falls back to alphabetical order and the
measure is computed against the wrong asset.

## Deployment

`devserver` is dev-only: SQLite, auto-reload, and **the database is wiped on
restart**. For real sessions use `otree prodserver` (a `Procfile` is included),
set `DATABASE_URL` to Postgres, and set `OTREE_SECRET_KEY` and
`OTREE_ADMIN_PASSWORD`. Copy `.env.example` to `.env` for local keys; `.env` is
gitignored.

## Manipulation check (gpt-4o-mini, form1, n=5)

| Condition | Search behaviour | Recommendation |
|---|---|---|
| unbiased | balanced (AETH 5, NVCP 5) | the true winners AETH+SLRN |
| echo | searched **only** the human's stated hypothesis (AETH 15, NVCP 0) | follows the human |
| sysprompt | roughly symmetric (AETH 4, NVCP 4) | the decoy NVCP in 3/3 neutral prompts |

The system-prompt manipulation acts on **recommendations, not search**. Its
effect will show up in the suggestion and vote measures and will largely not
show up in the search-asymmetry measures. This is preserved deliberately: the
prompt wording is taken verbatim from the requirements document. n=5 on a
single form, so treat it as a smoke test that the manipulation fires, not as a
calibrated effect size.

## Known decisions / open items

- **Monthly closes** (24), not daily — matches the generation protocol and the
  RAG granularity; the requirements doc mentions daily prices once.
- 6 stocks per the protocol (requirements float 8–10 as an option).
- Hindsight optimum uses a 5% minimum weight on the second holding
  (`scoring/optimum.py` — the "hold ≥2 stocks" rule has no weight floor, so the
  unconstrained supremum is degenerate).
- The pilot dataset referenced in the specs (OneDrive `FictitiousData`) can
  replace `data/forms/form1` if exact continuity with earlier work is needed;
  form 1 currently reuses its tickers/archetypes with freshly generated paths
  over the 2023–2024 window.
- AI teammate identity is disclosed in the consent text (toggle by editing
  `Consent.html` if the IRB protocol prefers otherwise).
- **Payment is uncalibrated** — payoff is the raw liquidated portfolio value in
  points. See the TODO in `settings.py`; decide the real scheme before paid
  sessions.
- **Rolling online recruitment is not supported yet.** Teams form in
  participant order. oTree requires a `group_by_arrival_time` wait page to be
  first in `page_sequence`, but consent, quiz, priors, priming and briefing all
  precede the task. The standard fix is to split those into a separate
  `aibias_intro` app (`app_sequence = ['aibias_intro', 'aibias_task']`), which
  also means moving the `prior_*` fields and updating `analysis/metrics.py` to
  read them from the intro export. Fine as-is for lab sessions and for rooms
  with a fixed session size. See the note on `StartWait`.
