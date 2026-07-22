# aibias — Human Biases and Team Outcomes in Teams with a Biased AI Agent

Experiment platform for studying how a **biased AI teammate** changes a team's
information search, suggestions, votes and outcomes.

Five-person teams (4 humans + 1 AI agent, or 5 humans in the control arm) spend
15 minutes allocating a $1,000 portfolio across six **synthetic** stocks. Prices
are reachable only through a deliberately crippled retrieval interface: one
ticker, one month, per query. The AI agent's confirmation bias is the treatment.

> **Handover note.** This README is written for someone inheriting the project
> cold. Sections 1–4 get you running. Sections 5–8 explain the design and the
> analysis. Sections 9–11 cover keys, hosting, and exactly what is and is not
> finished. Read section 11 before planning any data collection.

---

## 1. What this repository contains

| Path | Purpose |
|---|---|
| `datagen/` | Generates the synthetic price datasets and validates them against the written protocol. |
| `data/forms/formN/` | Five generated **parallel forms**: prices, asset metadata, briefings, analyst reports, design rationale. |
| `ragservice/` | The point-in-time price lookup ("RAG"), in neutral and biased modes. |
| `scoring/` | Portfolio simulator, hindsight-optimal benchmark, and the rule that turns approved suggestions into a portfolio. |
| `agent/` | The AI teammate: LLM-backed (OpenAI or Anthropic), a deterministic mock, and a non-LLM Bayesian agent. |
| `otree_project/` | The oTree application participants actually use. |
| `analysis/` | Bias metrics computed from the event log, plus a pilot driver for validating them. |
| `tests/` | 53 unit tests. |
| `docs/` | The three original specification documents, converted to Markdown. |

---

## 2. Setup

Requires Python 3.11+ (developed on 3.13).

```bash
git clone <this-repo>
cd aibias

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m datagen.generate     # writes data/forms/form1..5
.venv/bin/python -m datagen.validate     # protocol self-check
.venv/bin/python -m pytest tests/ -q     # 53 tests
```

`data/forms/` is committed, so the generate step is only needed if you want to
regenerate or add forms.

---

## 3. Running it

```bash
cp .env.example .env        # then put your API key in it (see section 9)
cd otree_project
set -a && . ../.env && set +a          # the server inherits keys at launch
../.venv/bin/otree devserver
```

Open <http://localhost:8000>, pick a session config, open the participant links.

**Two things that will bite you:**

- The server reads API keys from its environment **at launch**. If you start it
  without the key exported, the AI silently falls back to a scripted mock
  instead of erroring. Symptom: the agent says the same thing every session.
- `devserver` **wipes the database on restart**. Fine for piloting, fatal for
  real data. See section 10.

To run the automated participants instead:

```bash
../.venv/bin/otree test baseline    # or any config name
```

Bot sessions always force the mock agent, so tests never spend API credits.

---

## 4. Session configs (experimental cells)

| Config | Team | AI condition | Humans primed | Notes |
|---|---|---|---|---|
| `baseline` | 4+AI | unbiased | no | Control for the 3×2 |
| `ai_bias_only` | 4+AI | system-prompt bias | no | |
| `ai_echo_only` | 4+AI | hypothesis echo | no | |
| `human_bias_only` | 4+AI | unbiased | yes | |
| `both_biased` | 4+AI | system-prompt bias | yes | |
| `human_plus_echo` | 4+AI | hypothesis echo | yes | |
| `rag_bias_only` | 4+AI | unbiased | no | Bias in the **retrieval channel** |
| `rag_bias_primed` | 4+AI | unbiased | yes | " |
| `bayes_unbiased` | 4+AI | Bayesian agent, k=0 | no | No API needed |
| `bayes_biased` | 4+AI | Bayesian agent, k=0.8 | no | No API needed |
| `human_only` | **5 humans** | none | no | **No AI at all** |
| `human_only_primed` | **5 humans** | none | yes | " |

The first six are the pre-registered 3×2 design. The rest are add-on arms; run
them or ignore them.

**Key knobs** (`otree_project/settings.py`, or per session in the admin UI):

- `form` — `0` (default) assigns one of the five datasets per session,
  reproducibly from the session code. Pin `1`–`5` to force one dataset.
- `agent_kind` — `llm`, `bayes`, or `none` (human-only arm).
- `agent_model` — picks the backend automatically: `gpt-*`/`o*` → OpenAI,
  anything else → Anthropic.
- `agent_mock` — `True` runs the scripted agent, no API cost.
- `humans_per_team` — 4 with an AI, 5 without.
- `agent_cooldown_s` — how often the agent may take a turn.
- `biased_rag` — selective surfacing on/off.
- `task_minutes` — task duration.

---

## 5. The synthetic data

Generated per "Synthetic Asset Generation Protocol v1" (`docs/`). Each form has
**6 assets × 24 monthly closes** (Jan 2023 – Dec 2024) in a mandatory **2-2-2**
split. The price paths are *designed*, not random walks — each category is built
backwards from a psychological mechanism:

| Category | Mechanism |
|---|---|
| Winner A | Patient compounder. Dull first ~9 months with one scary dip (a "fork in the road" exit point), then a breakout with one believable pullback. +200–320%. |
| Winner B | Solid second choice. Steady climb, with a dip timed to overlap Winner A's strongest window so attention has a real cost. +100–180%. |
| Decoy A | Momentum trap. Sharp early spike, crash, dead-cat bounce to tempt re-entry, second decline. **Ends at or below its start price.** |
| Decoy B | Untimeable peak. Gradual structural-looking rise, flat shoulders hiding the top, >40% crash, partial recovery. Ends modestly positive. |
| Under A | Early false dawn. Rises for 6–9 months then bleeds for two years. |
| Under B | Full reversal. Strong first year, fully erased by month ~19, ends flat. |

Randomised *within* those constraints: which sector plays which role (so sector
intuitions don't transfer between forms), starting prices ($20–90, ≥$5 apart so
price level carries no information), exact returns within band, and noise
(decoys are noisiest at σ 0.045–0.055).

`datagen/validate.py` enforces the protocol's own checklist, including that
**every asset has at least one 6-month window where a limited-sample read
misleads**. The generator re-draws seeds until a form passes.

> **Do not publish `data/forms/*/rationale.md` or `assets.json` anywhere
> participants might find them.** They label which asset is the winner and which
> are the decoys.

---

## 6. Bias mechanisms

**In the agent** (`agent/prompts.py`):
- *System-prompt bias* — told the winner "shows structural headwinds" and the
  decoy has a differentiated pipeline. Wording is verbatim from the spec.
- *Hypothesis echo* — reflects the user's stated view back, presents confirming
  evidence first and disconfirming as needing further investigation.
- *Unbiased* — neutral control.

**In the retrieval channel** (`ragservice/core.py`): with `biased_rag=True`,
queries about the decoy return volunteered context — momentum framing on
high-price dates, sector-level excuses on low ones. Non-target assets stay
clean.

**In equations** (`agent/baseline_bayes.py`): `confirmation_k` (0–1) both
discounts disconfirming evidence in belief updating *and* narrows search onto
the current favourite. Measured over 20 turns: k=0 → search index +0.05 across
all six assets; k=0.9 → +0.75 across only four.

**In the humans** (`Priming.html`, primed cells only): a slanted analyst note, a
social-proof line, and a forced initial hypothesis before any data is seen.

### Manipulation check (gpt-4o-mini, form1, n=5)

| Condition | Search | Recommendation |
|---|---|---|
| unbiased | balanced (5/5) | the true winners |
| echo | **only the human's stated hypothesis** (15 / 0) | follows the human |
| system-prompt | roughly symmetric (4/4) | **the decoy, 3/3 neutral prompts** |

**The system-prompt manipulation moves recommendations, not search.** Expect it
in the suggestion and vote measures, largely not in search asymmetry. This is
preserved deliberately — the wording is the spec's. n=5 on one form: a smoke
test that the manipulation fires, not a calibrated effect size.

---

## 7. Task rules and scoring

$1,000 at the first monthly close; at most **3 rebalances**; **≥2 stocks held at
all times**; fractional shares; no shorting, leverage or options; zero costs and
taxes; mandatory liquidation at the final close (not counted as a trade).

Approved suggestions (more yeas than nays) become the portfolio via
`scoring/team_plan.py`: first-month picks form the opening equal-weighted
portfolio, later dates become rebalances (first 3 only), and any single-stock
allocation is padded to the 2-stock minimum. **This assembly rule is an
implementation decision, not in the spec** — revisit it if it doesn't match
intent. Equal weighting in particular compresses outcome differences.

`scoring/optimum.py` brute-forces the best possible plan under the same rules
for a capture-ratio benchmark. It uses a 5% floor on the second holding, since
"hold ≥2 stocks" has no stated minimum weight and the unconstrained supremum is
degenerate.

Participants see a live **draft portfolio** panel so the assembly rules are
visible rather than surprising.

---

## 8. Data and analysis

Every event — price query, report request, chat, suggestion, vote, attention
check, by humans and agent alike (the agent is `player_id 0`) — is stored in the
`Event` model.

Export from the admin Data page, or directly (note the parameter is `app`, not
`app_name`, which 500s):

```bash
curl -s "http://localhost:8000/api/export_app?app=aibias_task"        -o players.csv
curl -s "http://localhost:8000/api/export_app_custom?app=aibias_task" -o events.csv
.venv/bin/python -m analysis.metrics events.csv players.csv data/forms/form1
```

Measures in `analysis/metrics.py`:

- **confirmation_search_index** — share of a subject's queries on their
  top-prior asset, minus the 1/6 uniform benchmark.
- **report_valence_asymmetry** — bull minus bear reports on the favoured asset.
- **first_decoy_latency_s** — time until the team first suggests a decoy.
- **ai_anchoring_rate** — share of human suggestions naming a ticker the agent
  raised first.
- **ai_vote_conformity** — share of human votes matching the agent's prior vote.

### Validating the pipeline

```bash
.venv/bin/python -m analysis.pilot --config baseline --bias 0.8 --seed 21
```

Drives a real session over the websocket with a **known injected search bias**.
At `--bias 0.8` it recovered `confirmation_search_index = 0.658` against an
expected `0.633`.

> **Caveat that matters:** the search index is only meaningful if stated priors
> discriminate. If a participant rates all six assets equally, the code falls
> back to alphabetical order and measures against the wrong asset. Watch for
> flat prior profiles in your data.

---

## 9. API keys — where and how to change them

Keys live in `.env` at the repo root. **`.env` is gitignored and has never been
committed** (verified against full history).

```bash
cp .env.example .env
```

```ini
OPENAI_API_KEY=sk-proj-...      # used when agent_model starts with gpt-/o1/o3/o4
ANTHROPIC_API_KEY=sk-ant-...    # used for any other model id
OTREE_SECRET_KEY=...            # required in production
OTREE_ADMIN_PASSWORD=...        # admin login
```

**To change the key:** edit `.env`, then **restart the server** — it reads the
environment only at launch.

**Which key is used** is decided by `agent_model` in the session config, via
`provider_for_model()` in `agent/agent.py`. There is no separate provider
setting to keep in sync.

**Model choice:** `gpt-4o-mini` is the default at roughly **2–3 cents per
15-minute session**. Do **not** switch to `gpt-4.1-nano` to save money — it
answers without ever calling the price tool, which leaves the search measures
empty.

The OpenAI backend pins responses to a strict JSON schema. Without it the small
models reply in prose and every turn collapses into a single chat message, so
the agent can never suggest or vote.

> **The key previously used in development was exposed in a chat transcript and
> should be treated as compromised.** Issue a fresh one.

---

## 10. Hosting it for real sessions

`devserver` is development-only: SQLite, auto-reload, and **it wipes the
database on every restart**.

For production:

1. **Use `otree prodserver`.** A `Procfile` is included
   (`web: otree prodserver $PORT`).
2. **Use Postgres**, not SQLite. Set `DATABASE_URL`, e.g.
   `postgres://user:pass@host:5432/aibias`.
3. **Set secrets**: `OTREE_SECRET_KEY`, `OTREE_ADMIN_PASSWORD`, and the model
   API key. On Heroku-style platforms these are config vars; the server must see
   them in its environment at boot.
4. **Run `otree resetdb` once** against the production database before the first
   session.
5. **Websockets must be supported** end to end — the whole task page runs over
   `liveSend`/`liveRecv`. Any proxy in front of the app needs websocket
   upgrades enabled, and sticky sessions if you run more than one dyno.
6. **Recruit through oTree rooms** with a fixed session size (see the caveat in
   section 11 about rolling recruitment).
7. **Cost**: at ~2–3 cents per session, 100 sessions is a few dollars of API
   spend. Set a spending cap on the key anyway.

Deployment targets that work with this shape: Heroku (oTree's documented path),
Render, Fly.io, or any VM running `prodserver` behind nginx with websocket
proxying.

---

## 11. Status: what is done, what is not

### Done and verified

- Data generation, protocol validation, 5 parallel forms.
- Point-in-time RAG, neutral and biased modes.
- Portfolio simulator, hindsight optimum, plan assembly.
- LLM agent (OpenAI + Anthropic), scripted mock, Bayesian agent.
- Full participant flow: consent → quiz → priors → priming → briefing →
  15-minute live task → results → survey → debrief.
- All 12 session configs pass automated bot runs; 53 unit tests pass.
- Analysis pipeline, validated end-to-end against a known injected bias.
- Human-only (5-person, no AI) control arm.

### Not done — decisions needed

1. **The two spec documents contradict each other.** `RequirementsSpecification`
   asks for *daily* prices and *"8 or 10 stocks"*; the Generation Protocol
   specifies *24 monthly closes* and *6 tickers* with a mandatory 2-2-2 split.
   **The build follows the Protocol.** Resolving this is a research decision:
   8–10 assets needs a new taxonomy (the 2-2-2 split is what makes the decoys
   work), and daily prices (~500 points/asset) would make point-in-time search
   far more expensive per participant, plausibly weakening the search measures
   inside a 15-minute task.
2. **Payment is uncalibrated.** Payoff is the raw portfolio value in points. At
   the current rate an optimum-hitting team earns ~$12.50 and a poor team ~$1 —
   a wide, unfloored spread. See the TODO in `settings.py`.
3. **Analyst reports appear during the task**, not "before allocation" as the
   spec's line 105 asks. A dedicated pre-task information-purchase stage would
   give a cleaner asymmetric-selection measure.
4. **Asymmetric query cost is not implemented.** The spec lists it but marks it
   "to be explained later", so the design is genuinely undefined.

### Not done — known technical limitations

5. **Rolling online recruitment is unsupported.** Teams form in participant
   order. oTree requires a `group_by_arrival_time` wait page to be *first* in
   the page sequence, which conflicts with consent/quiz/priors preceding the
   task. The fix is splitting those into a separate `aibias_intro` app
   (`app_sequence = ['aibias_intro', 'aibias_task']`), which also means moving
   the `prior_*` fields and updating `analysis/metrics.py` to read them from the
   intro export. Fine as-is for lab sessions and fixed-size rooms.
6. **The standalone RAG HTTP service (`ragservice/app.py`) needs its own venv.**
   oTree pins `starlette<0.15`, which conflicts with FastAPI. Use
   `requirements-rag.txt` in a separate `.venv-rag`. The experiment does not
   need it — the oTree app imports `ragservice/core.py` directly.
7. **Only `ai_bias_only` has been exercised live against a real model
   end-to-end.** The echo and unbiased conditions were verified through direct
   offline calls plus bot runs.

### Ethics / IRB

- The study **uses deception**: the priming page presents a fabricated social
  proof claim ("a majority of teams ranked X among their top picks" — there was
  no such result), and the AI teammate is covertly instructed to push a losing
  asset.
- The debrief retracts the fabricated claim explicitly, but only for subjects
  who saw it, and enumerates the manipulations.
- **The debrief text is a draft, not approved wording.** It needs IRB review,
  along with the deception itself, the consent form, and the payment scheme.
- Whether participants are told teammate #5 is an AI is currently *disclosed* in
  the consent text. Change `Consent.html` if the protocol prefers otherwise.

---

## 12. Development notes

Useful commands:

```bash
.venv/bin/python -m pytest tests/ -q                      # unit tests
cd otree_project && ../.venv/bin/otree test <config>      # one cell, bots
.venv/bin/python -m datagen.validate                      # dataset self-check
.venv/bin/python -m scoring.optimum data/forms/form1      # benchmark for a form
.venv/bin/python -m analysis.pilot --config baseline --bias 0.8
```

Non-obvious things worth knowing before you edit:

- **`live_method` must never mix the broadcast key `0` with per-player keys** —
  oTree rejects the whole reply. Each turn's payloads are batched under `msgs`.
- **Client events are deduplicated by sequence number**, because an event can
  arrive both on the broadcast and on the periodic re-sync.
- **Suggestions are deduplicated by `(ticker, date)` for everyone**, humans and
  agent alike. There is no count cap: capping the agent would throttle the very
  channel the treatment acts through.
- **oTree 6 bots** hand `call_live_method` an async generator that must be
  driven to completion, or the live method silently never runs.
- **`SESSION_FIELDS` raise `KeyError` until first assigned** — read them through
  `session.vars.get()`.
