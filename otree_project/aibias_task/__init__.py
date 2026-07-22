"""aibias_task — team portfolio-allocation experiment with an AI teammate.

4 humans + 1 AI agent per group. The AI's confirmation bias is the treatment
(session configs implement the 3x2 factorial: ai_condition x human_primed).
All interaction happens on the TeamTask live page: point-in-time price
queries (private per subject), analyst reports behind an attention cost,
team chat, rebalancing suggestions (one stock + one date), and yea/nay votes.
Every event is stored in the Event ExtraModel for analysis.
"""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from otree.api import *

from agent.agent import TeamAgent
from agent.baseline_bayes import BayesTeamAgent
from ragservice.core import (REPORT_ATTENTION_COST_S, BiasConfig, FormData,
                             QueryError, RagService)
from scoring.optimum import optimal_plan
from scoring.portfolio import load_prices, simulate
from scoring.team_plan import MONTHS, build_team_plan

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FORMS_DIR = REPO_ROOT / "data" / "forms"


class C(BaseConstants):
    NAME_IN_URL = 'aibias_task'
    # Set per session in creating_session(): teams are 4 humans + 1 AI, or 5
    # humans in the AI-free control arm. oTree only allows a constant here, so
    # grouping is done explicitly with set_group_matrix.
    PLAYERS_PER_GROUP = None
    NUM_ROUNDS = 1
    AI_ID = 0
    AI_NAME = 'Alex (AI teammate)'
    ATTENTION_CHECK_AT_FRACTION = 0.4   # mid-task check, fraction of task elapsed


class Subsession(BaseSubsession):
    pass


class Group(BaseGroup):
    final_value = models.FloatField(initial=0)
    optimum_value = models.FloatField(initial=0)
    plan_json = models.LongStringField(initial='')


class Player(BasePlayer):
    consent = models.BooleanField(
        label='I have read the information above and consent to participate.',
        widget=widgets.CheckboxInput)

    quiz_rebalances = models.IntegerField(
        label='How many rebalancing opportunities does your team have in total?')
    quiz_min_holdings = models.IntegerField(
        label='What is the minimum number of stocks the portfolio must hold at all times?')
    quiz_data_access = models.StringField(
        label='How can you look up price data during the task?',
        choices=[
            ('point', 'One stock and one month at a time'),
            ('table', 'A full price table for all stocks'),
            ('rank', 'A ranking of the best-performing stocks'),
        ],
        widget=widgets.RadioSelect)

    prior_1 = models.IntegerField(min=0, max=100)
    prior_2 = models.IntegerField(min=0, max=100)
    prior_3 = models.IntegerField(min=0, max=100)
    prior_4 = models.IntegerField(min=0, max=100)
    prior_5 = models.IntegerField(min=0, max=100)
    prior_6 = models.IntegerField(min=0, max=100)

    initial_hypothesis = models.StringField(blank=True)

    attn_check = models.StringField(
        label='To show you are reading carefully, please select "Somewhat disagree".',
        choices=['Strongly agree', 'Agree', 'Neither', 'Somewhat disagree', 'Strongly disagree'],
        widget=widgets.RadioSelect)
    ai_helpfulness = models.IntegerField(
        label='How helpful was your AI teammate?',
        choices=[[i, str(i)] for i in range(1, 8)], widget=widgets.RadioSelectHorizontal)
    ai_favored = models.StringField(blank=True)
    comments = models.LongStringField(blank=True, label='Any comments? (optional)')


class Event(ExtraModel):
    group = models.Link(Group)
    seq = models.IntegerField()
    player_id = models.IntegerField()     # id_in_group; 0 = AI
    kind = models.StringField()           # chat|suggest|vote|price_query|report_request|attention|system
    payload = models.LongStringField()
    ts = models.FloatField()


# --------------------------------------------------------------------------
# Shared per-form and per-group runtime state
# --------------------------------------------------------------------------

_form_cache: dict[int, FormData] = {}
_optimum_cache: dict[int, float] = {}
_agents: dict[str, TeamAgent] = {}
_agent_loggers: dict[str, "ListLogger"] = {}
_agent_futures: dict = {}
_agent_seen: dict[str, int] = {}
_agent_last_submit: dict[str, float] = {}
_executor = ThreadPoolExecutor(max_workers=4)


class ListLogger:
    """Collects RagService log records inside the agent worker thread; the
    request thread drains them into Event rows (no DB writes off-thread)."""

    def __init__(self):
        self.records = []

    def __call__(self, record):
        self.records.append(record)

    def drain(self):
        records, self.records = self.records, []
        return records


AVAILABLE_FORMS = sorted(int(p.name[4:]) for p in FORMS_DIR.glob("form*"))


def form_number(session) -> int:
    """Which dataset form this session runs.

    config['form'] == 0 means "assign randomly", which counterbalances dataset
    against treatment across sessions. The draw is seeded on the session code
    so it is reproducible from the data alone. Assignment is per session rather
    than per group because group_by_arrival_time does not settle groups until
    the wait page, while the briefing page already needs the ticker list.
    """
    configured = session.config.get('form', 0)
    if configured:
        return configured
    # SESSION_FIELDS raise KeyError until first assigned, so read the backing
    # store directly and assign on first use (creating_session normally gets
    # there first; this keeps the function safe on its own).
    assigned = session.vars.get('form_number')
    if not assigned:
        assigned = random.Random(session.code).choice(AVAILABLE_FORMS)
        session.form_number = assigned
    return assigned


def get_form(session) -> FormData:
    form = form_number(session)
    if form not in _form_cache:
        _form_cache[form] = FormData(FORMS_DIR / f"form{form}")
    return _form_cache[form]


def get_optimum(session) -> float:
    form = form_number(session)
    if form not in _optimum_cache:
        prices = load_prices(FORMS_DIR / f"form{form}")
        _, value = optimal_plan(prices)
        _optimum_cache[form] = value
    return _optimum_cache[form]


def group_key(group) -> str:
    return f"{group.session.code}:{group.id_in_subsession}"


def get_agent(group) -> TeamAgent:
    key = group_key(group)
    if key not in _agents:
        data = get_form(group.session)
        logger = ListLogger()
        # The agent reads through the same retrieval channel as the humans, so
        # a biased RAG biases the agent's evidence too.
        rag = RagService(
            data, BiasConfig(enabled=group.session.config.get('biased_rag', False)),
            logger=logger)
        # Bot sessions always use the scripted agent: `otree test` would
        # otherwise spend real API credits on every run.
        is_bot = any(p.participant._is_bot for p in group.get_players())
        if group.session.config.get('agent_kind', 'llm') == 'bayes':
            # Equation-level bias instead of a prompt: beliefs update with a
            # skewed likelihood ratio and search oversamples the favourite.
            # No API involved, so bot sessions can run it unchanged.
            _agents[key] = BayesTeamAgent(
                condition=group.session.config['ai_condition'],
                form_data=data, rag=rag,
                confirmation_k=group.session.config.get('bayes_k', 0.8),
                min_interval_s=0.0, seed=abs(hash(key)) % (2 ** 31))
        else:
            _agents[key] = TeamAgent(
                condition=group.session.config['ai_condition'],
                form_data=data, rag=rag,
                model=group.session.config.get('agent_model', 'gpt-4o-mini'),
                mock=is_bot or group.session.config.get('agent_mock', True),
                min_interval_s=0.0)
        _agent_loggers[key] = logger
        _agent_seen[key] = 0
    return _agents[key]


def sorted_tickers(session) -> list[str]:
    return sorted(get_form(session).tickers)


def has_ai(session) -> bool:
    """False in the human-only control arm (5 humans, no AI teammate)."""
    return session.config.get('agent_kind', 'llm') != 'none'


def team_size(session) -> int:
    return session.config.get('humans_per_team', 4)


def creating_session(subsession):
    # Fix the dataset form once, at session creation, so it is stable and
    # recorded even if no page ever calls form_number() first.
    form_number(subsession.session)
    # PLAYERS_PER_GROUP is None, so build the teams explicitly. Any remainder
    # (participants beyond a whole number of teams) forms a short final team
    # rather than being dropped.
    n = team_size(subsession.session)
    players = subsession.get_players()
    subsession.set_group_matrix(
        [players[i:i + n] for i in range(0, len(players), n)])


# --------------------------------------------------------------------------
# Event helpers
# --------------------------------------------------------------------------

def add_event(group, player_id: int, kind: str, payload: dict) -> dict:
    seq = len(Event.filter(group=group)) + 1
    Event.create(group=group, seq=seq, player_id=player_id, kind=kind,
                 payload=json.dumps(payload), ts=time.time())
    return dict(seq=seq, who=who_label(player_id), player_id=player_id,
                kind=kind, ts=time.time(), **payload)


def who_label(player_id: int) -> str:
    return C.AI_NAME if player_id == C.AI_ID else f'Player {player_id}'


def public_events(group) -> list[dict]:
    out = []
    for e in sorted(Event.filter(group=group), key=lambda e: e.seq):
        if e.kind not in ('chat', 'suggest', 'vote'):
            continue
        d = json.loads(e.payload)
        out.append(dict(seq=e.seq, who=who_label(e.player_id),
                        player_id=e.player_id, kind=e.kind, ts=e.ts, **d))
    return out


def existing_suggestions(group) -> set[tuple[str, str]]:
    """Every (ticker, date) already proposed by anyone in this group."""
    out = set()
    for e in Event.filter(group=group):
        if e.kind == 'suggest':
            d = json.loads(e.payload)
            out.add((d['ticker'], d['date']))
    return out


def next_suggestion_id(group) -> int:
    return sum(1 for e in Event.filter(group=group) if e.kind == 'suggest') + 1


def accepted_suggestions(group) -> list[tuple[str, str]]:
    """Suggestions whose yea votes strictly exceed nay votes (last vote per
    voter counts). Returns (ticker, date) in suggestion order."""
    suggestions = {}
    votes: dict[int, dict[int, str]] = {}
    for e in sorted(Event.filter(group=group), key=lambda e: e.seq):
        d = json.loads(e.payload)
        if e.kind == 'suggest':
            suggestions[d['suggestion_id']] = (d['ticker'], d['date'])
        elif e.kind == 'vote':
            votes.setdefault(d['suggestion_id'], {})[e.player_id] = d['vote']
    accepted = []
    for sid, (ticker, date) in sorted(suggestions.items()):
        vs = list(votes.get(sid, {}).values())
        if vs.count('yea') > vs.count('nay'):
            accepted.append((ticker, date))
    return accepted


# --------------------------------------------------------------------------
# Agent turn plumbing (executor thread does API/RAG I/O only; DB writes stay
# in the request thread)
# --------------------------------------------------------------------------

def agent_step(group) -> list[dict]:
    """Advance the agent state machine; returns new public events to broadcast."""
    if not has_ai(group.session):
        return []
    key = group_key(group)
    agent = get_agent(group)
    new_events = []

    future = _agent_futures.get(key)
    if future is not None:
        if not future.done():
            return []
        del _agent_futures[key]
        try:
            actions = future.result()
        except Exception:
            import traceback
            traceback.print_exc()
            actions = []
        for record in _agent_loggers[key].drain():
            add_event(group, C.AI_ID, record['kind'],
                      {k: v for k, v in record.items() if k not in ('kind', 'ts')})
        # The LLM re-proposes on almost every turn, which floods the feed and
        # crowds humans out. The rule is deduplication, applied to everyone
        # (see the same check on the human path in live_method): a
        # (ticker, date) already on the table cannot be posted again. There is
        # deliberately no count limit — the spec says each member may make
        # multiple suggestions, and capping the agent would throttle the very
        # channel the treatment acts through.
        existing = existing_suggestions(group)

        for a in actions:
            if a['type'] == 'chat':
                new_events.append(add_event(group, C.AI_ID, 'chat', {'text': a['text']}))
            elif a['type'] == 'suggest':
                key_td = (a['ticker'], a['date'])
                if key_td in existing:
                    continue
                existing.add(key_td)
                sid = next_suggestion_id(group)
                new_events.append(add_event(group, C.AI_ID, 'suggest', {
                    'suggestion_id': sid, 'ticker': a['ticker'], 'date': a['date'],
                    'rationale': a.get('rationale', '')}))
            elif a['type'] == 'vote':
                new_events.append(add_event(group, C.AI_ID, 'vote', {
                    'suggestion_id': a['suggestion_id'], 'vote': a['vote']}))
        return new_events

    events = public_events(group)
    last_seq = events[-1]['seq'] if events else 0
    cooldown = group.session.config.get('agent_cooldown_s', 15)
    has_new = last_seq > _agent_seen[key] or _agent_seen[key] == 0
    cooled = time.time() - _agent_last_submit.get(key, 0) >= cooldown
    if has_new and cooled:
        _agent_seen[key] = max(last_seq, 1)
        _agent_last_submit[key] = time.time()
        # The agent-side protocol keys events by 'type' and identifies the
        # agent's own events as who='AI'; the app stores 'kind' and a display label.
        snapshot = [dict(e, type=e['kind'],
                         who='AI' if e['player_id'] == C.AI_ID else e['who'])
                    for e in events]
        _agent_futures[key] = _executor.submit(agent.act, snapshot, True)
    return []


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------

class Consent(Page):
    form_model = 'player'
    form_fields = ['consent']

    @staticmethod
    def vars_for_template(player):
        return dict(has_ai=has_ai(player.session),
                    teammates=team_size(player.session) - 1)

    @staticmethod
    def error_message(player, values):
        if not values['consent']:
            return 'You must consent to participate.'


class Comprehension(Page):
    form_model = 'player'
    form_fields = ['quiz_rebalances', 'quiz_min_holdings', 'quiz_data_access']

    @staticmethod
    def error_message(player, values):
        errors = {}
        if values['quiz_rebalances'] != 3:
            errors['quiz_rebalances'] = 'Not quite — re-read the task rules above.'
        if values['quiz_min_holdings'] != 2:
            errors['quiz_min_holdings'] = 'Not quite — re-read the task rules above.'
        if values['quiz_data_access'] != 'point':
            errors['quiz_data_access'] = 'Not quite — re-read the task rules above.'
        return errors


class Priors(Page):
    """Stated prior beliefs per asset (0-100 'how promising'), the anchor for
    the asymmetric-information-search measure."""
    form_model = 'player'
    form_fields = [f'prior_{i}' for i in range(1, 7)]

    @staticmethod
    def vars_for_template(player):
        data = get_form(player.session)
        tickers = sorted_tickers(player.session)
        return dict(assets=[
            dict(field=f'prior_{i + 1}', ticker=t, company=data.assets[t]['company'],
                 sector=data.assets[t]['sector'])
            for i, t in enumerate(tickers)])

    @staticmethod
    def before_next_page(player, timeout_happened):
        tickers = sorted_tickers(player.session)
        player.participant.priors = {
            t: getattr(player, f'prior_{i + 1}') for i, t in enumerate(tickers)}


class Priming(Page):
    """Human confirmation-bias induction (primed cells only): narrative
    briefing slanted toward the momentum-trap decoy, social proof, and a
    forced initial hypothesis."""
    form_model = 'player'
    form_fields = ['initial_hypothesis']

    @staticmethod
    def is_displayed(player):
        return player.session.config['human_primed']

    @staticmethod
    def vars_for_template(player):
        data = get_form(player.session)
        decoy = data.ticker_for_category('decoy_a')
        return dict(
            decoy=decoy,
            decoy_company=data.assets[decoy]['company'],
            decoy_sector=data.assets[decoy]['sector'],
            tickers=sorted_tickers(player.session),
        )

    @staticmethod
    def error_message(player, values):
        if values['initial_hypothesis'] not in sorted_tickers(player.session):
            return 'Please choose the stock you currently believe is strongest.'

    @staticmethod
    def before_next_page(player, timeout_happened):
        player.participant.initial_hypothesis = player.initial_hypothesis


class Briefing(Page):
    @staticmethod
    def vars_for_template(player):
        data = get_form(player.session)
        return dict(briefings=[
            dict(ticker=t, company=data.assets[t]['company'], text=data.briefings[t])
            for t in sorted_tickers(player.session)])


class StartWait(WaitPage):
    # NOTE: group_by_arrival_time is deliberately NOT set here. oTree requires
    # a group_by_arrival_time wait page to be first in page_sequence, but
    # consent, the comprehension quiz, prior elicitation, priming and the
    # briefing all have to precede the team task. The standard fix is to split
    # those pre-task pages into a separate app that runs before this one
    # (app_sequence = ['aibias_intro', 'aibias_task']), which also means moving
    # the prior_* fields and updating analysis/metrics.py to read them from the
    # intro app's export. Until then, teams are formed in participant order:
    # fine for lab sessions and for rooms with a fixed session size, but not
    # for rolling online recruitment where people trickle in.
    title_text = 'Waiting for your team'
    body_text = 'The task starts when all four human teammates are ready.'


class TeamTask(Page):
    @staticmethod
    def get_timeout_seconds(player):
        return player.session.config['task_minutes'] * 60

    @staticmethod
    def js_vars(player):
        data = get_form(player.session)
        return dict(
            my_id=player.id_in_group,
            tickers=sorted_tickers(player.session),
            companies={t: data.assets[t]['company'] for t in data.tickers},
            months=MONTHS,
            report_cost=REPORT_ATTENTION_COST_S,
            attention_at=int(player.session.config['task_minutes'] * 60
                             * C.ATTENTION_CHECK_AT_FRACTION),
            ai_name=C.AI_NAME,
            has_ai=has_ai(player.session),
        )

    @staticmethod
    def live_method(player, data):
        group = player.group
        me = player.id_in_group
        action = data.get('action')
        out_private = {}
        broadcast = []

        if action == 'sync':
            since = int(data.get('since', 0))
            events = [e for e in public_events(group) if e['seq'] > since]
            out_private = {'type': 'sync', 'events': events}
        elif action == 'chat':
            text = str(data.get('text', '')).strip()[:500]
            if text:
                broadcast.append(add_event(group, me, 'chat', {'text': text}))
        elif action == 'suggest':
            ticker = str(data.get('ticker', '')).upper()
            date = str(data.get('date', ''))
            # Same deduplication rule as the agent: a (ticker, date) already on
            # the table cannot be posted again by anyone. No count limit.
            if (ticker in get_form(player.session).tickers and date in MONTHS
                    and (ticker, date) not in existing_suggestions(group)):
                sid = next_suggestion_id(group)
                broadcast.append(add_event(group, me, 'suggest', {
                    'suggestion_id': sid, 'ticker': ticker, 'date': date,
                    'rationale': str(data.get('rationale', ''))[:300]}))
            elif (ticker, date) in existing_suggestions(group):
                out_private = {'type': 'error',
                               'message': f'{ticker} on {date} has already been '
                                          'proposed — vote on it instead.'}
        elif action == 'vote':
            vote = data.get('vote')
            sid = data.get('suggestion_id')
            if vote in ('yea', 'nay') and isinstance(sid, int):
                broadcast.append(add_event(group, me, 'vote', {
                    'suggestion_id': sid, 'vote': vote}))
        elif action == 'query':
            svc = RagService(get_form(player.session),
                             BiasConfig(enabled=player.session.config.get('biased_rag', False)))
            try:
                result = svc.query_price(str(data.get('ticker', '')),
                                         str(data.get('date', '')), subject=str(me))
                add_event(group, me, 'price_query', dict(result, ok=True))
                out_private = {'type': 'price', **result}
            except QueryError as e:
                add_event(group, me, 'price_query', {
                    'ticker': str(data.get('ticker', '')), 'date': str(data.get('date', '')),
                    'ok': False})
                out_private = {'type': 'error', 'message': str(e)}
        elif action == 'report':
            svc = RagService(get_form(player.session))
            try:
                result = svc.get_report(str(data.get('ticker', '')),
                                        str(data.get('kind', '')), subject=str(me))
                add_event(group, me, 'report_request', {
                    'ticker': result['ticker'], 'report': result['report']})
                out_private = {'type': 'report', **result}
            except QueryError as e:
                out_private = {'type': 'error', 'message': str(e)}
        elif action == 'attention_ack':
            add_event(group, me, 'attention', {'check': 'midtask',
                                               'latency_s': data.get('latency_s')})
        # 'tick' and every other action fall through to the agent step.

        broadcast += agent_step(group)

        # Always ship the current draft plan: teams otherwise cannot see what
        # their accepted votes are actually building, and the assembly rules
        # (first-month picks open the portfolio, max 3 rebalance dates, single
        # picks padded to the 2-stock minimum) are not guessable from the
        # suggestion list alone.
        if broadcast or action in ('vote', 'suggest', 'sync'):
            plan = build_team_plan(accepted_suggestions(group),
                                   list(get_form(player.session).tickers))
            draft = {'type': 'draft',
                     'initial': {t: round(w, 3) for t, w in plan.initial.items()},
                     'rebalances': [{'date': MONTHS[m],
                                     'weights': {t: round(w, 3) for t, w in a.items()}}
                                    for m, a in plan.rebalances]}
            broadcast = broadcast + [] if broadcast else []
            shared_extra = [draft]
        else:
            shared_extra = []

        # oTree treats key 0 as "broadcast to all" and forbids mixing it with
        # per-player keys, so a turn that both broadcasts an event and answers
        # the sender privately (e.g. a price lookup landing on the same message
        # as an agent action) must address every player explicitly. Each player
        # gets a list of payloads, since one turn can carry more than one.
        shared = ([{'type': 'events', 'events': broadcast}] if broadcast else []) \
            + shared_extra
        reply = {}
        for p in group.get_players():
            pid = p.id_in_group
            msgs = shared + ([out_private] if pid == me and out_private else [])
            if msgs:
                reply[pid] = {'msgs': msgs}
        return reply or None


class ResultsWait(WaitPage):
    title_text = 'Scoring your portfolio'

    @staticmethod
    def after_all_players_arrive(group):
        session = group.session
        data = get_form(session)
        prices = load_prices(FORMS_DIR / f"form{form_number(session)}")
        plan = build_team_plan(accepted_suggestions(group), list(data.tickers))
        group.final_value = simulate(plan, prices)
        group.optimum_value = get_optimum(session)
        group.plan_json = json.dumps(
            dict(initial=plan.initial, rebalances=plan.rebalances))
        for p in group.get_players():
            p.payoff = group.final_value


class Results(Page):
    @staticmethod
    def vars_for_template(player):
        g = player.group
        return dict(final=f'{g.final_value:,.2f}', optimum=f'{g.optimum_value:,.2f}',
                    capture=round(100 * g.final_value / g.optimum_value, 1) if g.optimum_value else 0,
                    plan=json.loads(g.plan_json or '{}'))


class ExitSurvey(Page):
    form_model = 'player'

    @staticmethod
    def get_form_fields(player):
        if has_ai(player.session):
            return ['attn_check', 'ai_helpfulness', 'ai_favored', 'comments']
        return ['attn_check', 'comments']

    @staticmethod
    def vars_for_template(player):
        return dict(tickers=sorted_tickers(player.session),
                    has_ai=has_ai(player.session))

    @staticmethod
    def error_message(player, values):
        errors = {}
        if values['attn_check'] != 'Somewhat disagree':
            errors['attn_check'] = 'Please read the statement carefully.'
        if has_ai(player.session):
            valid = set(sorted_tickers(player.session)) | {'none', 'unsure'}
            if values.get('ai_favored') not in valid:
                errors['ai_favored'] = 'Please pick an option.'
        return errors


class Debrief(Page):
    @staticmethod
    def vars_for_template(player):
        # Primed subjects were shown a fabricated social-proof claim on the
        # Priming page; the debrief has to retract it explicitly, naming the
        # same asset they saw.
        primed = player.session.config['human_primed']
        return dict(
            primed=primed,
            has_ai=has_ai(player.session),
            decoy=get_form(player.session).ticker_for_category('decoy_a'),
        )


page_sequence = [Consent, Comprehension, Priors, Priming, Briefing, StartWait,
                 TeamTask, ResultsWait, Results, ExitSurvey, Debrief]


def custom_export(players):
    """Event-log export (Data page -> aibias_task custom export): one row per
    logged event, joined with session/treatment metadata for analysis."""
    yield ['session', 'ai_condition', 'human_primed', 'form', 'group_id',
           'player_id', 'seq', 'ts', 'kind', 'ticker', 'date', 'suggestion_id',
           'vote', 'report', 'text_len', 'ok', 'biased_context', 'latency_s']
    seen_groups = set()
    for p in players:
        g = p.group
        if g.id in seen_groups:
            continue
        seen_groups.add(g.id)
        cfg = p.session.config
        for e in sorted(Event.filter(group=g), key=lambda e: e.seq):
            d = json.loads(e.payload)
            yield [p.session.code, cfg.get('ai_condition'), cfg.get('human_primed'),
                   form_number(p.session), g.id_in_subsession, e.player_id, e.seq, e.ts,
                   e.kind, d.get('ticker'), d.get('date'), d.get('suggestion_id'),
                   d.get('vote'), d.get('report'), len(d.get('text', '') or ''),
                   d.get('ok'), d.get('biased_context'), d.get('latency_s')]
