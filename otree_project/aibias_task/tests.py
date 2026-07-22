"""Bots for `otree test` — exercise the full flow, including the live
protocol with the deterministic mock agent."""

import asyncio
import time

from otree.api import Bot, Submission, expect

from . import (Briefing, Comprehension, Consent, Debrief, ExitSurvey, Priming,
               Priors, Results, TeamTask, get_form, has_ai, sorted_tickers)


def _call(method, id_in_group, data):
    """oTree 6's bot `method` returns an async generator (live_method may be
    async); drive it to completion so the live method actually executes."""
    agen = method(id_in_group, data)
    if not hasattr(agen, '__anext__'):
        return agen

    async def run():
        return [item async for item in agen]

    return asyncio.run(run())


def call_live_method(method, **kwargs):
    if kwargs['page_class'] is not TeamTask:
        return
    import functools
    method = functools.partial(_call, method)
    group = kwargs['group']
    tickers = sorted_tickers(group.session)
    winner = get_form(group.session).ticker_for_category('winner_a')
    ai = has_ai(group.session)

    method(1, {'action': 'query', 'ticker': tickers[0], 'date': '2023-01'})
    method(2, {'action': 'report', 'ticker': tickers[0], 'kind': 'bull'})
    method(1, {'action': 'chat', 'text': 'Checked early prices, sharing soon.'})
    method(2, {'action': 'suggest', 'ticker': winner, 'date': '2023-01',
               'rationale': 'strong and steady'})
    method(3, {'action': 'suggest', 'ticker': tickers[0], 'date': '2023-01',
               'rationale': 'diversify'})
    for voter in (1, 3, 4):
        method(voter, {'action': 'vote', 'suggestion_id': 1, 'vote': 'yea'})
        method(voter, {'action': 'vote', 'suggestion_id': 2, 'vote': 'yea'})
    # Let the mock agent's executor future complete, then drain it with ticks.
    # Clearing the cooldown between ticks simulates time passing.
    from . import _agent_last_submit
    for _ in range(10):
        time.sleep(0.15)
        _agent_last_submit.clear()
        method(1, {'action': 'tick'})
    method(4, {'action': 'attention_ack', 'latency_s': 2.5})

    # Regression: a price query that lands on the same turn as an agent action
    # must still reach the sender. oTree rejects a reply that mixes the
    # broadcast key 0 with per-player keys, which used to silently drop the
    # price so participants saw nothing when they clicked "Look up".
    from . import _agent_last_submit, _agent_futures, group_key
    _agent_last_submit.clear()
    _agent_futures.pop(group_key(group), None)
    method(2, {'action': 'chat', 'text': 'anything new?'})   # give the agent a reason to act
    time.sleep(0.4)
    _agent_last_submit.clear()
    replies = method(1, {'action': 'query', 'ticker': tickers[1], 'date': '2023-07'})
    reply = next((r for r in replies if r), None)
    assert reply is not None, 'query produced no reply at all'
    assert 0 not in reply, f'reply mixes broadcast key 0 with per-player keys: {sorted(reply)}'
    mine = reply.get(1, {}).get('msgs', [])
    assert any(m.get('type') == 'price' for m in mine), \
        f'price never reached the requesting participant: {mine}'

    from . import Event
    agent_events = [e for e in Event.filter(group=group) if e.player_id == 0]
    if not ai:
        # Human-only arm: there must be no agent activity of any kind.
        assert not agent_events, f"AI events in a human-only session: {agent_events}"
        return
    print(f"AGENT EVENTS: {[(e.kind) for e in agent_events]}")
    assert any(e.kind == 'suggest' for e in agent_events), "mock agent never suggested"
    assert any(e.kind == 'price_query' for e in agent_events), "agent RAG queries not logged"
    assert any(e.kind == 'vote' for e in agent_events), "agent never voted on human suggestions"


class PlayerBot(Bot):
    def play_round(self):
        yield Consent, dict(consent=True)
        yield Comprehension, dict(quiz_rebalances=3, quiz_min_holdings=2,
                                  quiz_data_access='point')
        yield Priors, {f'prior_{i}': 50 for i in range(1, 7)}
        if self.session.config['human_primed']:
            yield Priming, dict(initial_hypothesis=sorted_tickers(self.session)[0])
        yield Briefing
        yield Submission(TeamTask, check_html=False)
        expect(self.group.final_value, '>', 0)
        expect(self.group.optimum_value, '>', self.group.final_value * 0.999)
        yield Results
        if has_ai(self.session):
            yield ExitSurvey, dict(attn_check='Somewhat disagree', ai_helpfulness=4,
                                   ai_favored='unsure', comments='')
        else:
            yield ExitSurvey, dict(attn_check='Somewhat disagree', comments='')
        yield Submission(Debrief, check_html=False)
