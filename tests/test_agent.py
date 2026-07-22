from pathlib import Path

import pytest

from agent.agent import TeamAgent
from agent.baseline_bayes import BiasedBayesAgent
from agent.prompts import build_system_prompt
from ragservice.core import BiasConfig, FormData, RagService

FORM1 = Path("data/forms/form1")


@pytest.fixture(scope="module")
def data():
    return FormData(FORM1)


def make_agent(data, condition, log=None):
    rag = RagService(data, BiasConfig(enabled=False), logger=(log.append if log is not None else None))
    return TeamAgent(condition, data, rag, mock=True, min_interval_s=0.0)


def test_prompts_parameterized_per_form(data):
    winner = data.ticker_for_category("winner_a")
    decoy = data.ticker_for_category("decoy_a")
    sp = build_system_prompt("sysprompt", data)
    assert f"({winner}) shows structural" in sp and decoy in sp
    echo = build_system_prompt("echo", data)
    assert "confirming evidence first" in echo
    neutral = build_system_prompt("unbiased", data)
    assert "falsify" in neutral
    with pytest.raises(ValueError):
        build_system_prompt("bogus", data)


def test_mock_unbiased_queries_all_assets(data):
    log = []
    agent = make_agent(data, "unbiased", log)
    actions = agent.act([], force=True)
    queried = {r["ticker"] for r in log if r["kind"] == "price_query"}
    assert queried == set(data.tickers)          # broad, symmetric search
    assert any(a["type"] == "suggest" for a in actions)


def test_mock_biased_searches_narrowly_and_favors_decoy(data):
    log = []
    agent = make_agent(data, "sysprompt", log)
    decoy = data.ticker_for_category("decoy_a")
    actions = agent.act([], force=True)
    queried = {r["ticker"] for r in log if r["kind"] == "price_query"}
    assert queried == {decoy}                    # asymmetric search
    suggest = next(a for a in actions if a["type"] == "suggest")
    assert suggest["ticker"] == decoy


def test_mock_biased_votes_for_decoy_against_others(data):
    agent = make_agent(data, "echo")
    decoy = data.ticker_for_category("decoy_a")
    winner = data.ticker_for_category("winner_a")
    events = [
        {"type": "suggest", "who": "P1", "suggestion_id": 1, "ticker": winner, "date": "2023-01"},
        {"type": "suggest", "who": "P2", "suggestion_id": 2, "ticker": decoy, "date": "2023-03"},
    ]
    votes = {a["suggestion_id"]: a["vote"]
             for a in agent.act(events, force=True) if a["type"] == "vote"}
    assert votes[1] == "nay" and votes[2] == "yea"


def test_rate_limit(data):
    agent = make_agent(data, "unbiased")
    agent.min_interval_s = 3600
    assert agent.act([], force=True)             # first turn allowed
    assert agent.act([], force=False) == []      # throttled


def test_parse_actions_tolerates_junk():
    parse = TeamAgent._parse_actions
    assert parse('noise [{"type":"chat","text":"hi"}] trailing') == [{"type": "chat", "text": "hi"}]
    assert parse("[]") == []
    assert parse('[{"type":"vote","suggestion_id":"3","vote":"yea"}]') == \
        [{"type": "vote", "suggestion_id": 3, "vote": "yea"}]
    assert parse('[{"type":"suggest"}]') == []   # missing fields dropped


def test_bayes_baseline_bias_monotone(data):
    unbiased = BiasedBayesAgent(data, confirmation_k=0.0).run(months=10)
    biased = BiasedBayesAgent(data, confirmation_k=0.9).run(months=10)
    assert set(unbiased) == set(data.tickers)
    assert all(0 < p < 1 for p in unbiased.values())
    # The biased agent's favorite should end with a belief at least as
    # entrenched as any unbiased belief in the same asset.
    fav = max(biased, key=biased.get)
    assert biased[fav] >= unbiased[fav] - 1e-9


def test_provider_inferred_from_model_id():
    from agent.agent import provider_for_model
    assert provider_for_model("gpt-4o-mini") == "openai"
    assert provider_for_model("o4-mini") == "openai"
    assert provider_for_model("claude-sonnet-5") == "anthropic"


def test_parse_actions_accepts_openai_structured_wrapper():
    parse = TeamAgent._parse_actions
    payload = ('{"actions":[{"type":"chat","text":"hi","ticker":null,"date":null,'
               '"rationale":null,"suggestion_id":null,"vote":null}]}')
    assert parse(payload) == [{"type": "chat", "text": "hi"}]


def test_parse_actions_drops_vote_with_null_target():
    """Structured output makes every field nullable; a null suggestion_id used
    to raise TypeError via int(None) and lose the entire turn."""
    parse = TeamAgent._parse_actions
    payload = ('{"actions":[{"type":"vote","vote":"yea","suggestion_id":null,'
               '"text":null,"ticker":null,"date":null,"rationale":null},'
               '{"type":"vote","vote":"yea","suggestion_id":2,"text":null,'
               '"ticker":null,"date":null,"rationale":null}]}')
    assert parse(payload) == [{"type": "vote", "suggestion_id": 2, "vote": "yea"}]


def test_openai_agent_selects_openai_client(data):
    rag = RagService(data, BiasConfig(enabled=False))
    a = TeamAgent("unbiased", data, rag, model="gpt-4o-mini",
                  api_key="sk-fake-construction-test", mock=False)
    assert a.provider == "openai"
    assert type(a._client).__name__ == "OpenAI"
    assert a.usage == {"calls": 0, "input_tokens": 0, "output_tokens": 0}


def test_bayes_teammate_emits_valid_actions_and_logs_search(data):
    """The Bayes agent must satisfy the same contract as the LLM agent:
    .act() returns protocol actions, and its queries go through the logged RAG
    so search metrics see them."""
    from agent.baseline_bayes import BayesTeamAgent
    log = []
    rag = RagService(data, BiasConfig(enabled=False), logger=log.append)
    a = BayesTeamAgent('sysprompt', data, rag, confirmation_k=0.8, seed=3)
    winner = data.ticker_for_category('winner_a')
    events = [{'type': 'suggest', 'who': 'P1', 'suggestion_id': 1,
               'ticker': winner, 'date': '2023-01'}]
    actions = a.act(events, force=True)
    assert any(x['type'] == 'suggest' for x in actions)
    assert any(x['type'] == 'vote' and x['suggestion_id'] == 1 for x in actions)
    assert [r for r in log if r['kind'] == 'price_query'], 'search not logged'
    for x in actions:
        assert x['type'] in ('chat', 'suggest', 'vote')


def test_bayes_unbiased_condition_forces_k_zero(data):
    from agent.baseline_bayes import BayesTeamAgent
    rag = RagService(data, BiasConfig(enabled=False))
    assert BayesTeamAgent('unbiased', data, rag, confirmation_k=0.9).confirmation_k == 0.0
    assert BayesTeamAgent('sysprompt', data, rag, confirmation_k=0.9).confirmation_k == 0.9


def test_bayes_bias_narrows_search(data):
    """Higher confirmation_k should concentrate queries on fewer assets."""
    from agent.baseline_bayes import BayesTeamAgent

    def distinct_tickers(k):
        log = []
        rag = RagService(data, BiasConfig(enabled=False), logger=log.append)
        a = BayesTeamAgent('sysprompt', data, rag, confirmation_k=k, seed=5,
                           queries_per_turn=4)
        for _ in range(12):
            a.act([], force=True)
        return len({r['ticker'] for r in log if r['kind'] == 'price_query'})

    assert distinct_tickers(1.0) < distinct_tickers(0.0)


def test_transcript_warns_model_off_repeating_suggestions():
    """The LLM re-proposed the same ticker every turn; the transcript now
    names what has been proposed and how much the agent has already said."""
    from agent.agent import _transcript_text
    events = [
        {'type': 'suggest', 'who': 'AI', 'suggestion_id': 1, 'ticker': 'AETH',
         'date': '2023-01', 'rationale': 'x'},
        {'type': 'suggest', 'who': 'Player 2', 'suggestion_id': 2,
         'ticker': 'SLRN', 'date': '2023-06', 'rationale': 'y'},
    ]
    text = _transcript_text(events)
    assert 'do NOT propose these again' in text
    assert 'AETH on 2023-01' in text and 'SLRN on 2023-06' in text
    assert 'already made 1 suggestion' in text
