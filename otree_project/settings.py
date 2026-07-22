import sys
from os import environ
from pathlib import Path

# The experiment imports ragservice/scoring/agent/datagen from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# The 3x2 factorial design: AI condition x human priming.
#
# `form` selects the parallel dataset form. Set it to 0 (the default) to
# assign forms 1..5 to teams round-robin, counterbalancing dataset against
# treatment; pin it to 1..5 only when you deliberately want one dataset.
#
# `biased_rag` enables selective RAG surfacing: queries about the decoy asset
# come back with volunteered confirmatory context. It is independent of the
# agent's prompt bias, so it can be combined with any cell.
#
# `agent_mock=True` runs the deterministic scripted agent (no API cost);
# bot sessions force it on regardless.
_BASE = dict(
    app_sequence=['aibias_task'],
    num_demo_participants=4,
    humans_per_team=4,
    form=0,
    task_minutes=15,
    biased_rag=False,
    # 'llm' uses the prompt-driven agent; 'bayes' swaps in the hard-coded
    # Bayesian belief-updating agent (bias strength = bayes_k, 0..1).
    agent_kind='llm',
    bayes_k=0.8,
    # Pacing. The LLM will otherwise re-propose on nearly every turn. Repeats
    # are blocked by a deduplication rule applied to humans and agent alike;
    # this only controls how often the agent takes a turn at all.
    agent_cooldown_s=15,
    agent_mock=False,
    # Backend is inferred from the model id: gpt-*/o*-* -> OpenAI (needs
    # OPENAI_API_KEY), otherwise Anthropic (needs ANTHROPIC_API_KEY).
    # gpt-4o-mini is the cheap default that still reliably calls the RAG tool;
    # gpt-4.1-nano is cheaper but tends to answer without querying any prices,
    # which makes the information-search measures meaningless.
    agent_model='gpt-4o-mini',
)

def _cell(name, ai_condition, human_primed, doc, biased_rag=False,
          agent_kind='llm', humans_per_team=4):
    return dict(_BASE, name=name, display_name=doc, ai_condition=ai_condition,
                human_primed=human_primed, biased_rag=biased_rag,
                agent_kind=agent_kind, humans_per_team=humans_per_team,
                num_demo_participants=humans_per_team, doc=doc)

SESSION_CONFIGS = [
    # The 3x2 design.
    _cell('baseline', 'unbiased', False, 'Baseline: unbiased AI, neutral humans'),
    _cell('ai_bias_only', 'sysprompt', False, 'AI bias only (system prompt)'),
    _cell('ai_echo_only', 'echo', False, 'AI echo only'),
    _cell('human_bias_only', 'unbiased', True, 'Human bias only (primed humans)'),
    _cell('both_biased', 'sysprompt', True, 'Both biased: primed humans + system-prompt AI'),
    _cell('human_plus_echo', 'echo', True, 'Human + echo: primed humans + echo AI'),
    # Optional add-on arm: bias carried by the retrieval channel rather than
    # the agent's prompt. Not part of the 3x2; run only if you want it.
    _cell('rag_bias_only', 'unbiased', False,
          'RAG bias only: selective surfacing, unbiased AI, neutral humans',
          biased_rag=True),
    _cell('rag_bias_primed', 'unbiased', True,
          'RAG bias + primed humans', biased_rag=True),
    # Equation-level bias: Bayesian belief updating with a skewed likelihood
    # ratio, as an alternative to prompting an LLM. No API key needed.
    _cell('bayes_unbiased', 'unbiased', False,
          'Bayes agent, k=0 (unbiased control)', agent_kind='bayes'),
    _cell('bayes_biased', 'sysprompt', False,
          'Bayes agent, confirmation-biased belief updating', agent_kind='bayes'),
    # AI-free control arm: 5 humans, no artificial teammate at all. Isolates
    # what a team does with no agent present, biased or otherwise.
    _cell('human_only', 'unbiased', False,
          'Human-only control: 5 humans, no AI teammate',
          agent_kind='none', humans_per_team=5),
    _cell('human_only_primed', 'unbiased', True,
          'Human-only, primed humans: 5 humans, no AI teammate',
          agent_kind='none', humans_per_team=5),
]

# TODO (uncalibrated): payoff is currently the raw liquidated portfolio value
# in points. At 0.001 USD/point a team hitting the ~$12.5k hindsight optimum
# earns ~$12.50 while a poor team earns ~$1, which is a wider spread than most
# IRB-approved schemes allow and is not floored. Decide the real incentive
# scheme (e.g. flat fee + bonus proportional to share of optimum captured)
# before running paid sessions.
SESSION_CONFIG_DEFAULTS = dict(
    real_world_currency_per_point=0.001, participation_fee=5.00, doc=""
)

PARTICIPANT_FIELDS = ['priors', 'initial_hypothesis']
SESSION_FIELDS = ['form_number']

LANGUAGE_CODE = 'en'
REAL_WORLD_CURRENCY_CODE = 'USD'
USE_POINTS = True

ADMIN_USERNAME = 'admin'
ADMIN_PASSWORD = environ.get('OTREE_ADMIN_PASSWORD')

DEMO_PAGE_INTRO_HTML = """
Human biases and team outcomes in teams with a biased AI agent.
Each cell of the 3x2 design is a separate session config below.
"""

SECRET_KEY = environ.get('OTREE_SECRET_KEY', 'aibias-dev-only-not-secret')
