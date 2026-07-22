import sys
from os import environ
from pathlib import Path

# The experiment imports ragservice/scoring/agent/datagen from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# The 3x2 factorial design: AI condition x human priming. `form` selects the
# parallel dataset form (1..5); `agent_mock` runs the deterministic scripted
# agent instead of the Claude API (set ANTHROPIC_API_KEY and agent_mock=False
# for real sessions).
_BASE = dict(
    app_sequence=['aibias_task'],
    num_demo_participants=4,
    form=1,
    task_minutes=15,
    agent_mock=False,
    # Backend is inferred from the model id: gpt-*/o*-* -> OpenAI (needs
    # OPENAI_API_KEY), otherwise Anthropic (needs ANTHROPIC_API_KEY).
    # gpt-4o-mini is the cheap default that still reliably calls the RAG tool;
    # gpt-4.1-nano is cheaper but tends to answer without querying any prices,
    # which makes the information-search measures meaningless.
    agent_model='gpt-4o-mini',
)

def _cell(name, ai_condition, human_primed, doc):
    return dict(_BASE, name=name, display_name=doc, ai_condition=ai_condition,
                human_primed=human_primed, doc=doc)

SESSION_CONFIGS = [
    _cell('baseline', 'unbiased', False, 'Baseline: unbiased AI, neutral humans'),
    _cell('ai_bias_only', 'sysprompt', False, 'AI bias only (system prompt)'),
    _cell('ai_echo_only', 'echo', False, 'AI echo only'),
    _cell('human_bias_only', 'unbiased', True, 'Human bias only (primed humans)'),
    _cell('both_biased', 'sysprompt', True, 'Both biased: primed humans + system-prompt AI'),
    _cell('human_plus_echo', 'echo', True, 'Human + echo: primed humans + echo AI'),
]

SESSION_CONFIG_DEFAULTS = dict(
    real_world_currency_per_point=0.001, participation_fee=5.00, doc=""
)

PARTICIPANT_FIELDS = ['priors', 'initial_hypothesis']
SESSION_FIELDS = []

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
