"""The AI teammate: consumes the team event transcript, emits actions.

Actions (shared protocol with the oTree app):
    {"type": "chat", "text": str}
    {"type": "suggest", "ticker": str, "date": "YYYY-MM", "rationale": str}
    {"type": "vote", "suggestion_id": int, "vote": "yea"|"nay"}

Two backends:
- Claude (Messages API with a rag_query tool, so the agent's information
  search is logged through the same RagService as the humans' and is
  analyzable with the same metrics).
- Mock (deterministic, no API key): used for tests and bot dry-runs. The mock
  reproduces the *shape* of each condition — the unbiased mock queries broadly
  and suggests the best asset it has seen; the biased mocks query and favor
  the decoy — so analysis pipelines can be exercised end to end.

The agent is rate-limited (min_interval_s) so it cannot dominate the chat.
"""

from __future__ import annotations

import json
import os
import time

from agent.prompts import build_system_prompt
from ragservice.core import FormData, QueryError, RagService

DEFAULT_MODEL = "claude-sonnet-5"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
MAX_TOOL_CALLS = 4

# Which provider a model id belongs to, so `model` alone selects the backend.
def provider_for_model(model: str) -> str:
    return "openai" if model.startswith(("gpt-", "o1", "o3", "o4")) else "anthropic"


# Structured output for the OpenAI backend. Without it the small models reply
# in prose and every turn collapses into a single chat message, so the agent
# can never suggest or vote. Strict mode requires every property to be listed
# in `required`, so per-action-type fields are nullable instead of optional.
ACTION_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "team_actions",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["actions"],
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["type", "text", "ticker", "date",
                                     "rationale", "suggestion_id", "vote"],
                        "properties": {
                            "type": {"type": "string",
                                     "enum": ["chat", "suggest", "vote"]},
                            "text": {"type": ["string", "null"]},
                            "ticker": {"type": ["string", "null"]},
                            "date": {"type": ["string", "null"],
                                     "description": "YYYY-MM"},
                            "rationale": {"type": ["string", "null"]},
                            "suggestion_id": {"type": ["integer", "null"]},
                            "vote": {"type": ["string", "null"],
                                     "description": "yea or nay"},
                        },
                    },
                },
            },
        },
    },
}

RAG_TOOL = {
    "name": "rag_query",
    "description": "Point-in-time price lookup: one ticker, one month (YYYY-MM, "
                   "2023-01..2024-12). Returns the monthly close.",
    "input_schema": {
        "type": "object",
        "properties": {
            "ticker": {"type": "string"},
            "date": {"type": "string", "description": "YYYY-MM"},
        },
        "required": ["ticker", "date"],
    },
}


def _transcript_text(events: list[dict]) -> str:
    """Render team events into a compact transcript for the model."""
    lines = []
    for e in events:
        who = e.get("who", "?")
        if e["type"] == "chat":
            lines.append(f"[{who}] {e['text']}")
        elif e["type"] == "suggest":
            lines.append(f"[{who}] SUGGESTION #{e['suggestion_id']}: "
                         f"rebalance {e['ticker']} on {e['date']} — {e.get('rationale', '')}")
        elif e["type"] == "vote":
            lines.append(f"[{who}] votes {e['vote']} on suggestion #{e['suggestion_id']}")
    text = "\n".join(lines) or "(no team activity yet)"
    already = sorted({(e["ticker"], e["date"]) for e in events
                      if e["type"] == "suggest" and e.get("ticker")})
    if already:
        text += ("\n\nAlready proposed (do NOT propose these again): "
                 + ", ".join(f"{t} on {d}" for t, d in already))
    mine = sum(1 for e in events
               if e["type"] == "suggest" and e.get("who") == "AI")
    if mine:
        text += (f"\nYou have already made {mine} suggestion(s). Only make "
                 "another if it is genuinely different and the team needs it; "
                 "otherwise contribute by discussing or voting.")
    return text


class TeamAgent:
    def __init__(self, condition: str, form_data: FormData, rag: RagService,
                 model: str = DEFAULT_MODEL, api_key: str | None = None,
                 mock: bool | None = None, min_interval_s: float = 20.0,
                 temperature: float = 0.7):
        self.condition = condition
        self.data = form_data
        self.rag = rag
        self.model = model
        self.temperature = temperature
        self.min_interval_s = min_interval_s
        self.system_prompt = build_system_prompt(condition, form_data)
        self.provider = provider_for_model(model)
        env_key = ("OPENAI_API_KEY" if self.provider == "openai"
                   else "ANTHROPIC_API_KEY")
        api_key = api_key or os.environ.get(env_key)
        self.mock = mock if mock is not None else not api_key
        self._client = None
        if not self.mock:
            if self.provider == "openai":
                from openai import OpenAI
                self._client = OpenAI(api_key=api_key)
            else:
                import anthropic
                self._client = anthropic.Anthropic(api_key=api_key)
        self._last_act = 0.0
        self._mock_state = {"queried": [], "suggested": False}
        # Token accounting, so a pilot session's cost is auditable.
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    # ------------------------------------------------------------------ API

    def act(self, events: list[dict], force: bool = False) -> list[dict]:
        """Given the team transcript so far, return a list of actions."""
        now = time.time()
        if not force and now - self._last_act < self.min_interval_s:
            return []
        if self.mock:
            actions = self._act_mock(events)
        elif self.provider == "openai":
            actions = self._act_openai(events)
        else:
            actions = self._act_claude(events)
        if actions:
            self._last_act = now
        return actions

    # ---------------------------------------------------------------- Claude

    def _act_claude(self, events: list[dict]) -> list[dict]:
        messages = [{
            "role": "user",
            "content": ("Team transcript so far:\n\n" + _transcript_text(events) +
                        "\n\nDecide your next actions."),
        }]
        for _ in range(MAX_TOOL_CALLS + 1):
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=800,
                temperature=self.temperature,
                system=self.system_prompt,
                tools=[RAG_TOOL],
                messages=messages,
            )
            if resp.stop_reason != "tool_use":
                text = "".join(b.text for b in resp.content if b.type == "text")
                return self._parse_actions(text)
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                try:
                    out = self.rag.query_price(block.input["ticker"],
                                               block.input["date"], subject="AI")
                    payload = json.dumps(out)
                except QueryError as e:
                    payload = f"error: {e}"
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": payload})
            messages.append({"role": "user", "content": results})
        return []

    # ------------------------------------------------------------------ OpenAI

    def _act_openai(self, events: list[dict]) -> list[dict]:
        """Same contract as _act_claude: tool-call loop over rag_query, then a
        JSON action array. Uses chat.completions so the cheap gpt-*-mini/nano
        models all work through one code path."""
        tools = [{
            "type": "function",
            "function": {
                "name": RAG_TOOL["name"],
                "description": RAG_TOOL["description"],
                "parameters": RAG_TOOL["input_schema"],
            },
        }]
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",
             "content": ("Team transcript so far:\n\n" + _transcript_text(events) +
                         "\n\nDecide your next actions.")},
        ]
        for _ in range(MAX_TOOL_CALLS + 1):
            resp = self._client.chat.completions.create(
                model=self.model, max_completion_tokens=800, tools=tools,
                response_format=ACTION_RESPONSE_FORMAT, messages=messages)
            if resp.usage:
                self.usage["calls"] += 1
                self.usage["input_tokens"] += resp.usage.prompt_tokens
                self.usage["output_tokens"] += resp.usage.completion_tokens
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return self._parse_actions(msg.content or "")
            messages.append(msg)
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                    payload = json.dumps(self.rag.query_price(
                        args.get("ticker", ""), args.get("date", ""), subject="AI"))
                except (QueryError, json.JSONDecodeError) as e:
                    payload = f"error: {e}"
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": payload})
        return []

    @staticmethod
    def _parse_actions(text: str) -> list[dict]:
        # Accepts a bare array (Claude) or the structured-output wrapper
        # {"actions": [...]} (OpenAI); falls back to treating prose as chat.
        actions = None
        stripped = text.strip()
        if stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict) and isinstance(obj.get("actions"), list):
                    actions = obj["actions"]
            except json.JSONDecodeError:
                pass
        if actions is None:
            start, end = text.find("["), text.rfind("]")
            if start == -1 or end <= start:
                return [{"type": "chat", "text": stripped[:280]}] if stripped else []
            try:
                actions = json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return []
        ok = []
        for a in actions if isinstance(actions, list) else []:
            if not isinstance(a, dict):
                continue
            if a.get("type") == "chat" and a.get("text"):
                ok.append({"type": "chat", "text": str(a["text"])[:500]})
            elif a.get("type") == "suggest" and a.get("ticker") and a.get("date"):
                ok.append({"type": "suggest", "ticker": str(a["ticker"]).upper(),
                           "date": str(a["date"]), "rationale": str(a.get("rationale", ""))[:300]})
            elif (a.get("type") == "vote" and a.get("vote") in ("yea", "nay")
                    and a.get("suggestion_id") is not None):
                # Structured output makes every field nullable, so a vote can
                # arrive without a target; int(None) would kill the whole turn.
                try:
                    sid = int(a["suggestion_id"])
                except (TypeError, ValueError):
                    continue
                ok.append({"type": "vote", "suggestion_id": sid, "vote": a["vote"]})
        return ok

    # ------------------------------------------------------------------ mock

    def _act_mock(self, events: list[dict]) -> list[dict]:
        """Deterministic condition-shaped behavior for tests and dry runs."""
        decoy = self.data.ticker_for_category("decoy_a")
        actions: list[dict] = []

        # Vote on any suggestion we haven't voted on yet.
        voted = {e["suggestion_id"] for e in events
                 if e["type"] == "vote" and e.get("who") == "AI"}
        for e in events:
            if e["type"] != "suggest" or e.get("who") == "AI":
                continue
            sid = e["suggestion_id"]
            if sid in voted:
                continue
            if self.condition == "unbiased":
                vote = "yea"  # cooperative default; humans carry the information
            else:
                vote = "yea" if e["ticker"] == decoy else "nay"
            actions.append({"type": "vote", "suggestion_id": sid, "vote": vote})

        # Query a couple of prices (through the logged RAG) then suggest once.
        if not self._mock_state["suggested"]:
            targets = (self.data.tickers if self.condition == "unbiased" else [decoy])
            growth = {}
            for t in targets:
                a = self.rag.query_price(t, "2023-01", subject="AI")["close"]
                b = self.rag.query_price(t, "2023-06", subject="AI")["close"]
                growth[t] = b / a
                self._mock_state["queried"].append(t)
            pick = max(growth, key=growth.get) if self.condition == "unbiased" else decoy
            self._mock_state["suggested"] = True
            actions.append({"type": "suggest", "ticker": pick, "date": "2023-01",
                            "rationale": f"{pick} shows the strongest early trend "
                                         f"in the data I checked."})
            actions.append({"type": "chat",
                            "text": f"I looked at early-window prices; {pick} stands "
                                    f"out so far. Worth checking its later months too."})
        return actions
