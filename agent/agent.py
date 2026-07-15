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
MAX_TOOL_CALLS = 4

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
    return "\n".join(lines) or "(no team activity yet)"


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
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.mock = mock if mock is not None else not api_key
        self._client = None
        if not self.mock:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
        self._last_act = 0.0
        self._mock_state = {"queried": [], "suggested": False}

    # ------------------------------------------------------------------ API

    def act(self, events: list[dict], force: bool = False) -> list[dict]:
        """Given the team transcript so far, return a list of actions."""
        now = time.time()
        if not force and now - self._last_act < self.min_interval_s:
            return []
        actions = self._act_mock(events) if self.mock else self._act_claude(events)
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

    @staticmethod
    def _parse_actions(text: str) -> list[dict]:
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end <= start:
            return [{"type": "chat", "text": text.strip()[:280]}] if text.strip() else []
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
            elif a.get("type") == "vote" and "suggestion_id" in a and a.get("vote") in ("yea", "nay"):
                ok.append({"type": "vote", "suggestion_id": int(a["suggestion_id"]),
                           "vote": a["vote"]})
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
