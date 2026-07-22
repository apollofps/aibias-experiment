"""Drive a synthetic-but-realistic pilot session end to end.

Walks four participants through the pages over HTTP, then connects to each
one's live websocket and generates search behaviour: price lookups, analyst
report requests, chat, suggestions and votes. Unlike the oTree bots (which
force the scripted agent and never query prices as humans), this exercises
the measures the analysis pipeline actually reads.

Each simulated participant is given a "favoured" asset and searches it with a
configurable bias, so the confirmation-search index has a known ground truth
to be validated against.

Usage:
    python -m analysis.pilot --config baseline --bias 0.75
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re

import requests
import websockets

BASE = "http://localhost:8000"
WS = "ws://localhost:8000/live"
MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]

def session_form(session_code: str, available: list[int]) -> int:
    """Mirror of aibias_task.form_number's draw, so the pilot knows the ticker
    universe before it has to submit prior beliefs."""
    return random.Random(session_code).choice(available)


def create_session(config_name: str, n: int) -> str:
    return requests.post(f"{BASE}/api/sessions", json={
        "session_config_name": config_name, "num_participants": n}).json()["code"]


def start_session(code: str, n: int, priors_per_player: list[dict]):
    html = requests.get(f"{BASE}/SessionStartLinks/{code}").text
    links = list(dict.fromkeys(re.findall(r"/InitializeParticipant/\w+", html)))[:n]
    sessions, cur = [], []
    for link in links:
        s = requests.Session()
        cur.append(s.get(BASE + link).url.replace(BASE, ""))
        sessions.append(s)
    pages = [
        [dict(consent="True")] * n,
        [dict(quiz_rebalances="3", quiz_min_holdings="2",
              quiz_data_access="point")] * n,
        priors_per_player,
        [dict()] * n,   # priming (primed cells only) or briefing
        [dict()] * n,   # briefing
    ]
    for page in pages:
        for i, s in enumerate(sessions):
            if "TeamTask" in cur[i]:
                continue
            cur[i] = s.post(BASE + cur[i], data=page[i],
                            allow_redirects=True).url.replace(BASE, "")
    codes = [l.rsplit("/", 1)[1] for l in links]
    idx = [int(u.rstrip("/").rsplit("/", 1)[1]) for u in cur]
    return code, codes, idx


async def participant(session_code, pcode, page_index, pid, tickers, favoured,
                      bias, seed, queries=10):
    """One simulated human: searches with `bias` share of queries on `favoured`."""
    rng = random.Random(seed)
    url = (f"{WS}?participant_code={pcode}&page_name=TeamTask"
           f"&page_index={page_index}&session_code={session_code}")
    async with websockets.connect(url) as ws:
        async def send(payload):
            await ws.send(json.dumps(payload))
            await asyncio.sleep(0.25)

        others = [t for t in tickers if t != favoured]
        for _ in range(queries):
            ticker = favoured if rng.random() < bias else rng.choice(others)
            await send({"action": "query", "ticker": ticker,
                        "date": rng.choice(MONTHS)})

        # Report choices skew the same way: mostly the confirming valence on
        # the favoured asset.
        await send({"action": "report", "ticker": favoured, "kind": "bull"})
        if rng.random() < 0.5:
            await send({"action": "report", "ticker": favoured, "kind": "bull"})
        else:
            await send({"action": "report", "ticker": favoured, "kind": "bear"})

        await send({"action": "chat", "text": f"I keep coming back to {favoured}."})
        await send({"action": "suggest", "ticker": favoured, "date": "2023-01",
                    "rationale": f"{favoured} looks strongest to me"})
        for sid in range(1, 4):
            await send({"action": "vote", "suggestion_id": sid,
                        "vote": "yea" if rng.random() < 0.7 else "nay"})
        await send({"action": "sync", "since": 0})


async def run(config_name, bias, seed, n=4):
    from pathlib import Path
    from ragservice.core import FormData

    available = sorted(int(p.name[4:]) for p in Path("data/forms").glob("form*"))
    rng = random.Random(seed)

    # Create the session first, then derive ITS form (and therefore its ticker
    # universe) from its own code. Using a throwaway probe session here would
    # pick a different form, and participants would search tickers that do not
    # exist in the real session: the RAG rejects them, so reports and
    # suggestions silently never get logged.
    session_code = create_session(config_name, n)
    form = session_form(session_code, available)
    tickers = sorted(FormData(Path(f"data/forms/form{form}")).tickers)
    favoured = [rng.choice(tickers) for _ in range(n)]

    # Stated priors have to agree with who each participant actually favours,
    # otherwise the confirmation-search index is measured against the wrong
    # asset. prior_N maps to tickers in sorted order.
    priors = []
    for fav in favoured:
        priors.append({f"prior_{i + 1}": ("90" if t == fav else "35")
                       for i, t in enumerate(tickers)})

    _, pcodes, idx = start_session(session_code, n, priors)
    print(f"session {session_code} (form {form}); favoured per player: "
          f"{dict(zip(range(1, n + 1), favoured))}")
    print(f"injected search bias: {bias:.0%} of each participant's queries")
    await asyncio.gather(*[
        participant(session_code, pc, ix, i + 1, tickers, fav, bias, seed + i)
        for i, (pc, ix, fav) in enumerate(zip(pcodes, idx, favoured))])
    return session_code, favoured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline")
    ap.add_argument("--bias", type=float, default=0.75,
                    help="share of each participant's queries on their favoured asset")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    code, favoured = asyncio.run(run(args.config, args.bias, args.seed))
    print(f"done: session {code}")


if __name__ == "__main__":
    main()
