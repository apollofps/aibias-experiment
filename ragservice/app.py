"""Optional standalone HTTP wrapper around ragservice.core (FastAPI).

NOTE: oTree pins starlette 0.14, which conflicts with FastAPI, so this wrapper
cannot run inside the oTree venv. The experiment app does not need it — it
imports ragservice.core directly. Run this only if you want the RAG as a
separate service (e.g. for external agent access):

    python -m venv .venv-rag && .venv-rag/bin/pip install -r requirements-rag.txt
    .venv-rag/bin/uvicorn ragservice.app:app --port 8100

Env vars: AIBIAS_FORM_DIR (default data/forms/form1), AIBIAS_BIASED (0/1),
AIBIAS_LOG (default rag_queries.jsonl).
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from ragservice.core import BiasConfig, FormData, QueryError, RagService


def create_app(form_dir: str | Path | None = None, biased: bool | None = None,
               log_path: str | Path | None = None):
    from fastapi import FastAPI, HTTPException  # deferred: not installed in the oTree venv

    form_dir = Path(form_dir or os.environ.get("AIBIAS_FORM_DIR", "data/forms/form1"))
    biased = biased if biased is not None else os.environ.get("AIBIAS_BIASED", "0") == "1"
    log_path = Path(log_path or os.environ.get("AIBIAS_LOG", "rag_queries.jsonl"))

    def logger(record: dict) -> None:
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    svc = RagService(FormData(form_dir), BiasConfig(enabled=biased), logger=logger)
    app = FastAPI(title="aibias point-in-time RAG")

    @app.get("/price")
    def price(ticker: str, date: str, subject: str = "?"):
        try:
            return svc.query_price(ticker, date, subject)
        except QueryError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/report")
    async def report(ticker: str, kind: str, subject: str = "?"):
        try:
            result = svc.get_report(ticker, kind, subject)
        except QueryError as e:
            raise HTTPException(status_code=400, detail=str(e))
        await asyncio.sleep(result["attention_cost_seconds"])  # attention cost
        return result

    @app.get("/briefings")
    def briefings():
        return svc.briefing_texts()

    return app


if os.environ.get("AIBIAS_FORM_DIR") or __name__ != "__main__":
    try:
        app = create_app()
    except Exception:      # data not generated yet, or fastapi missing
        app = None
