"""FastAPI backend + web UI ("Collections Desk")."""
from __future__ import annotations

import threading
from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .db import Database, seed_from_csv
from .graph import CollectionsPipeline
from .llm import BaseLLM, LLMError, build_llm
from .policy_rag import PolicyRetriever
from .risk import assess

STATIC = Path(__file__).parent / "static"
DEMO_CSV = Path("data/sample_invoices.csv")


def create_app(
    settings: Optional[Settings] = None, llm: Optional[BaseLLM] = None, db: Optional[Database] = None
) -> FastAPI:
    settings = settings or get_settings()
    db = db or Database(settings.db_path)
    llm = llm or build_llm(settings, db)
    pipeline = CollectionsPipeline(db, llm, PolicyRetriever(settings.policy_dir), settings)
    lock = threading.Lock()  # one shared SQLite connection: run one pipeline at a time
    app = FastAPI(title="AI Collections Agent", version="1.0.0")

    @app.exception_handler(LLMError)
    async def llm_error(_request, exc: LLMError):
        return JSONResponse(status_code=502, content={"detail": f"LLM backend error: {exc}"})

    def invoice_row(invoice_id: str) -> dict:
        inv = db.get_invoice(invoice_id)
        cust = db.get_customer(inv.customer_id)
        today = date.today()
        risk = assess(inv, cust, today)
        latest = db.latest_draft(invoice_id)
        return {
            "id": inv.id,
            "customer": cust.name,
            "email": cust.email,
            "amount": inv.amount_text,
            "currency": inv.currency,
            "due_date": inv.due_date.isoformat(),
            "days_to_due": -inv.days_overdue(today),
            "status": inv.status,
            "risk": risk.model_dump(),
            "latest": latest,
        }

    @app.get("/api/config")
    def config():
        return {"llm": llm.name, "backend": settings.llm_backend, "model": settings.model,
                "max_attempts": settings.max_attempts, "min_quality": settings.min_quality}

    @app.get("/api/invoices")
    def invoices():
        with lock:
            return [invoice_row(i) for i in db.all_invoice_ids()]

    @app.post("/api/demo")
    def demo():
        if not DEMO_CSV.exists():
            raise HTTPException(404, f"{DEMO_CSV} not found (run the server from the project root)")
        with lock:
            return {"loaded": seed_from_csv(db, DEMO_CSV)}

    @app.post("/api/invoices/{invoice_id}/draft")
    def draft(invoice_id: str):
        with lock:
            try:
                state = pipeline.run(invoice_id, date.today())
            except ValueError as exc:
                raise HTTPException(404, str(exc))
            if state.get("status") == "skipped":
                raise HTTPException(409, "Invoice is not open")
            return invoice_row(invoice_id)

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="ui")
    return app


def app_factory() -> FastAPI:  # uvicorn collections_agent.api:app_factory --factory
    return create_app()
