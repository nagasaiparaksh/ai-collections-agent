"""LangGraph workflow:

    load_context -> assess_risk -> retrieve_policy -> draft -> quality_check
                                                        ^           |
                                                        +-- fail ---+   (up to MAX_ATTEMPTS)
                                       pass -> approve        exhausted -> escalate
"""
from __future__ import annotations

from datetime import date
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from .agents import DRAFT_SYSTEM, build_draft_prompt, facts_for
from .config import Settings
from .db import Database
from .llm import BaseLLM, LLMError
from .models import Customer, Draft, Invoice, QualityReport, RiskAssessment
from .policy_rag import PolicyRetriever
from .quality import check_quality
from .risk import assess


class State(TypedDict, total=False):
    invoice_id: str
    as_of: date
    invoice: Invoice
    customer: Customer
    risk: RiskAssessment
    policy: list[str]
    draft: Optional[Draft]
    quality: QualityReport
    attempts: int
    feedback: list[str]
    status: str  # approved | escalated | skipped


class CollectionsPipeline:
    def __init__(self, db: Database, llm: BaseLLM, retriever: PolicyRetriever, settings: Settings):
        self.db, self.llm, self.retriever, self.settings = db, llm, retriever, settings
        self.graph = self._build()

    # ---- nodes ----------------------------------------------------------------
    def load_context(self, state: State) -> State:
        invoice = self.db.get_invoice(state["invoice_id"])
        if invoice is None:
            raise ValueError(f"Unknown invoice {state['invoice_id']!r}")
        customer = self.db.get_customer(invoice.customer_id)
        status = "skipped" if invoice.status != "open" else ""
        return {"invoice": invoice, "customer": customer, "status": status, "attempts": 0, "feedback": []}

    def assess_risk(self, state: State) -> State:
        return {"risk": assess(state["invoice"], state["customer"], state["as_of"])}

    def retrieve_policy(self, state: State) -> State:
        risk = state["risk"]
        query = f"{risk.stage} {risk.tone} {risk.tier} tone email sms call rules prohibited language"
        chunks = self.retriever.search(query, k=3)
        return {"policy": [f"## {c.heading}\n{c.text}" for c in chunks]}

    def draft(self, state: State) -> State:
        attempts = state.get("attempts", 0) + 1
        facts = facts_for(state["invoice"], state["customer"].name, state["risk"])
        prompt = build_draft_prompt(facts, state.get("policy", []), state.get("feedback", []))
        try:
            raw = self.llm.chat_json("draft", DRAFT_SYSTEM, prompt, temperature=0.3)
            return {"draft": Draft.model_validate(raw), "attempts": attempts}
        except (LLMError, ValidationError) as exc:
            return {
                "draft": None,
                "attempts": attempts,
                "feedback": [f"Previous output was not valid: {str(exc)[:200]}"],
            }

    def quality_check(self, state: State) -> State:
        report = check_quality(
            state.get("draft"), state["invoice"], state["risk"], self.llm, self.settings.min_quality
        )
        update: State = {"quality": report}
        if not report.passed:
            update["feedback"] = report.issues
        return update

    def approve(self, state: State) -> State:
        self.db.save_draft(
            state["invoice_id"], "approved", state["attempts"], state["risk"],
            state["draft"], state["quality"],
        )
        return {"status": "approved"}

    def escalate(self, state: State) -> State:
        self.db.save_draft(
            state["invoice_id"], "needs_human_review", state["attempts"], state["risk"],
            state.get("draft"), state["quality"],
        )
        return {"status": "escalated"}

    # ---- routing ----------------------------------------------------------------
    @staticmethod
    def _after_load(state: State) -> str:
        return "skip" if state.get("status") == "skipped" else "go"

    def _after_quality(self, state: State) -> str:
        if state["quality"].passed:
            return "approve"
        return "redraft" if state["attempts"] < self.settings.max_attempts else "escalate"

    # ---- wiring -------------------------------------------------------------------
    def _build(self):
        g = StateGraph(State)
        g.add_node("load_context", self.load_context)
        g.add_node("assess_risk", self.assess_risk)
        g.add_node("retrieve_policy", self.retrieve_policy)
        g.add_node("draft", self.draft)
        g.add_node("quality_check", self.quality_check)
        g.add_node("approve", self.approve)
        g.add_node("escalate", self.escalate)

        g.add_edge(START, "load_context")
        g.add_conditional_edges("load_context", self._after_load, {"skip": END, "go": "assess_risk"})
        g.add_edge("assess_risk", "retrieve_policy")
        g.add_edge("retrieve_policy", "draft")
        g.add_edge("draft", "quality_check")
        g.add_conditional_edges(
            "quality_check",
            self._after_quality,
            {"approve": "approve", "redraft": "draft", "escalate": "escalate"},
        )
        g.add_edge("approve", END)
        g.add_edge("escalate", END)
        return g.compile()

    def run(self, invoice_id: str, as_of: Optional[date] = None) -> State:
        return self.graph.invoke({"invoice_id": invoice_id, "as_of": as_of or date.today()})
