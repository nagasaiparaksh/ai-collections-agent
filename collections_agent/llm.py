"""LLM access layer: local Ollama, an offline mock, and a SQLite-backed draft cache."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import requests

from .config import Settings
from .db import Database


class LLMError(RuntimeError):
    pass


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating code fences or leading chatter."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise LLMError(f"model did not return JSON: {text[:120]!r}")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise LLMError(f"invalid JSON from model: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("model JSON must be an object")
    return data


class BaseLLM:
    name = "base"

    def chat_json(self, task: str, system: str, user: str, temperature: float = 0.2) -> dict:
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    """Talks to a locally hosted Ollama server, so customer financial data never leaves the machine."""

    def __init__(self, host: str, model: str, timeout: int = 180):
        self.host, self.model, self.timeout = host, model, timeout
        self.name = f"ollama:{model}"

    def chat_json(self, task: str, system: str, user: str, temperature: float = 0.2) -> dict:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            resp = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return parse_json(resp.json()["message"]["content"])
        except requests.RequestException as exc:
            raise LLMError(
                f"Ollama request failed ({exc}). Is `ollama serve` running and "
                f"`ollama pull {self.model}` done?"
            ) from exc


class MockLLM(BaseLLM):
    """Deterministic stand-in so the whole pipeline runs (and is tested) without a model."""

    name = "mock"

    def chat_json(self, task: str, system: str, user: str, temperature: float = 0.2) -> dict:
        if task == "review":
            return {"score": 0.92, "issues": []}
        facts = json.loads(re.search(r"<facts>(.*?)</facts>", user, re.S).group(1))
        return _template_draft(facts)


def _template_draft(f: dict) -> dict:
    inv, amt, cur, due = f["invoice_id"], f["amount"], f["currency"], f["due_date"]
    name = f["customer_name"]
    if f["stage"] == "upcoming":
        subject = f"Friendly reminder: invoice {inv} is due on {due}"
        body = (
            f"Hello {name} team,\n\nThis is a friendly reminder that invoice {inv} for {cur} {amt} "
            f"is due on {due}. If payment is already on its way, thank you!\n\nIf you need a copy of "
            "the invoice or have any questions, just reply to this email.\n\nKind regards,\n"
            "Accounts Receivable"
        )
        sms = f"Reminder: invoice {inv} ({cur} {amt}) is due {due}. Questions? Reply here. Thank you!"
    elif f["tone"] == "friendly":
        subject = f"Invoice {inv} is past due"
        body = (
            f"Hello {name} team,\n\nOur records show invoice {inv} for {cur} {amt}, due on {due}, "
            f"is {f['days_overdue']} day(s) overdue. It may simply have been missed, so we wanted to "
            "check in.\n\nCould you let us know when we can expect payment? We are happy to resend "
            "the invoice.\n\nKind regards,\nAccounts Receivable"
        )
        sms = f"Invoice {inv} ({cur} {amt}) was due {due}. Please pay or reply with any questions."
    elif f["tone"] == "firm":
        subject = f"Action needed: invoice {inv} is {f['days_overdue']} days overdue"
        body = (
            f"Hello {name} team,\n\nInvoice {inv} for {cur} {amt} was due on {due} and is now "
            f"{f['days_overdue']} days overdue. We have not yet received payment or a response.\n\n"
            "Please arrange payment within 7 days, or contact us to agree a payment plan if that "
            "would help.\n\nKind regards,\nAccounts Receivable"
        )
        sms = f"Invoice {inv} ({cur} {amt}) is {f['days_overdue']} days overdue. Please pay or call us to arrange a plan."
    else:
        subject = f"Urgent: invoice {inv} is seriously overdue"
        body = (
            f"Hello {name} team,\n\nInvoice {inv} for {cur} {amt} was due on {due} and is "
            f"{f['days_overdue']} days overdue despite earlier reminders. We would like to resolve "
            "this directly before it needs to be escalated to our collections team.\n\n"
            "Please pay in full or call us within 5 business days so we can agree a plan together.\n\n"
            "Kind regards,\nAccounts Receivable"
        )
        sms = f"Urgent: invoice {inv} ({cur} {amt}) is {f['days_overdue']} days overdue. Please call us within 5 days."
    call_prep = [
        f"Confirm the contact and reference invoice {inv} ({cur} {amt}, due {due}).",
        "Ask if the invoice was received and whether there is a dispute or a blocker.",
        "Agree a concrete payment date, or offer an instalment plan within policy.",
        "Log the outcome and any promised date in the collections system.",
    ]
    return {"email_subject": subject, "email_body": body, "sms": sms[:160], "call_prep": call_prep}


class CachedLLM(BaseLLM):
    """Wraps any LLM with a SQLite cache so identical prompts are never generated twice."""

    def __init__(self, inner: BaseLLM, db: Database):
        self.inner, self.db = inner, db
        self.name = f"cached({inner.name})"
        self.hits = 0
        self.misses = 0

    def chat_json(self, task: str, system: str, user: str, temperature: float = 0.2) -> dict:
        key = hashlib.sha256(
            json.dumps([self.inner.name, task, system, user, temperature]).encode()
        ).hexdigest()
        cached = self.db.cache_get(key)
        if cached is not None:
            self.hits += 1
            return json.loads(cached)
        result = self.inner.chat_json(task, system, user, temperature)
        self.db.cache_put(key, json.dumps(result))
        self.misses += 1
        return result


def build_llm(settings: Settings, db: Database) -> CachedLLM:
    if settings.llm_backend == "mock":
        inner: BaseLLM = MockLLM()
    elif settings.llm_backend == "ollama":
        inner = OllamaLLM(settings.ollama_host, settings.model)
    else:
        raise ValueError(f"Unknown LLM_BACKEND {settings.llm_backend!r} (use 'ollama' or 'mock')")
    return CachedLLM(inner, db)
