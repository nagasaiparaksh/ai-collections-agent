"""Quality gate: deterministic compliance rules + an LLM reviewer.

Only drafts that pass BOTH layers reach the collections team. The rules catch the failures an
LLM judge tends to miss (wrong amounts, missing invoice details, threatening language), and the
reviewer scores tone and clarity.
"""
from __future__ import annotations

import re

from .llm import BaseLLM, LLMError
from .models import Draft, Invoice, QualityReport, RiskAssessment

THREATS = re.compile(r"\b(lawsuit|sue|sued|suing|arrest|jail|police|blacklist|garnish\w*)\b", re.I)
ESCALATION = re.compile(r"legal action|credit bureau|collections agency", re.I)
PLACEHOLDER = re.compile(r"\[[A-Za-z _]+\]|\{\{.*?\}\}|<[A-Z_ ]+>")
MONEY = re.compile(r"\d{1,3}(?:,\d{3})*\.\d{2}|\d+\.\d{2}")

REVIEW_SYSTEM = (
    "You are a strict QA reviewer for accounts-receivable collections messages. Judge tone "
    "(professional, respectful, matches the requested tone), clarity, and whether a clear next "
    'step is given. Respond with JSON only: {"score": <0.0-1.0>, "issues": [<short strings>]}.'
)


def rule_checks(draft: Draft, invoice: Invoice, risk: RiskAssessment) -> list[str]:
    issues: list[str] = []
    text = f"{draft.email_subject}\n{draft.email_body}\n{draft.sms}"
    email = f"{draft.email_subject}\n{draft.email_body}"

    if invoice.id not in email:
        issues.append(f"Email must reference invoice number {invoice.id}.")
    if invoice.amount_text not in draft.email_body:
        issues.append(f"Email must state the exact amount {invoice.amount_text}.")
    if invoice.due_date.isoformat() not in draft.email_body:
        issues.append(f"Email must state the due date {invoice.due_date.isoformat()} (YYYY-MM-DD).")
    wrong = {m.replace(",", "") for m in MONEY.findall(text)} - {f"{invoice.amount:.2f}"}
    if wrong:
        issues.append(f"Message contains amounts that do not match the invoice: {sorted(wrong)}.")
    if invoice.id not in draft.sms and invoice.amount_text not in draft.sms:
        issues.append("SMS must reference the invoice number or amount.")
    if len(draft.sms) > 160:
        issues.append(f"SMS is {len(draft.sms)} characters; the limit is 160.")
    if len(draft.call_prep) < 3:
        issues.append("Call prep needs at least 3 talking points.")
    if THREATS.search(text):
        issues.append("Remove threatening or intimidating language.")
    if ESCALATION.search(text) and not (risk.tier == "high" and risk.days_overdue >= 30):
        issues.append("Do not mention legal action or escalation for this risk level.")
    if PLACEHOLDER.search(text):
        issues.append("Remove unfilled placeholders such as [Name] or {{amount}}.")
    return issues


def check_quality(
    draft: Draft | None,
    invoice: Invoice,
    risk: RiskAssessment,
    llm: BaseLLM,
    min_quality: float,
) -> QualityReport:
    if draft is None:
        return QualityReport(passed=False, score=0.0, issues=["No valid draft was produced."])

    issues = rule_checks(draft, invoice, risk)
    try:
        review = llm.chat_json(
            "review",
            REVIEW_SYSTEM,
            f"Requested tone: {risk.tone}. Stage: {risk.stage}.\n"
            f"<draft>{draft.model_dump_json()}</draft>",
            temperature=0.0,
        )
        score = max(0.0, min(1.0, float(review.get("score", 0))))
        issues.extend(str(i) for i in review.get("issues", []) if i)
    except (LLMError, ValueError, TypeError) as exc:
        score = 0.0
        issues.append(f"Reviewer unavailable, failing closed: {exc}")

    passed = not issues and score >= min_quality
    if not passed and score < min_quality and not issues:
        issues.append(f"Reviewer score {score:.2f} is below the {min_quality:.2f} threshold.")
    return QualityReport(passed=passed, score=round(score, 2), issues=issues)
