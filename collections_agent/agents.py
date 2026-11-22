"""Prompt construction for the drafting agent."""
from __future__ import annotations

import json

from .models import Invoice, RiskAssessment

DRAFT_SYSTEM = (
    "You write accounts-receivable collections messages for a finance team. Be accurate, courteous "
    "and compliant. Use ONLY the facts provided: never invent amounts, dates or payment links. "
    "Never threaten, shame or mention unlawful consequences. Write dates in YYYY-MM-DD format and "
    "copy the amount exactly as given. Follow the policy excerpts.\n"
    'Respond with JSON only: {"email_subject": str, "email_body": str, '
    '"sms": str (max 160 characters), "call_prep": [3 to 5 short talking points]}.'
)


def facts_for(invoice: Invoice, customer_name: str, risk: RiskAssessment) -> dict:
    """Facts handed to the drafter, pre-formatted so the model never does arithmetic."""
    return {
        "customer_name": customer_name,
        "invoice_id": invoice.id,
        "amount": invoice.amount_text,
        "currency": invoice.currency,
        "due_date": invoice.due_date.isoformat(),
        "days_overdue": risk.days_overdue,
        "stage": risk.stage,
        "tone": risk.tone,
        "risk_tier": risk.tier,
    }


def build_draft_prompt(facts: dict, policy: list[str], feedback: list[str]) -> str:
    parts = [
        f"<facts>{json.dumps(facts)}</facts>",
        "<policy>\n" + "\n\n".join(policy) + "\n</policy>" if policy else "<policy></policy>",
    ]
    if feedback:
        parts.append(
            "Your previous draft was rejected by QA. Fix every issue below:\n- "
            + "\n- ".join(feedback)
        )
    parts.append(f"Write the {facts['tone']} {facts['stage']} outreach now.")
    return "\n\n".join(parts)
