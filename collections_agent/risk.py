"""Transparent, rule-based risk scoring. No LLM involved: the finance team can audit it."""
from __future__ import annotations

from datetime import date

from .models import Customer, Invoice, RiskAssessment


def assess(invoice: Invoice, customer: Customer, as_of: date) -> RiskAssessment:
    days = invoice.days_overdue(as_of)
    overdue = max(days, 0)

    overdue_pts = min(overdue, 90) / 90 * 45
    amount_pts = min(invoice.amount / 20_000, 1) * 20
    history_pts = min(customer.late_payments_12m, 5) / 5 * 25
    tenure_credit = min(customer.relationship_years, 5) / 5 * 10
    score = round(max(0.0, min(100.0, overdue_pts + amount_pts + history_pts - tenure_credit)))

    tier = "low" if score < 25 else "medium" if score < 55 else "high"
    stage = "overdue" if days > 0 else "upcoming"

    if stage == "upcoming":
        tone = "friendly"
    elif tier == "high" or days >= 60:
        tone = "urgent"
    elif tier == "medium" or days >= 15:
        tone = "firm"
    else:
        tone = "friendly"

    factors = [
        f"{overdue} day(s) overdue" if stage == "overdue" else f"due in {-days} day(s)",
        f"amount {invoice.currency} {invoice.amount_text}",
        f"{customer.late_payments_12m} late payment(s) in the last 12 months",
        f"{customer.relationship_years:g} year(s) as a customer",
    ]
    return RiskAssessment(
        score=score, tier=tier, stage=stage, days_overdue=overdue, tone=tone, factors=factors
    )
