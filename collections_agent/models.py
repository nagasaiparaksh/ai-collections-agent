"""Pydantic data contracts shared by every stage of the workflow."""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Customer(BaseModel):
    id: int
    name: str
    email: str
    phone: str = ""
    late_payments_12m: int = Field(default=0, ge=0)
    relationship_years: float = Field(default=0, ge=0)


class Invoice(BaseModel):
    id: str
    customer_id: int
    amount: float = Field(gt=0)
    currency: str = "USD"
    issue_date: date
    due_date: date
    status: Literal["open", "paid", "in_collections"] = "open"

    def days_overdue(self, as_of: date) -> int:
        """Positive when overdue, negative when not yet due."""
        return (as_of - self.due_date).days

    @property
    def amount_text(self) -> str:
        return f"{self.amount:,.2f}"


class RiskAssessment(BaseModel):
    score: int = Field(ge=0, le=100)
    tier: Literal["low", "medium", "high"]
    stage: Literal["upcoming", "overdue"]
    days_overdue: int
    tone: Literal["friendly", "firm", "urgent"]
    factors: list[str]


class Draft(BaseModel):
    """The three artefacts the collections team receives per invoice."""

    email_subject: str = Field(min_length=3)
    email_body: str = Field(min_length=20)
    sms: str = Field(min_length=5)
    call_prep: list[str] = Field(min_length=1)


class QualityReport(BaseModel):
    passed: bool
    score: float
    issues: list[str]
