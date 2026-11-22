"""SQLite persistence: customers, invoices, approved drafts and the LLM cache."""
from __future__ import annotations

import csv
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from .models import Customer, Draft, Invoice, QualityReport, RiskAssessment

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    phone TEXT DEFAULT '',
    late_payments_12m INTEGER DEFAULT 0,
    relationship_years REAL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS invoices (
    id TEXT PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    amount REAL NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    issue_date TEXT NOT NULL,
    due_date TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open'
);
CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_id TEXT NOT NULL REFERENCES invoices(id),
    status TEXT NOT NULL,              -- approved | needs_human_review
    attempts INTEGER NOT NULL,
    risk_json TEXT NOT NULL,
    draft_json TEXT,
    quality_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY,
    response TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | Path = "data/collections.db"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---- customers & invoices -------------------------------------------------
    def upsert_customer(
        self, name: str, email: str, phone: str = "", late: int = 0, years: float = 0
    ) -> int:
        row = self.conn.execute("SELECT id FROM customers WHERE email = ?", (email,)).fetchone()
        if row:
            self.conn.execute(
                "UPDATE customers SET name=?, phone=?, late_payments_12m=?, relationship_years=? "
                "WHERE id=?",
                (name, phone, late, years, row["id"]),
            )
            self.conn.commit()
            return int(row["id"])
        cur = self.conn.execute(
            "INSERT INTO customers (name, email, phone, late_payments_12m, relationship_years) "
            "VALUES (?, ?, ?, ?, ?)",
            (name, email, phone, late, years),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def upsert_invoice(self, inv: Invoice) -> None:
        self.conn.execute(
            "INSERT INTO invoices (id, customer_id, amount, currency, issue_date, due_date, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET customer_id=excluded.customer_id, amount=excluded.amount, "
            "currency=excluded.currency, issue_date=excluded.issue_date, due_date=excluded.due_date, "
            "status=excluded.status",
            (
                inv.id,
                inv.customer_id,
                inv.amount,
                inv.currency,
                inv.issue_date.isoformat(),
                inv.due_date.isoformat(),
                inv.status,
            ),
        )
        self.conn.commit()

    def get_invoice(self, invoice_id: str) -> Optional[Invoice]:
        row = self.conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        return Invoice(**dict(row)) if row else None

    def get_customer(self, customer_id: int) -> Optional[Customer]:
        row = self.conn.execute("SELECT * FROM customers WHERE id = ?", (customer_id,)).fetchone()
        return Customer(**dict(row)) if row else None

    def open_invoice_ids(self) -> list[str]:
        rows = self.conn.execute(
            "SELECT id FROM invoices WHERE status = 'open' ORDER BY due_date"
        ).fetchall()
        return [r["id"] for r in rows]

    # ---- drafts ---------------------------------------------------------------
    def save_draft(
        self,
        invoice_id: str,
        status: str,
        attempts: int,
        risk: RiskAssessment,
        draft: Optional[Draft],
        quality: QualityReport,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO drafts (invoice_id, status, attempts, risk_json, draft_json, quality_json, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                invoice_id,
                status,
                attempts,
                risk.model_dump_json(),
                draft.model_dump_json() if draft else None,
                quality.model_dump_json(),
                _now(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list_drafts(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT id, invoice_id, status, attempts, created_at FROM drafts ORDER BY id DESC"
        ).fetchall()

    def all_invoice_ids(self) -> list[str]:
        rows = self.conn.execute("SELECT id FROM invoices ORDER BY due_date").fetchall()
        return [r["id"] for r in rows]

    def latest_draft(self, invoice_id: str) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT * FROM drafts WHERE invoice_id = ? ORDER BY id DESC LIMIT 1", (invoice_id,)
        ).fetchone()
        if not row:
            return None
        return {
            "status": row["status"],
            "attempts": row["attempts"],
            "created_at": row["created_at"],
            "risk": json.loads(row["risk_json"]),
            "draft": json.loads(row["draft_json"]) if row["draft_json"] else None,
            "quality": json.loads(row["quality_json"]),
        }

    # ---- LLM cache ------------------------------------------------------------
    def cache_get(self, key: str) -> Optional[str]:
        row = self.conn.execute("SELECT response FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return row["response"] if row else None

    def cache_put(self, key: str, response: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO llm_cache (key, response, created_at) VALUES (?, ?, ?)",
            (key, response, _now()),
        )
        self.conn.commit()


def seed_from_csv(db: Database, csv_path: str | Path, today: Optional[date] = None) -> int:
    """Load demo invoices. `due_offset_days` is relative to `today` so the demo never goes stale."""
    today = today or date.today()
    count = 0
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cid = db.upsert_customer(
                row["customer_name"],
                row["email"],
                row.get("phone", ""),
                int(row.get("late_payments_12m") or 0),
                float(row.get("relationship_years") or 0),
            )
            due = today + timedelta(days=int(row["due_offset_days"]))
            db.upsert_invoice(
                Invoice(
                    id=row["invoice_id"],
                    customer_id=cid,
                    amount=float(row["amount"]),
                    currency=row.get("currency") or "USD",
                    issue_date=due - timedelta(days=30),
                    due_date=due,
                )
            )
            count += 1
    return count
