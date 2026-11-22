import json

from collections_agent.llm import CachedLLM, MockLLM, parse_json
from collections_agent.quality import rule_checks
from collections_agent.models import Draft
from collections_agent.risk import assess

from conftest import TODAY, ScriptedLLM, make_pipeline


def test_risk_tiers_and_tones(db):
    expected = {
        "INV-1001": ("low", "friendly", "upcoming"),
        "INV-1002": ("low", "friendly", "overdue"),
        "INV-1003": ("medium", "firm", "overdue"),
        "INV-1004": ("high", "urgent", "overdue"),
        "INV-1006": ("high", "urgent", "overdue"),
    }
    for inv_id, (tier, tone, stage) in expected.items():
        inv = db.get_invoice(inv_id)
        risk = assess(inv, db.get_customer(inv.customer_id), TODAY)
        assert (risk.tier, risk.tone, risk.stage) == (tier, tone, stage), inv_id


def test_policy_retrieval_matches_tone(retriever):
    top = retriever.search("overdue urgent high risk", k=1)[0]
    assert "Urgent" in top.heading
    top = retriever.search("sms email call rules prohibited language", k=3)
    assert any("Prohibited" in c.heading or "Channel" in c.heading for c in top)


def test_every_sample_invoice_is_approved_with_mock(db, mock_pipeline):
    for inv_id in db.open_invoice_ids():
        state = mock_pipeline.run(inv_id, TODAY)
        assert state["status"] == "approved", (inv_id, state["quality"].issues)
        assert state["attempts"] == 1
    assert len(db.list_drafts()) == 6


def test_qa_loop_recovers_after_bad_draft(db, settings, retriever):
    good = MockLLM().chat_json(
        "draft", "", "<facts>" + json.dumps({
            "customer_name": "Crestline Foods", "invoice_id": "INV-1003", "amount": "15,250.00",
            "currency": "USD", "due_date": str(db.get_invoice("INV-1003").due_date),
            "days_overdue": 38, "stage": "overdue", "tone": "firm", "risk_tier": "medium",
        }) + "</facts>",
    )
    bad = dict(good, email_body=good["email_body"] + " Pay now or we will sue you.")
    llm = ScriptedLLM([bad, good])
    state = make_pipeline(db, settings, retriever, llm).run("INV-1003", TODAY)
    assert state["status"] == "approved"
    assert state["attempts"] == 2 and llm.draft_calls == 2


def test_wrong_amount_is_caught(db):
    inv = db.get_invoice("INV-1002")
    risk = assess(inv, db.get_customer(inv.customer_id), TODAY)
    draft = Draft(
        email_subject="Invoice INV-1002", call_prep=["a", "b", "c"], sms=f"INV-1002 due",
        email_body=f"Invoice INV-1002 for USD 9,999.00 was due on {inv.due_date}. Please pay.",
    )
    issues = " ".join(rule_checks(draft, inv, risk))
    assert "exact amount" in issues and "do not match" in issues


def test_escalates_to_human_when_attempts_exhausted(db, settings, retriever):
    junk = {"email_subject": "Hi", "email_body": "Pay up or face arrest, [Name].", "sms": "pay", "call_prep": ["x"]}
    llm = ScriptedLLM([junk])
    state = make_pipeline(db, settings, retriever, llm).run("INV-1004", TODAY)
    assert state["status"] == "escalated" and state["attempts"] == settings.max_attempts
    assert db.list_drafts()[0]["status"] == "needs_human_review"


def test_invalid_model_output_does_not_crash(db, settings, retriever):
    llm = ScriptedLLM([{"unexpected": "shape"}])
    state = make_pipeline(db, settings, retriever, llm).run("INV-1001", TODAY)
    assert state["status"] == "escalated" and state["draft"] is None


def test_draft_cache_avoids_regeneration(db, settings, retriever):
    llm = CachedLLM(MockLLM(), db)
    pipeline = make_pipeline(db, settings, retriever, llm)
    pipeline.run("INV-1002", TODAY)
    misses = llm.misses
    pipeline.run("INV-1002", TODAY)
    assert llm.misses == misses and llm.hits >= 2


def test_parse_json_tolerates_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_web_api_and_ui(tmp_path, settings):
    from fastapi.testclient import TestClient

    from collections_agent.api import create_app
    from collections_agent.db import Database

    db = Database(tmp_path / "web.db")
    client = TestClient(create_app(settings, db=db))
    assert "Collections Desk" in client.get("/").text
    assert client.get("/api/config").json()["backend"] == "mock"
    assert client.get("/api/invoices").json() == []
    assert client.post("/api/demo").json()["loaded"] == 6
    rows = client.get("/api/invoices").json()
    assert len(rows) == 6 and rows[0]["latest"] is None
    out = client.post(f"/api/invoices/{rows[0]['id']}/draft").json()
    assert out["latest"]["status"] == "approved" and out["latest"]["draft"]["sms"]
    assert client.post("/api/invoices/NOPE/draft").status_code == 404
