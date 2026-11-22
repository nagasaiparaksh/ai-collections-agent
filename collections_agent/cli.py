"""Command line interface.

    python -m collections_agent.cli init                 # create DB + load demo invoices
    python -m collections_agent.cli run --all            # draft outreach for every open invoice
    python -m collections_agent.cli run --invoice INV-1003
    python -m collections_agent.cli drafts               # list saved drafts
    python -m collections_agent.cli serve                # web app on http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from .config import get_settings
from .db import Database, seed_from_csv
from .graph import CollectionsPipeline
from .llm import LLMError, build_llm
from .policy_rag import PolicyRetriever


def _render_markdown(state: dict) -> str:
    inv, risk, d, q = state["invoice"], state["risk"], state["draft"], state["quality"]
    lines = [
        f"# {inv.id} - {state['customer'].name}",
        f"- Amount: {inv.currency} {inv.amount_text}   Due: {inv.due_date}",
        f"- Risk: {risk.tier} ({risk.score}/100), tone: {risk.tone}, stage: {risk.stage}",
        f"- Status: **{state['status']}** after {state['attempts']} attempt(s); QA score {q.score}",
    ]
    if q.issues:
        lines += ["- QA issues:"] + [f"  - {i}" for i in q.issues]
    if d:
        lines += [
            "", "## Email", f"**Subject:** {d.email_subject}", "", d.email_body,
            "", "## SMS", d.sms, "", "## Call prep", *[f"- {p}" for p in d.call_prep],
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="collections_agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_init = sub.add_parser("init", help="create the database and load demo invoices")
    p_init.add_argument("--csv", default="data/sample_invoices.csv")
    p_run = sub.add_parser("run", help="generate outreach drafts")
    p_run.add_argument("--invoice")
    p_run.add_argument("--all", action="store_true")
    p_run.add_argument("--as-of", type=date.fromisoformat, default=None)
    sub.add_parser("drafts", help="list saved drafts")
    p_serve = sub.add_parser("serve", help="start the web app")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("collections_agent.api:app_factory", factory=True, host=args.host, port=args.port)
        return 0

    settings = get_settings()
    db = Database(settings.db_path)

    if args.cmd == "init":
        n = seed_from_csv(db, args.csv)
        print(f"Loaded {n} invoices into {settings.db_path}")
        return 0

    if args.cmd == "drafts":
        for r in db.list_drafts():
            print(f"#{r['id']:<4} {r['invoice_id']:<10} {r['status']:<18} attempts={r['attempts']}  {r['created_at']}")
        return 0

    if not args.all and not args.invoice:
        parser.error("run needs --invoice ID or --all")
    llm = build_llm(settings, db)
    pipeline = CollectionsPipeline(db, llm, PolicyRetriever(settings.policy_dir), settings)
    ids = db.open_invoice_ids() if args.all else [args.invoice]
    settings.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"LLM: {llm.name}\n{'INVOICE':<10} {'RISK':<12} {'TONE':<9} {'ATTEMPTS':<9} STATUS")
    for invoice_id in ids:
        try:
            state = pipeline.run(invoice_id, args.as_of)
        except (LLMError, ValueError) as exc:
            print(f"{invoice_id:<10} ERROR: {exc}")
            continue
        if state.get("status") == "skipped":
            print(f"{invoice_id:<10} skipped (not open)")
            continue
        risk = state["risk"]
        print(f"{invoice_id:<10} {risk.tier + ' ' + str(risk.score):<12} {risk.tone:<9} "
              f"{state['attempts']:<9} {state['status']}")
        Path(settings.out_dir, f"{invoice_id}.md").write_text(_render_markdown(state), encoding="utf-8")
    print(f"\nDrafts written to {settings.out_dir}/  |  cache hits={llm.hits} misses={llm.misses}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
