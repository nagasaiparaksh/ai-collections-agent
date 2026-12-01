# AI Collections Communication Agent

An AI agent that drafts personalised overdue-invoice outreach (email, SMS and call-prep notes) from each
customer's invoice and risk profile. A multi-agent workflow with a built-in quality gate means only
drafts that meet quality standards reach the collections team. It runs on a **locally hosted LLM**
(Ollama), so sensitive financial data never leaves your machine.

**Stack:** Python, LangGraph, RAG, Pydantic, Ollama, SQLite, Claude

## How it works

```mermaid
flowchart LR
    A[load_context<br/>SQLite] --> B[assess_risk<br/>rule-based score]
    B --> C[retrieve_policy<br/>RAG over policy docs]
    C --> D[draft<br/>local LLM]
    D --> E{quality_check<br/>rules + LLM reviewer}
    E -- pass --> F[approve -> SQLite]
    E -- fail, attempts left --> D
    E -- attempts exhausted --> G[escalate to human]
```

| Stage | What it does |
|---|---|
| **Risk scoring** (`risk.py`) | Transparent 0-100 score from days overdue, amount, late-payment history and customer tenure. Picks the tone: friendly, firm or urgent. No LLM, so it is auditable. |
| **Policy RAG** (`policy_rag.py`) | TF-IDF retrieval over `policies/*.md` injects the relevant tone, channel and prohibited-language rules into the prompt. |
| **Drafter** (`graph.py`) | The LLM returns JSON that is validated against a Pydantic `Draft` schema: email subject and body, SMS (max 160 characters) and call-prep talking points. |
| **Quality gate** (`quality.py`) | Hard rules (exact amount and due date, invoice number, no wrong figures, no threats, no placeholders, SMS length) **plus** an LLM reviewer score. Failures loop back to the drafter with the specific issues. After `MAX_ATTEMPTS` the invoice is escalated to a human instead of being sent. |
| **Draft cache** (`llm.py`) | Identical prompts are answered from SQLite, so repeated runs never regenerate the same draft. |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# 1. try it with no model at all (deterministic mock LLM)
export LLM_BACKEND=mock
python -m collections_agent.cli init
python -m collections_agent.cli run --all
cat out/INV-1004.md

# 2. run it for real with a local model
ollama pull llama3.1:8b          # and keep `ollama serve` running
unset LLM_BACKEND
python -m collections_agent.cli run --all
python -m collections_agent.cli drafts
```

Drafts are written to `out/<invoice>.md` and stored in SQLite with status `approved` or
`needs_human_review`. Run the tests with `pytest`.

## Web UI ("Collections Desk")

```bash
python -m collections_agent.cli serve        # then open http://127.0.0.1:8000
```

A clean dashboard of all invoices with risk chips, a detail panel with the risk breakdown, and one-click
draft generation (single invoice or all open ones). Each draft shows the email, SMS and call prep, plus the QA
verdict, attempts used and any issues. Click **Load demo data** on first run. Run it from the project root so
it can find `data/` and `policies/`.

## Configuration

See `.env.example`. Key settings: `LLM_BACKEND` (`ollama` or `mock`), `OLLAMA_MODEL`, `MAX_ATTEMPTS`,
`MIN_QUALITY`. Add your own rules by editing `policies/collections_policy.md`, since the agent
retrieves from it on every run.

## Use your own data

Replace `data/sample_invoices.csv` (columns: `invoice_id, customer_name, email, phone, amount,
currency, due_offset_days, late_payments_12m, relationship_years`) and run `init` again.
`due_offset_days` is relative to today (negative means overdue).

## Project layout

```
collections_agent/
  graph.py       LangGraph workflow and routing
  risk.py        rule-based risk scoring
  policy_rag.py  policy retrieval (RAG)
  quality.py     compliance rules + LLM reviewer
  llm.py         Ollama client, mock LLM, SQLite draft cache
  models.py      Pydantic contracts
  db.py          SQLite persistence
  cli.py         init | run | drafts
policies/        collections policy used by RAG
tests/           pytest suite (QA loop, escalation, cache, risk tiers)
```

## License

MIT
