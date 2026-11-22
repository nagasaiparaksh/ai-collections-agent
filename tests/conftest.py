from datetime import date

import pytest

from collections_agent.config import Settings
from collections_agent.db import Database, seed_from_csv
from collections_agent.graph import CollectionsPipeline
from collections_agent.llm import BaseLLM, CachedLLM, MockLLM
from collections_agent.policy_rag import PolicyRetriever

TODAY = date(2026, 11, 22)


@pytest.fixture
def settings(tmp_path):
    return Settings(
        llm_backend="mock", ollama_host="", model="mock", db_path=tmp_path / "t.db",
        policy_dir="policies", out_dir=tmp_path / "out", max_attempts=3, min_quality=0.8,
    )


@pytest.fixture
def db(settings):
    database = Database(settings.db_path)
    seed_from_csv(database, "data/sample_invoices.csv", today=TODAY)
    return database


@pytest.fixture
def retriever():
    return PolicyRetriever("policies")


def make_pipeline(db, settings, retriever, llm: BaseLLM):
    return CollectionsPipeline(db, llm, retriever, settings)


class ScriptedLLM(BaseLLM):
    """Returns queued drafts in order (repeating the last), to exercise the QA loop."""

    name = "scripted"

    def __init__(self, drafts, review_score=0.95):
        self.drafts, self.review_score, self.draft_calls = list(drafts), review_score, 0

    def chat_json(self, task, system, user, temperature=0.2):
        if task == "review":
            return {"score": self.review_score, "issues": []}
        self.draft_calls += 1
        return self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]


@pytest.fixture
def mock_pipeline(db, settings, retriever):
    return make_pipeline(db, settings, retriever, CachedLLM(MockLLM(), db))
