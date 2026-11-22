"""Runtime settings, read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    llm_backend: str  # "ollama" (default, fully local) or "mock" (offline / tests)
    ollama_host: str
    model: str
    db_path: Path
    policy_dir: Path
    out_dir: Path
    max_attempts: int  # draft -> QA loops before escalating to a human
    min_quality: float  # minimum LLM-reviewer score (0-1) to pass the QA gate


def get_settings() -> Settings:
    return Settings(
        llm_backend=os.getenv("LLM_BACKEND", "ollama").lower(),
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
        db_path=Path(os.getenv("COLLECTIONS_DB", "data/collections.db")),
        policy_dir=Path(os.getenv("POLICY_DIR", "policies")),
        out_dir=Path(os.getenv("OUT_DIR", "out")),
        max_attempts=int(os.getenv("MAX_ATTEMPTS", "3")),
        min_quality=float(os.getenv("MIN_QUALITY", "0.8")),
    )
