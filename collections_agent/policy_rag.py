"""Lightweight RAG over the company's collections policy (markdown files).

A pure-Python TF-IDF retriever keeps the project dependency-free and fully local. The retrieved
sections are injected into the drafting prompt so every message follows the written policy.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_STOP = set(
    "a an and are as at be by for from has have in is it its of on or that the this to was were "
    "will with you your we our".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9']+", text.lower()) if t not in _STOP]


@dataclass
class PolicyChunk:
    source: str
    heading: str
    text: str
    score: float = 0.0


class PolicyRetriever:
    def __init__(self, policy_dir: str | Path):
        self.chunks: list[PolicyChunk] = []
        for path in sorted(Path(policy_dir).glob("*.md")):
            self.chunks.extend(self._split(path))
        self._tf = [Counter(_tokens(f"{c.heading} {c.heading} {c.text}")) for c in self.chunks]
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = max(len(self.chunks), 1)
        self._idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self._norms = [self._norm(tf) for tf in self._tf]

    @staticmethod
    def _split(path: Path) -> list[PolicyChunk]:
        out: list[PolicyChunk] = []
        heading, buf = path.stem, []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if buf:
                    out.append(PolicyChunk(path.name, heading, "\n".join(buf).strip()))
                heading, buf = line[3:].strip(), []
            elif not line.startswith("# "):
                buf.append(line)
        if buf:
            out.append(PolicyChunk(path.name, heading, "\n".join(buf).strip()))
        return [c for c in out if c.text]

    def _norm(self, tf: Counter) -> float:
        return math.sqrt(sum((c * self._idf.get(t, 1.0)) ** 2 for t, c in tf.items())) or 1.0

    def search(self, query: str, k: int = 3) -> list[PolicyChunk]:
        q = Counter(_tokens(query))
        qn = self._norm(q)
        scored = []
        for chunk, tf, norm in zip(self.chunks, self._tf, self._norms):
            dot = sum(c * self._idf.get(t, 1.0) * tf.get(t, 0) * self._idf.get(t, 1.0) for t, c in q.items())
            scored.append(PolicyChunk(chunk.source, chunk.heading, chunk.text, dot / (qn * norm)))
        scored.sort(key=lambda c: c.score, reverse=True)
        return [c for c in scored[:k] if c.score > 0]
