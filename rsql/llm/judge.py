"""LLM-as-a-judge (the paper's RLAIF reward).

Three implementations behind one interface:

``OpenAIJudge``  the paper's judge prompt (appendix A.3) sent to the configured
                 OpenAI-compatible endpoint; returns the raw 0.0-2.0 score.
``MockJudge``    a deterministic *proxy* used offline. It is monotone in schema and n-gram
                 similarity and bounded to 0-2, but it is **not** a language model -- every
                 report that uses it is labelled ``judge=mock``.
``CachedJudge``  wraps either one with a ``(question, gold, predicted)`` disk cache and a
                 hard ``max_calls`` budget, so a training run can never silently burn API
                 quota.

The judge is only called for candidates that already failed execution (Algorithm 1,
appendix A.7), which is also what keeps the cost bounded.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any

from ..linking.items import items_from_sql
from ..prompts.templates import JUDGE_PROMPT, render
from ..similarity import ngram_jaccard, schema_jaccard
from .client import ChatClient

__all__ = [
    "Judge",
    "OpenAIJudge",
    "MockJudge",
    "CachedJudge",
    "JudgeBudgetExceeded",
    "build_judge",
    "parse_score",
]

_NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+")


def parse_score(text: str | None, upper: float = 2.0) -> float | None:
    """First number in the judge reply, clamped to ``[0, upper]``."""
    if not text:
        return None
    match = _NUMBER_RE.search(text)
    if not match:
        return None
    try:
        value = float(match.group(0))
    except ValueError:
        return None
    return max(0.0, min(upper, value))


class JudgeBudgetExceeded(RuntimeError):
    """Raised when the configured judge call budget is exhausted."""


class Judge:
    name = "base"

    def score_raw(self, question: str, hint: str, gold_sql: str, predicted_sql: str) -> float | None:
        raise NotImplementedError

    def stats(self) -> dict:
        return {"judge": self.name}


class OpenAIJudge(Judge):
    name = "openai"

    def __init__(self, client: ChatClient, upper: float = 2.0, max_tokens: int = 16):
        self.client = client
        self.upper = upper
        self.max_tokens = max_tokens
        self.calls = 0
        self.failures = 0

    def score_raw(self, question: str, hint: str, gold_sql: str, predicted_sql: str) -> float | None:
        prompt = render(
            JUDGE_PROMPT,
            QUESTION=question or "",
            HINT=hint or "",
            GOLD_QUERY=gold_sql or "",
            PREDICTED_QUERY=predicted_sql or "",
        )
        result = self.client.chat(prompt=prompt, temperature=0.0, max_tokens=self.max_tokens)
        self.calls += 1
        score = parse_score(result.content, upper=self.upper) if result.ok else None
        if score is None or result.extra.get("finish_reason") == "length":
            self.failures += 1
            reason = result.error or result.extra.get("finish_reason") or "invalid score"
            raise RuntimeError(f"LLM judge failed ({reason}). Check API settings and rewards.judge.max_tokens")
        return score

    def stats(self) -> dict:
        return {"judge": self.name, "calls": self.calls, "failures": self.failures,
                **self.client.stats()}


class MockJudge(Judge):
    """Deterministic structural proxy for the judge (offline smoke tests only)."""

    name = "mock"

    def __init__(self, upper: float = 2.0):
        self.upper = upper
        self.calls = 0

    def score_raw(self, question: str, hint: str, gold_sql: str, predicted_sql: str) -> float | None:
        self.calls += 1
        if not predicted_sql or not predicted_sql.strip():
            return 0.0
        pred_items = items_from_sql(predicted_sql)
        gold_items = items_from_sql(gold_sql)
        if not pred_items.items:
            return 0.0
        structural = 0.5 * ngram_jaccard(predicted_sql, gold_sql, n=2, unit="token") \
            + 0.5 * schema_jaccard(pred_items.items, gold_items.items)
        score = round(self.upper * structural * 20) / 20  # snap to 0.05 like a rubric judge
        return max(0.0, min(self.upper, score))

    def stats(self) -> dict:
        return {"judge": self.name, "calls": self.calls}


class CachedJudge(Judge):
    """Disk cache + budget gate around another judge."""

    def __init__(self, inner: Judge, cache_path: str | None = None, max_calls: int = 0):
        self.inner = inner
        self.cache_path = cache_path
        self.max_calls = int(max_calls or 0)
        self.calls = 0
        self.hits = 0
        self.budget_hit = False
        self._cache: dict[str, float] = {}
        if cache_path and os.path.exists(cache_path):
            self._load()

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"cached:{self.inner.name}"

    def _load(self) -> None:
        try:
            with open(self.cache_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = row.get("key")
                    value = row.get("score")
                    if key and isinstance(value, (int, float)):
                        self._cache[key] = float(value)
        except OSError:
            pass

    @staticmethod
    def _key(question: str, gold_sql: str, predicted_sql: str) -> str:
        blob = "\x1f".join((question or "", gold_sql or "", predicted_sql or ""))
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def score_raw(self, question: str, hint: str, gold_sql: str, predicted_sql: str) -> float | None:
        key = self._key(question, gold_sql, predicted_sql)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        if self.max_calls and self.calls >= self.max_calls:
            self.budget_hit = True
            raise JudgeBudgetExceeded(f"judge budget {self.max_calls} exhausted")
        score = self.inner.score_raw(question, hint, gold_sql, predicted_sql)
        self.calls += 1
        if score is None:
            return None
        self._cache[key] = score
        if self.cache_path:
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "score": score, "judge": self.inner.name}) + "\n")
        return score

    def stats(self) -> dict:
        return {
            "judge": self.inner.name,
            "calls": self.calls,
            "cache_hits": self.hits,
            "cache_size": len(self._cache),
            "budget": self.max_calls or "unlimited",
            "budget_exhausted": self.budget_hit,
            **{k: v for k, v in self.inner.stats().items() if k != "judge"},
        }


def build_judge(cfg: dict, cache_path: str | None = None, client: ChatClient | None = None) -> Judge:
    """Build the judge described by ``rewards.judge`` in the config."""
    judge_cfg = ((cfg.get("rewards") or {}).get("judge")) or {}
    upper = float(judge_cfg.get("upper", 2.0))
    provider = str(judge_cfg.get("provider", "mock")).lower()

    if provider in ("openai", "deepseek", "api"):
        chat_client = client or ChatClient(cfg)
        missing = chat_client.missing()
        if missing:
            # fail loudly at build time instead of silently training without RLAIF
            raise RuntimeError(f"judge provider 'openai' unavailable: {missing}")
        inner: Judge = OpenAIJudge(chat_client, upper=upper, max_tokens=int(judge_cfg.get("max_tokens", 16)))
    elif provider == "mock":
        inner = MockJudge(upper=upper)
    else:
        raise ValueError(f"unknown judge provider {provider!r} (mock|openai)")

    return CachedJudge(inner, cache_path=cache_path, max_calls=int(judge_cfg.get("max_calls", 0)))


def judge_to_dict(judge: Judge | None) -> dict[str, Any]:
    return judge.stats() if judge is not None else {}
