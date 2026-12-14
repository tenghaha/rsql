"""OpenAI-compatible chat client (DeepSeek by default, any endpoint via ``.env``).

Secrets are read from environment variables named in the YAML config -- never from the
config itself, never logged, never written to a run directory.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import requests

__all__ = ["ChatResult", "ChatClient", "extract_json", "build_client"]


@dataclass
class ChatResult:
    content: str | None = None
    usage: dict | None = None
    model: str = ""
    seconds: float = 0.0
    error: str | None = None
    attempts: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.content) and self.error is None


class ChatClient:
    """Thin retrying wrapper over ``POST {base}/chat/completions``."""

    def __init__(self, cfg: dict, section: str = "llm"):
        section_cfg = cfg.get(section) or {}
        self.cfg = section_cfg
        self.api_key = os.environ.get(section_cfg.get("api_key_env", "OPENAI_API_KEY"), "")
        self.base_url = (os.environ.get(section_cfg.get("base_url_env", "OPENAI_API_BASE"), "") or "").rstrip("/")
        self.model = os.environ.get(section_cfg.get("model_env", "OPENAI_API_MODEL"), "")
        self.session = requests.Session()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    # -- status ---------------------------------------------------------------
    def missing(self) -> str | None:
        if not self.api_key:
            return f"env {self.cfg.get('api_key_env', 'OPENAI_API_KEY')} is empty"
        if not self.base_url:
            return f"env {self.cfg.get('base_url_env', 'OPENAI_API_BASE')} is empty"
        if not self.model:
            return f"env {self.cfg.get('model_env', 'OPENAI_API_MODEL')} is empty"
        return None

    def available(self) -> bool:
        return self.missing() is None

    # -- call -----------------------------------------------------------------
    def chat(
        self,
        prompt: str | None = None,
        messages: list[dict] | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict | None = None,
    ) -> ChatResult:
        started = time.perf_counter()
        missing = self.missing()
        if missing:
            return ChatResult(model=self.model, error=missing, seconds=time.perf_counter() - started)

        payload_messages: list[dict] = []
        if system:
            payload_messages.append({"role": "system", "content": system})
        if messages:
            payload_messages.extend(messages)
        elif prompt is not None:
            payload_messages.append({"role": "user", "content": prompt})
        if not payload_messages:
            return ChatResult(model=self.model, error="empty prompt", seconds=0.0)

        body = {
            "model": self.model,
            "messages": payload_messages,
            "temperature": float(self.cfg.get("temperature", 0.0) if temperature is None else temperature),
            "max_tokens": int(self.cfg.get("max_tokens", 2048) if max_tokens is None else max_tokens),
        }
        body_extra = extra_body if extra_body is not None else (self.cfg.get("extra_body") or {})
        # Short structured replies need the token budget for the answer itself.
        if (urlparse(self.base_url).hostname == "api.deepseek.com"
                and self.model.lower() == "deepseek-flash"):
            body["thinking"] = {"type": "disabled"}
        if body_extra:
            body.update(body_extra)

        attempts = max(1, int(self.cfg.get("retries", 3)))
        timeout = float(self.cfg.get("timeout", 180))
        last_error: str | None = None
        for attempt in range(1, attempts + 1):
            try:
                self.calls += 1
                response = self.session.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                    },
                    json=body,
                    timeout=timeout,
                )
                if response.status_code >= 400:
                    last_error = f"HTTP {response.status_code}"
                    # 4xx (other than rate limit) will not get better by retrying
                    if response.status_code != 429 and response.status_code < 500:
                        break
                else:
                    data = response.json()
                    choice = (data.get("choices") or [{}])[0]
                    content = ((choice.get("message") or {}).get("content") or "").strip() or None
                    usage = data.get("usage") or {}
                    self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.completion_tokens += int(usage.get("completion_tokens") or 0)
                    return ChatResult(
                        content=content,
                        extra={"finish_reason": choice.get("finish_reason")},
                        usage=usage if isinstance(usage, dict) else None,
                        model=data.get("model") or self.model,
                        seconds=time.perf_counter() - started,
                        attempts=attempt,
                    )
            except Exception as exc:  # noqa: BLE001 - transport hiccups are retried
                last_error = type(exc).__name__
            if attempt < attempts:
                time.sleep(2 * attempt)
        return ChatResult(model=self.model, error=last_error, seconds=time.perf_counter() - started,
                          attempts=attempts)

    def stats(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "model": self.model,
        }


_JSON_START = re.compile(r"[\[{]")


def extract_json(text: str | None) -> dict | list | None:
    """Parse the first JSON object/array in ``text`` (tolerates fences and prose)."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for match in _JSON_START.finditer(cleaned):
        start = match.start()
        opening = cleaned[start]
        closing = "}" if opening == "{" else "]"
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opening:
                depth += 1
            elif char == closing:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(cleaned[start:index + 1])
                    except json.JSONDecodeError:
                        break
    return None


def build_client(cfg: dict, section: str = "llm") -> ChatClient:
    return ChatClient(cfg, section=section)
