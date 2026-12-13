"""On-disk cache for schema-linking decisions.

One JSON file per ``(split, mode, linker-tag)``. The key is the question id, so a change in
the linker (higher ``PROMPT_VERSION`` or a different model) writes a *new* file instead of
silently mixing results -- the same discipline the reference project uses for its LLM
summary caches.
"""

from __future__ import annotations

import json
import os
import re

from ..prompts.templates import PROMPT_VERSION

__all__ = ["LinkStore", "safe_tag"]


def safe_tag(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text or "").strip("-") or "default"


class LinkStore:
    def __init__(self, cfg: dict, split: str, mode: str, tag: str = ""):
        self.cfg = cfg
        self.split = split
        self.mode = mode
        self.tag = safe_tag(tag)
        base = os.path.join(cfg["paths"]["artifacts"], "links")
        self.path = os.path.join(base, f"{split}_{mode}_{self.tag}.json")
        self.payload = {
            "split": split,
            "mode": mode,
            "tag": self.tag,
            "prompt_version": PROMPT_VERSION,
            "entries": {},
        }
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return
        if data.get("prompt_version") != PROMPT_VERSION:
            # stale cache: keep the file, start a fresh in-memory view
            self.payload["stale_path"] = self.path
            return
        self.payload["entries"] = data.get("entries") or {}

    def get(self, qid: int) -> dict | None:
        return (self.payload["entries"] or {}).get(str(qid))

    def put(self, qid: int, value: dict) -> None:
        self.payload["entries"][str(qid)] = value
        self._dirty = True

    def flush(self) -> str | None:
        if not self._dirty:
            return self.path if os.path.exists(self.path) else None
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(self.payload, fh, ensure_ascii=False, indent=1)
        self._dirty = False
        return self.path

    def __len__(self) -> int:
        return len(self.payload["entries"])

    def stats(self) -> dict:
        return {"path": self.path, "entries": len(self), "mode": self.mode, "tag": self.tag}
