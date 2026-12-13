"""Inference backends: local HF/LoRA, the API model, and an offline mock."""

from __future__ import annotations

import re

__all__ = ["BaseGenerator", "HFGenerator", "OpenAIGenerator", "MockGenerator", "build_generator"]

_TABLE_RE = re.compile(r"CREATE TABLE\s+([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)


class BaseGenerator:
    name = "base"

    def generate(self, prompt_text: str, n: int = 1, temperature: float = 0.0) -> list[str]:
        raise NotImplementedError

    def stats(self) -> dict:
        return {"backend": self.name}


class MockGenerator(BaseGenerator):
    """Deterministic offline backend.

    It only reads the *schema* inside the prompt, never the gold SQL, so an evaluation run
    with ``backend: mock`` measures the harness (parsing, linking, scoring, reporting) and
    not a model. Reports label it ``backend=mock``.
    """

    name = "mock"

    def generate(self, prompt_text: str, n: int = 1, temperature: float = 0.0) -> list[str]:
        tables = _TABLE_RE.findall(prompt_text)
        table = tables[0] if tables else "sqlite_master"
        variants = []
        for index in range(n):
            if index == 0:
                sql = f"SELECT * FROM {table} LIMIT 5"
            elif index == 1:
                sql = f"SELECT COUNT(*) FROM {table}"
            else:
                sql = f"SELECT * FROM {table} LIMIT {index + 1}"
            variants.append(
                "<reasoning>\nMock backend: answering from the first linked table only.\n"
                "</reasoning>\n<answer>\n```sql\n" + sql + "\n```\n</answer>"
            )
        return variants

    def stats(self) -> dict:
        return {"backend": "mock", "note": "deterministic, schema-only"}


class OpenAIGenerator(BaseGenerator):
    """Send the paper prompt verbatim to the configured OpenAI-compatible model."""

    name = "openai"

    def __init__(self, client, max_tokens: int | None = None):
        self.client = client
        self.max_tokens = max_tokens
        self.calls = 0

    def generate(self, prompt_text: str, n: int = 1, temperature: float = 0.0) -> list[str]:
        out: list[str] = []
        for _ in range(max(1, n)):
            result = self.client.chat(prompt=prompt_text, temperature=temperature,
                                      max_tokens=self.max_tokens)
            self.calls += 1
            out.append(result.content or "")
        return out

    def stats(self) -> dict:
        return {"backend": "openai", "calls": self.calls, **self.client.stats()}


class HFGenerator(BaseGenerator):
    """Local Qwen model, optionally with a LoRA adapter."""

    name = "hf"

    def __init__(self, cfg: dict, adapter_path: str | None = None):
        from ..training import modeling

        self.cfg = cfg
        self.model_cfg = cfg.get("model") or {}
        self.tokenizer = modeling.load_tokenizer(self.model_cfg["path"])
        self.model = modeling.load_model(cfg, for_training=False)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.adapter_path = adapter_path
        self.max_prompt_tokens = int(self.model_cfg.get("max_prompt_tokens", 1400))

    def generate(self, prompt_text: str, n: int = 1, temperature: float = 0.0) -> list[str]:
        from ..training import modeling
        from ..training.rollout import sample_group

        chat_prompt = modeling.build_prompt_text(self.tokenizer, prompt_text)
        ids = modeling.prompt_ids(self.tokenizer, chat_prompt, max_tokens=self.max_prompt_tokens)
        max_new = int((self.cfg.get("inference") or {}).get("max_new_tokens", 512))
        rollouts = sample_group(
            self.model, self.tokenizer, ids, group_size=max(1, n),
            max_new_tokens=max_new, temperature=temperature,
            top_p=float((self.cfg.get("inference") or {}).get("top_p", 1.0)),
        )
        return [rollout.text for rollout in rollouts]

    def stats(self) -> dict:
        return {"backend": "hf", "adapter": self.adapter_path,
                "model_path": self.model_cfg.get("path")}


def build_generator(cfg: dict, adapter_path: str | None = None) -> BaseGenerator:
    inference_cfg = cfg.get("inference") or {}
    backend = str(inference_cfg.get("backend", "hf")).lower()
    if backend == "mock":
        return MockGenerator()
    if backend == "openai":
        from ..llm.client import ChatClient

        client = ChatClient(cfg)
        missing = client.missing()
        if missing:
            raise RuntimeError(f"inference backend 'openai' unavailable: {missing}")
        return OpenAIGenerator(client, max_tokens=int(inference_cfg.get("max_new_tokens", 512)))
    if backend == "hf":
        return HFGenerator(cfg, adapter_path=adapter_path)
    raise ValueError(f"unknown inference backend {backend!r} (hf|openai|mock)")
