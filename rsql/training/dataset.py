"""Turn BIRD records into training prompts.

Prompt construction is the only place where the paper's "filtered schema" shows up, so it is
shared by GRPO, SFT, STaR-SFT and inference:

* **training** uses ``linking.mode: union`` -- the linked schema merged with the gold
  schema's tables, which is what section 4.1 describes for training;
* **inference** never sees the gold schema (``gold`` mode is refused there).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..data import bird
from ..data.schema_build import db_schema, load_schema_artifact
from ..linking.cache import LinkStore
from ..linking.link import resolve_schema
from ..llm.client import ChatClient
from ..prompts import templates

__all__ = ["TrainingExample", "build_training_examples", "build_sft_examples", "gold_completion"]


@dataclass
class TrainingExample:
    record: object
    prompt_text: str
    link: dict = field(default_factory=dict)
    db_path: str = ""

    @property
    def qid(self) -> int:
        return int(getattr(self.record, "qid", -1))

    def as_dict(self, include_prompt: bool = True) -> dict:
        out = {
            "qid": self.qid,
            "db_id": getattr(self.record, "db_id", ""),
            "question": getattr(self.record, "question", ""),
            "tables": self.link.get("tables", []),
            "link_mode": self.link.get("mode"),
        }
        if include_prompt:
            out["prompt"] = self.prompt_text
        return out


def _schema_payload(cfg: dict, split: str) -> dict:
    payload = load_schema_artifact(split, cfg)
    if payload is None:
        raise FileNotFoundError(
            f"missing schema artefact for split {split!r}; "
            "run scripts/build_schema.py --split " + split
        )
    return payload


def _prompt_for(record, ddl: str, cfg: dict) -> str:
    format_cfg = (cfg.get("rewards") or {}).get("format") or {}
    if bool(format_cfg.get("require_reasoning", True)):
        return templates.grpo_prompt(ddl, record.question, record.hint)
    return templates.render(
        templates.NO_REASONING_PROMPT,
        ADMIN_INSTRUCTIONS=templates.ADMIN_INSTRUCTIONS,
        DATABASE_SCHEMA=ddl,
        QUESTION=record.question,
        HINT=record.hint or "",
    )


def build_training_examples(
    records,
    cfg: dict,
    link_mode: str | None = None,
    client=None,
    log=print,
) -> list[TrainingExample]:
    """Prompt per record; the schema comes from the linker (``union`` by default)."""
    examples: list[TrainingExample] = []
    payload_cache: dict[str, dict] = {}
    mode = link_mode or (cfg.get("linking") or {}).get("mode") or "union"
    if mode not in ("heuristic", "union", "llm"):
        raise ValueError("training requires union, heuristic or llm linking")
    if mode in ("llm", "union") and client is None:
        client = ChatClient(cfg)
    tag = client.model if client and client.available() else "offline"
    stores = {}
    for index, record in enumerate(records, start=1):
        if record.split not in payload_cache:
            payload_cache[record.split] = _schema_payload(cfg, record.split)
            stores[record.split] = LinkStore(cfg, record.split, mode, tag=tag)
        entry = db_schema(payload_cache[record.split], record.db_id)
        ddl, link = resolve_schema(record, entry, cfg, client=client, mode=mode,
                                   store=stores[record.split])
        examples.append(
            TrainingExample(
                record=record,
                prompt_text=_prompt_for(record, ddl, cfg),
                link=link,
                db_path=bird.db_path(record.split, record.db_id, cfg),
            )
        )
        if index % 100 == 0:
            stores[record.split].flush()
        if index % 25 == 0:
            log(f"  prompts built: {index}/{len(records)}")
    for store in stores.values():
        store.flush()
    return examples


def gold_completion(sql: str, reasoning: str = "") -> str:
    """The completion SFT is trained on: optional reasoning + the gold SQL in a fence."""
    sql = (sql or "").strip().rstrip(";")
    if reasoning:
        return (
            "<reasoning>\n" + reasoning.strip() + "\n</reasoning>\n<answer>\n```sql\n"
            + sql + "\n```\n</answer>"
        )
    return "```sql\n" + sql + "\n```"


def sft_prompt_for(record, ddl: str) -> str:
    return templates.sft_prompt(ddl, record.question, record.hint)


def build_sft_examples(records, cfg: dict, exclude_failed_gold: bool = True, log=print) -> list[dict]:
    """Prompt/completion pairs for the direct-SQL SFT baseline (section 3.3)."""
    from ..exec_sql import execute

    payload_cache: dict[str, dict] = {}
    out: list[dict] = []
    skipped = 0
    for record in records:
        if record.split not in payload_cache:
            payload_cache[record.split] = _schema_payload(cfg, record.split)
        entry = db_schema(payload_cache[record.split], record.db_id)
        ddl, _ = resolve_schema(record, entry, cfg, mode="union")
        if exclude_failed_gold:
            db_file = bird.db_path(record.split, record.db_id, cfg)
            timeout = float((cfg.get("executor") or {}).get("timeout_seconds", 15))
            if not execute(record.gold_sql, db_file, timeout=timeout).ok:
                skipped += 1
                continue
        out.append(
            {
                "qid": record.qid,
                "db_id": record.db_id,
                "split": record.split,
                "prompt": sft_prompt_for(record, ddl),
                "completion": gold_completion(record.gold_sql),
            }
        )
    if skipped:
        log(f"  skipped {skipped} examples whose gold SQL does not execute")
    return out
