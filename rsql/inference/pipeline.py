"""The inference pipeline: link schema -> generate -> (self-correct) -> select.

Every run writes ``predictions.jsonl`` (one row per question), ``prompts.jsonl`` (the exact
prompt text, so any number in a report can be traced to what the model saw) and ``run.json``
(config + backend + timing).
"""

from __future__ import annotations

import os
import time

from ..data import bird
from ..data.schema_build import db_schema, load_schema_artifact
from ..exec_sql import execute
from ..linking.link import resolve_schema
from ..logging_utils import JsonlWriter, log as _log, write_run_meta
from ..parsing import parse_completion
from ..prompts import templates
from ..prompts.templates import ADMIN_INSTRUCTIONS, CORRECTION_PROMPT, render
from .generator import build_generator
from .selector import select_candidate

__all__ = ["run_inference", "build_prompt_for_record"]


def build_prompt_for_record(record, ddl: str, cfg: dict) -> str:
    style = str((cfg.get("inference") or {}).get("prompt_style", "grpo")).lower()
    if style == "sft":
        return templates.sft_prompt(ddl, record.question, record.hint)
    if style == "star":
        return render(
            templates.STAR_PROMPT,
            ADMIN_INSTRUCTIONS=ADMIN_INSTRUCTIONS,
            DATABASE_SCHEMA=ddl,
            QUESTION=record.question,
            HINT=record.hint or "",
        )
    if style in ("no_reasoning", "answer_only"):
        return render(
            templates.NO_REASONING_PROMPT,
            ADMIN_INSTRUCTIONS=ADMIN_INSTRUCTIONS,
            DATABASE_SCHEMA=ddl,
            QUESTION=record.question,
            HINT=record.hint or "",
        )
    return templates.grpo_prompt(ddl, record.question, record.hint)


def _self_correct(generator, record, ddl: str, bad_sql: str, error: str,
                  temperature: float, log_rewards: bool):
    prompt = render(
        CORRECTION_PROMPT,
        ADMIN_INSTRUCTIONS=ADMIN_INSTRUCTIONS,
        DATABASE_SCHEMA=ddl,
        QUESTION=record.question,
        HINT=record.hint or "",
        PREVIOUS_SQL=bad_sql,
        ERROR=error or "unknown error",
    )
    outputs = generator.generate(prompt, n=1, temperature=temperature)
    return outputs[0] if outputs else "", prompt


def run_inference(cfg: dict, records, out_dir: str, generator=None, evaluator=None,
                  log=_log) -> dict:
    inference_cfg = cfg.get("inference") or {}
    n_candidates = max(1, int(inference_cfg.get("num_candidates", 1)))
    temperature = float(inference_cfg.get("temperature", 0.0))
    selection = str(inference_cfg.get("selection", "first"))
    self_correct = bool(inference_cfg.get("self_correct", False))
    rounds = max(1, int(inference_cfg.get("self_correct_rounds", 1)))
    link_mode = inference_cfg.get("link_mode") or (cfg.get("linking") or {}).get("mode")
    if link_mode not in ("llm", "heuristic"):
        raise ValueError("inference requires llm or heuristic linking")
    timeout = float((cfg.get("executor") or {}).get("timeout_seconds", 15))
    log_rewards = bool(inference_cfg.get("log_rewards", True))

    generator = generator or build_generator(cfg, adapter_path=inference_cfg.get("adapter_path"))
    write_run_meta(out_dir, cfg, {
        "stage": "inference",
        "n_questions": len(records),
        "backend": generator.name,
        "link_mode": link_mode,
        "generator": generator.stats(),
    })
    predictions = JsonlWriter(os.path.join(out_dir, "predictions.jsonl"))
    prompts = JsonlWriter(os.path.join(out_dir, "prompts.jsonl"))

    payload_cache: dict[str, dict] = {}
    started = time.perf_counter()
    summary = {"questions": 0, "format_ok": 0, "sql_found": 0, "executable": 0,
               "self_corrected": 0, "errors": 0}
    try:
        for index, record in enumerate(records, start=1):
            if record.split not in payload_cache:
                payload_cache[record.split] = load_schema_artifact(record.split, cfg) or {}
            payload = payload_cache[record.split]
            if not payload:
                raise FileNotFoundError(
                    f"missing schema artefact for split {record.split!r}: "
                    f"run scripts/build_schema.py --split {record.split}"
                )
            entry = db_schema(payload, record.db_id)
            question_started = time.perf_counter()
            ddl, link = resolve_schema(record, entry, cfg, mode=link_mode)
            prompt = build_prompt_for_record(record, ddl, cfg)
            prompts.write({"qid": record.qid, "db_id": record.db_id, "prompt": prompt,
                           "link": {k: v for k, v in link.items() if k != "column_scores"}})

            try:
                outputs = generator.generate(prompt, n=n_candidates, temperature=temperature)
            except Exception as exc:  # noqa: BLE001 - one bad question must not kill a run
                outputs = []
                summary["errors"] += 1
                log(f"[infer] qid={record.qid} generation failed: {type(exc).__name__}: {exc}")

            parsed = [parse_completion(text) for text in outputs]
            db_file = bird.db_path(record.split, record.db_id, cfg)
            corrected = 0
            if self_correct and parsed:
                for _ in range(rounds):
                    bad = next((item for item in parsed
                                if not item.sql or not execute(item.sql, db_file,
                                                               timeout=timeout).ok), None)
                    if bad is None:
                        break
                    error = execute(bad.sql, db_file, timeout=timeout).error if bad.sql else "no sql"
                    text, correction_prompt = _self_correct(
                        generator, record, ddl, bad.sql, error or "", temperature, log_rewards)
                    if text:
                        parsed.append(parse_completion(text))
                        prompts.write({"qid": record.qid, "db_id": record.db_id,
                                       "prompt": correction_prompt, "kind": "self_correct"})
                        corrected += 1

            selected_index, select_info = select_candidate(parsed, db_file, strategy=selection,
                                                           timeout=timeout)
            selected = parsed[selected_index] if 0 <= selected_index < len(parsed) else None
            summary["questions"] += 1
            summary["self_corrected"] += corrected
            if selected is not None:
                summary["sql_found"] += 1 if selected.sql else 0
                summary["format_ok"] += 1 if selected.format_ok else 0
                if selected.sql and execute(selected.sql, db_file, timeout=timeout).ok:
                    summary["executable"] += 1

            rewards = None
            if log_rewards and evaluator is not None and selected is not None:
                from ..rewards.composite import context_for_record

                context = context_for_record(record, cfg, judge=evaluator.judge)
                rewards = evaluator.evaluate(context, selected.text).as_dict()

            predictions.write({
                "qid": record.qid,
                "db_id": record.db_id,
                "split": record.split,
                "difficulty": record.difficulty,
                "question": record.question,
                "hint": record.hint,
                "gold_sql": record.gold_sql,
                "pred_sql": selected.sql if selected else "",
                "reasoning": selected.reasoning if selected else "",
                "raw_output": (outputs[selected_index] if 0 <= selected_index < len(outputs) else "")[:4000],
                "format_ok": bool(selected.format_ok) if selected else False,
                "n_candidates": len(parsed),
                "selected_index": selected_index,
                "selection": select_info,
                "self_corrected": corrected,
                "link_tables": link.get("tables", []),
                "link_mode": link.get("mode"),
                "rewards": rewards,
                "seconds": round(time.perf_counter() - question_started, 3),
                "backend": generator.name,
            })
            if index % 5 == 0 or index == len(records):
                elapsed = time.perf_counter() - started
                log(f"[infer] {index}/{len(records)} questions, {elapsed:.1f}s, "
                    f"exec_ok={summary['executable']}")
    finally:
        predictions.close()
        prompts.close()

    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["backend"] = generator.name
    summary["generator"] = generator.stats()
    return summary
