"""Review BIRD train samples twice using FILTER_1_API_* and FILTER_2_API_*.
Drop a sample only when both reviews reject it (paper section 4.1).
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load, log, records_for, valid_review  # noqa: E402
from rsql.llm.client import ChatClient, extract_json  # noqa: E402

PROMPT = """You are a database expert reviewing a Text-to-SQL benchmark sample.
Decide whether the gold SQL query truly answers the question for the given schema.
Report "correct": false only when the query is clearly wrong (wrong table/column, missing
condition, wrong aggregation, or it cannot answer the question at all).

[Schema]
{DATABASE_SCHEMA}

[Question]
{QUESTION}

[Hint]
{HINT}

[Gold SQL]
{GOLD_SQL}

Respond with JSON only: {"correct": true, "reason": "..."}"""


def build_reviewers(cfg: dict) -> list[ChatClient]:
    clients = []
    for index in (1, 2):
        prefix = f"FILTER_{index}_API_"
        settings = {
            **cfg.get("llm", {}),
            "retries": 1,  # review() owns the three-attempt budget, including transport errors
            "api_key_env": prefix + "KEY",
            "base_url_env": prefix + "BASE",
            "model_env": prefix + "MODEL",
        }
        client = ChatClient({"llm": settings})
        missing = client.missing()
        if missing:
            raise ValueError(missing)
        clients.append(client)
    return clients


def lock_output(fh):
    if os.name == "posix":
        import fcntl

        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)


def resume_position(fh, records):
    """Validate a complete ordered prefix before any API requests or writes."""
    completed = kept = skipped = 0
    for line_no, line in enumerate(fh, 1):
        try:
            row = json.loads(line)
            record = records[completed]
            valid = (line.endswith("\n") and valid_review(row)
                     and (row["qid"], row["db_id"]) == (record.qid, record.db_id))
        except (IndexError, KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(f"line {line_no} is incomplete or does not match the selected records")
        completed += 1
        kept += int(row["keep"])
        skipped += int(row.get("status") == "skipped")
    return completed, kept, skipped


def review(client, prompt, max_tokens, label):
    """Retry only the affected reviewer. Never use a partial verdict."""
    ceiling = max(max_tokens, 8192)
    for attempt in range(3):
        result = client.chat(prompt=prompt, temperature=0.0, max_tokens=max_tokens)
        truncated = result.extra.get("finish_reason") == "length"
        if result.error:
            reason = "request_failed"
        elif truncated:
            reason = "truncated"
        else:
            parsed = extract_json(result.content or "")
            if isinstance(parsed, dict) and type(parsed.get("correct")) is bool:
                return parsed["correct"], attempt + 1, None
            reason = "invalid_json"
        if attempt == 2:
            return None, 3, reason
        if result.error:
            time.sleep(2 ** attempt)
        else:
            max_tokens = min(ceiling, max_tokens * 2)
        log(f"{label}: {reason}, retry {attempt + 1}/2 with max_tokens={max_tokens}")


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--resume", action="store_true",
                        help="validate and append to an existing ordered review file")
    parser.add_argument("--max-calls", type=int, default=100,
                        help="maximum new logical reviews (retries excluded)")
    parser.set_defaults(split="train")
    args = parser.parse_args()
    if args.train_filter:
        parser.error("--train-filter is an input to training, not to filter_train.py")
    if args.split != "train":
        parser.error("filtering requires train")
    cfg = load(args)

    from rsql.data.schema_build import db_schema, load_schema_artifact
    from rsql.data.ddl import render_ddl

    try:
        clients = build_reviewers(cfg)
    except ValueError as exc:
        parser.error(str(exc))

    records = records_for(args, cfg)
    payload = load_schema_artifact("train", cfg)
    if not payload:
        log("!! no schema artefact; run scripts/build_schema.py --split train")
        return 2

    out_path = args.out or os.path.join(cfg["paths"]["artifacts"], "train_filter.jsonl")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    max_tokens = int(cfg.get("llm", {}).get("max_tokens", 2048))
    if not records or max_tokens <= 0:
        parser.error("select records and set llm.max_tokens to a positive number")
    reviews = attempts = 0
    with ExitStack() as stack:
        fh = None
        completed = kept = skipped = 0
        if args.resume:
            try:
                fh = stack.enter_context(open(out_path, "r+", encoding="utf-8"))
                lock_output(fh)
                completed, kept, skipped = resume_position(fh, records)
                fh.seek(0, os.SEEK_END)
            except (OSError, ValueError) as exc:
                parser.error(f"cannot resume {out_path}: {exc}")
            log(f"verified {completed} completed records, remaining={len(records) - completed}")
        elif os.path.exists(out_path):
            parser.error(f"{out_path} exists. Use --resume or choose a new --out path")
        required = 2 * (len(records) - completed)
        if args.max_calls < required:
            parser.error(f"remaining records require --max-calls >= {required}")
        dropped = completed - kept - skipped
        for record in records[completed:]:
            entry = db_schema(payload, record.db_id)
            ddl = render_ddl(entry)
            prompt = PROMPT.replace("{DATABASE_SCHEMA}", ddl).replace("{QUESTION}", record.question) \
                .replace("{HINT}", record.hint or "").replace("{GOLD_SQL}", record.gold_sql)
            verdicts = []
            row = {"qid": record.qid, "db_id": record.db_id, "verdicts": verdicts}
            for index, client in enumerate(clients, 1):
                vote, count, reason = review(client, prompt, max_tokens, f"reviewer {index}, qid={record.qid}")
                reviews += 1
                attempts += count
                if vote is None:
                    row.update(status="skipped", failed_reviewer=index, reason=reason, keep=False)
                    skipped += 1
                    log(f"qid={record.qid} skipped: reviewer {index}, {reason} after {count} attempts")
                    break
                verdicts.append(vote)
            else:
                row["keep"] = any(verdicts)
                kept += int(row["keep"])
                dropped += int(not row["keep"])
                log(f"  qid={record.qid} verdicts={verdicts} keep={row['keep']}")
            if fh is None:
                fh = stack.enter_context(open(out_path, "x", encoding="utf-8"))
                lock_output(fh)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
    log(f"kept {kept}, dropped {dropped}, skipped {skipped}, "
        f"new reviews {reviews}, attempts {attempts} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
