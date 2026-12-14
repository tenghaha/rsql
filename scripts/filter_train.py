"""Review BIRD train samples twice using FILTER_1_API_* and FILTER_2_API_*.
Drop a sample only when both reviews reject it (paper section 4.1).
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load, log, records_for  # noqa: E402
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


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--max-calls", type=int, default=100,
                        help="maximum logical reviews (transport retries excluded)")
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

    if args.max_calls < 2 * len(records):
        parser.error("insufficient --max-calls for two reviews per question")
    out_path = args.out or os.path.join(cfg["paths"]["artifacts"], "train_filter.jsonl")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    max_tokens = int(cfg.get("llm", {}).get("max_tokens", 2048))
    calls = 0
    kept = dropped = 0
    if os.path.exists(out_path):
        parser.error(f"{out_path} exists. Choose a new --out path")
    if not records:
        parser.error("no records selected")
    with ExitStack() as stack:
        fh = None
        for record in records:
            entry = db_schema(payload, record.db_id)
            ddl = render_ddl(entry)
            prompt = PROMPT.replace("{DATABASE_SCHEMA}", ddl).replace("{QUESTION}", record.question) \
                .replace("{HINT}", record.hint or "").replace("{GOLD_SQL}", record.gold_sql)
            verdicts = []
            for index, client in enumerate(clients, 1):
                result = client.chat(prompt=prompt, temperature=0.0, max_tokens=max_tokens)
                calls += 1
                parsed = extract_json(result.content or "")
                if (not result.ok or result.extra.get("finish_reason") == "length"
                        or not isinstance(parsed, dict) or type(parsed.get("correct")) is not bool):
                    reason = result.error or ("truncated" if result.extra.get("finish_reason") == "length"
                                              else "invalid JSON")
                    parser.error(f"reviewer {index}, qid={record.qid}: {reason}. "
                                 "Check API settings or increase --set llm.max_tokens=4096")
                verdicts.append(parsed["correct"])
            keep = any(verdicts)
            kept += int(keep)
            dropped += int(not keep)
            if fh is None:
                fh = stack.enter_context(open(out_path, "x", encoding="utf-8"))
            fh.write(json.dumps({"qid": record.qid, "db_id": record.db_id,
                                 "verdicts": verdicts, "keep": keep}, ensure_ascii=False) + "\n")
            fh.flush()
            log(f"  qid={record.qid} verdicts={verdicts} keep={keep}")
    log(f"kept {kept}, dropped {dropped}, api calls {calls} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
