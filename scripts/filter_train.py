"""Filter the BIRD train split the way section 4.1 describes (9,428 -> 8,026).

The paper drops samples flagged as incorrect by *both* Gemini-2.0-flash and GPT-4o. This
script implements the shape of that step with whatever OpenAI-compatible models the ``.env``
exposes (two model names, two independent calls) and caches every verdict. Run it with
``--limit`` for a sanity check; the full pass is a long API job and is not part of the local
validation.

Verdict protocol: for each question the judge sees the gold SQL and answers
``{"correct": true|false, "reason": "..."}``. A sample is dropped only when both models say
``false`` -- the paper's conjunction, which is deliberately conservative.
"""

from __future__ import annotations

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

Respond with JSON only: {{"correct": true, "reason": "..."}}"""


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--models", default=None,
                        help="comma separated model names, default: OPENAI_API_MODEL twice")
    parser.add_argument("--max-calls", type=int, default=100,
                        help="hard cap on API calls for this invocation")
    args = parser.parse_args()
    cfg = load(args)

    from rsql.data.schema_build import db_schema, load_schema_artifact
    from rsql.linking.link import resolve_schema

    models = [m.strip() for m in (args.models or "").split(",") if m.strip()]
    if not models:
        primary = ChatClient(cfg)
        if not primary.available():
            log(f"!! {primary.missing()}")
            return 2
        models = [primary.model, primary.model]

    clients = []
    for name in models:
        client = ChatClient(cfg)
        client.model = name
        clients.append(client)

    records = records_for(args, cfg)
    payload = load_schema_artifact("train", cfg) or load_schema_artifact(args.split, cfg) or {}
    if not payload:
        log("!! no schema artefact; run scripts/build_schema.py --split train")
        return 2

    out_path = os.path.join(cfg["paths"]["artifacts"], "train_filter.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    calls = 0
    kept = dropped = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for record in records:
            entry = db_schema(payload, record.db_id)
            ddl, _ = resolve_schema(record, entry, cfg, mode="union")
            prompt = PROMPT.replace("{DATABASE_SCHEMA}", ddl).replace("{QUESTION}", record.question) \
                .replace("{HINT}", record.hint or "").replace("{GOLD_SQL}", record.gold_sql)
            verdicts = []
            for client in clients:
                if calls >= args.max_calls:
                    break
                result = client.chat(prompt=prompt, temperature=0.0, max_tokens=200)
                calls += 1
                parsed = extract_json(result.content or "")
                verdicts.append(bool(parsed.get("correct", True)) if isinstance(parsed, dict) else True)
            keep = any(verdicts) if verdicts else True
            kept += int(keep)
            dropped += int(not keep)
            fh.write(json.dumps({"qid": record.qid, "db_id": record.db_id,
                                 "verdicts": verdicts, "keep": keep}, ensure_ascii=False) + "\n")
            log(f"  qid={record.qid} verdicts={verdicts} keep={keep}")
    log(f"kept {kept}, dropped {dropped}, api calls {calls} -> {out_path}")
    if calls >= args.max_calls:
        log("!! stopped at --max-calls; results are partial")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
