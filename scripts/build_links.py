"""Pre-compute schema linking for a split (cached in ``artifacts/links``)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load, log, records_for  # noqa: E402
from rsql.data.schema_build import db_schema, load_schema_artifact  # noqa: E402
from rsql.linking.cache import LinkStore  # noqa: E402
from rsql.linking.link import link_record  # noqa: E402
from rsql.llm.client import ChatClient  # noqa: E402


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--mode", default=None, choices=["llm", "heuristic", "gold", "union"])
    args = parser.parse_args()
    cfg = load(args)
    mode = args.mode or (cfg.get("linking") or {}).get("mode") or "heuristic"
    records = records_for(args, cfg)

    payload = load_schema_artifact(args.split, cfg)
    if payload is None:
        log(f"!! no schema artefact for {args.split}; run scripts/build_schema.py first")
        return 2

    client = None
    if mode in ("llm", "union"):
        client = ChatClient(cfg)
        if not client.available():
            if mode == "llm":
                parser.error(client.missing())
            log("No LLM configured. Using heuristic + gold for training.")
            client = None

    store = LinkStore(cfg, args.split, mode, tag=(client.model if client else "offline"))
    covered = 0
    for record in records:
        entry = db_schema(payload, record.db_id)
        result = link_record(record, entry, cfg, client=client, store=store, mode=mode)
        covered += 1
        log(f"  qid={record.qid} db={record.db_id} mode={result.get('mode')} "
            f"tables={len(result.get('tables') or [])} columns={len(result.get('columns') or [])}")
    path = store.flush()
    log(f"{covered} questions linked -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
