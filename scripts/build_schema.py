"""Build the schema artefact for a BIRD split (tables + descriptions + sampled values).

``--limit N`` here means "the databases used by the first N questions of the split", which is
what a smoke run actually needs; a partial build **merges** into the existing artefact, so a
2-database smoke can never shrink a full 11-database build. With ``--allow-full`` and no limit the artefact is
rebuilt from scratch.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import run_limit, base_parser, load, log  # noqa: E402
from rsql.data import bird  # noqa: E402
from rsql.data.schema_build import (  # noqa: E402
    build_split_schema,
    merge_split_schema,
    write_split_schema,
)


def main() -> int:
    parser = base_parser(__doc__)
    args = parser.parse_args()
    cfg = load(args)

    args.limit = run_limit(args, cfg)
    partial = bool(args.db or args.limit)
    db_ids: list[str] | None = None
    if args.db:
        db_ids = [args.db]
    elif args.limit:
        questions = bird.load_questions(args.split, cfg)
        seen: list[str] = []
        for record in questions[:args.limit]:
            if record.db_id not in seen:
                seen.append(record.db_id)
        db_ids = seen
        log(f"limiting to the {len(db_ids)} databases needed by the first {args.limit} questions")

    log(f"building schema for split={args.split}")
    payload = build_split_schema(args.split, cfg, db_ids=db_ids, log=log)
    if partial:
        payload = merge_split_schema(payload, args.split, cfg, log=log)
    path = write_split_schema(payload, args.split, cfg)
    stats = payload["stats"]
    log(f"wrote {path}: {stats['databases']} dbs / {stats['tables']} tables / "
        f"{stats['columns']} columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
