"""Build STaR-SFT data: teacher traces kept only when their SQL executes correctly."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load, log, records_for  # noqa: E402
from rsql.llm.client import ChatClient  # noqa: E402
from rsql.training.star import build_star_examples, write_star_dataset  # noqa: E402


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--teacher", default=None, choices=["llm", "mock"])
    args = parser.parse_args()
    cfg = load(args)

    teacher = args.teacher or (cfg.get("star") or {}).get("teacher") or "llm"
    client = ChatClient(cfg) if teacher == "llm" else None
    if teacher == "llm" and client is not None and not client.available():
        log(f"!! {client.missing()}")
    records = records_for(args, cfg)
    examples, stats = build_star_examples(records, cfg, teacher=teacher, client=client, log=log)

    path = os.path.join(cfg["paths"]["artifacts"], "star", f"{args.split}.jsonl")
    write_star_dataset(examples, path)
    with open(os.path.join(cfg["paths"]["artifacts"], "star", f"{args.split}_stats.json"),
              "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)
    log(f"wrote {path}: {len(examples)} accepted / {stats['rejected']} rejected "
        f"({stats['attempts']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
