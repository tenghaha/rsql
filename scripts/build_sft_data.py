"""Build the direct-SQL SFT dataset (prompt + gold SQL in a ```sql fence)."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load, log, records_for  # noqa: E402
from rsql.training.dataset import build_sft_examples  # noqa: E402


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--keep-broken-gold", action="store_true",
                        help="keep examples whose gold SQL fails to execute")
    args = parser.parse_args()
    cfg = load(args)
    records = records_for(args, cfg)
    examples = build_sft_examples(records, cfg, exclude_failed_gold=not args.keep_broken_gold, log=log)

    path = os.path.join(cfg["paths"]["artifacts"], "sft", f"{args.split}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for example in examples:
            fh.write(json.dumps(example, ensure_ascii=False) + "\n")
    log(f"wrote {path}: {len(examples)} examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
