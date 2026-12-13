"""SFT baseline training (direct SQL prediction or STaR traces)."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load, log, new_run_dir, seed_everything, write_run_meta  # noqa: E402
from rsql.training.sft import SFTTrainer  # noqa: E402


def _load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--data", required=True, help="jsonl from build_sft_data.py or build_star_data.py")
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()
    cfg = load(args)

    examples = _load_jsonl(args.data)
    if args.limit:
        examples = examples[: args.limit]
    if not examples:
        log("!! empty dataset")
        return 2
    seed_everything(int((cfg.get("run") or {}).get("seed", 42)))

    run_dir = new_run_dir(args, cfg, default_tag="sft")
    write_run_meta(run_dir, cfg, {"stage": "run_sft", "data": os.path.abspath(args.data),
                                  "n_examples": len(examples)})
    log(f"run dir: {run_dir} ({len(examples)} examples)")
    trainer = SFTTrainer(cfg, examples, run_dir)
    stats = trainer.train(max_steps=args.steps, log=log)
    if stats.get("steps"):
        trainer.save("final", log=log)
    log(f"sft finished: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
