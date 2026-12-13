"""GRPO training (paper Algorithm 1)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load, log, new_run_dir, records_for, seed_everything, write_run_meta  # noqa: E402
from rsql.llm.client import ChatClient  # noqa: E402
from rsql.llm.judge import build_judge  # noqa: E402
from rsql.rewards.composite import RewardEvaluator, check_weight_invariant  # noqa: E402
from rsql.training.dataset import build_training_examples  # noqa: E402
from rsql.training.grpo import GRPOTrainer  # noqa: E402


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--steps", type=int, default=None, help="stop after N optimiser steps")
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--prompt-limit", type=int, default=None, help="build prompts for N examples")
    parser.set_defaults(split="train")
    args = parser.parse_args()
    cfg = load(args)

    if cfg["rewards"]["judge"]["provider"] == "openai":
        missing = ChatClient(cfg).missing()
        if missing:
            parser.error(missing)
    grpo_cfg = cfg.setdefault("grpo", {})
    if args.group_size:
        grpo_cfg["group_size"] = args.group_size
    if args.max_new_tokens:
        grpo_cfg["max_new_tokens"] = args.max_new_tokens
    if args.steps:
        grpo_cfg["save_steps"] = grpo_cfg.get("save_steps") or args.steps

    ok, evidence = check_weight_invariant(cfg)
    log(f"reward invariant: ok={ok} {evidence}")
    if not ok:
        log("!! warning: an incorrect query could out-score a correct one with these weights")

    records = records_for(args, cfg)
    if not records:
        parser.error("no training records")
    if args.prompt_limit:
        records = records[: args.prompt_limit]
    seed_everything(int((cfg.get("run") or {}).get("seed", 42)))
    log(f"building prompts for {len(records)} examples (link mode "
        f"{(cfg.get('linking') or {}).get('mode')})")
    examples = build_training_examples(records, cfg, log=log)

    run_dir = new_run_dir(args, cfg, default_tag="grpo")
    write_run_meta(run_dir, cfg, {"stage": "run_grpo", "n_examples": len(examples)})
    log(f"run dir: {run_dir}")

    judge = build_judge(cfg, cache_path=os.path.join(run_dir, "judge_cache.jsonl"),
                        client=ChatClient(cfg) if
                        ((cfg.get("rewards") or {}).get("judge") or {}).get("provider") == "openai"
                        else None)
    evaluator = RewardEvaluator(cfg, judge=judge)
    trainer = GRPOTrainer(cfg, examples, run_dir, judge=judge, evaluator=evaluator)
    stats = trainer.train(max_steps=args.steps, log=log)
    if stats.get("steps"):
        trainer.save("final", log=log)
    log(f"grpo finished: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
