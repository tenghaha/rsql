"""Run inference over a split: schema linking -> generation -> (self-correction) -> selection."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load, log, new_run_dir, records_for, seed_everything, write_run_meta  # noqa: E402
from rsql.inference.generator import build_generator  # noqa: E402
from rsql.inference.pipeline import run_inference  # noqa: E402


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--backend", default=None, choices=["hf", "openai", "mock"])
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory")
    parser.add_argument("--num-candidates", type=int, default=None)
    parser.add_argument("--selection", default=None, choices=["first", "exec_first", "exec_vote"])
    parser.add_argument("--self-correct", action="store_true")
    parser.add_argument("--no-rewards", action="store_true", help="skip reward logging")
    args = parser.parse_args()
    cfg = load(args)

    inference_cfg = cfg.setdefault("inference", {})
    if args.backend:
        inference_cfg["backend"] = args.backend
    if args.adapter:
        inference_cfg["adapter_path"] = args.adapter
    if args.num_candidates:
        inference_cfg["num_candidates"] = args.num_candidates
    if args.selection:
        inference_cfg["selection"] = args.selection
    if args.self_correct:
        inference_cfg["self_correct"] = True
    if args.no_rewards:
        inference_cfg["log_rewards"] = False

    records = records_for(args, cfg)
    seed_everything(int((cfg.get("run") or {}).get("seed", 42)))
    run_dir = new_run_dir(args, cfg, default_tag=f"infer_{args.split}")
    write_run_meta(run_dir, cfg, {"stage": "run_inference", "n_questions": len(records)})
    log(f"run dir: {run_dir}")

    evaluator = None
    if inference_cfg.get("log_rewards", True):
        from rsql.llm.judge import build_judge
        from rsql.rewards.composite import RewardEvaluator

        judge_cfg = ((cfg.get("rewards") or {}).get("judge") or {})
        cache = os.path.join(run_dir, "judge_cache.jsonl") if judge_cfg.get("cache", True) else None
        judge = build_judge(cfg, cache_path=cache)
        evaluator = RewardEvaluator(cfg, judge=judge)

    generator = build_generator(cfg, adapter_path=inference_cfg.get("adapter_path"))
    log(f"backend={generator.name} link_mode={inference_cfg.get('link_mode') or (cfg.get('linking') or {}).get('mode')}")
    summary = run_inference(cfg, records, run_dir, generator=generator, evaluator=evaluator, log=log)
    log(f"done: {summary}")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
