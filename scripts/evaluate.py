"""Evaluate a predictions file (EX + Table-1 diagnostics) and write a markdown report."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load, log  # noqa: E402
from rsql.evaluation.ex import load_predictions, write_details  # noqa: E402
from rsql.evaluation.metrics import evaluate_and_aggregate  # noqa: E402
from rsql.evaluation.report import render_error_cases, render_report, write_report  # noqa: E402


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--records", required=True, help="predictions.jsonl from run_inference")
    parser.add_argument("--report", default=None, help="markdown output path")
    parser.add_argument("--details", default=None, help="details json output path")
    parser.add_argument("--error-cases", type=int, default=5)
    args = parser.parse_args()
    cfg = load(args)

    predictions = load_predictions(args.records)
    if args.limit is not None:
        predictions = predictions[: args.limit]
    if not predictions:
        log("!! no predictions found")
        return 2

    details, result = evaluate_and_aggregate(predictions, cfg)
    run_dir = os.path.dirname(os.path.abspath(args.records))
    report_path = args.report or os.path.join(run_dir, "report.md")
    details_path = args.details or os.path.join(run_dir, "eval_details.json")

    notes = [
        f"EX 口径：`{(cfg.get('executor') or {}).get('mode', 'multiset')}`"
        "（multiset = 论文的 exact row match；set = BIRD 官方榜单口径）",
        f"Schema linking：`{predictions[0].get('link_mode')}`；"
        "`gold` 对应论文的 filtered-schema EX",
        "本机为限量验证，数字不可与论文表 2 直接比较",
    ]
    text = render_report(result, title=f"评测报告 · {args.split}", source=os.path.abspath(args.records),
                         notes=notes)
    text += "\n" + render_error_cases(details, limit=args.error_cases)
    write_report(text, report_path)
    write_details(details, details_path)
    overall = result["overall"]
    log(f"EX={overall['ex']:.4f} ({overall['n']} 题) exec_rate={overall['exec_rate']:.4f} "
        f"schema_J={overall['schema_jaccard']:.4f} ngram_J={overall['ngram_jaccard']:.4f}")
    log(f"report: {report_path}")
    log(f"details: {details_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
