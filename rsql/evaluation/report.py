"""Markdown reports for evaluation runs."""

from __future__ import annotations

import os

__all__ = ["render_report", "write_report", "render_error_cases"]

PAPER_REFERENCE = {
    "Qwen2.5-coder-3B": {"ex": 45.17, "fs_ex": 48.17},
    "Qwen2.5-coder-3B SFT": {"ex": 55.90, "fs_ex": 63.62},
    "Qwen2.5-coder-3B(all rewards)": {"ex": 58.67, "fs_ex": 65.31},
}


def _pct(value: float) -> str:
    return f"{100.0 * value:.2f}"


def render_report(result: dict, title: str = "Evaluation", source: str = "",
                  notes: list[str] | None = None) -> str:
    overall = result["overall"]
    meta = result.get("meta") or {}
    lines = [f"# {title}", ""]
    if source:
        lines += [f"- 记录：`{source}`"]
    if meta.get("backend"):
        lines.append(f"- 推理后端：`{meta['backend']}`"
                     + ("（mock = 只验证管线，不代表模型能力）" if meta["backend"] == "mock" else ""))
    if meta.get("link_mode"):
        lines.append(f"- Schema linking：`{meta['link_mode']}`"
                     + ("（gold = 论文的 filtered-schema 口径）" if meta["link_mode"] == "gold" else ""))
    if meta.get("n_candidates"):
        lines.append(f"- 候选数/题：{meta['n_candidates']:.2f}")
    lines += ["", "## 总体", "",
              "| 指标 | 值 |", "|---|---|",
              f"| 题目数 | {overall['n']} |",
              f"| **EX (%)** | **{_pct(overall['ex'])}** |",
              f"| 可执行率 (%) | {_pct(overall['exec_rate'])} |",
              f"| 语法通过 (%) | {_pct(overall['syntax_rate'])} |",
              f"| 格式合规 (%) | {_pct(overall['format_rate'])} |",
              f"| Schema Jaccard (%) | {_pct(overall['schema_jaccard'])} |",
              f"| N-gram Jaccard (%) | {_pct(overall['ngram_jaccard'])} |",
              f"| gold 无法执行 | {overall['gold_exec_failed']} |",
              ""]

    if result.get("by_difficulty"):
        lines += ["## 分层（BIRD 难度）", "", "| 难度 | n | EX (%) | 可执行 (%) | Schema J (%) | N-gram J (%) |",
                  "|---|---|---|---|---|---|"]
        for name, bucket in result["by_difficulty"].items():
            lines.append(
                f"| {name} | {bucket['n']} | {_pct(bucket['ex'])} | {_pct(bucket['exec_rate'])} "
                f"| {_pct(bucket['schema_jaccard'])} | {_pct(bucket['ngram_jaccard'])} |"
            )
        lines.append("")

    if result.get("by_db"):
        lines += ["## 分库", "", "| 数据库 | n | EX (%) | 可执行 (%) |", "|---|---|---|---|"]
        for name, bucket in sorted(result["by_db"].items(), key=lambda item: item[1]["ex"]):
            lines.append(f"| {name} | {bucket['n']} | {_pct(bucket['ex'])} "
                         f"| {_pct(bucket['exec_rate'])} |")
        lines.append("")

    lines += ["## 与论文表 2 的参照", "",
              "| 配置 | 论文 EX (%) | 论文 filtered-schema EX (%) |", "|---|---|---|"]
    for name, ref in PAPER_REFERENCE.items():
        lines.append(f"| {name} | {ref['ex']:.2f} | {ref['fs_ex']:.2f} |")
    lines += ["", "> 论文数字来自 8×H100 上的全量训练；本机只做限量验证，"
                  "两者不可直接比较（见 `docs/08-reproduction-status.md`）。", ""]

    if notes:
        lines += ["## 说明", ""] + [f"- {note}" for note in notes] + [""]
    return "\n".join(lines)


def render_error_cases(details: list[dict], limit: int = 5) -> str:
    failures = [row for row in details if not row["ex"]]
    if not failures:
        return ""
    lines = [f"## 失败样例（前 {min(limit, len(failures))} 条）", ""]
    for row in failures[:limit]:
        lines += [
            f"### qid {row['qid']}（{row['db_id']}, {row['difficulty'] or '-'}）",
            "```sql",
            "-- predicted",
            (row["pred_sql"] or "<empty>")[:600],
            "-- gold",
            (row["gold_sql"] or "")[:600],
            "```",
            f"- 可执行：{row['exec_ok']}；错误：{row['error']}；"
            f"schema J={row['schema_jaccard']}；n-gram J={row['ngram_jaccard']}",
            "",
        ]
    return "\n".join(lines)


def write_report(text: str, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path
