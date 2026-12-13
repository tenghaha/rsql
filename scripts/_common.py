"""Shared CLI plumbing for the scripts in this directory."""

from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsql.config import load_config, set_dotted  # noqa: E402
from rsql.data import bird  # noqa: E402
from rsql.logging_utils import build_run_dir, log, write_run_meta  # noqa: E402

__all__ = ["base_parser", "load", "records_for", "new_run_dir", "seed_everything", "log",
           "write_run_meta", "set_dotted"]


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=None, help="experiment YAML (default: configs/base.yaml)")
    parser.add_argument("--split", default="dev", choices=["dev", "minidev", "train"])
    parser.add_argument("--limit", type=int, default=None, help="max questions (required unless --allow-full)")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--db", default=None, help="restrict to one database id")
    parser.add_argument("--difficulty", default=None, help="simple | moderate | challenging")
    parser.add_argument("--allow-full", action="store_true",
                        help="lift the run-size gate (full runs need 8xH100; do not use here)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", default="", help="suffix for the run directory name")
    parser.add_argument("--out", default=None, help="explicit output directory")
    parser.add_argument("--link-mode", default=None, choices=["llm", "heuristic", "gold", "union", "none"])
    parser.add_argument("--judge", default=None, choices=["mock", "openai"])
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a dotted config key, e.g. --set grpo.group_size=2")
    return parser


def _parse_overrides(pairs: list[str]) -> dict:
    overrides: dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects KEY=VALUE, got {pair!r}")
        key, value = pair.split("=", 1)
        try:
            parsed = _literal(value)
        except ValueError:
            parsed = value
        set_dotted(overrides, key.strip(), parsed)
    return overrides


def _literal(value: str):
    text = value.strip()
    lowered = text.lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if lowered in ("none", "null"):
        return None
    if lowered.startswith("[") and lowered.endswith("]"):
        inner = text[1:-1].strip()
        return [_literal(item) for item in inner.split(",")] if inner else []
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        raise


def load(args) -> dict:
    overrides = _parse_overrides(getattr(args, "set", []) or [])
    if getattr(args, "link_mode", None):
        set_dotted(overrides, "linking.mode", args.link_mode)
    if getattr(args, "judge", None):
        set_dotted(overrides, "rewards.judge.provider", args.judge)
    if getattr(args, "seed", None) is not None:
        set_dotted(overrides, "run.seed", args.seed)
    cfg = load_config(args.config, overrides=overrides)
    if getattr(args, "allow_full", False):
        cfg.setdefault("run", {})["allow_full"] = True
    return cfg


def records_for(args, cfg: dict):
    all_records = bird.load_questions(args.split, cfg)
    limit = args.limit
    if limit is None:
        limit = int((cfg.get("run") or {}).get("limit", 5))
    bird.guard_full(limit, bool(getattr(args, "allow_full", False)), what="load")
    return bird.select_records(all_records, limit=limit, offset=args.offset,
                               db_id=args.db, difficulty=args.difficulty)


def new_run_dir(args, cfg: dict, default_tag: str = "") -> str:
    if getattr(args, "out", None):
        os.makedirs(args.out, exist_ok=True)
        return args.out
    base = os.path.join(cfg["paths"]["outputs"], "runs")
    tag = args.tag or default_tag
    return build_run_dir(base, tag=tag)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # noqa: BLE001 - numpy is optional for seeding
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001 - torch is optional for offline scripts
        pass
