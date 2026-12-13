"""Run directories and JSONL logging.

Every run gets ``outputs/runs/<yyyymmdd_HHMMSS_ffffff>[_<tag>]/`` plus a ``run.json``
holding the resolved config, so any number in a report can be traced back to a command.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import sys
import time

__all__ = ["build_run_dir", "JsonlWriter", "write_run_meta", "now_stamp", "log"]


def now_stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def build_run_dir(base: str, tag: str = "") -> str:
    name = now_stamp() + (f"_{tag}" if tag else "")
    path = os.path.join(base, name)
    os.makedirs(path, exist_ok=False)
    return path


def write_run_meta(run_dir: str, cfg: dict, extra: dict | None = None) -> str:
    meta = {
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "argv": sys.argv,
        "config_path": cfg.get("_config_path"),
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
    }
    if extra:
        meta.update(extra)
    path = os.path.join(run_dir, "run.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return path


class JsonlWriter:
    """Append-only JSONL writer that flushes every record."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    def write(self, record: dict) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001 - closing twice is harmless
            pass

    def __enter__(self) -> "JsonlWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def log(message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)
