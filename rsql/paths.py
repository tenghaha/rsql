"""Project paths and split-aware dataset paths."""

from __future__ import annotations

import os

__all__ = [
    "PROJECT_ROOT",
    "ARTIFACTS_DIR",
    "OUTPUTS_DIR",
    "MODELS_DIR",
    "SPLIT_KEYS",
    "resolve",
    "expand",
]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

#: canonical split names used everywhere (config keys under ``split:``)
SPLIT_KEYS = ("dev", "minidev", "train")


def resolve(path: str, base: str | None = None) -> str:
    """Absolute path; relative paths resolve against the project root."""
    if not path:
        return path
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(base or PROJECT_ROOT, path))


def expand(template: str, mapping: dict[str, str]) -> str:
    """Expand ``{name}`` placeholders in a config path template."""
    out = template
    for key, value in mapping.items():
        out = out.replace("{" + key + "}", str(value))
    return out
