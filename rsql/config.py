"""Config loading: a base YAML + an experiment YAML, plus ``.env`` for secrets.

Configuration rules:

* every experiment file is a recursive override of ``configs/base.yaml``;
* ``paths.bird_root`` etc. may be absolute, and split file paths use ``{bird_root}``;
* secrets never live in YAML -- only env-var *names* do, resolved at call time.
"""

from __future__ import annotations

import copy
import os

import yaml

from . import paths

__all__ = ["load_config", "load_env", "get_dotted", "set_dotted", "CONFIG_DIR"]

CONFIG_DIR = os.path.join(paths.PROJECT_ROOT, "configs")

_ENV_CANDIDATES = (os.path.join(paths.PROJECT_ROOT, ".env"),)


def load_env(paths_to_try: tuple[str, ...] | None = None) -> list[str]:
    """Load ``KEY=VALUE`` pairs into ``os.environ`` without overriding existing ones."""
    loaded: list[str] = []
    for path in paths_to_try or _ENV_CANDIDATES:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
                    loaded.append(key)
    return loaded


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def get_dotted(cfg: dict, dotted: str, default=None):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_dotted(cfg: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def load_config(path: str | None = None, overrides: dict | None = None) -> dict:
    """Load ``configs/base.yaml`` merged with ``path`` (and ``overrides``)."""
    base_path = os.path.join(CONFIG_DIR, "base.yaml")
    with open(base_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    cfg["_config_path"] = os.path.abspath(path) if path else None
    load_env()
    for env, key in (("BIRD_ROOT", "paths.bird_root"), ("MODEL_PATH", "model.path")):
        if os.getenv(env) and get_dotted(overrides or {}, key) is None:
            set_dotted(cfg, key, os.environ[env])
    _resolve_paths(cfg)
    return cfg


def _resolve_paths(cfg: dict) -> None:
    path_cfg = cfg.setdefault("paths", {})
    path_cfg["root"] = paths.PROJECT_ROOT
    for key in ("bird_root", "artifacts", "outputs", "models"):
        if path_cfg.get(key):
            path_cfg[key] = paths.resolve(path_cfg[key])
    path_cfg.setdefault("artifacts", paths.ARTIFACTS_DIR)
    path_cfg.setdefault("outputs", paths.OUTPUTS_DIR)
    path_cfg.setdefault("models", paths.MODELS_DIR)

    mapping = {"bird_root": path_cfg["bird_root"]}
    for name, entry in (cfg.get("split") or {}).items():
        if not isinstance(entry, dict):
            continue
        for key in ("questions", "tables", "databases"):
            if entry.get(key):
                entry[key] = paths.resolve(paths.expand(entry[key], mapping))

    model_cfg = cfg.setdefault("model", {})
    if model_cfg.get("path"):
        model_cfg["path"] = paths.resolve(model_cfg["path"])
