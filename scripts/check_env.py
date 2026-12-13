"""Environment self-check: stack versions, GPU budget, BIRD data, model weights.

Run this first on a new machine::

    conda run -n rsql python scripts/check_env.py
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsql.config import load_config  # noqa: E402

PACKAGES = ["torch", "transformers", "peft", "accelerate", "sqlglot", "yaml",
            "requests", "pytest"]


def _version(module: str) -> str:
    try:
        mod = importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001 - report, do not crash
        return f"MISSING ({type(exc).__name__})"
    return str(getattr(mod, "__version__", "?"))


def check_packages() -> bool:
    ok = True
    print("== packages")
    for name in PACKAGES:
        version = _version(name)
        flag = "ok " if not version.startswith("MISSING") else "!! "
        if version.startswith("MISSING"):
            ok = False
        print(f"  {flag}{name:14s} {version}")
    return ok


def check_gpu() -> bool:
    print("== gpu")
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"  !! torch import failed: {exc}")
        return False
    print(f"  torch {torch.__version__}  cuda_build={torch.version.cuda}")
    if not torch.cuda.is_available():
        print("  !! CUDA not available (CPU-only torch?)")
        return False
    capability = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info()
    print(f"  device: {torch.cuda.get_device_name(0)}  capability={capability}")
    print(f"  vram: {free/1e9:.2f} GB free / {total/1e9:.2f} GB total")
    if free / 1e9 < 3.0:
        print("  !! less than 3 GB free: close other GPU apps before training")
    return capability >= (8, 0)


def check_data(cfg: dict) -> bool:
    print("== BIRD data")
    ok = True
    for split, entry in (cfg.get("split") or {}).items():
        if split == "minidev":
            continue
        for key in ("questions", "tables", "databases"):
            path = entry.get(key)
            exists = bool(path) and os.path.exists(path)
            ok = ok and exists
            print(f"  {'ok ' if exists else '!! '}{split}.{key}: {path}")
    return ok


def check_models(cfg: dict) -> bool:
    print("== model weights")
    from pathlib import Path
    root = Path(cfg["model"]["path"])
    print(root)
    return (root / "config.json").is_file() and any(root.glob("*.safetensors"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)

    results = {
        "packages": check_packages(),
        "gpu": check_gpu(),
        "data": check_data(cfg),
        "models": check_models(cfg),
    }
    print("== verdict")
    for name, value in results.items():
        print(f"  {'ok ' if value else '!! '}{name}")
    offline_ok = all(results.values())
    return 0 if offline_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
