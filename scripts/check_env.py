"""Environment self-check: stack versions, GPU budget, BIRD data, model weights, secrets.

Run this first on a new machine::

    conda run -n rsql python scripts/check_env.py
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsql import paths  # noqa: E402
from rsql.config import load_config  # noqa: E402

PACKAGES = ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "sqlglot", "yaml",
            "requests", "pytest", "tiktoken"]
MIN_MODEL_GB = {"Qwen2.5-Coder-3B-Instruct": 6.1, "Qwen2.5-Coder-1.5B-Instruct": 3.0}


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
        for key in ("questions", "tables", "databases"):
            path = entry.get(key)
            exists = bool(path) and os.path.exists(path)
            ok = ok and exists
            print(f"  {'ok ' if exists else '!! '}{split}.{key}: {path}")
    return ok


def check_models(cfg: dict) -> bool:
    print("== model weights")
    ok = True
    model_dir = os.path.join(cfg["paths"]["models"])
    for name, min_gb in MIN_MODEL_GB.items():
        target = os.path.join(model_dir, name)
        if not os.path.isdir(target):
            print(f"  -- {name}: not downloaded ({target})")
            ok = False
            continue
        total = 0
        missing_config = not os.path.exists(os.path.join(target, "config.json"))
        for root, _dirs, files in os.walk(target):
            for file in files:
                if file.endswith((".safetensors", ".bin")):
                    total += os.path.getsize(os.path.join(root, file))
        manifest = os.path.join(target, "MANIFEST.json")
        complete = False
        if os.path.exists(manifest):
            with open(manifest, "r", encoding="utf-8") as fh:
                complete = bool(json.load(fh).get("completed"))
        good = total / 1e9 >= min_gb and not missing_config and complete
        ok = ok and good
        print(f"  {'ok ' if good else '!! '}{name}: {total/1e9:.2f} GB"
              f"{'' if complete else ' (MANIFEST incomplete)'}")
    return ok


def check_env_file() -> bool:
    print("== secrets (names only)")
    path = os.path.join(paths.PROJECT_ROOT, ".env")
    if not os.path.exists(path):
        print("  !! .env missing (copy .env.example)")
        return False
    with open(path, "r", encoding="utf-8") as fh:
        keys = [line.split("=", 1)[0].strip() for line in fh
                if "=" in line and not line.strip().startswith("#")]
    for key in ("OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_API_MODEL"):
        present = key in keys or key in os.environ
        print(f"  {'ok ' if present else '-- '}{key}: {'set' if present else 'missing'}")
    return True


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
        "secrets": check_env_file(),
    }
    print("== verdict")
    for name, value in results.items():
        print(f"  {'ok ' if value else '!! '}{name}")
    offline_ok = results["packages"] and results["data"]
    return 0 if offline_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
