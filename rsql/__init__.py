"""Reasoning-SQL reproduction package (BIRD / Qwen2.5-Coder).

Layout mirrors the reference project at ``D:/JEV``: one YAML config per experiment,
``outputs/runs/<timestamp>/`` for run artefacts, numbered docs under ``docs/``.
"""

from __future__ import annotations

import os

# The cloned conda env also carries TensorFlow/Flax, which ``transformers`` eagerly probes
# for on import (~4 s of startup and noisy oneDNN logs). This project is torch-only, so the
# probes are switched off before any transformers import happens.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "0.1.0"

__all__ = ["__version__"]
