"""Generate the Table-1 ablation configs (one YAML per reward subset).

Table 1 of the paper reports: exe, exe+syn, exe+syn+schema, exe+syn+schema+ngram, all,
"only RLAIF", and a no-reasoning variant. Each row only changes ``rewards.enabled`` (plus
the reasoning flag for the last one), so the files are generated rather than hand-copied.
"""

from __future__ import annotations

import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import base_parser, load  # noqa: E402

ROWS = {
    "exe": {"enabled": ["exec"]},
    "exe_syn": {"enabled": ["exec", "syntax"]},
    "exe_syn_schema": {"enabled": ["exec", "syntax", "schema"]},
    "exe_syn_schema_ngram": {"enabled": ["exec", "syntax", "schema", "ngram"]},
    "all": {"enabled": ["exec", "judge", "syntax", "schema", "ngram", "format"]},
    "only_rlaif": {"enabled": ["judge"]},
    "no_reasoning": {
        "enabled": ["exec", "judge", "syntax", "schema", "ngram", "format"],
        "format": {"require_reasoning": False},
    },
}


def main() -> int:
    parser = base_parser(__doc__)
    args = parser.parse_args()
    cfg = load(args)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "ablations")
    os.makedirs(out_dir, exist_ok=True)
    for name, row in ROWS.items():
        payload = {"rewards": row}
        path = os.path.join(out_dir, f"{name}.yaml")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"# Table 1 ablation: {name}\n")
            yaml.safe_dump(payload, fh, sort_keys=False, allow_unicode=True)
        print(f"wrote {path}")
    print(f"config root: {cfg.get('_config_path')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
