"""Run a small controlled baseline / LoRA comparison on one visible A100."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, choices=list("0123"))
    parser.add_argument("--adapter", type=Path, help="skip smoke training and use this adapter")
    parser.add_argument("--limit", type=int, default=2, choices=range(1, 201), metavar="1..200")
    parser.add_argument("--mock", action="store_true", help="offline pipeline check only")
    args = parser.parse_args()
    if args.mock and args.adapter:
        parser.error("mock cannot load an adapter")
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=args.gpu)
    Path("outputs").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="compare-", dir="outputs"))
    print(root, flush=True)

    def run(script, *options):
        subprocess.run([sys.executable, f"scripts/{script}.py", *map(str, options)], check=True)

    if not args.mock:
        run("check_env")
    adapter = args.adapter
    if not adapter and not args.mock:
        run("build_schema", "--split", "train", "--limit", 2)
        run("run_grpo", "--config", "configs/grpo_3b_smoke.yaml", "--split", "train",
            "--limit", 2, "--steps", 2, "--out", root / "train")
        adapter = root / "train" / "final"
    run("build_schema", "--split", "dev", "--limit", args.limit)
    for name in (["mock"] if args.mock else ["base", "lora"]):
        out = root / name
        run("run_inference", "--backend", "mock" if args.mock else "hf", "--split", "dev",
            "--limit", args.limit, "--link-mode", "heuristic", "--no-rewards", "--out", out,
            *(["--adapter", adapter] if name == "lora" else []))
        run("evaluate", "--records", out / "predictions.jsonl", "--limit", args.limit)
        print(out / "report.md", flush=True)


if __name__ == "__main__":
    main()
