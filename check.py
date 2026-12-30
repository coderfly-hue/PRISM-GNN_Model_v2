"""Validate packaged configuration and analytical records."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*args):
    print("+ python -B", *args, flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def main():
    run("baselines/verify.py")
    run("training/compute_budget.py", "--check")
    from training.plan import build
    if build() != json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8")):
        raise ValueError("Regenerate experiments with plan.py and check the changes")
    print("PASS. Configuration coverage, training plan and analytical budget tables verified.")


if __name__ == "__main__":
    main()
