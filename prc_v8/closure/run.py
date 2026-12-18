#!/usr/bin/env python3
"""Replay v8 closure diagnostics and Figures 3–5 from stored model tensors."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Release repository root")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--records", type=Path, help="Optional Table III seed diagnostics CSV")
    parser.add_argument("--pdf-exact", type=Path, help="Optional joint exact fit NPZ")
    parser.add_argument("--pdf-half", type=Path, help="Optional joint half-noise fit NPZ")
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("analytic", "history", "closure_checks.json")):
        parser.error("Choose a fresh output directory to keep previous results separate.")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MPLBACKEND="Agg")

    def run(script, target, *options):
        cmd = [sys.executable, "-B", HERE / script, "--repo", args.repo.resolve(),
               "--out", target]
        for option in options:
            path = getattr(args, option.replace("-", "_"))
            if path is not None:
                cmd.extend(["--" + option, path.resolve()])
        subprocess.run(cmd, env=env, check=True)

    run("reconstruct.py", out / "analytic")
    run("figures.py", out)
    run("table_iii.py", out / "history", "records")
    run("table_vii.py", out / "history", "pdf-exact", "pdf-half")


if __name__ == "__main__":
    main()
