"""Reproduce the eight PRC v8 figures or run a separate, staged spin refit."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from manifest import HERE, ROOT, verify, sha

DIAGRAMS = ("FiLM_block", "GPD_extraction")
CLOSURE = ("fig01_exact_closure", "fig02_exact_surface", "fig03_exact_noisy")
SPIN = ("spin_data", "projection", "distributions")


def invoke(*args, cwd=ROOT):
    print("+", *args, flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=cwd, check=True)


def write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        item = Path(tmp) / "record"
        item.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        item.replace(path)


def prepare(work, family, fingerprint):
    marker = work / "run.json"
    spin = work / "spin"
    identity = {"family": family, "source_sha256": fingerprint}
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise SystemExit("Different run type or source version. Select a new --out.")
    else:
        if any(p.name != ".lock" for p in work.iterdir()):
            raise SystemExit("Refusing to use an unrelated nonempty directory.")
        write_json(marker, identity)
    os.environ["MPLCONFIGDIR"] = str(work / "mpl-cache")
    if not spin.exists():
        with TemporaryDirectory(dir=work) as tmp:
            tree = Path(tmp) / "spin"
            tree.mkdir()
            for module in (HERE / "spin").glob("*.py"):
                shutil.copy2(module, tree)
            invoke(HERE / "prepare/run.py", "--repo", ROOT, "--out", tree / "inputs")
            (tree / "note").mkdir()
            if family == "replay":
                shutil.copytree(HERE / "benchmark/results", tree / "results")
            else:
                (tree / "results").mkdir()
            files = [*tree.glob("*.py"), *(tree / "inputs").glob("*")]
            write_json(tree / "prepared.json", {str(f.relative_to(tree)):sha(f) for f in files})
            tree.rename(spin)
    files = [*spin.glob("*.py"), *(spin / "inputs").glob("*")]
    if {str(f.relative_to(spin)):sha(f) for f in files} != json.loads((spin / "prepared.json").read_text()):
        raise SystemExit("Staged code or inputs changed. Use a new --out.")
    return spin


def replay(spin):
    # The archive is read-only. Recreate all derived tables in the private copy.
    for src in (HERE / "benchmark/results").iterdir():
        dst = spin / "results" / src.name
        if not dst.exists() or sha(src) != sha(dst):
            shutil.copyfile(src, dst)
    for script in ("summarize", "ratios", "paired_table", "replicas", "warm", "audit",
                   "verify", "figures"):
        args = ["report"] if script in ("replicas", "warm") else []
        invoke(script + ".py", *args, cwd=spin)


def audit(work, args, central=False):
    out = work / ("central_checks" if central else "checks")
    flags = ["--central-only"] if central else []
    if args.upstream:
        flags.extend(["--upstream", args.upstream.resolve()])
    invoke(HERE / "checks/run.py", "--repo", ROOT, "--spin", work / "spin",
           "--out", out, *flags)
    source = ["--upstream", args.upstream.resolve()] if args.upstream else []
    invoke(HERE / "checks/uu_source.py", "--spin", work / "spin", "--out", work / "uu", *source)
    report = json.loads((out / "summary.json").read_text())
    if report["benchmark_deviations"]:
        print("Review benchmark departures in", out / "claims.csv", flush=True)
        if args.mode == "replay":
            raise SystemExit("Saved replay does not match the reference.")
    return report


def approval(work):
    paths = [work / "run.json", work / "central_checks/claims.csv"]
    paths += [work / "checkpoints" / name for name in
              ("central.json", "pilot.json", "pilot.csv", "sensitivity.csv")]
    if not all(p.is_file() for p in paths):
        raise SystemExit("Run central and pilot, then inspect their results before production.")
    return hashlib.sha256("".join(map(sha, paths)).encode()).hexdigest()[:16]


def refit(work, args):
    def stage(name):
        invoke(HERE / "driver/refit.py", "--work", work, "--jobs", str(args.jobs),
               "--stage", name)

    if args.mode in ("central", "pilot"):
        stage("central")
        audit(work, args, central=True)
        if args.mode == "pilot":
            stage("pilot")
            print("Review central_checks/claims.csv and checkpoints/{pilot,sensitivity}.csv.")
            print("For this pilot the production approval code is", approval(work))
        return False
    if args.mode == "production":
        if args.approve != approval(work):
            raise SystemExit("Approval code does not match this pilot. No fits started.")
        stage("conditional")
        stage("continued")
    stage("finish")  # report and production both read the verified per-draw files
    return True


def closure(work, args):
    opts = []
    for key in ("records", "pdf_exact", "pdf_half"):
        if value := getattr(args, key):
            opts.extend(["--" + key.replace("_", "-"), value.resolve()])
    with TemporaryDirectory(dir=work) as tmp:
        output = Path(tmp) / "closure"
        invoke(HERE / "closure/run.py", "--repo", ROOT, "--out", output, *opts)
        old = work / "closure"
        if old.exists():
            old.rename(Path(tmp) / "previous")
        output.rename(old)


def tex(directory, stem):
    with (directory / (stem + "-compile.txt")).open("w") as log:
        subprocess.run(["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                        "-halt-on-error", "-file-line-error", stem + ".tex"], cwd=directory,
                       check=True, stdout=log, stderr=subprocess.STDOUT)


def figures(work, args):
    target = work / "figures"
    target.mkdir(exist_ok=True)
    for folder, names in [(work / "closure", CLOSURE), (work / "spin/note", SPIN)]:
        for name in names:
            shutil.copyfile(folder / (name + ".pdf"), target / (name + ".pdf"))
    folder = work / "diagrams"
    folder.mkdir(exist_ok=True)
    generated = True
    for name in DIAGRAMS:
        shutil.copyfile(HERE / "diagrams" / (name + ".tex"), folder / (name + ".tex"))
        try:
            tex(folder, name)
        except (FileNotFoundError, subprocess.CalledProcessError):
            if args.require_tex or args.paper_source:
                raise SystemExit(f"TeX required. Inspect {folder}/{name}-compile.txt")
            generated = False
            break
    source = folder if generated else HERE / "diagrams"
    for name in DIAGRAMS:
        shutil.copyfile(source / (name + ".pdf"), target / (name + ".pdf"))
    for name in DIAGRAMS + CLOSURE + SPIN:
        pdf = target / (name + ".pdf")
        if not pdf.read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"Invalid PDF {pdf}")
    return "rebuilt from TeX" if generated else "copied from reference PDFs (TeX unavailable or failed)"


def paper(work, source):
    # Opt-in only. Use trusted private LaTeX. Ignore every figure in the supplied ZIP.
    out = work / "paper"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        for name in ("main.tex", "references.bib"):
            (out / name).write_bytes(archive.read(name))
    shutil.copytree(work / "figures", out / "figs", dirs_exist_ok=True)
    tex(out, "main")
    with (out / "biblog.txt").open("w") as log:
        subprocess.run(["bibtex", "main"], cwd=out, check=True, stdout=log)
    for _ in range(3):
        tex(out, "main")
    log = (out / "main.log").read_text(errors="replace")
    if "undefined references" in log or "undefined citations" in log or "Rerun to get" in log:
        raise SystemExit(f"Unresolved cross-references. Inspect {out}/main.log")
    print("Manuscript built from supplied text. Numerical prose was not edited.", out / "main.pdf")


def summarize(work, mode, audit_result, diagrams):
    import numpy as np
    import scipy
    import pandas as pd
    import matplotlib

    root = work / "spin/results"
    central = pd.read_csv(root / "spin_both_curves.csv").Hplus.to_numpy().reshape(6, 301)
    def norm2(h):
        return np.trapezoid(h**2, dx=1/300, axis=-1).sum()
    spreads = {}
    for tag in ("conditional", "continued"):
        with np.load(root / f"{tag}_replicas.npz", allow_pickle=False) as data:
            idx = data["index"]
            draws = data["Hplus"][idx >= 0]
            np.testing.assert_array_equal(idx[idx >= 0], np.arange(32))
            value = 100 * np.sqrt(norm2(draws.std(axis=0, ddof=1)) / norm2(central))
            spreads[tag] = {"n": len(draws), "percent": float(value)}
    with (work / "checks/shape_changes.csv").open() as stream:
        shifts = {f"{r['first']} to {r['second']}": float(r["relative_percent"])
                  for r in csv.DictReader(stream)}
    uu = json.loads((work / "uu/summary.json").read_text())
    summary = dict(mode=mode, diagrams=diagrams, checks=audit_result,
                   uu_comparison=uu["historical_rms"],
                   spreads=spreads, changes_percent_of_spin_both=shifts,
                   source=json.loads((work / "run.json").read_text()),
                   history={name:json.loads((work / f"closure/history/{name}.json").read_text())
                            for name in ("table_iii", "table_vii")},
                   versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                 pandas=pd.__version__, matplotlib=matplotlib.__version__),
                   figures={p.name:sha(p) for p in sorted((work / "figures").glob("*.pdf"))})
    write_json(work / "summary.json", summary)
    print("Figures 1 and 2", diagrams)
    print("Figures 3–8 rebuilt. Integrated sample spreads for 32 matched draws each")
    for key, record in spreads.items():
        print(f"  {key}: {record['percent']:.6f}%")
    if summary["history"]["table_iii"].get("status") == "MISSING_ORIGINAL_RECORDS":
        print("Table III lacks original run records. See closure/history/table_iii.json.")
    print("Table VII exact CFF-only A rounds to 0.48%, vs 0.49% in v8. See closure/history.")
    print("Report:", work / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="replay",
                        choices=("check", "replay", "central", "pilot", "production", "report"))
    parser.add_argument("--out", type=Path, help="Run directory under outputs/ or outside this checkout")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel workers for explicit refits only")
    parser.add_argument("--approve", help="Pilot-specific production code")
    parser.add_argument("--upstream", type=Path, help="Additional Rivanna source directory")
    parser.add_argument("--paper-source", type=Path, help="Trusted private v8 Overleaf ZIP")
    parser.add_argument("--require-tex", action="store_true", help="Require TeX rebuild of both diagrams")
    parser.add_argument("--records", type=Path, help="Optional Table III run records")
    parser.add_argument("--pdf-exact", type=Path, help="Optional exact joint Table VII state")
    parser.add_argument("--pdf-half", type=Path, help="Optional half-noise joint Table VII state")
    args = parser.parse_args()
    if args.jobs < 1 or sys.flags.optimize:
        parser.error("Use a positive worker count and leave assertions enabled.")
    if (args.mode == "production") != bool(args.approve):
        parser.error("Only production takes --approve and it requires a reviewed pilot code.")
    if args.mode in ("check", "central", "pilot") and any(
            (args.require_tex, args.paper_source, args.records, args.pdf_exact, args.pdf_half)):
        parser.error("Figure and historical options apply to replay, report or production.")
    if args.paper_source or args.upstream:
        from importlib.util import find_spec
        if find_spec("fitz") is None:
            parser.error("Source comparisons require PyMuPDF. Install prc_v8/optional.txt.")
    if args.paper_source and not args.paper_source.is_file():
        parser.error("Supply the private v8 Overleaf ZIP.")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE"):
        os.environ.pop(key, None)
    os.environ.update(MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    fingerprint = verify()
    if args.mode == "check":
        return
    family = "replay" if args.mode == "replay" else "refit"
    work = (args.out or ROOT / "outputs/prc_v8" / family).resolve()
    if work.is_relative_to(ROOT) and not work.is_relative_to(ROOT / "outputs"):
        parser.error("Choose a path under outputs/ or outside the repository.")
    if args.mode in ("production", "report") and not (work / "checkpoints/central.json").is_file():
        parser.error("Missing completed central run. No fit started.")
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "run.json").exists() and any(p.name != ".lock" for p in work.iterdir()):
        parser.error("Choose an empty directory or resume a previous run.")
    with (work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spin = prepare(work, family, fingerprint)
        if args.mode in ("replay", "report", "production"):
            (work / "summary.json").unlink(missing_ok=True)
        if family == "replay":
            replay(spin)
        elif not refit(work, args):
            return
        info = audit(work, args)
        closure(work, args)
        diagrams = figures(work, args)
        source = ["--paper-source", args.paper_source.resolve()] if args.paper_source else []
        invoke(HERE / "panels/run.py", "--work", work, *source)
        if args.paper_source:
            paper(work, args.paper_source)
        summarize(work, args.mode, info, diagrams)


if __name__ == "__main__":
    main()
