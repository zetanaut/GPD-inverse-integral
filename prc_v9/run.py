"""Rebuild the eleven PRC figures from saved states. This command has no optimizer mode."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURES = ("lo_example", "FiLM_block", "fig01_exact_closure", "fig02_exact_surface",
           "fig03_exact_noisy", "real_only", "GPD_extraction", "cff_comparison",
           "spin_data", "projection", "distributions")
# The order in the old panel index is v8, not the order in the current paper.
V8_TO_V9 = {1: 2, 2: 7, 3: 3, 4: 4, 5: 5, 6: 9, 7: 10, 8: 11}
VII = {("exact", "no"): ("0.92", "0.48", "0.87", "0.75"),
       ("exact", "yes"): ("0.47", "0.68", "0.25", "0.54"),
       ("half", "no"): ("11.46", "4.99", "1.28", "28.61"),
       ("half", "yes"): ("10.13", "3.54", "3.24", "38.13")}
III = dict(E="1.48", spread="0.86", bias="1.22", median="1.16",
           minimum="0.37", maximum="3.65", grid="1.13")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, values):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def record_history(folder):
    """Verify a portable manifest and the diagnostics used in Appendix C."""
    folder = folder.resolve()
    required = {"records.csv", "pdf_exact.npz", "pdf_half.npz"}
    data = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (folder / name).resolve()
        require(path.is_relative_to(folder) and not Path(name).is_absolute()
                and name not in data and sha(path) == digest, f"Invalid history digest for {name}")
        data[name] = digest
    require(required <= data.keys(), "Missing history inputs in SHA256SUMS")
    records = rows(folder / "records.csv")
    require(sorted(int(r["seed"]) for r in records) == list(range(106, 137)), "Unexpected start IDs")
    failed = [r for r in records if int(r["cff_pass_count"]) != 160]
    stationarity = [r for r in records if float(r["gradient_l2"]) > 1e-6]
    require(len(failed) == 7 and all(int(r["cff_pass_count"]) == 159 for r in failed)
            and len(stationarity) == 2 and all(r in failed for r in stationarity),
            "Recheck the failure counts in Appendix C against the recovered diagnostics")
    for row in records:
        if row not in failed:
            name = row["state_npz"]
            require(name.endswith(".npz") and name in data and data[name] == row["sha256"],
                    f"Missing or inconsistent state for start {row['seed']}")
    return sha(folder / "SHA256SUMS")


def tables(history, with_states):
    a, b = history["table_iii"], history["table_vii"]["rows"]
    if with_states:
        require(a["status"] == "METRICS_RECOMPUTED" and a["n_retained"] == 24
                and a["accepted_count_agrees"] and not a["disagree_at_printed_precision"],
                "Table III did not reproduce from 24 retained states")
        require({k: f"{a['recomputed_pct'][k]:.2f}" for k in III} == III, "Table III mismatch")
    require(len(b) == 4 and {(r["CFF"], r["PDF"]) for r in b} == VII.keys(),
            "Unexpected Table VII cases")
    for r in b:
        key = r["CFF"], r["PDF"]
        values = tuple(f"{r[k]:.2f}" for k in ("Hobs_pct", "A_pct", "B_pct", "Hgrid_pct"))
        require(values == VII[key], f"Table VII mismatch in {key}: {values}")
        if with_states or r["PDF"] == "no":
            require(r["source"] == "weights + geometry", f"Missing Table VII weights for {key}")
    return {"III": "metrics from supplied diagnostics and 24 states" if with_states
            else "summary arithmetic only, no recovered states supplied",
            "VII": "four rows from weights" if with_states else "two rows from weights, two from scores",
            "exact_no_PDF_A_percent": next(r["A_pct"] for r in b
                                           if (r["CFF"], r["PDF"]) == ("exact", "no"))}


def checks(report, old, upstream):
    spin = report["checks"]
    uu = rows(old / "uu/checks.csv")
    require(report["mode"] == "replay" and not spin["failures"] and not spin["benchmark_deviations"],
            "Inspect v8 replay failures and benchmark deviations")
    require(spin["raw_source_check"] == upstream and spin["status"]["pass"] >= (353 if upstream else 351)
            and len(uu) >= (21 if upstream else 8) and all(r["passed"] == "True" for r in uu),
            "Incomplete spin or unpolarized checks")
    spreads, delta = report["spreads"], report["changes_percent_of_spin_both"]
    require(all(spreads[k]["n"] == 32 for k in ("conditional", "continued")), "Missing replica draws")
    values = {"conditional": spreads["conditional"]["percent"], "continued": spreads["continued"]["percent"],
              "profile": delta["spin_both to spin_profile"], "wider_scale": delta["spin_both to spin_wide"]}
    expected = {"conditional": "2.203052", "continued": "3.281034", "profile": "17.505510",
                "wider_scale": "18.129350"}
    require({k: f"{v:.6f}" for k, v in values.items()} == expected, "Review the four Mac benchmarks")
    return dict(percent=values, draws_per_ensemble=32, spin=spin["status"]["pass"], unpolarized=len(uu),
                raw_sources=upstream, benchmark_deviations=spin["benchmark_deviations"])


def new_figures(out, old):
    new, figs = out / "data", out / "figures"
    new.mkdir()
    figs.mkdir()
    for plot in (HERE / "plots").glob("*.py"):
        shutil.copyfile(plot, new / plot.name)
    run(new / "matched_nlo.py", "--repo", ROOT, "--out", new)
    run(HERE / "builder.py", "--results", old / "spin/results", "--out", new)
    for script in ("lo_example", "real_only"):
        run(new / (script + ".py"))
    run(new / "cff_comparison.py", "--out", figs / "cff_comparison.pdf")
    matched = rows(new / "matched_160.csv")
    projections = [float(r["measured_projection"]) for r in matched if r["measured_projection"]]
    require(len(matched) == 160 and len(projections) == 158 and min(projections) > 0,
            "Unexpected helicity projections")
    require(all(float(r["ImH_local"]) < 0 < float(r["ImH_joint"]) for r in matched),
            "Unexpected signs of the imaginary amplitude")
    return dict(settings=len(matched), positive_central_projections=len(projections))


def index(out, old):
    figs = out / "figures"
    data = []
    for row in rows(old / "panels/index.csv"):
        n = V8_TO_V9[int(row["figure"])]
        src = old / row["vector_pdf"]
        expected = FIGURES[n - 1] + ".pdf"
        require(src.name == expected and sha(src) == row["sha256"], "Unexpected v8 figure or hash")
        if not (figs / expected).exists():
            shutil.copyfile(src, figs / expected)
        values = row["plotted_values_or_source"]
        values = values if values.startswith("prc_v8/") else "v8/" + values
        obs = row["observations"]
        data.append((n, row["panel"], row["script"], values, "v8/" + obs if obs else "", ""))
    require(len(data) == 27, "Missing v8 panels")
    for panel in "ab":
        data.append((1, panel, "prc_v9/plots/lo_example.py", "data/lo_example.csv", "", ""))
    for panel, source in zip("abc", "adf"):
        data.append((6, panel, "prc_v9/plots/real_only.py", "data/matched_slices.csv", "",
                     "Fig. 11(" + source + ") kinematics"))
    for panel in "abc":
        data.append((8, panel, "prc_v9/plots/cff_comparison.py", "data/comparison_cffs.csv",
                     "data/comparison_lu.csv" if panel == "c" else "",
                     "160 settings" if panel == "a" else "Hall A E00-110, source_set 1"))
    panels = ("ab", "-", "abcd", "abc", "abcdef", "abc", "-", "abc", "abc", "abc", "abcdef")
    require(sorted(x[:2] for x in data) == [(i, p) for i, letters in enumerate(panels, 1) for p in letters],
            "Check figure and panel assignments")
    result = []
    for i, panel, script, values, obs, note in sorted(data):
        pdf = figs / (FIGURES[i - 1] + ".pdf")
        require((ROOT / script).is_file(), script)
        for item in (values, obs):
            if item:
                require(((ROOT if item.startswith("prc_") else out) / item).is_file(), item)
        result.append(dict(figure=i, panel=panel, script=script, data=values, measurements=obs,
                           note=note, pdf="figures/" + pdf.name, sha256=sha(pdf)))
    write_rows(out / "index.csv", result)
    return len(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New run directory, otherwise created under outputs/prc_v9/")
    parser.add_argument("--history", type=Path, help="Recovered states with records.csv and SHA256SUMS")
    parser.add_argument("--require-history", action="store_true", help="Require weight-level Tables III and VII")
    parser.add_argument("--upstream", type=Path, help="Optional private v8 upstream inputs")
    parser.add_argument("--paper-source", type=Path, help="Trusted private v9 Overleaf ZIP for local comparison")
    args = parser.parse_args()
    if sys.flags.optimize:
        parser.error("Run with assertions enabled.")
    history = args.history or (HERE / "history" if (HERE / "history").is_dir() else None)
    if args.require_history and not history:
        parser.error("Provide --history or install prc_v9/history. No run started.")
    if args.paper_source and not args.paper_source.is_file():
        parser.error("Supply the trusted private v9 manuscript ZIP.")
    if args.out:
        out = args.out.resolve()
        if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "outputs"):
            parser.error("Choose a new location under outputs/ or outside the checkout.")
        if out.exists():
            parser.error("Choose a new directory. Prior results are preserved.")
        out.mkdir(parents=True)
    else:
        base = ROOT / "outputs/prc_v9"
        base.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="replay-", dir=base))
    print("Output:", out, flush=True)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(out / "mpl-cache"), PYTHONDONTWRITEBYTECODE="1")
    for key in ("PYTHONOPTIMIZE", "PYTHONHOME", "PYTHONPATH"):
        os.environ.pop(key, None)
    from publication import collect
    old = out / "v8"
    flags = []
    history_sha = None
    if history:
        history_sha = record_history(history)
        for option, name in (("--records", "records.csv"), ("--pdf-exact", "pdf_exact.npz"),
                             ("--pdf-half", "pdf_half.npz")):
            flags.extend([option, (history / name).resolve()])
    if args.upstream:
        flags.extend(["--upstream", args.upstream.resolve()])
    run(ROOT / "prc_v8/run.py", "replay", "--require-tex", "--out", old, *flags)
    report = json.loads((old / "summary.json").read_text())
    require(report["diagrams"] == "rebuilt from TeX", "The two diagrams must be regenerated")
    result = checks(report, old, bool(args.upstream))
    result.update(tables=tables(report["history"], bool(history)), history_manifest=history_sha,
                  versions=report["versions"], source=report["source"], diagrams=report["diagrams"])
    result["matched"] = new_figures(out, old)
    from verify_tables import spin_tables
    result["tables"].update(spin_tables(out))
    result["panel_entries"] = index(out, old)
    result["figures"] = collect(out, FIGURES, args.paper_source)
    result["code_sha256"] = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(HERE.rglob("*.py"))}
    (out / "summary.json").write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print("Eleven figures rebuilt. See", out / "summary.json")
    print("Table III:", result["tables"]["III"])
    print("Table VII:", result["tables"]["VII"], "— exact CFF-only A = 0.48% in v9.")


if __name__ == "__main__":
    main()
