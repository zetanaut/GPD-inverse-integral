#!/usr/bin/env python3
"""Export the spin plot tables and optionally compare all eight PDFs with v8."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "checks"), str(ROOT / "spin")]
from bmj import full_response
from spinors import scattering

FIGURES = [
    ("FiLM_block", "-"), ("GPD_extraction", "-"),
    ("fig01_exact_closure", "abcd"), ("fig02_exact_surface", "abc"),
    ("fig03_exact_noisy", "abcdef"), ("spin_data", "abc"),
    ("projection", "abc"), ("distributions", "abcdef"),
]


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-8, equal_nan=False)


def save(path, table):
    if table.empty or not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError(f"Empty or nonfinite plot data in {path.name}")
    table.to_csv(path, index=False)


def export_spin(work, out):
    results = work / "spin/results"
    angular = csv(results / "spin_both_angular.csv")
    fits = {case: csv(results / f"{case}_CFF.csv").set_index("source_set", verify_integrity=True)
            for case in ("spin_both", "onlyH", "spin_hold")}
    ref = fits["spin_both"]
    for fit in fits.values():
        if not fit.index.equals(ref.index):
            raise ValueError("Inconsistent CFF source set order")

    # Fig. 6. Independently check every point of each line by explicit spin sums.
    degrees = np.arange(361)
    for panel, idx in zip("abc", (116, 180, 32)):
        data = angular[angular.source_set == idx]
        s = data.iloc[0]
        args = (s.k, s.q_squared, s.x_b, s.t)
        response = full_response(*args, np.deg2rad(degrees))[0]
        alternative = scattering(*args, degrees)[0]
        check(response, alternative)
        line = pd.DataFrame({"phi_deg": degrees})
        for case in ("onlyH", "spin_both"):
            amplitudes = fits[case].loc[idx, ["ImH", "ImE", "ImHt"]].to_numpy(dtype=float)
            line[case + "_pb"] = 1000 * (response @ amplitudes)
            check(line[case + "_pb"], 1000 * (alternative @ amplitudes))
        save(out / f"fig6{panel}.csv", line)
        measured = pd.DataFrame(dict(source_set=data.source_set, phi_deg=data.phi_deg,
                                     y_pb=1000*data.xsec_diff, err_pb=1000*data.xsec_diff_err))
        save(out / f"fig6{panel}_data.csv", measured)

    # Fig. 7. Each group of five points is one connected segment of a line.
    projection = ref[ref.experiment.str.startswith("E12")].copy()
    if len(projection) != 45:
        raise ValueError("Expected 45 E12 projection points")
    for case, fit in fits.items():
        projection[case] = fit.loc[projection.index, "pred_eff"]
    audit = work / "checks/figure_7.csv"
    if audit.exists():
        independent = csv(audit).set_index("Set #").loc[projection.index]
        check(projection[["data_eff", "sigma_eff", "spin_both"]],
              independent[["measured_projection", "sigma_projection", "calculated_projection"]])
    columns = ["xB", "Q2_GeV2", "t_GeV2", "data_eff", "sigma_eff", "onlyH", "spin_hold", "spin_both"]
    for panel, start, stop in (("a", 0, 15), ("b", 15, 35), ("c", 35, 45)):
        section = projection.iloc[start:stop][columns]
        if not (np.diff(-section.t_GeV2.to_numpy().reshape(-1, 5), axis=1) > 0).all():
            raise ValueError(f"Incorrect t ordering in Fig. 7({panel})")
        save(out / f"fig7{panel}.csv", section.reset_index())

    # Fig. 8. The band is centered on the reference fit.
    band = csv(results / "GPD_spin_curves.csv")
    if len(band) != 6*301 or (band.std_continued < 0).any():
        raise ValueError("Unexpected Fig. 8 grid or negative replica spread")
    coords = ["x", "xi", "t_GeV2"]
    cases = ["spin_both", "spin_profile", "spin_wide"]
    for case in cases:
        fitted = csv(results / f"{case}_curves.csv")
        check(fitted[coords], band[coords])
        band[case] = fitted.Hplus
    check(band.spin_both, band.Hplus)
    band["low"] = band.Hplus - band.std_continued
    band["high"] = band.Hplus + band.std_continued
    for i, panel in enumerate("abcdef"):
        section = band.iloc[301*i:301*(i+1)]
        check(section.x, np.linspace(0, 1, 301))
        save(out / f"fig8{panel}.csv", section[coords + cases + ["low", "high"]])


def index(work):
    """Use repository-relative paths for code and work-relative paths for run data."""
    rows = []
    for number, (stem, panels) in enumerate(FIGURES, 1):
        pdf = work / "figures" / (stem + ".pdf")
        raw = pdf.read_bytes()
        if not raw.startswith(b"%PDF-"):
            raise ValueError(f"Invalid PDF {pdf.name}")
        digest = hashlib.sha256(raw).hexdigest()
        for panel in panels:
            measured = ""
            if number <= 2:
                script = "prc_v8/run.py"
                source = f"prc_v8/diagrams/{stem}.tex"
            elif number <= 5:
                script = "prc_v8/closure/figures.py"
                key = {3: "fig3_CFF" if panel == "d" else "fig3_slices",
                       4: "fig4_surfaces", 5: "fig5_positive_x"}[number]
                source = f"closure/{key}.npz"
            else:
                script = "prc_v8/spin/figures.py"
                source = f"panels/fig{number}{panel}.csv"
                if number == 6:
                    measured = f"panels/fig6{panel}_data.csv"
            if number >= 3 and not (work / source).is_file():
                raise FileNotFoundError(source)
            rows.append(dict(figure=number, panel=panel, script=script,
                             plotted_values_or_source=source, observations=measured,
                             vector_pdf=pdf.relative_to(work).as_posix(), sha256=digest))
    return pd.DataFrame(rows)


def compare(work, source, table, out):
    """Read the eight single-page PDFs directly from the ZIP without extraction."""
    try:
        import pymupdf as pdf
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("PDF comparison requires PyMuPDF >= 1.24 and Pillow. "
                         "The panel CSV files are available without this step.") from exc

    def rgb(page):
        pix = page.get_pixmap(dpi=144, colorspace=pdf.csRGB, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    with zipfile.ZipFile(source) as archive, pdf.open() as comparison:
        for number, (stem, _) in enumerate(FIGURES, 1):
            reference = archive.read(f"figs/{stem}.pdf")
            built = work / "figures" / f"{stem}.pdf"
            with pdf.open(stream=reference, filetype="pdf") as a, pdf.open(built) as b:
                if len(a) != 1 or len(b) != 1:
                    raise ValueError(f"Expected one page per PDF for Fig. {number}")
                x, y = rgb(a[0]), rgb(b[0])
                if np.asarray(y).min() >= 155 or np.asarray(x).min() >= 155:
                    raise ValueError(f"Blank PDF for Fig. {number}")
                error = np.abs(np.asarray(x, float) - np.asarray(y.resize(x.size), float)).mean() / 255
                page = comparison.new_page(width=1190, height=510)
                for i, (doc, label) in enumerate(((a, "v8 reference"), (b, "Rebuilt"))):
                    left = 590*i + 16
                    page.insert_text((left, 27), f"Figure {number}   /   {label}",
                                     fontname="hebo", fontsize=13)
                    page.show_pdf_page(pdf.Rect(left, 44, left+565, 481), doc, 0)
                page.insert_text((16, 500), f"Mean absolute RGB difference (0 to 1)    {error:.6g}"
                                 "      Check numerical values separately.", fontsize=10)
                mask = table.figure == number
                table.loc[mask, "reference_sha256"] = hashlib.sha256(reference).hexdigest()
                table.loc[mask, "original_pt"] = str(tuple(a[0].rect))
                table.loc[mask, "rebuilt_pt"] = str(tuple(b[0].rect))
                table.loc[mask, "whole_figure_rgb_MAE"] = error
        comparison.save(out / "comparison.pdf", deflate=True, garbage=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--paper-source", type=Path, help="Private Overleaf ZIP containing figs/*.pdf")
    args = parser.parse_args()
    work = args.work.resolve()
    out = work / "panels"
    out.mkdir(exist_ok=True)
    export_spin(work, out)
    if not json.loads((work / "closure/closure_checks.json").read_text())["matches_saved_outputs"]:
        raise ValueError("Closure checks disagree with the saved values")
    table = index(work)
    table.to_csv(out / "index.csv", index=False)
    print(f"Exported 15 plot tables and indexed {len(table)} panels in {out}")
    if args.paper_source:
        compare(work, args.paper_source, table, out)
        table.to_csv(out / "index.csv", index=False)
        print("Wrote side-by-side PDF comparison", out / "comparison.pdf")


if __name__ == "__main__":
    main()
