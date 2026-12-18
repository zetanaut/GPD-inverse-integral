"""Extract the PRC v9 Fig. 8 tables from a v8 spin results directory.

No fitting or sign conversion. Retain the original CSV decimal strings.
With --reference, compare both tables and any available matched_160.csv.
A fresh matched_160.csv in --out is also checked, if present.
"""
import argparse
import csv
import math
from pathlib import Path

CFF = "source_set xB xi t_GeV2 Q2_GeV2 ReH_source sigma_reported ReH_v7 ImH_v7 ReH ImH ImE ImHt".split()
LU = "source_set k q_squared x_b t phi_deg xsec_diff xsec_diff_err calc".split()


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check(label, a, b, tol=1e-12):
    x, y = float(a), float(b)
    if not (math.isfinite(x) and math.isfinite(y) and abs(x - y) <= tol):
        raise ValueError(f"{label}: {a} differs from {b} (absolute tolerance {tol})")
    return abs(x - y)


def compare(path, rows, columns):
    expected = read(path)
    if len(rows) != len(expected):
        raise ValueError(f"Row count mismatch in {path}")
    largest = max(check(f"{path.name} row {i} {k}", a[k], b[k])
                  for i, (a, b) in enumerate(zip(rows, expected), 1) for k in columns)
    print(f"{path.name} max absolute difference {largest:.3g}")


def matched(path, cffs):
    # Independently evaluated weights and projections use matched_nlo.py tolerances.
    expected = read(path)
    by_id = {int(r["source_set"]): r for r in expected}
    if len(expected) != 160 or set(by_id) != {int(r["source_set"]) for r in cffs}:
        raise ValueError(f"Different settings in {path}")
    pairs = [(k, k, 1e-12) for k in ("xi", "t_GeV2", "Q2_GeV2", "ReH_source", "sigma_reported")]
    pairs += [("ReH_v7", "ReH_local", 1e-9), ("ImH_v7", "ImH_local", 1e-9),
              ("ReH", "ReH_joint", 1e-8), ("ImH", "ImH_joint", 1e-8),
              ("Hplus_xi_Q02", "H_cross_joint", 1e-8), ("data_eff", "measured_projection", 1e-8),
              ("sigma_eff", "sigma_projection", 1e-8), ("pred_eff", "joint_projection", 1e-8)]
    largest = 0
    for row in cffs:
        key = int(row["source_set"])
        for k, ref, tol in pairs:
            a, b = row[k], by_id[key][ref]
            if k in ("data_eff", "sigma_eff", "pred_eff") and a == b == "":
                continue  # Two settings have no helicity measurements.
            largest = max(largest, check(f"{path} setting {key} {k}", a, b, tol))
    print(f"{path} max absolute difference {largest:.3g}")


def build(results, out, reference=None):
    if out.resolve() in {results.resolve(), reference.resolve() if reference else None}:
        raise ValueError("Use an output directory separate from the inputs")
    cffs = sorted(read(results / "GPD_spin_CFFs.csv"), key=lambda r: int(r["source_set"]))
    angles = read(results / "spin_both_angular.csv")
    if len(cffs) != 160 or len({int(r["source_set"]) for r in cffs}) != 160 or len(angles) != 3291:
        raise ValueError("Expected 160 distinct CFF settings and 3291 angular measurements")
    lu = sorted((r for r in angles if int(r["source_set"]) == 1), key=lambda r: float(r["phi_deg"]))
    if len(lu) != 24:
        raise ValueError("Expected 24 helicity points at the selected Hall A setting")
    h, = [r for r in cffs if int(r["source_set"]) == 1]
    for row in cffs:
        xb = float(row["xB"])
        check("xi", row["xi"], xb / (2 - xb))
        if not float(row["ImH_v7"]) < 0 < float(row["ImH"]):
            raise ValueError("Unexpected imaginary-part sign in Fig. 8")
    for j, row in enumerate(lu):
        for k, val in [("k", 5.7572), ("phi_deg", 7.5 + 15*j), ("t", h["t_GeV2"]),
                       ("q_squared", h["Q2_GeV2"]), ("x_b", h["xB"])]:
            check(k, row[k], val)
        prediction = sum(float(row[k])*float(h[v]) for k, v in
                         (("iH", "ImH"), ("iE", "ImE"), ("iHt", "ImHt")))
        check("joint helicity half-difference", row["calc"], prediction)

    tables = [("comparison_cffs.csv", cffs, CFF), ("comparison_lu.csv", lu, LU)]
    for name, rows, fields in tables:
        if (out / name).exists():
            raise FileExistsError(f"Choose a fresh output directory. Found {out / name}")
        if not all(math.isfinite(float(r[k])) for r in rows for k in fields):
            raise ValueError(f"Nonfinite value in {name}")
        if reference:
            compare(reference / name, rows, fields)
    for directory in (reference, out):
        if directory and (directory / "matched_160.csv").is_file():
            matched(directory / "matched_160.csv", cffs)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows, fields in tables:
        with (out / name).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {out / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    build(**vars(parser.parse_args()))
