"""Compare two Ktilde prescriptions in unpolarized cross sections with fixed local CFFs.

The public calculation evaluates the hadronic prescription with explicit spin
sums and adds the analytic change of the transverse cos(0 phi) and cos(2 phi)
harmonics to recover the archived response. Optionally compare each to the
Rivanna upstream implementation and reselect rows from the original tables.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

SPINORS_SHA = "81f4879d4306426ff419c4f21b27d112d08de21e61ae77f06bb67251c3faa83d"
ARCHIVE_SHA = "a688afb172da07daf0b2549fed814e353551a9daa0de61872a092a242acfe3a6"


def checked_module(path, expected):
    """Use the exact bytes checked, without consulting import paths or cached bytecode."""
    code = path.read_bytes()
    if hashlib.sha256(code).hexdigest() != expected:
        raise ValueError(f"Refused to run {path.name} because its SHA-256 changed")
    module = ModuleType(path.stem)
    exec(compile(code, str(path), "exec"), module.__dict__)  # noqa: S102 - SHA-256 verified above
    return module


def prepared(inp, cache):
    """Recover coordinates and fit constants in the angular table's row order."""
    m = read(inp / "measurement_rows.csv")
    r = (
        read(inp / "real.csv")
        .set_index("source_set", verify_integrity=True)
        .loc[m.source_set]
        .reset_index()
    )
    local = (
        read(inp / "local_terms.csv")
        .set_index("Set #", verify_integrity=True)
        .loc[m.source_set]
        .reset_index()
    )
    a = local[["Set #", "Pred dvcs", "Pred ReE", "Pred ReHt"]].copy()
    a["Pred ReH"] = r.ReH_source
    a["Pred ReH Std"] = r.sigma_reported
    a[["source_row", "set", "experiment"]] = m[["source_row", "set", "experiment"]]
    a["phi_deg"] = m.phi_deg
    a["phi"] = np.deg2rad((m.phi_deg + 180.0) % 360.0 - 180.0)
    a["UU"] = cache.unp_beam_unp_target_xsec
    a["err"] = cache.unp_beam_unp_target_xsec_err
    source = r[["k_GeV", "Q2_GeV2", "xB", "t_GeV2"]].values
    measured = m[["k", "q_squared", "x_b", "t"]].values
    distances = np.abs(source - measured)
    if not (distances <= [0.007201, 0.005001, 1.0e-10, 0.00011]).all():
        raise ValueError("Measured kinematics outside matching tolerances")
    a["all_coordinates_equal"] = (distances < 1.0e-10).all(axis=1)
    if len(m) != 3291 or not m.source_row.is_unique or m.source_set.nunique() != 158:
        raise ValueError("Unexpected angular selection")
    if not np.isfinite(a[["UU", "err"]]).all().all() or min(a.err) <= 0:
        raise ValueError("Invalid unpolarized data")
    return a, source, measured


def harmonic_shift(kin, phi):
    """Archived minus hadronic UU coefficients at fixed K and fixed propagators.

    BM10 (arXiv:1005.5209), Appendix A.1.1. In the pure transverse twist-two
    amplitude only n=0 and n=2 depend on Ktilde squared. Differentiate those
    coefficients with respect to Ktilde^2/Q^2. This finite difference is exact
    because the dependence is linear. Angles use the Trento convention.
    """
    E, q2, x, t = kin.T
    mass = 0.93827208816
    y = q2 / (2 * mass * x * E)
    e2 = 4 * (mass * x) ** 2 / q2
    r = np.sqrt(1 + e2)
    c = 2 - y
    u = t / q2
    lo = 1 - y - e2 * y * y / 4
    hi = 1 - y + e2 * y * y / 4
    tmin = -q2 * (2 * (1 - x) * (1 - r) + e2) / (4 * x * (1 - x) + e2)
    kt2 = (tmin - t) * ((1 - x) * r + (t - tmin) * (e2 + 4 * x * (1 - x)) / (4 * q2))
    if np.any((kt2 < 0) | (lo <= 0) | (hi <= 0)):
        raise ValueError("Nonphysical Ktilde kinematics")
    K = np.sqrt(kt2 * lo / q2)
    archived2 = kt2 * lo / hi
    j = (1 - y - e2 * y / 2) * (1 + u) - (1 - x) * c * u
    p1 = (2 * K * np.cos(phi) - j) / (y * r * r)
    p2 = 1 + u - p1
    tau = -t / (4 * mass**2)
    ge = (1 - 0.24 * tau) / (1 + 10.98 * tau + 12.82 * tau**2 + 21.97 * tau**3)
    gm = 2.79284734463 * (1 + 0.12 * tau) / (1 + 10.97 * tau + 18.86 * tau**2 + 6.55 * tau**3)
    f2 = (gm - ge) / (1 + tau)
    f1 = gm - f2
    v = x * gm / (2 - x + x * u)

    # Common, vector and axial amplitudes after the harmonic sum.
    w = lo * np.cos(2 * phi)
    common = -0.5 * (1 + r) * c**2 + 2 * (r - 1) * w
    vector = x * u * (c**2 + 4 * w)
    axial = u * (0.5 * (1 + r - 2 * x) * c**2 - 2 * r * lo + 2 * (1 - 2 * x) * w)
    response = np.column_stack(
        [common * f1 + vector * v, common * tau * f2 + vector * v, (common + axial) * v]
    )
    norm = 0.389379e6 / (137.035999177**3 * 8 * np.pi * r * q2**2 * y * t * p1 * p2)
    shift = norm * (8 * c / r**5) * (archived2 - kt2) / q2
    return shift[:, None] * response, np.sqrt(archived2), np.sqrt(kt2)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def rebuild(up):
    """Match intact angular rows to the local real amplitudes and quoted constants."""
    raw = read(up / "data_20260807_003945.csv")
    removed = read(up / "dvcs_xsec_diff_excluded_rows.csv")
    raw = raw.drop(index=removed.source_row)
    raw["source_row"] = raw.index
    c = read(up / "final_summary_by_DNN.csv")
    c = c.loc[(c.QQ > 1.5) & (-4 * c.t <= c.QQ) & (c.t < 0)].reset_index(drop=True)
    if len(c) != 160 or len(raw) != 6824 or not c["Set #"].is_unique:
        raise ValueError("Unexpected local selection or angular file")
    delta = abs(
        raw[["k", "Q2", "xB", "t"]].values[:, None, :] - c[["k", "QQ", "x_b", "t"]].values[None, :, :]
    )
    i, j = np.where((delta <= [0.007201, 0.005001, 1.0e-10, 0.00011]).all(axis=2))
    if len(np.unique(i)) != len(i) or len(i) != 3291 or len(np.unique(j)) != 158:
        raise ValueError("Ambiguous or missing matches to the 158 angular settings")
    r = raw.iloc[i].reset_index(drop=True)
    t = c.iloc[j].reset_index(drop=True)
    source = t[["k", "QQ", "x_b", "t"]].values
    measured = r[["k", "Q2", "xB", "t"]].values
    a = t[["Set #", "Pred ReH", "Pred ReE", "Pred ReHt", "Pred ReH Std", "Pred dvcs"]].copy()
    a[["source_row", "set", "bin", "experiment"]] = r[["source_row", "set", "bin", "experiment"]]
    a["phi_deg"] = r.phi
    a["phi"] = np.deg2rad((r.phi + 180.0) % 360.0 - 180.0)
    a["UU"] = r["exp d4sig (nb/Gev^4)"]
    a["err"] = np.hypot(r.d4sig_stat, np.maximum(abs(r["d4sig_sys+"]), abs(r["d4sig_sys-"])))
    a["all_coordinates_equal"] = (delta[i, j] < 1.0e-10).all(axis=1)
    if not np.isfinite(a[["UU", "err"]]).all().all() or min(a.err) <= 0:
        raise ValueError("Invalid unpolarized data")
    archive = read(up / "predictions_with_pulls.csv").set_index("source_row").loc[a.source_row]
    np.testing.assert_allclose(
        a[["UU", "err"]].values,
        archive[["unp_beam_unp_target_xsec", "unp_beam_unp_target_xsec_err"]].values,
        atol=1e-12,
        rtol=1e-10,
    )
    return a, source, measured


def responses(b, kin, phi):
    E, Q2, xb, t = kin.T
    Q2, x, t, eps, y, xi, K, _, _, old, dt, ang, P1, P2 = b.prepare_bkm10_kinematics(E, Q2, xb, t, phi)
    lo = 1 - y - 0.25 * (eps * y) ** 2
    hi = 1 - y + 0.25 * (eps * y) ** 2
    # The original auxiliary layer includes sqrt(lo/hi) in Ktilde. The
    # alternate definition absorbs the lepton factor in K only.
    alternate = K * np.sqrt(Q2 / lo)
    np.testing.assert_allclose(old, alternate * np.sqrt(lo / hi), atol=1e-13, rtol=1e-13)
    # Independent kinematic calculation directly from t - t_min.
    t0 = -Q2 * (2 * (1 - x) * (1 - np.sqrt(1 + eps**2)) + eps**2) / (4 * x * (1 - x) + eps**2)
    had = (1 - x) * np.sqrt(1 + eps**2) + (t - t0) * (eps**2 + 4 * x * (1 - x)) / (4 * Q2)
    np.testing.assert_allclose(alternate, np.sqrt((t0 - t) * had), atol=1e-13, rtol=1e-13)
    tau = -t / (4 * b._MASS_OF_PROTON_IN_GEV**2)
    ge = (1 - 0.24 * tau) / (1 + 10.98 * tau + 12.82 * tau**2 + 21.97 * tau**3)
    gm = (
        b._PROTON_MAGNETIC_MOMENT * (1 + 0.12 * tau) / (1 + 10.97 * tau + 18.86 * tau**2 + 6.55 * tau**3)
    )
    f2 = (gm - ge) / (1 + tau)
    f1 = gm - f2
    phase = (
        b._CONVERSION_FACTOR
        * b._QED_FINE_STRUCTURE**3
        * x
        * y**2
        / (8 * np.pi * Q2**2 * np.sqrt(1 + eps**2))
    )
    bh = phase * b.bh_squared(1.0, 0.0, Q2, x, t, eps, y, K, f1, f2, ang, P1, P2)

    def coefficients(kt):
        def term(h, e, ht):
            return phase * b.interference_amplitude(
                1.0,
                0.0,
                Q2,
                x,
                t,
                eps,
                y,
                xi,
                K,
                f1,
                f2,
                kt,
                dt,
                ang,
                P1,
                P2,
                h,
                ht,
                e,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                True,
            )

        return np.stack([term(*v) for v in np.eye(3)], axis=1)

    # Restrict this test to the transverse twist-two amplitude, Le and
    # Keller Eq. (9). Restore the original routine even if evaluation fails.
    keep = b.f_eff
    try:
        b.f_eff = lambda *args, **kwargs: 0.0
        cached = coefficients(old)
        changed = coefficients(alternate)
    finally:
        b.f_eff = keep
    return bh, cached, changed, old, alternate


def per_setting(rows, orig, alt):
    """Linear sensitivity of Re H with the other local amplitudes held fixed.

    Also record the rank of the free three-CFF + constant design. No solution
    of a deficient unrestricted problem is treated as a new CFF extraction.
    """
    records = []
    for key, group in rows.groupby("Set #"):
        n = group.index.to_numpy()
        sig = group.err.to_numpy()
        pred = group[["Pred ReH", "Pred ReE", "Pred ReHt"]].values[0]
        data = (group.UU - group.BH).to_numpy() / sig
        result = {
            "source_set": int(key),
            "experiment": group.experiment.iloc[0],
            "angles": len(n),
            "source_ReH": pred[0],
            "source_ReH_sd": group["Pred ReH Std"].iloc[0],
        }
        for label, x in [("archived", orig[n]), ("alternate", alt[n])]:
            X = np.column_stack([x, np.ones(len(n))]) / sig[:, None]
            s = np.linalg.svd(X, compute_uv=False)
            result[label + "_rank"] = np.linalg.matrix_rank(X)
            result[label + "_singular_ratio"] = s[-1] / s[0]
            target = data - X[:, 1:] @ np.r_[pred[1:], group["Pred dvcs"].iloc[0]]
            v = X[:, 0]
            result[label + "_conditional_ReH"] = (target @ v) / (v @ v)
            result[label + "_conditional_chi2"] = np.sum(
                (target - result[label + "_conditional_ReH"] * v) ** 2
            )
            profiled = v - X[:, 1:] @ np.linalg.lstsq(X[:, 1:], v, rcond=None)[0]
            result[label + "_profiled_ReH_sensitivity"] = np.linalg.norm(profiled)
        result["conditional_change"] = (
            result["alternate_conditional_ReH"] - result["archived_conditional_ReH"]
        )
        result["conditional_change_over_source_sd"] = (
            result["conditional_change"] / result["source_ReH_sd"]
        )
        records.append(result)
    return pd.DataFrame(records)


def score(rows):
    return {
        k: float(np.sqrt(np.mean(((rows[k] - rows.UU) / rows.err) ** 2)))
        for k in ("archived", "alternate", "spinor", "reverse_alternate", "reverse_archived")
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("spin", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument(
        "--upstream", type=Path, help="Optional upstream directory in the original Rivanna kit"
    )
    args = ap.parse_args()
    up = args.upstream
    out = args.out.resolve()
    if any(
        out.is_relative_to(d.resolve()) for d in (args.spin, up, Path(__file__).parent) if d is not None
    ):
        raise ValueError("Choose an audit directory outside the input and source trees")
    out.mkdir(exist_ok=True, parents=True)
    b = checked_module(up / "bkm10_observables_corrected.py", ARCHIVE_SHA) if up is not None else None
    spinors = checked_module(Path(__file__).with_name("spinors.py"), SPINORS_SHA)
    inp = args.spin / "inputs"
    cache = read(inp / "archived_UU.csv")
    a, source, measured = prepared(inp, cache)
    checks = []

    def match(name, computed, reference, tol):
        x, y = np.asarray(computed, float), np.asarray(reference, float)
        if x.shape != y.shape:
            raise ValueError("Shape mismatch for " + name)
        err = float(np.max(np.abs(x - y)))
        checks.append({"test": name, "max_abs": err, "tolerance": tol, "passed": bool(err <= tol)})

    if up is not None:
        raw, raw_source, raw_measured = rebuild(up)
        cols = [
            "Set #",
            "source_row",
            "phi_deg",
            "UU",
            "err",
            "Pred ReH",
            "Pred ReH Std",
            "Pred ReE",
            "Pred ReHt",
            "Pred dvcs",
        ]
        match("raw selection and local constants", raw[cols], a[cols], 1e-12)
        match("raw source coordinates", raw_source, source, 1e-13)
        match("raw measured coordinates", raw_measured, measured, 1e-13)
        if raw.experiment.tolist() != a.experiment.tolist():
            raise ValueError("Experimental labels differ")
        a, source, measured = raw, raw_source, raw_measured
    match("cached setting IDs", a["Set #"], cache["Set #"], 0)
    match("source coordinates", source, cache[["k", "q_squared", "x_b", "t"]], 1e-13)
    match("azimuths", a.phi, cache.phi, 1e-12)
    match(
        "local inputs",
        a[["Pred ReH", "Pred ReE", "Pred ReHt", "Pred dvcs"]],
        cache[["Pred ReH", "Pred ReE", "Pred ReHt", "DVCSsq"]],
        1e-12,
    )
    summary = {
        "rows": len(a),
        "settings": int(a["Set #"].nunique()),
        "exact_matches": int(a.loc[a.all_coordinates_equal, "Set #"].nunique()),
        "raw_source_check": up is not None,
        "source_sha256": ARCHIVE_SHA if b else None,
        "spinors_sha256": SPINORS_SHA,
        "scope": "Fixed local CFFs, DVCS constants and Kelly form factors. Only the Ktilde factor in the transverse interference harmonics changes.",
        "conditional_test": "One-parameter sensitivity of Re H with all other local values fixed. No new DNN fit or uncertainty estimate.",
    }
    for label, kin in [("source", source), ("measured", measured)]:
        d = a.copy()
        _, _, spin, bhspin = spinors.scattering(*kin.T, np.rad2deg(d.phi.values))
        delta, kt0, kt1 = harmonic_shift(kin, d.phi.values)
        bh, orig, alt = bhspin, spin + delta, spin
        if b is not None:
            bh, orig, alt, old, new = responses(b, kin, d.phi.values)
            match(label + " archived Ktilde", old, kt0, 1e-13)
            match(label + " alternate Ktilde", new, kt1, 1e-13)
            match(label + " Kelly BH vs spin sums", bh, bhspin, 1e-9)
            match(label + " alternate interference vs spin sums", alt, spin, 1e-10)
            match(label + " archived interference vs shifted spin sums", orig, spin + delta, 1e-10)
        d[["energy", "Q2", "xB", "t"]] = kin
        d["Ktilde_archived"] = kt0
        d["Ktilde_alternate"] = kt1
        d["BH"] = bh
        d["BH_spinor"] = bhspin
        d[["U_H", "U_E", "U_Ht"]] = orig
        d[["U_H_alternate", "U_E_alternate", "U_Ht_alternate"]] = alt
        real = d[["Pred ReH", "Pred ReE", "Pred ReHt"]].values
        fixed = bh + d["Pred dvcs"]
        for name, coeff in [("archived", orig), ("alternate", alt)]:
            inter = np.sum(coeff * real, axis=1)
            d[name] = fixed + inter
            d["reverse_" + name] = fixed - inter
        d["spinor"] = bhspin + d["Pred dvcs"] + np.sum(spin * real, axis=1)
        d["change_over_error"] = (d.alternate - d.archived) / d.err
        if label == "source":
            match("cached BH", bh, cache.BH, 1e-10)
            match("cached original", d.archived, cache.original, 1e-10)
            match("cached original coefficients", orig, cache[["U_H", "U_E", "U_Ht"]], 1e-10)
            match(
                "cached alternate coefficients",
                alt,
                cache[["U_H_alternate", "U_E_alternate", "U_Ht_alternate"]],
                1e-10,
            )
            result = score(d)
            rms = [result[k] for k in ("archived", "alternate", "reverse_alternate")]
            summary["historical_rms"] = {
                "columns": ["archived", "alternate", "reverse_alternate"],
                "reference": [1.117, 1.109, 2.964],
                "actual": rms,
                "status": "pass"
                if np.allclose(rms, [1.117, 1.109, 2.964], atol=0.0005, rtol=0)
                else "review",
            }
        d.to_csv(out / (label + "_predictions.csv"), index=False)
        sensitivity = per_setting(d, orig, alt)
        sensitivity.to_csv(out / (label + "_sensitivity.csv"), index=False)
        summary[label] = {
            "rms": score(d),
            "by_experiment": {k: score(group) for k, group in d.groupby("experiment")},
            "max_abs_prediction_change_over_error": float(abs(d.change_over_error).max()),
            "archived_rank_counts": sensitivity.archived_rank.value_counts().to_dict(),
            "alternate_rank_counts": sensitivity.alternate_rank.value_counts().to_dict(),
            "conditional_abs_change_over_source_sd_median": float(
                abs(sensitivity.conditional_change_over_source_sd).median()
            ),
        }
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False)
    summary["failed"] = [entry["test"] for entry in checks if not entry["passed"]]
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Unpolarized source RMS", summary["source"]["rms"])
    print("Unpolarized measured-coordinate RMS", summary["measured"]["rms"])
    print("Checks", len(checks), "failed", summary["failed"])
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
