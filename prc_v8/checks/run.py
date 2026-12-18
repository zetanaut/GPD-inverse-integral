"""Independent numerical checks of the spin analysis. See README.md for scope."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from born import born
from fields import Grid, gjr, neural, nuisance
from spinors import scattering

claims = []


def compare(test, got, expected, atol=0, kind="consistency"):
    got = np.asarray(got, float)
    expected = np.asarray(expected, float)
    same = got.shape == expected.shape
    diff = np.abs(got - expected) if same else np.array([np.inf])
    largest = np.max(diff)
    relative = np.max(diff / np.maximum(np.abs(expected), max(atol, 1e-12))) if same else np.inf
    single = got.ndim == 0 and expected.ndim == 0
    valid = same and np.isfinite(got).all() and np.isfinite(expected).all()
    status = (
        "pass" if valid and largest <= atol else ("review" if valid and kind == "benchmark" else "fail")
    )
    claims.append(
        {
            "test": test,
            "kind": kind,
            "status": status,
            "expected": float(expected) if single else str(expected.shape),
            "actual": float(got) if single else str(got.shape),
            "max_abs": largest,
            "max_scaled_relative": relative,
            "atol": atol,
        }
    )


def benchmark(test, value, expected, tol):
    compare(test, value, expected, tol, "benchmark")


def csv(p):
    return pd.read_csv(p, float_precision="round_trip")


def rms(a):
    return np.sqrt(np.mean(np.square(a)))


def ids(frame):
    return frame["Set #"].to_numpy()


def real_grid(up, inp):
    setup = json.loads((inp / "setup.json").read_text())
    for path, key in [
        (up / "final_summary_by_DNN.csv", "source_DNN"),
        (up / "banks/index.json", "nlo_source_index"),
    ]:
        if sha256(path.read_bytes()).hexdigest() != setup[key]:
            raise ValueError("Source file checksum mismatch for " + path.name)
    allrows = csv(up / "final_summary_by_DNN.csv")
    d = (
        allrows.loc[(allrows.QQ > 1.5) & (4 * abs(allrows.t) <= allrows.QQ)]
        .copy()
        .reset_index(drop=True)
    )
    d["xi"] = d.x_b / (2 - d.x_b)
    compare(
        "Local selection, unique xi, t and operator pairs",
        [len(allrows), len(d), d.xi.nunique(), d.t.nunique(), len(d.drop_duplicates(["xi", "QQ"]))],
        [189, 160, 67, 79, 102],
    )
    r = csv(inp / "real.csv")
    compare(
        "DNN source rows and quoted errors",
        d[["Set #", "k", "QQ", "x_b", "t", "xi", "Pred ReH", "Pred ReH Std"]],
        r[["source_set", "k_GeV", "Q2_GeV2", "xB", "t_GeV2", "xi", "ReH_source", "sigma_reported"]],
        1e-13,
    )
    terms = csv(inp / "local_terms.csv")
    compare("Local unpolarized terms", d[terms.columns], terms, 1e-13)
    return d


def check_operators(g, inp):
    # Resolve the permutation explicitly, including both real and imaginary signs.
    r = csv(inp / "real.csv")
    mapping = np.full(102, -1, dtype=int)
    for slot, bank in zip(g.labels, r.bank):
        if int(bank) != bank or mapping[slot] not in (-1, bank):
            raise ValueError("Invalid mapping for the source operator")
        mapping[slot] = int(bank)
    if sorted(mapping) != list(range(102)):
        raise ValueError("The spin bank is not a permutation of 102 operators")
    with np.load(inp / "nlo.npz", allow_pickle=False) as op:
        for i, name in enumerate(("nominal", "reference")):
            compare(name + " mapped integration nodes", op[name + "_x"][mapping], g.nodes)
            compare(
                name + " mapped weights, both CFF signs", op[name + "_weights"][mapping], -g.weights[i]
            )
    return int(np.count_nonzero(mapping != np.arange(102)))


def angular_grid(up, inp, d, out):
    reference = csv(inp / "measurement_rows.csv").sort_values("source_row").reset_index(drop=True)
    if not reference.source_row.is_unique:
        raise ValueError("Duplicate angular source rows")
    # Compare the rows the fit actually loads against the public measurement table.
    fit = pd.concat([csv(inp / "helicity.csv"), csv(inp / "nearby.csv")], ignore_index=True)
    order = ["source_set", "phi_deg"]
    rb = reference.sort_values(order)
    fb = fit.sort_values(order)
    cols = ["source_set", "k", "q_squared", "x_b", "t", "phi_deg", "xsec_diff", "xsec_diff_err"]
    compare("Angular likelihood rows", rb[cols], fb[cols], 1e-13)
    if rb.experiment.tolist() != fb.experiment.tolist():
        raise ValueError("Experimental labels differ")
    if up is None:
        selected = reference.rename(
            columns={
                "x_b": "xB",
                "q_squared": "Q2",
                "phi_deg": "phi",
                "xsec_diff": "exp del4sig (nb/GeV^4)",
                "xsec_diff_errstat": "del4sig_stat",
                "xsec_diff_errsyst_plus": "del4sig_sys+",
                "xsec_diff_errsyst_minus": "del4sig_sys-",
            }
        ).set_index("source_row")
    else:
        raw = csv(up / "data_20260807_003945.csv")
        excluded = csv(up / "dvcs_xsec_diff_excluded_rows.csv").source_row
        selected = raw.drop(index=excluded).copy()
        compare(
            "Source table selection count", [len(raw), len(excluded), len(selected)], [7055, 231, 6824]
        )
    offsets = (
        selected[["xB", "Q2", "k", "t"]].to_numpy()[:, None]
        - d[["x_b", "QQ", "k", "t"]].to_numpy()[None, :]
    )
    match = (np.abs(offsets) <= [1e-10, 0.005001, 0.007201, 0.00011]).all(-1)
    compare("Multiple possible CFF matches", sum(match.sum(1) > 1), 0)
    i, j = np.where(match)
    angle = selected.iloc[i].copy()
    angle["source_set"] = ids(d)[j]
    angle["source_row"] = angle.index
    if angle.experiment.tolist() != reference.experiment.tolist():
        raise ValueError("Angular experiments differ")
    compare(
        "Raw row index, source set, energy, Q2, xB, t, angle, half difference",
        angle[["source_row", "source_set", "k", "Q2", "xB", "t", "phi", "exp del4sig (nb/GeV^4)"]],
        reference[["source_row", "source_set", "k", "q_squared", "x_b", "t", "phi_deg", "xsec_diff"]],
        1e-13,
    )
    compare(
        "Angle counts CLAS E00 E07 E12",
        [sum(angle.experiment.str.startswith(s)) for s in ("e1-", "E00", "E07", "E12")],
        [1422, 468, 324, 1077],
    )
    compare("CFF settings with matched angles", len(np.unique(j)), 158)
    err = angle[["del4sig_sys+", "del4sig_sys-"]].astype(float).abs().max(axis=1)
    angle["del4sig_sigma"] = np.hypot(angle.del4sig_stat, err)
    compare("Half-difference errors", angle.del4sig_sigma, reference.xsec_diff_err, 1e-13)
    # Compare explicit sums for electron helicities and fixed-axis target spins.
    lu, _, _, _ = scattering(*angle[["k", "Q2", "xB", "t", "phi"]].values.T)
    ranks = [np.linalg.matrix_rank(lu[j == k], tol=np.max(abs(lu[j == k])) * 1e-9) for k in np.unique(j)]
    compare("Maximum response rank", max(ranks), 2)
    angle[["aH", "aE", "aHt"]] = lu
    angle[
        [
            "source_row",
            "source_set",
            "experiment",
            "k",
            "Q2",
            "xB",
            "t",
            "phi",
            "exp del4sig (nb/GeV^4)",
            "del4sig_sigma",
            "aH",
            "aE",
            "aHt",
        ]
    ].to_csv(out / "angle_selection.csv", index=False)
    return angle, j, lu


def pair_grid(up, inp, out):
    pairs = csv(inp / "clas_table_v.csv")
    cols = [
        "Q2",
        "xB",
        "minus_t",
        "phi_deg",
        "LU",
        "stat_LU",
        "syst_LU",
        "UL",
        "stat_UL",
        "syst_UL",
        "cAUT",
        "LL",
        "stat_LL",
        "syst_LL",
        "cALT",
    ]
    source = "Prepared Pisano Table V transcription"
    if up is not None:
        import fitz

        values = []
        with fitz.open(up / "Pisano_1501.07052v1.pdf") as doc:
            for page, n in zip((24, 25, 26), (62, 62, 42)):
                text = doc[page].get_text().split("(deg)", 1)[1].replace("−", "-")
                vals = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)", text)
                values.extend(np.asarray(vals[: 15 * n], float).reshape(n, 15))
        tab = pd.DataFrame(values, columns=cols)
        compare("Independent PDF transcription", tab, pairs[cols], 1e-12)
        pairs = tab
        source = "Pisano Table V, PDF pages 25-27 via PyMuPDF"
    use = (pairs.stat_LU > 0) & (pairs.stat_UL > 0)
    p = pairs.loc[use & (pairs.Q2 > 1.5) & (4 * pairs.minus_t <= pairs.Q2)].copy()
    compare("Printed, usable, retained pairs", [len(pairs), sum(use), len(p)], [166, 165, 110])
    p["t"] = -p.minus_t
    p["E"] = 5.932
    for a in ["LU", "UL"]:
        p["sigma_" + a] = np.hypot(p["stat_" + a], p["syst_" + a])
    lu, ul, _, _ = scattering(*p[["E", "Q2", "xB", "t", "phi_deg"]].values.T)
    return p, np.stack([lu, ul], axis=1), source


def pair_fit(p, resp, v):
    n = np.einsum("nji,ni->nj", resp, v)
    a = p[["LU", "UL"]].values
    w = 1 / p[["sigma_LU", "sigma_UL"]].values ** 2
    lam = np.maximum(0, np.sum(w * n * a, axis=1) / np.sum(w * n**2, axis=1))
    prediction = n * lam[:, None]
    chi = np.sum(w * (a - prediction) ** 2, axis=1)
    return chi, lam, prediction, n


def unpolarized(inp, out):
    d = csv(inp / "archived_UU.csv")
    _, _, uu, bh = scattering(d.k, d.q_squared, d.x_b, d.t, np.rad2deg(d.phi))
    compare(
        "Unpolarized spinor response vs alternate Ktilde",
        uu,
        d[["U_H_alternate", "U_E_alternate", "U_Ht_alternate"]],
        1e-10,
    )
    compare("Unpolarized spinor BH squared", bh, d.BH, 1e-9)
    source = d[["Pred ReH", "Pred ReE", "Pred ReHt"]].values
    interference = np.sum(source * uu, axis=1)
    pred = bh + d.DVCSsq
    for title, v, ref in [
        ("archived", d.original, 1.117),
        ("spinors", pred + interference, 1.109),
        ("reverse interference", pred - interference, 2.964),
    ]:
        benchmark(
            "UU " + title,
            rms((v - d.unp_beam_unp_target_xsec) / d.unp_beam_unp_target_xsec_err),
            ref,
            0.0005,
        )
    pd.DataFrame(
        {
            "source_set": d["Set #"],
            "phi_rad": d.phi,
            "archived": d.original,
            "spinors": pred + interference,
            "BH": bh,
            "interference": interference,
        }
    ).to_csv(out / "UU.csv", index=False)


def baseline(repo, inp, g):
    with np.load(repo / "analysis/checkpoints/local_cff.npz", allow_pickle=False) as f:
        state = dict(f)
    with np.load(inp / "v7_network.npz", allow_pickle=False) as f:
        if list(state) != f.files or any(not np.array_equal(state[k], f[k]) for k in state):
            raise ValueError("Starting model differs from the original local CFF checkpoint")
    v7 = g.cffs(state, "v7")[0]
    compare("Previous real-only model", v7, csv(inp / "real.csv")[["ReH_v7", "ImH_v7"]], 1e-9)
    compare("Old extracted negative Im H count", sum(v7[:, 1] < 0), 160)
    x, w = np.polynomial.legendre.leggauss(180)
    x = np.r_[(x + 1) / 2, 0.4]
    fw = neural(state, x[None, :], np.zeros(1), np.zeros(1), 2)[0]
    for label, f, refH, refMom in [("old", fw, -0.40, 0.26), ("GJR08", gjr(x), 0.64, 1.0)]:
        benchmark(label + " forward charge at x=0.4", 2 / 9 * sum(f[-1, :2]), refH, 0.005)
        benchmark(
            label + " momentum fraction", 0.5 * w @ (x[:-1] * f[:-1, 0] + f[:-1, 2]), refMom, 0.005
        )


def integrate(h):
    return np.sqrt(np.sum(np.trapezoid(h * h, dx=1 / 300, axis=-1)))


def ratio(h, ref):
    return 100 * integrate(h) / integrate(ref)


def ensembles(results, out, shapes):
    ref = shapes["spin_both"]
    curves = csv(results / "GPD_spin_curves.csv")
    cffs = csv(results / "GPD_spin_CFFs.csv")
    compare(
        "Summary GPD central grid",
        curves[["x", "xi", "t_GeV2", "Hplus"]],
        csv(results / "spin_both_curves.csv")[["x", "xi", "t_GeV2", "Hplus"]],
        1e-12,
    )
    stats = []
    for label, target in [("conditional", 2.20), ("continued", 3.28)]:
        with np.load(results / (label + "_replicas.npz")) as z:
            names = z["index"]
            compare(
                label + " draw records", np.sort(names), np.arange(-3 if label == "continued" else 0, 32)
            )
            idx = np.flatnonzero(names >= 0)
            h = z["Hplus"][idx]
            compare(
                label + " positive ImH signs",
                int(np.sum(z["CFF"][idx, :, 1] > 0)),
                32 * 160,
                0,
                "benchmark",
            )
            s = np.sqrt(np.sum((h - h.mean(0)) ** 2, axis=0) / (len(h) - 1))
            mean_column = "mean" if label == "conditional" else "mean_continued"
            compare(label + " curve mean", h.mean(axis=0).ravel(), curves[mean_column], 2e-10)
            if label == "conditional":
                compare(
                    "Conditional 16th and 84th percentiles",
                    np.quantile(h, [0.16, 0.84], axis=0).reshape(2, -1).T,
                    curves[["q16", "q84"]],
                    2e-10,
                )
            compare(label + " uncertainty column", s.ravel(), curves["std_" + label], 2e-10)
            compare(
                label + " CFF sample deviations",
                z["CFF"][idx].std(axis=0, ddof=1),
                cffs[[name + "_" + label + "_std" for name in ("ReH", "ImH", "ImE", "ImHt")]],
                2.0e-10,
            )
            benchmark(label + " integrated spread (%)", ratio(s, ref), target, 0.005)
            for i, (b, c) in enumerate(zip(s, ref)):
                stats.append({"ensemble": label, "panel": chr(97 + i), "relative_percent": ratio(b, c)})
            if label == "continued":
                compare("Continuation steps", z["iterations"][idx], np.repeat(48, 32), 0, "benchmark")
                for k, target, key in [
                    (-3, 18.66, "spin_profile"),
                    (-2, 3.74, "spin_both"),
                    (-1, 0.66, "spin_both"),
                ]:
                    v = z["Hplus"][names == k][0]
                    benchmark(
                        "Control " + str(k) + " shift (%)",
                        ratio(v - shapes[key], shapes[key]),
                        target,
                        0.005,
                    )
    pd.DataFrame(stats).to_csv(out / "replica_spreads.csv", index=False)
    for name, ref_shift in [("spin_profile", 17.51), ("spin_wide", 18.13), ("spin_narrow", 5.45)]:
        benchmark(name + " relative shape shift (%)", ratio(shapes[name] - ref, ref), ref_shift, 0.005)


def run(args):
    claims.clear()
    repo = args.repo.resolve()
    up = args.upstream
    inp = args.spin / "inputs"
    results = args.spin / "results"
    frozen = repo / "prc_v8/benchmark/results"
    out = args.out.resolve()
    if (out.is_relative_to(repo) and not out.is_relative_to(repo / "outputs")) or out.is_relative_to(args.spin.resolve()):
        raise ValueError("Use a separate audit directory under outputs or outside the repository, separate from the spin tree")
    out.mkdir(exist_ok=True, parents=True)
    born(out)
    d = real_grid(repo / "data/experimental", inp)
    g = Grid(repo / "data/experimental/banks", d)
    permuted = check_operators(g, inp)
    baseline(repo, inp, g)
    a, j, lu = angular_grid(up, inp, d, out)
    p, response, source = pair_grid(up, inp, out)
    unpolarized(inp, out)
    paired_cols = ["Q2", "xB", "t", "E", "phi_deg", "LU", "sigma_LU", "UL", "sigma_UL"]
    compare(
        "Paired measurements and errors",
        p[paired_cols],
        csv(results / "paired_observables.csv")[paired_cols],
        1.0e-12,
    )

    # Profile out the nonnegative cross section scale in each pair individually.
    def chi2(trial):
        return pair_fit(p, response, np.tile([1.0, 0.0, trial], (len(p), 1)))[0].sum()

    axial = minimize_scalar(chi2, bounds=(-1.0, 2.0), method="bounded", options={"xatol": 1e-11})
    benchmark("Im Htilde / Im H for Im E=0", axial.x, 0.38, 0.005)
    benchmark("Pair minimum, one common ratio", axial.fun, 98, 0.5)
    benchmark("Pair sum, ratio zero", chi2(0), 176, 0.5)
    z = d.xi.values
    q = d.QQ.values
    t = d.t.values
    score = csv(results / "comparison.csv").set_index("case")
    keys = ["both", "onlyH", "pauli", "axial", "profile", "hold", "wide", "narrow", "short"]
    keys += ["spin_" + k for k in keys if k not in ("onlyH", "pauli")]
    if sorted(keys) != sorted(score.index):
        raise ValueError("Expected nine beam-only and seven spin fits")
    ref = csv(results / "spin_both_curves.csv")
    # Match rounded labels by both coordinates. Curves use full-precision settings.
    coords = np.array(
        [
            [0.207, -0.172],
            [0.222, -0.586],
            [0.226, -0.209],
            [0.332, -0.526],
            [0.441, -0.904],
            [0.442, -1.328],
        ]
    )
    idx = np.array(
        [np.where((abs(u - z) < 0.0005) & (abs(v - t) < 0.0005))[0].item() for u, v in coords]
    )
    x = np.tile(np.linspace(0, 1, 301), (6, 1))
    compare("Six x grids", ref.x, x.ravel(), 1.0e-13)
    compare(
        "Panel kinematics", ref[["xi", "t_GeV2"]], np.repeat(np.c_[z[idx], t[idx]], 301, axis=0), 1e-13
    )
    h = a["exp del4sig (nb/GeV^4)"].values
    sigma = a.del4sig_sigma.values

    def acc(val):
        return np.bincount(j, weights=val, minlength=160)

    info = acc((lu[:, 0] / sigma) ** 2)
    used = info > 0
    e12 = np.unique(j[a.experiment.str.startswith("E12")])

    def project(values):
        return np.divide(
            acc(lu[:, 0] * values / sigma**2), info, out=np.full(len(d), np.nan), where=used
        )

    observed = project(h)
    rows = []
    shapes = {}
    residuals = []
    archived = csv(frozen / "comparison.csv").set_index("case")
    for key in keys:
        tag = key.removeprefix("spin_")
        with np.load(results / (key + "_model.npz")) as f:
            state = dict(f)
        primary, refined = g.cffs(state, tag)
        cff = np.column_stack([primary, nuisance(state, tag, d.x_b, t, q)])
        measured = csv(results / (key + "_CFF.csv"))
        compare(key + " identifier order", ids(d), measured.source_set)
        compare(key + " all CFFs", cff, measured[["ReH", "ImH", "ImE", "ImHt"]], 1e-8)
        at_cross = g.charge(state, tag, z[:, None], z, t).ravel()
        compare(key + " crossover", at_cross, measured.Hplus_xi_Q02, 1e-8)
        curves = g.charge(state, tag, x, z[idx], t[idx])
        compare(
            key + " six GPD curves", curves.ravel(), csv(results / (key + "_curves.csv")).Hplus, 1e-8
        )
        compare(
            key + " curve kinematics",
            csv(results / (key + "_curves.csv"))[["x", "xi", "t_GeV2"]],
            ref[["x", "xi", "t_GeV2"]],
            1.0e-13,
        )
        shapes[key] = curves
        estimate = np.einsum("ni,ni->n", lu, cff[j, 1:])
        pred = project(estimate)
        pull = (pred - observed) * np.sqrt(info)
        compare(
            key + " effective projections",
            np.c_[observed, pred, pull][used],
            measured.loc[used, ["data_eff", "pred_eff", "pull_eff"]],
            1e-8,
        )
        compare(
            key + " projection errors and response ratios",
            np.c_[1 / np.sqrt(info[used]), project(lu[:, 1])[used], project(lu[:, 2])[used]],
            measured.loc[used, ["sigma_eff", "coefficient_iE", "coefficient_iHt"]],
            1.0e-8,
        )
        pv = g.project(state, tag, p)
        pairchi, scale, fit, numer = pair_fit(p, response, pv)
        if key == "spin_both":
            compare(
                "Reference paired CFFs and observables",
                np.c_[pv, numer, scale, fit, pairchi],
                csv(results / "paired_observables.csv")[
                    [
                        "ImH_interpolated",
                        "ImE",
                        "ImHt",
                        "n_LU",
                        "n_UL",
                        "scale",
                        "LU_fit",
                        "UL_fit",
                        "pair_chi2",
                    ]
                ],
                1e-7,
            )
            if not args.central_only:
                compare(
                    "Measured and calculated projections, Table V inputs",
                    cff,
                    csv(results / "GPD_spin_CFFs.csv")[["ReH", "ImH", "ImE", "ImHt"]],
                    1.0e-8,
                )
            vals = d[["Set #", "x_b", "QQ", "xi", "t"]].copy()
            vals[["ReH", "ImH", "ImE", "ImHt"]] = cff
            vals["Hplus_cross"] = at_cross
            vals["measured_projection"] = observed
            vals["calculated_projection"] = pred
            vals["sigma_projection"] = np.divide(
                1, np.sqrt(info), out=np.full(len(d), np.nan), where=used
            )
            vals["pull_projection"] = pull
            vals.to_csv(out / "central.csv", index=False)
            vals.iloc[idx].to_csv(out / "table_V.csv", index=False)
            vals.iloc[e12].to_csv(out / "figure_7.csv", index=False)
            compare("Positive interior samples", np.sum(curves[:, 1:-1] > 0), 6 * 299, 0, "benchmark")
            for k, value, expected, digits in [
                ("h", cff[6, 1], 2.93, 2),
                ("projection", pred[6], 3.88, 2),
                ("data", observed[6], 4.20, 2),
            ]:
                benchmark("Hall A example " + k, value, expected, 0.5 * 10 ** (-digits))
        scores = {
            "Re_RMS": rms((primary[:, 0] - d["Pred ReH"]) / d["Pred ReH Std"]),
            "total_angular": rms((estimate - h) / sigma),
            "E12-06-114_proj": rms(pull[e12]),
            "E12-06-114_below": int(np.sum(pull[e12] < 0)),
            "primary": np.sqrt(pairchi.mean()),
            "boundary": int(np.sum(scale == 0)),
            "positive_ImH": int(sum(primary[:, 1] > 0)),
            "median_abs_ImE": np.median(abs(cff[:, 2])),
            "median_abs_ImHt": np.median(abs(cff[:, 3])),
            "max_operator_diff": np.max(abs(primary - refined)),
        }
        rows.append(dict(case=key, **scores))
        for k, v in scores.items():
            tol = 0 if isinstance(v, int) else 1.0e-8
            compare(key + " " + k, v, score.loc[key, k], tol)
            residuals.append(
                {
                    "case": key,
                    "metric": k,
                    "value": v,
                    "reference": archived.loc[key, k],
                    "difference": v - archived.loc[key, k],
                }
            )
        old = csv(frozen / f"{key}_CFF.csv")
        for k, value in zip(("ReH", "ImH", "ImE", "ImHt"), cff.T):
            residuals.append(
                {
                    "case": key,
                    "metric": k + "_max_abs_change",
                    "value": max(abs(value - old[k])),
                    "reference": 0.0,
                    "difference": max(abs(value - old[k])),
                }
            )
    table = pd.DataFrame(rows).set_index("case")
    table.to_csv(out / "scorecard.csv")
    pd.DataFrame(residuals).to_csv(out / "frozen_comparison.csv", index=False)
    for case, v in [
        ("onlyH", [1.97, 0.97, 2.21, 1.27]),
        ("both", [1.54, 0.92, 0.84, 1.25]),
        ("spin_both", [1.54, 0.93, 0.85, 0.95]),
        ("spin_hold", [1.61, 0.94, 1.45, 0.96]),
    ]:
        for metric, r in zip(["Re_RMS", "total_angular", "E12-06-114_proj", "primary"], v):
            benchmark("Table IV " + case + " " + metric, table.loc[case, metric], r, 0.005)
    benchmark("Table IV positive reference ImH", table.loc["spin_both", "positive_ImH"], 160, 0)
    benchmark("Reference pair boundary count", table.loc["spin_both", "boundary"], 7, 0)
    for key, value in [("onlyH", 43), ("spin_both", 21)]:
        benchmark(key + " E12 points below", table.loc[key, "E12-06-114_below"], value, 0)
    # Differences all use the same six-curve reference norm.
    shifts = []
    for first, second in [
        ("onlyH", "both"),
        ("both", "spin_both"),
        ("onlyH", "spin_both"),
        ("spin_both", "spin_profile"),
        ("spin_both", "spin_wide"),
        ("spin_both", "spin_narrow"),
    ]:
        shifts.append(
            {
                "first": first,
                "second": second,
                "relative_percent": ratio(shapes[second] - shapes[first], shapes["spin_both"]),
            }
        )
    pd.DataFrame(shifts).to_csv(out / "shape_changes.csv", index=False)
    if not args.central_only:
        ensembles(results, out, shapes)
    report = pd.DataFrame(claims)
    report.to_csv(out / "claims.csv", index=False)
    summary = {
        "mode": "central" if args.central_only else "complete",
        "n_permuted_operators": permuted,
        "raw_source_check": up is not None,
        "pairs_source": source,
        "status": dict(report.status.value_counts().items()),
        "failures": report.loc[report.status == "fail", "test"].tolist(),
        "benchmark_deviations": report.loc[report.status == "review", "test"].tolist(),
        "scope": "Independent calculations from shared evolution kernels, measured inputs and fitted weights. No covariance model or new fit.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int) + "\n")
    print(json.dumps(summary, default=int))
    if summary["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("repo", "spin", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument(
        "--upstream",
        type=Path,
        help="Optional directory with raw cross sections, excluded row indices and original Pisano PDF",
    )
    ap.add_argument(
        "--central-only",
        action="store_true",
        help="Check all 16 central branches before running replicas",
    )
    run(ap.parse_args())
