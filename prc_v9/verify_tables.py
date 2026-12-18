"""Match the printed spin results to the independent v8 calculations and v9 settings."""
import csv
from pathlib import Path

IV = {"onlyH": "1.97 0.97 2.21 1.27", "both": "1.54 0.92 0.84 1.25",
      "spin_both": "1.54 0.93 0.85 0.95", "spin_hold": "1.61 0.94 1.45 0.96"}
V = ("0.207 -0.172 1.82 1.852 -0.81 +2.88",
     "0.222 -0.586 3.18 0.697 -0.39 +0.96",
     "0.226 -0.209 4.53 1.648 -0.10 +3.75",
     "0.332 -0.526 7.09 0.663 -0.06 +1.61",
     "0.441 -0.904 5.62 0.209 -0.07 +0.54",
     "0.442 -1.328 8.51 0.157 +0.02 +0.41")


def read(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def spin_tables(out):
    checks = out / "v8/checks"
    table = {r["case"]: r for r in read(checks / "scorecard.csv")}
    for key, expected in IV.items():
        cols = ("Re_RMS", "total_angular", "E12-06-114_proj", "primary")
        if " ".join(f"{float(table[key][k]):.2f}" for k in cols) != expected:
            raise ValueError("Table IV mismatch for " + key)
    source = read(checks / "table_V.csv")
    panel = read(out / "data/matched_6.csv")
    if len(source) != 6 or len(panel) != 6:
        raise ValueError("Expected the six Fig. 11 settings")
    for label, r, s, expected in zip("abcdef", source, panel, V, strict=True):
        if int(r["Set #"]) != int(s["source_set"]) or label != s["panel"]:
            raise ValueError("Table V panel order differs from Fig. 11")
        columns = ("xi", "t", "QQ", "Hplus_cross", "ReH", "ImH")
        other = ("xi", "t_GeV2", "Q2_GeV2", "H_cross_joint", "ReH_joint", "ImH_joint")
        values = [float(r[k]) for k in columns]
        if any(not abs(v-float(s[k])) <= 1e-8 for v, k in zip(values, other)):
            raise ValueError("Table V and the matched curves differ")
        if "{:.3f} {:.3f} {:.2f} {:.3f} {:+.2f} {:+.2f}".format(*values) != expected:
            raise ValueError("Table V mismatch for panel " + label)
    return {"IV": "16 entries from residuals", "V": "36 entries in Fig. 11 panel order"}
