# Unpolarized check of the two Ktilde prescriptions

From the repository root, use the staged `spin` directory. The script needs only NumPy, pandas and the four prepared CSVs in `spin/inputs`. It can run before any fit.

```bash
python prc_v8/checks/uu_source.py --spin /path/to/work/spin --out /path/to/work/uu
```

The hadronic prescription uses explicit spin sums. To reconstruct the archived prediction the script adds the exact change in the constant and second cosine interference harmonics at fixed K. It compares both sets of coefficients with `archived_UU.csv` for 3,291 observations at 158 settings. In public mode the alternate and spinor columns share a calculation.

`summary.json` reports normalized RMS residuals separately at the local CFF coordinates and the measured coordinates. In the former, the archived and hadronic values round to 1.117 and 1.109. `checks.csv` records numerical tests. The per-setting sensitivity calculations vary only the real part of H, with the other CFFs and constant DVCS term fixed. They do not replace the original fits or determine a new uncertainty.

## Optional comparison with the original source

Add `--upstream /path/to/GPD_PRC_v8_Rivanna/upstream` to reselect observations, rebuild errors and compare the public calculation with the archived harmonic routine. This needs the original `bkm10_observables_corrected.py`, `data_20260807_003945.csv`, `dvcs_xsec_diff_excluded_rows.csv`, `final_summary_by_DNN.csv` and `predictions_with_pulls.csv`. Both the local spinor script and the optional external Python source must match the SHA-256 values in `uu_source.py` before they run.

### Isolated test with the full Rivanna kit

Set `KIT` to the absolute path of the unpacked kit and run from the repository root. This test copies only the two checked programs and four prepared inputs to a temporary directory. It checks the public calculation first, then verifies the original sources independently. Python runs in isolated mode with the installed environment.

```bash
(
set -eu
: "${KIT:?Set KIT to the full Rivanna kit directory}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/src" "$tmp/spin"
cp prc_v8/checks/uu_source.py prc_v8/checks/spinors.py "$tmp/src/"
cd "$tmp"
python -I - "$KIT" <<'PY'
from pathlib import Path
from sys import argv
from zipfile import ZipFile
with ZipFile(Path(argv[1]) / "reference/GPD_spin_analysis.zip") as archive:
    for name in ("archived_UU", "local_terms", "real", "measurement_rows"):
        archive.extract(f"inputs/{name}.csv", "spin")
PY
python -I src/uu_source.py --spin spin --out public
python -I src/uu_source.py --spin spin --out primary --upstream "$KIT/upstream"
python -I - <<'PY'
from pathlib import Path
import json
import numpy as np
reports = [json.loads(Path(d, "summary.json").read_text()) for d in ("public", "primary")]
for full, report in enumerate(reports):
    assert report["raw_source_check"] == bool(full) and not report["failed"]
    assert (report["rows"], report["settings"]) == (3291, 158)
    assert report["historical_rms"]["status"] == "pass"
for grid in ("source", "measured"):
    for key, value in reports[0][grid]["rms"].items():
        np.testing.assert_allclose(value, reports[1][grid]["rms"][key], atol=1e-10, rtol=0)
PY
)
```
