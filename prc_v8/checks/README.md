# Check the v8 spin extraction

Run from the repository root in the spin analysis environment with NumPy 2, SciPy and pandas. Point `SPIN` at a staged analysis directory containing `inputs/` and `results/`. Give each audit its own directory under `outputs/` or outside the repository, separate from the spin files.

```bash
SPIN=/path/to/work/spin
python prc_v8/checks/run.py --repo "$PWD" --spin "$SPIN" --out "$SPIN/../audit"
```

Add `--central-only` to check the 16 central fits before spending time on replicas. This mode requires the model, curve and CFF files for each case, plus `comparison.csv` and `paired_observables.csv`. It skips both ensembles and their combined tables. Neither mode starts a fit.

## What the audit establishes

- Reapply the kinematic cuts to the original 189 local CFF estimates. Match the 160 retained rows to the 102 archived NLO operators. Verify checksums, the row permutation and the sign of both mapped weight components on both integration grids. Compare the starting network with the v0.3.0 checkpoint.
- Evaluate the signed-flavor Born example, the input-scale forward limit, the crossover and the six GPD curves. For each fitted model, recompute all CFFs using a separate implementation of the field and contraction. These calculations share the archived QCD evolution and hard kernels with the fit. The Born example tests the pole prescription alone.
- Match 3,291 angular observations to 158 CFF settings and reconstruct their errors. Compute helicity responses by summing explicit spinors. Check the unpolarized Bethe–Heitler and interference terms, the angular projections, the E12-06-114 residuals and the profiled predictions for 110 beam and target pairs.
- In the full run, recompute the GPD and CFF sample standard deviations for each set of 32 draws. The three negative control indices in the continuation file are excluded from the spread. The integrated percentage is 100 times the square root of the ratio of two integrals, summed over the six panels. The numerator integrates the pointwise sample variance over x. The denominator integrates the square of the central `spin_both` curve. Each curve uses 301 points and the trapezoid rule.

The audit evaluates saved weights and replica arrays. It does not rerun optimization, infer convergence, validate a covariance model or estimate total uncertainty. Agreement with the archived spreads alone cannot demonstrate that a new fit is adequate.

## Reading the results

Start with `summary.json` and `claims.csv`. A failed consistency check, missing input, invalid shape or nonfinite comparison gives a nonzero exit status. Some input failures stop the run before it writes a summary. Historical numerical targets are marked `benchmark`. A finite departure from a rounded benchmark is marked `review` and does not by itself fail a new fit. Inspect these deviations before quoting any numbers.

| Output | Use |
| --- | --- |
| `scorecard.csv`, `frozen_comparison.csv` | Recomputed fit metrics and differences from the frozen v8 reference, including the maximum absolute change in each CFF |
| `central.csv`, `table_V.csv`, `figure_7.csv` | Reconstructed central values, six selected settings and E12-06-114 projections |
| `shape_changes.csv` | Integrated differences between central solutions using a common `spin_both` denominator |
| `replica_spreads.csv` | Individual panel spreads in full mode. The integrated values are in `claims.csv` |
| `LO_vector.csv`, `UU.csv`, `angle_selection.csv` | Pole test, unpolarized predictions and matched angular responses |

## Optional source check

By default the angular and paired checks begin with the public measurement rows and Table V transcription. This verifies their use in the fit. Checking the original row selection and PDF transcription also requires PyMuPDF and a separate directory containing the following files from the Rivanna archive.

- `data_20260807_003945.csv`
- `dvcs_xsec_diff_excluded_rows.csv`
- `Pisano_1501.07052v1.pdf`

Pass that directory with `--upstream /path/to/upstream`. This mode reapplies the supplied exclusion list and parses Table V on PDF pages 25–27. It records the input source in `summary.json`. The exclusion decisions themselves are taken as given.
