# Closure tests for the PRC v8 manuscript

Run from the repository root with Python 3.10+, NumPy, SciPy and Matplotlib 3.7+ in the analysis environment. Use a fresh output directory.

```sh
python prc_v8/closure/run.py --repo "$PWD" --out "$PWD/outputs/v8-closure"
```

This CPU calculation evaluates saved double-precision networks and contracts them with the archived NLO operators. It requires no GPU, cluster job, optimizer run or network access. Rebuilding the operators or retraining the models would be separate calculations.

## What the command verifies

- `analytic/tables.csv` compares all 14 percentages in Tables I and II to the printed precision. `analytic/table_VI.csv` gives all 16 analytic coefficients after comparison to the Z1 registry in the research code. The program stops on disagreement.
- `analytic/diagnostics.json` gives the full and regional field errors, training objectives, checks of the reconstructed observations and polynomiality tests for all five networks. The independent residual uses 160 skewness values and 13 transfer values, with 192 and 384 quadrature nodes per region. The two CFF CSVs cover 45 ideal and 512 held-out points.
- `fig01_exact_closure.pdf`, `fig02_exact_surface.pdf` and `fig03_exact_noisy.pdf` correspond to Figs. 3, 4 and 5. The filenames follow the original figure assets. The plotting code independently evaluates the fields and complex CFFs. It exports numerical grids in NPZ files and records differences from the release in `closure_checks.json`. Both CFF components change sign once when converting the archived operator output to Eq. (3). Objectives use internal signs.
- `history/table_iii.json` reports arithmetic based on the printed numbers. Standalone v8 replay requires an explicit records path. The [current workflow](../../prc_v9/README.md#historical-inputs) accepts a separate archive. The status `MISSING_ORIGINAL_RECORDS` means the 24 retained starts and their spread have **not** been independently verified.
- `history/table_vii.csv` identifies the source of each row. Both CFF-only rows use saved weights. The two joint rows use archived scores and newly evaluated analytic targets by default. The exact CFF-only error in A is 0.48476743%, which rounds to **0.48%**. The v8 draft prints 0.49%. The v9 draft uses the corrected 0.48%. The report preserves that discrepancy. The forward covariance, pseudodata and two CFF input sets are exported beside the report.

## Optional historical inputs

Pass `--records /path/to/records.csv` to recompute Table III from the original diagnostics and accepted states. Use the header and seed order in `records_template.csv`. Supply one record for each seed from 106 through 136. For each accepted state, supply its path relative to the CSV and SHA-256 digest. The calculation applies the acceptance rules to the supplied diagnostics. Independent validation of the original stationarity and CFF diagnostics still requires the run histories.

Pass `--pdf-exact /path/to/exact.npz` and/or `--pdf-half /path/to/half.npz` to check the joint fits in Table VII. All optional model files use the same 16 named float64 arrays as the release closure checkpoints. The code checks the resulting field errors, target errors, PDF chi-square and available objective values against the release. Here PDF denotes a parton distribution function.

## Input provenance

The five release checkpoints in `analysis/checkpoints` were compared tensor by tensor with the archived stage-60 models. All arrays matched exactly. The output checks use `analysis/data`, `analysis/config`, the experimental banks under `data/experimental/banks`, and the analytic registry under `research/GPD_three_stage_closure`. The supplemental files in this directory's `data/` are limited to the following inputs.

- `scale_rows.npz` stacks the 79 distinct additional operator pairs used by the two ideal grids. Each source row and its validation record were checked against the original index before extraction. The arrays retain the original nodes and weights for both quadrature rules.
- The three Z1 observation files and `Z1_noise.npz` retain the original generated closure targets and fluctuations. These are synthetic observations.
- `reference.json` contains selected objective and moment diagnostics, original model digests and release NPZ digests. The `sha256` entries in the analytic diagnostics refer to the original model files. The figure report uses the release NPZ digests. `final_predictions.npz` supplies an independent comparison for both nominal and refined CFF predictions.
- `exp_Re_half_Z1_s31.npz` stores the half-noise baseline tensors from the precision study. The original model SHA-256 was `ac09eccb0132501b0e968e3ac0c248dcf55998ad9baded404dbc49675c82873c`. Its 16 tensors were checked against the stored flat parameter vector.

The wrapper checks supplemental inputs against `data/checksums.json` before numerical replay. All NPZ reads disable pickle.
