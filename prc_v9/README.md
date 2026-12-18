# From the inverse integral to the spin-dependent extraction

The first step establishes what is lost in the integral over the quark momentum fraction. The second asks which distributions reproduce the real Compton amplitude across the measured kinematics. The third tests those solutions against the helicity data and includes the forward limit and target asymmetries in the extraction. All three steps appear in the same figure sequence.

## Rebuild the paper figures

Use a CPU, Python 3.12 and pdfLaTeX with TikZ, standalone, bm and amsmath. Run in the repository root. This entry point calls only saved-state replay. The original PyTorch environment is separate.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r prc_v8/requirements.txt -r prc_v8/optional.txt
python -B prc_v9/run.py
```

On Linux x86-64 you can use `python -m pip install --require-hashes -r prc_v8/requirements-linux.lock` instead. Every run uses a fresh directory under `outputs/prc_v9/`. To choose a location, pass `--out` with a new directory inside `outputs/` or outside the checkout. A failed run leaves its diagnostics there.

On Apple silicon, the same commands work with the standard pandas 2.2.3 wheel. The [input builder](../prc_v8/prepare/README.md#reproducing-the-historical-csv-rounding) preserves the historical decimal rounding and verifies all ten inputs.

Start with `PRC-v9-figures.pdf`, `summary.json` and `index.csv`. The index lists 35 entries, one per panel or unpanelled diagram. Paths to scripts beginning with `prc_` are relative to the repository root. The other paths are relative to the run directory. The original eight-figure results live in its `v8/` subdirectory. The newer figure numbers apply only to the current paper.

| Figure | v8 figure | What the reader can check |
|---|---|---|
| 1 | New | A leading-order deformation changes the GPD while leaving both parts of the CFF unchanged. The example is analytic. It checks the cancellation at 31 skewness values. |
| 2 | 1 | Feature-wise linear modulation in the NLO network |
| 3–5 | 3–5 | Exact complex amplitudes, the inferred surface and the effect of fluctuating real amplitudes |
| 6 | New | Real-amplitude-only fits from the saved local, mean and two individual smooth CFF inputs at the kinematics of Fig. 11(a,d,f) |
| 7 | 2 | How the forward distributions, CFFs and spin measurements enter the joint fit |
| 8 | New | Two reconstructions at 160 settings, a Hall A comparison of complex amplitudes and 24 measured helicity differences |
| 9–10 | 6–7 | Angular dependence and the higher-energy Hall A projection |
| 11 | 8 | Six extracted distributions, pointwise replica spreads and changes under alternative assumptions |

The original [inverse-integral program](../GPD-H_pt.py) and the [earlier NLO study](../analysis/README.md) retain their own input requirements. Figure 1 illustrates the original problem without retraining that network. The [spin analysis](../prc_v8/README.md) preserves its original figure numbering, model definitions and separate options for refitting.

## Interpreting the comparison

The real-amplitude and joint solutions use the same CFF convention. The former gives negative Im ℋ at all 160 settings. Under ℋ dominance its prediction for the helicity difference has the wrong sign at the selected Hall A setting. The joint fit also changes the forward constraint, endpoint behavior and regularization, and includes the imaginary parts of ℰ and H̃ in the spin observables. Table IV compares fits at fixed forward prescription. A measured projection is an observable combination of amplitudes. It coincides with Im ℋ only under ℋ dominance.

The conditional and continued fits use the same 32 experimental draws. Their respective integrated spreads are 2.20% and 3.28% over six settings. The figure bands use the continued fit's pointwise standard deviations. The 17.51% shift under the alternative profile and slope and the 18.13% shift from doubling the scale for the additional CFFs are separate sensitivities to modeling assumptions.

## Table sources

| Table | Result relative to the run directory |
|---|---|
| I and II | `v8/closure/analytic/tables.csv` |
| III | `v8/closure/history/table_iii.json` and, when supplied, curves evaluated from the 24 retained states |
| IV | `v8/checks/scorecard.csv` for the four rows onlyH, both, spin_both and spin_hold |
| V | `v8/checks/table_V.csv` checked against `data/matched_6.csv` in Fig. 11 order |
| VI | `v8/closure/analytic/table_VI.csv` |
| VII | `v8/closure/history/table_vii.csv`, checked against all 16 printed entries in v9 |

The exact CFF-only error for A is 0.48476743%. Table VII in v9 reports 0.48%. The underlying v8 comparison preserves the earlier printed 0.49% for provenance. The v9 check uses the full numerical results. See `summary.json` for coverage of the two historical studies.

## Historical inputs

The historical archive is separate from the repository. The corresponding author can provide the available records upon reasonable request. The public workflow checks Table III arithmetic and uses archived scores for the two joint rows of Table VII. To require a replay from the recorded diagnostics and all recovered weights, point the command at the extracted directory containing `SHA256SUMS`.

```sh
python -B prc_v9/run.py --history /path/to/history --require-history
```

The driver discovers `prc_v9/history/` if present. Pass `--history /path/to/history` to use a separate copy. Add `--require-history` to require the recovered inputs. The history directory contains the following files.

- `records.csv` follows the [31-row diagnostic layout](../prc_v8/closure/records_template.csv). Its state paths are relative to this directory. The 24 accepted rows require the original saved tensors and their SHA-256 digests.
- `pdf_exact.npz` and `pdf_half.npz` hold the recovered joint CFF and forward-PDF states. Each state uses the named float64 tensors read by [closure_data.py](../prc_v8/closure/closure_data.py).
- `SHA256SUMS` lists each input digest, two spaces and its relative path. Keep the manifest outside its own inventory.

The records cover all 31 completed starts (seeds 106–136), including seven exclusions. The portable states contain the 16 named tensors from each accepted endpoint and each of the two stage-60 joint fits. The driver reapplies the cuts to the recorded diagnostics, recomputes Table III from the 24 retained states and checks all four Table VII rows from weights. Independent evaluation of the original stationarity and integration diagnostics requires the original run histories.

## Optional local comparisons

With `--upstream /path/to/upstream` the earlier workflow compares the prepared inputs against the source material. The reference run has 353 spin and 21 unpolarized checks with these sources, or 351 and 8 using the portable inputs. Both modes evaluate the same archived fits.

Supply `--paper-source /path/to/trusted-v9-Overleaf.zip` only for local manuscript review. This requires REVTeX 4.2 and BibTeX. The driver compares the seven figure-source tables, checks figure order and the corrected entry, and saves the regenerated and reference plots side by side in `comparison.pdf`. Review rendering differences visually. It builds `paper/main.pdf` from the supplied text and bibliography using only regenerated graphics. Keep private source documents and run outputs outside version control.
