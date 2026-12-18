# Rebuild the v8 spin inputs

From the repository root, activate the v8 Python environment and run

```sh
python prc_v8/prepare/run.py --repo . --out /tmp/prc-v8-test/spin/inputs
```

Choose a new or empty output directory. The command runs offline, checks all ten inputs against the archived v8 values and publishes the directory only after the checks pass. It does no fitting. Keep the original LF line endings for text files. The CSV checks use the original pandas 2.2.3 parser and serialization.

## Where each input comes from

- The unmerged local CFF estimates and their quoted errors in `data/experimental/final_summary_by_DNN.csv` give the 160 settings of `real.csv` with Q² > 1.5 GeV² and |t| ≤ Q²/4. The same selection yields `local_terms.csv`. The code computes ξ = xB/(2 − xB) and assigns a bank index in order of first appearance of each (ξ, Q²).
- The 102 released nominal and reference operators under `data/experimental/banks/` give `nlo.npz`. The builder verifies both files for each index entry, matches the exact kinematics, and negates both components of each weight array once for the BMK convention. The reported real CFF measurements keep their original signs.
- The 3,867 parameters in `analysis/checkpoints/local_cff.npz` give `v7_network.npz`. The builder recomputes the two old comparison columns in `real.csv` from this checkpoint and the nominal operators.
- The fixed subset in `prc_v8/spin/inputs/measurement_rows.csv` gives 1,746 CLAS and E07 measurements in `helicity.csv` and 1,545 E00 and E12 measurements in `nearby.csv`. The builder checks the error in quadrature using the larger absolute systematic uncertainty and recomputes the three BM10 response columns with `spin/helicity.py`. Both sets of measurements are available for fitting.
- The archived unpolarized check in `archived_UU.csv`, CLAS asymmetries in `clas_table_v.csv`, measurement subset and normalization settings in `setup.json` are fixed inputs. The three CLAS combined errors are checked against the statistical and systematic columns.

The builder uses five columns from the archived `real.csv` and `helicity.csv` to retain their prior decimal rounding. It first requires agreement with independent recomputation to absolute tolerances of 10⁻¹¹ for the two comparison CFFs and 10⁻¹⁵ for the three response coefficients. It prints both differences. It then requires exact SHA-256 matches for all output tables and JSON, and for the names, shapes, data types and bytes of the arrays in each NPZ. This keeps the fit inputs stable across small changes in floating-point evaluation and ZIP compression.

## Reproducing the historical CSV rounding

Two historical reads used the pandas 2.2.3 C engine with its default float conversion. The Apple silicon wheel can fuse a multiplication and an addition when accumulating digits. That changed the last digit of 17 values on the test Mac and caused the exact file checks to fail. The original workaround built pandas from source with `-ffp-contract=off`.

The normal installation now works with the standard wheel. In [run.py](run.py), `historical_float` performs the same 17-digit accumulation with separate Python float operations for four fields in the two checksummed sources.

| Input | Field | Output |
|---|---|---|
| `prc_v8/spin/inputs/measurement_rows.csv` | `xsec_diff_err` | `nearby.csv` |
| `data/experimental/final_summary_by_DNN.csv` | `Pred dvcs Std`, `Pred ReE`, `Pred ReHt` | `local_terms.csv` |

The other reads retain their original precision settings. The regression test rebuilds both tables, checks the original digests and compares a decimal string from each affected field. To run it from the repository root, use `python -B -m unittest discover -s prc_v8/tests -k historical_csv_rounding -v`.

The starting point is the released local CFF table, operator bank, real-only checkpoint and fixed experimental inputs. Regenerating the local extraction from cross sections, constructing the evolution operators, training the real-only checkpoint and transcribing experimental publications are separate upstream tasks.
