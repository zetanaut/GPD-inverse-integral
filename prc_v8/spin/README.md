# Proton GPD extraction with beam and target spin data

Use the [v8 driver](../README.md) from the repository root. The driver reconstructs `inputs/`, stages the numerical programs in the run directory and records its results under `spin/`. Paths below are relative to this staged directory. Fit outputs in `prc_v8/benchmark/results/` are the saved v8 reference. The downstream refit reads the starting real-only network separately.

## What the numbers mean

- `results/GPD_spin_CFFs.csv` has one row at each of the 160 local CFF settings. The key `source_set` follows the original table. The reference predictions are `ReH`, `ImH`, `ImE` and `ImHt` at the measured Q². The last two denote imaginary parts of E and H tilde. The crossover `Hplus_xi_Q02` uses Q₀² = 2 GeV². The columns ending in `_v7` are the old real-only predictions for comparison.
- `data_eff`, `sigma_eff` and `pred_eff` refer to the experimental projection onto the H response, its error and the corresponding fit projection. The projection contains contributions from E and H tilde. Blank entries indicate the two settings without helicity measurements. Columns ending in `_continued_std` give the pointwise sample standard deviations for the local network refits. Columns ending in `_conditional_std` hold the hidden layers fixed.
- `results/GPD_spin_curves.csv` gives the six reference curves in panel order on 301 x points each. The shading in Fig. 8 uses `std_continued`. The unqualified mean and quantiles use the fixed-hidden-layer replicas. The alternative shapes are in `spin_profile_curves.csv` and `spin_wide_curves.csv`.
- `results/paired_observables.csv` gives the interpolated H amplitude, additional CFFs, spin numerators, fitted common inverse denominator and both predicted asymmetries at all 110 pairs. Seven best-fit scales are zero. These pairs contribute both squared measured asymmetries in uncertainty units. The absolute cross section is not determined from a pair. Per-branch files ending in `_target.csv` store residuals under several response prescriptions. The baseline coefficient columns in those files use the earlier BM10 parametrization. For the final calculation see `bmj.py` and `paired_table.py`.
- `results/comparison.csv` collects per-fit RMS residuals and numerical diagnostics. The E12 projection uses 45 projections and the angular RMS uses all 3291 angular rows, including the omitted experiment when evaluating the holdout. The column `primary` is the square root of the mean minimized sum of squares over pairs. The reported RMS values have no correction for the number of fitted parameters.
- `results/continued_replicas.npz` contains networks, CFFs and curves. Cases −3 and −2 use noiseless data from the alternate and reference solutions. Case −1 repeats the continuation with the original observations. Cases 0 through 31 fluctuate the data with seeds 92110 through 92141. Only the latter 32 enter the sample spread. The second archive `conditional_replicas.npz` uses the same fluctuations with fixed hidden layers.

## Inputs and signs

The input table `inputs/real.csv` uses the unmerged local estimates of [Le and Keller](https://arxiv.org/abs/2504.15458) before global smoothing, with Q² > 1.5 GeV² and |t| ≤ Q²/4. The original model, source table and bank-index hashes are in `inputs/setup.json`. The 102 distinct NLO operators and their refined versions in `inputs/nlo.npz` already use the reporting convention for **both** parts of the complex CFF. Do not reverse another sign. The input scale uses the standard three-flavor NLO parameters in [GJR08, Table 2](https://arxiv.org/abs/0709.0614). No finite-skewness positivity condition on the sign of H or Im H is imposed.

The source indices, energies, experimental errors and publication links for the measured half-differences are in `inputs/measurement_rows.csv`. The numerical tables `helicity.csv` and `nearby.csv` cover 78 CLAS and 15 E07 settings with all coordinates equal, 20 E00 settings with the same CFF invariants but a different recorded beam energy, and 45 E12 settings with small Q² or t offsets. The calculation uses measured angles in degrees and converts to radians internally. Cross sections use nb/GeV⁴. The fit uses the recorded beam energies and the larger absolute systematic error in quadrature with the statistical error.

The paired beam and longitudinal-target asymmetries are from [Pisano et al., Table V](https://arxiv.org/abs/1501.07052). Of 166 rows, 165 have usable errors and 110 pass the same cuts. The original signed measurements enter together. No measured asymmetry is divided by another. At each measured t, Im H is averaged over the four nearest available NLO operators in (xB, Q²), weighted by inverse squared distance. The coordinate units are 0.035 and 0.45 GeV². The nearest-operator result is included for comparison. The coefficients for the final fit follow [Belitsky, Müller and Ji](https://arxiv.org/abs/1212.6674). The separate trace evaluation is in `dirac.py`.

## Fit choices and limitations

| Branch | Change relative to the reference parametrization |
| --- | --- |
| both | Smooth Im E and Im H tilde with scale 2, profile power 3 and slope 2 GeV⁻² |
| onlyH | Set both extra imaginary amplitudes to zero |
| axial | Set Im E to zero |
| pauli | Set Im H tilde to zero |
| hold | Omit the E12 helicity measurements and keep all real amplitudes |
| narrow, wide | Set the extra CFF scale to 1 or 4 |
| short | Multiply the basis widths by 0.6 |
| profile | Use profile power 2 and slope 1 GeV⁻² |

A `spin_` prefix identifies a fit that includes the paired asymmetries as well as the real amplitudes and the selected helicity data. The manuscript reference is `spin_both`. All branches start from the common real-only network. The fit first adjusts the output layer and then all 3867 network parameters, profiling the angular nuisance terms by linear least squares with a quadratic penalty. This stage uses the [BM10](https://arxiv.org/abs/1005.5209) helicity coefficients. The five iteration budgets are 180, 160, 100, 90 and 60. The moment weights are 1000, 10000, 100000, 60000 and 500000. The last two stages add the observed t values to the original grid.

The data contribution is scaled by 160 plus the number of included helicity settings. The initial regularizers penalize squared parameter displacements with weight 0.003, mean squared excess above 0.90 of the overlap scales with weight 400, and mean squared differences of the two integration rules in units of 0.0001 with weight 0.2. The final fit uses BMJ coefficients, all 75 output weights and biases, and two sets of 32 nuisance coefficients. It applies a quadratic output penalty of 0.01 in the scaled objective and retains the integration check. The sampled overlap limit is 0.97 at 156 x points, and the normalized moment RMS limit is 0.00084 per t. The numerical constraints are finite-grid tests.

The replica calculation allows 48 additional network steps using BMJ beam coefficients before the constrained output and pair fit. Its 3.3% integrated spread describes local sensitivity to independent input fluctuations. The profile change alone gives a 17.5% relative displacement. Doubling the scale of the two additional CFFs gives 18.1%. The data informed the choice of parametrization. Shared systematic errors, the full inter-observable covariance, bin averaging, forward PDF uncertainties and independent network starts are outside the quoted spread. The extra CFFs are smooth fitted amplitudes with no separate GPD evolution model. Im E tilde, photon-helicity flip and spin-dependent DVCS-squared terms are omitted.

## Separate check of the unpolarized inputs

The archived auxiliary routine `bkm10_observables_corrected.py` included a factor √[(1−y−ε²y²/4)/(1−y+ε²y²/4)] in the quantity K tilde. The alternate calculation replaces K tilde by K √[Q²/(1−y−ε²y²/4)] with K unchanged. The input file `archived_UU.csv` contains the two sets of interference coefficients at the archived coordinates. The alternate coefficients agree with the independent trace calculation. With the same local CFFs, BH and fitted constant, the normalized RMS changes from 1.117 to 1.109. Reversing the full interference term gives 2.964. This checks an archived implementation. It does not establish which software produced the original local fits. We kept all published real-part inputs and their quoted errors unchanged.

The `audit.py` check also calculates the minimum transverse DVCS-squared contribution for the fitted imaginary amplitudes and fixed Re H, varying the other real amplitudes. The local constants in `local_terms.csv` share the unpolarized fit with Re H. Eleven constants are nonpositive. Across the 149 positive estimates, the largest excess of this minimum is 1.27 quoted standard deviations. These estimates have no independent likelihood role. See `results/DVCS_check.csv`.
