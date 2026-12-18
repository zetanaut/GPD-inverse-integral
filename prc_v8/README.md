# Reproducing the PRC v8 analysis

The experimental analysis starts with local estimates of the real part of the proton Compton form factor ℋ. Beam-helicity differences and paired beam and longitudinal-target asymmetries constrain the imaginary amplitudes. An NLO calculation maps the reconstructed GPDs to the CFFs at each measured scale. The six curves in Fig. 8 show the resulting charge-weighted H⁽⁺⁾ at the input scale of 2 GeV².

## Rebuild the figures

Run these commands from the repository root on Linux or macOS with Python 3.12. No GPU or cluster account is needed for replay.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r prc_v8/requirements.txt
python prc_v8/run.py replay
```

The last command is also the default with no arguments. It checks the input files, builds a private working directory, recalculates the observables from the saved parameters, tests the replica statistics and generates all eight figures. Only `central`, `pilot` and `production` can start optimization through this interface.

On Linux x86-64, the tested Python 3.12 wheels, including the optional PDF reader, can instead be installed with `python -m pip install --require-hashes -r prc_v8/requirements-linux.lock`. For an offline compute node add `--no-index --find-links /path/to/wheels` after installing or downloading the wheels on a connected host. The original Rivanna kit's `wheels/` directory is compatible. The v8 workflow runs independently of the legacy PyTorch environment.

To compile Figs. 1–2 from source, install pdfLaTeX with standalone, TikZ, amsmath and bm. Use `--require-tex` to stop on any TeX error. Without this switch the workflow falls back to the two archived vector PDFs if TeX is absent or incomplete. The run summary records which method was used. Figs. 3–8 are always regenerated numerically.

### Where to look

The default directory is `outputs/prc_v8/replay/`. Select a new location with `--out /absolute/run/path`. Use a directory under `outputs/` or outside the checkout. Repeating replay in the same directory refreshes its derived results.

| Result | File or directory in the run |
|---|---|
| Status, software versions, integrated spreads, shape changes and historical coverage | `summary.json` |
| Eight vector PDFs in manuscript order | `figures/` and [panel index](panels/README.md) at `panels/index.csv` |
| Analytic field errors, held-out CFFs and Figs. 3–5 | `closure/analytic/`, `closure/closure_checks.json` and `closure/*.npz` |
| Angular curves, projections and Fig. 8 error bands | `panels/fig6*.csv`, `panels/fig7*.csv` and `panels/fig8*.csv` |
| Local CFFs at 160 settings and six GPD curves | `spin/results/GPD_spin_CFFs.csv` and `spin/results/GPD_spin_curves.csv` |
| Fitted amplitudes for the 110 beam and target pairs | `spin/results/paired_observables.csv` |
| Fit comparisons and independent tests | `checks/scorecard.csv`, `checks/claims.csv` and `checks/frozen_comparison.csv` |
| Unpolarized cross sections and the two prescriptions for K̃ | `uu/summary.json` and `uu/checks.csv` |
| Historical evidence for Tables III and VII | `closure/history/` |

A consistency failure stops the run. Benchmarks compare independent calculations to the reference. A departure from a rounded benchmark stops a saved replay. In a fresh fit, inspect every `review` in `checks/claims.csv` and the unrounded differences in `checks/frozen_comparison.csv`. Exact optimizer trajectories can depend on the numerical libraries and hardware.

## Interpreting the reference numbers

The two ensembles use the same 32 input fluctuations. For each grid point take the sample standard deviation across draws with denominator 31. Integrate its square over x, sum over the six panels, divide by the corresponding integral of the squared central solution, then take the square root. The runs use the trapezoid rule on 301 points per panel.

| Calculation | Integrated result |
|---|---:|
| Refit the readout and nuisance amplitudes with hidden layers fixed | 2.203% |
| Allow 48 local network steps before the constrained readout and paired fit | 3.281% |
| Change the double-distribution profile and slope | 17.506% |
| Double the scale of the two additional CFFs | 18.129% |

The first two values measure local sensitivity to fluctuating inputs. The latter two measure the distance between fitted shapes relative to the reference. The quantities have different meanings and should be reported separately. The shaded bands in Fig. 8 use the **pointwise** standard deviations of the continued ensemble. They omit alternative parametrizations, shared systematic uncertainties and sensitivity to independent starts. These ensembles differ from the earlier real-only studies.

See [input construction](prepare/README.md), [fit definitions and data dictionary](spin/README.md), [independent spin checks](checks/README.md), [unpolarized tests](checks/UU.md) and [analytic closure](closure/README.md). The repository keeps the source CFF signs. The input builder converts both operator components once. A second sign reversal would change the reported amplitudes.

## Fresh downstream fit

Use these steps only to repeat the optimization. They begin with the released real-only checkpoint, the local CFF table, the operator bank and the experimental measurements. The working results directory starts empty. Saved v8 solutions supply comparisons after fitting. Every stage uses the same `--out` path.

1. **Central fits.** Run the nine beam-data branches and seven additional fits with the paired spin data. Inspect `central_checks/summary.json`, `central_checks/claims.csv` and the unpolarized residuals. Check the signs, projected residuals, holdout, moment and overlap tests, fitted scales and changes of profile before spending time on replicas.

   ```bash
   RUN="$PWD/outputs/prc_v8/refit"
   python prc_v8/run.py central --out "$RUN" --jobs 6
   ```

2. **Pilot.** Run both methods on draws 0, 15 and 31. The continued study also runs three controls and repeats the unchanged-data control and these three draws with a budget of 96 steps. If a central fit is missing, this command completes it first. Inspect `checkpoints/pilot.csv`, `checkpoints/sensitivity.csv` and the four `continuation_*.npz` comparisons. Assess whether further optimization moves the curves enough to affect the interpretation of their spread. The archived `benchmark/continuation_96.csv` records shifts of 2.02% on the original data and 1.35–1.69% on the three draws. Only these diagnostics survive from the earlier extension. The pilot saves the new arrays.

   ```bash
   python prc_v8/run.py pilot --out "$RUN" --jobs 6
   ```

3. **Production.** After review, replace `REVIEWED_CODE` with the code printed by the pilot. This code binds the request to the run, the central checks and the pilot diagnostics. The pilot draws are reused. Each method has 29 remaining draws in an uninterrupted run. The three controls and four longer tests stay outside the spreads.

   ```bash
   python prc_v8/run.py production --out "$RUN" --jobs 6 --approve REVIEWED_CODE
   ```

4. **Report.** Production already generates the figures and report. This command rebuilds them from a completed run without starting any fits.

   ```bash
   python prc_v8/run.py report --out "$RUN"
   ```

A run admits one writer. Every completed branch and draw has a receipt tied to its input state. After a timeout, wait for the previous process to exit and repeat the same command. The driver checks completed results and skips them. Unfinished draws or branches start again. A changed hash or damaged checkpoint stops reuse. Preserve the old directory for comparison. This restart format belongs to the new driver. It does not discover or resume a running job launched by the earlier Rivanna kit.

### Slurm

Activate the environment in the repository root on shared storage. The following example requests replay only. Give `ACCOUNT` the value of the authorized allocation.

```bash
export GPD_PYTHON="$(command -v python)"
sbatch --account="$ACCOUNT" prc_v8/slurm.sh replay --out "/scratch/$USER/gpd-v8/replay"
```

For a requested fresh stage, replace `replay` with its stage name and use a separate, shared run directory for all refit stages. Set the time, memory and CPU count on the `sbatch` command line for the allocation. The wrapper uses `SLURM_CPUS_PER_TASK` workers. A starting request for heavy stages is `--cpus-per-task=6 --mem=32G --time=24:00:00`. Only submit one stage at a time. The script itself never calls `sbatch`.

## Limits and optional source material

The public workflow reconstructs the spin analysis from prepared experimental inputs. It does not retrain the upstream local CFF extraction, regenerate the QCD kernels or train the historical closure networks. The five saved closure models determine Figs. 3–5. The operator pairs, auxiliary truth tables and noise fixtures are described in [closure provenance](closure/README.md).

- **Table III.** A standalone v8 replay omits the 31 seed records by default. The [current workflow](../prc_v9/README.md#historical-inputs) accepts a separate archive of recovered states. The default report checks the arithmetic of the printed summary. Pass `--records FILE` with the [record layout](closure/records_template.csv) and original accepted states to recompute the spread.
- **Table VII.** Two joint CFF and forward-PDF fits use archived scores. Supply `--pdf-exact MODEL.npz` and `--pdf-half MODEL.npz` for weight-level evaluation. The exact CFF-only result for A is 0.48476743%, rounding to **0.48%**. The v8 text gives 0.49%.
- **Source audit.** With `python -m pip install -r prc_v8/optional.txt`, add `--upstream /path/to/GPD_PRC_v8_Rivanna/upstream`. This checks the measured rows and the CLAS transcription against the original sources and compares the unpolarized implementation with the original routine. The required filenames are in [spin checks](checks/README.md) and [unpolarized checks](checks/UU.md).
- **Private manuscript.** With the optional dependencies, TeX, REVTeX 4.2 and BibTeX installed, add `--paper-source /path/to/GPD_Extraction_PRC_v8_Overleaf.zip`. Use a trusted archive. The build takes `main.tex` and `references.bib` from it, fills `paper/figs/` with regenerated PDFs and compiles `paper/main.pdf`. It uses the supplied plots only for `panels/comparison.pdf`. Cross-check the original numerical text before using any fresh-fit build. Keep both PDFs private.

## Maintenance

```bash
python tools/verify_sources.py
python prc_v8/run.py check
python -B -m unittest discover -s prc_v8/tests -v
```

The first command verifies the original release inventory. The second verifies `prc_v8/SHA256SUMS`, covering the numerical scripts, input files and snapshots used here. The tests exercise the separation of replay and refitting, approval checks, draw assembly and interrupted-run recovery. The GitHub workflow runs saved replay with TeX. Review deliberate code or data changes before refreshing the v8 inventory with `python prc_v8/manifest.py --write`. Never refresh it as a workaround for an unexplained mismatch. Preserve the release tag, original source manifest and benchmark separately from new work.
