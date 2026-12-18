# Figure panel data

Run from the repository root after generating the figures. Use the directory containing `spin/`, `closure/` and `figures/` as `--work`.

```sh
python prc_v8/panels/run.py --work "$PWD/outputs/prc_v8/replay"
```

The command writes `panels/index.csv` and 15 spin data tables in the run directory. The index maps all 27 figure and panel entries to their source, plotting code, PDF and SHA-256 checksum. Paths beginning with `prc_v8/` refer to the checkout. Other paths refer to the run directory. The first two figures use the diagram sources. Figures 3–5 use numerical arrays from the checked closure replay.

- Fig. 6 has one file per panel with 361 predictions at one-degree intervals. Each line is checked independently using explicit spin sums. The accompanying `_data.csv` files give the measurements and uncertainties. Cross sections are in pb/GeV⁴.
- Fig. 7 has 45 Hall A points divided into panels of 15, 20 and 10 rows. Consecutive groups of five follow increasing −t. When `checks/figure_7.csv` is available, the measured and reference projections and uncertainties are checked against it.
- Fig. 8 has six tables of 301 points each. The lower and upper edges use the reference curve plus or minus the standard deviation of the continued replicas. This step reads existing results and runs no fits.

## Optional private comparison

For a visual comparison, install PyMuPDF and Pillow in the plotting environment. The tested PyMuPDF version is 1.26.6.

```sh
python prc_v8/panels/run.py --work "$PWD/outputs/prc_v8/replay" \
  --paper-source /path/to/private/Overleaf.zip
```

The program reads only the eight PDFs under `figs/` in the ZIP. It writes an eight-page `panels/comparison.pdf` containing the private originals and regenerated figures side by side. Keep that output private. Running without the ZIP leaves any earlier comparison PDF untouched.

The index also records the original checksums, page rectangles in points and mean absolute RGB differences on a scale of 0 to 1. Each pair is rendered at 144 dpi with the rebuilt image resized to the reference dimensions. This whole-figure metric repeats across panels. Font, spacing and rendering differences can change it even when the plotted values agree. Check the numerical tables separately.
