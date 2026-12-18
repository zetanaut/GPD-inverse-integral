# Source attribution and rights

The original project scripts and current research code retain their existing authorship. This update does not assign a new project-wide license.

The captured Tiktaalik Fortran sources originate from Jefferson Science Associates, LLC. Their original copyright, redistribution terms, and disclaimer are retained in `research/GPD_NLO_completion_package/frozen/fortran/LICENSE.tiktaalik`. Those terms also apply to derived numerical-source copies in the research tree as applicable; no binary libraries are distributed here.

The numerical source mapping and formula references are retained in `research/GPD_NLO_completion_package/candidate/SOURCE_MAP.md`. Third-party dependencies such as NumPy, SciPy, PyTorch and plotting libraries are installed separately under their respective licenses.

The CFF input snapshot is attributed to Le and Keller, arXiv:2504.15458, as recorded in the prepared input summary. Scientific sources and imported artifacts are traced by `SOURCE_MANIFEST.json`.

## Spin measurements used in the PRC v8 and v9 workflows

The numerical inputs contain published measurements and uncertainties, organized for the fits with derived errors, kinematic selections and response coefficients. The project software license does not grant additional rights to the underlying publications or third-party material. Credit the originating experiments in addition to the reconstruction. The `link` column of `prc_v8/spin/inputs/measurement_rows.csv` identifies the publications for the angular data.

- The local CFF inputs follow [Le and Keller](https://arxiv.org/abs/2504.15458).
- Beam-helicity measurements include H. S. Jo et al. (CLAS), [Phys. Rev. Lett. 115, 212003 (2015)](https://doi.org/10.1103/PhysRevLett.115.212003) and M. Defurne et al. (Hall A E00), [Phys. Rev. C 92, 055202 (2015)](https://doi.org/10.1103/PhysRevC.92.055202).
- The two other Hall A publications carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) notices. They are M. Defurne et al., [A glimpse of gluons through deeply virtual Compton scattering on the proton](https://doi.org/10.1038/s41467-017-01819-3), Nature Communications 8, 1408 (2017), and F. Georges et al., [Deeply Virtual Compton Scattering Cross Section at High Bjorken xB](https://doi.org/10.1103/PhysRevLett.128.252002), Phys. Rev. Lett. 128, 252002 (2022). The analysis selects angular rows, matches them to local CFF settings, combines reported errors and calculates response coefficients. See [input construction](prc_v8/prepare/README.md).
- The paired asymmetry table is transcribed from [Pisano et al., Table V](https://arxiv.org/abs/1501.07052v1), [Phys. Rev. D 91, 052014 (2015)](https://doi.org/10.1103/PhysRevD.91.052014). The numerical scripts document the selection and transformation.
- The [spin analysis guide](prc_v8/spin/README.md) gives the normalization, parametrizations and references for the formulas. The checkpoint and operator sources for the closure study are recorded in [closure provenance](prc_v8/closure/README.md#input-provenance).

The v8 update includes numerical tables, saved parameters and the two analysis diagrams. It excludes the manuscript text, publication PDFs, private source archive, Python distributions and TeX binaries. The optional local comparison uses separately provided material. This update grants no additional rights to third-party data or code.
