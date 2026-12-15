# Two Earth-sized transiting planet candidates from unpromoted TESS detections: an inner companion to TOI-1630 b and a planet around TIC 260608820

**Author:** Sumanik Singh (Independent researcher), contact: sumaniksingh@gmail.com

Paper: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25258097.svg)](https://doi.org/10.5281/zenodo.25258097) · Code and data: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25257904.svg)](https://doi.org/10.5281/zenodo.25257904)

**Status:** planet candidates, not validated planets. Preprint and data release, December 2026.

## Summary

We searched TESS 2-minute light curves of 2,583 bright (Tmag < 10) Sun-like and cooler dwarfs, each observed in at least 8 sectors, for transit signals that are not TOIs or CTOIs. Two SPOC threshold-crossing events that were never promoted survive our vetting:

| Candidate | TIC | Tmag | P (d) | Rp (R⊕) | Transits / sectors | S/N | FPP (TRICERATOPS) |
|---|---|---|---|---|---|---|---|
| TOI-1630 inner candidate | 317597583 | 9.0 | 4.573819 ± 0.000012 | 1.03 ± 0.07 | 51 / 11 | 7.3–9.0 | 0.062 ± 0.003 (with speckle) |
| TIC 260608820 | 260608820 | 10.0 | 4.375585 ± 0.000017 | 0.94 ± 0.07 | 170 / 34 | 9.2–10.3 | 0.095 ± 0.002 (no imaging) |

- **TOI-1630 inner candidate** would orbit inside the confirmed sub-Neptune TOI-1630 b (12.06 d; Crossfield et al. 2025). The FPP falls to about 0.016 if the co-moving neighbour TIC 317597579 is excluded, which our pixel analysis supports at 3.0σ. The signal also appears, unclaimed, as a ranked follow-up TCE in the independent [ahrazzle/exoplanets](https://github.com/ahrazzle/exoplanets) survey, and we credit that listing.
- **TIC 260608820**: with all 34 sectors the signal ranks first in a blind 1–40 d search. Open concerns: there is no high-resolution imaging, Gaia flags a possible close companion (31% multi-peak scans), and an unexplained centroid shift appears in Sectors 87–96.
- Both pass tests that do not depend on a noise model: 0 of 3,000 random phases is as deep, and both beat all 20 per-sector-scrambled light curves. A PRF fit to the difference images puts both sources within 1σ of the target.
- **Independent recovery:** the 29.29 d candidate on GJ 237 A was first reported by **Fraser (2026), Zenodo [10.5281/zenodo.23249265](https://doi.org/10.5281/zenodo.23249265)**. We do not claim it.
- **Signals reported by others:** our TOI-host search also recovered a 5.67 d signal on TOI-802 and a 5.29 d signal on TOI-220, reported as TOI-802.02 and TOI-220.02 by A. W. Doos (2026, Zenodo [10.5281/zenodo.24992502](https://doi.org/10.5281/zenodo.24992502) and [10.5281/zenodo.24992953](https://doi.org/10.5281/zenodo.24992953)). We do not claim them.
- **Documented false positives:** a 311.5 d duo on TIC 367853801 (an eclipsing binary 85″ away), and the 14.81 d CTOI in the GJ 237 field.

Full paper (14 pages, including methods and the lessons for the pipeline): [`TESS_candidates_paper.pdf`](TESS_candidates_paper.pdf) (LaTeX source: [`paper/paper.tex`](paper/paper.tex)).

## Upcoming transits

Predicted mid-transit times (UTC). The 1σ uncertainties are inflated by the correlated-noise factor. The full 120-day list is in [`data/upcoming_transits_120d.csv`](data/upcoming_transits_120d.csv).

| Candidate | Next transits (UTC) | 1σ | Duration |
|---|---|---|---|
| TOI-1630 inner | 2026-12-16 08:08, 2026-12-20 21:54, 2026-12-25 11:41 | 9 min | 2.2 h |
| TIC 260608820 | 2026-12-13 21:20, 2026-12-18 06:21, 2026-12-22 15:22 | 14 min | 2.4 h |

Both depths (about 100–140 ppm) are beyond ground-based photometry but within reach of CHEOPS. The priorities are speckle imaging of TIC 260608820, and seeing-limited photometry of TOI-1630's co-moving neighbour during a transit.

## What is in this repository

```
TESS_candidates_paper.pdf      Paper (14 pages)
paper/paper.tex, paper.pdf     LaTeX source (AASTeX 6.31) and PDF
data/candidates.csv            Ephemerides, fitted parameters, test results
data/observed_transits.csv     Per-transit box depths of every transit used (221 rows)
data/upcoming_transits_120d.csv  Predicted transits for 120 days
data/supporting/paper/         Outputs behind every number in the paper (tests, fits,
                               pixel localisation, stellar parameters)
data/supporting/               TRICERATOPS runs, scramble tests, difference images,
                               speckle contrast curves, watch-list screen; first_pass/ = superseded first vetting
figures/                       Figures 1–4 of the paper; figS1–S2 the TIC 367853801 false positive
scripts/                       Analysis code (search, vetting, confidence checks)
scripts/vetting/               Vetting sheet (vet.py) and TRICERATOPS wrapper (fpp.py)
scripts/paper/                 Paper analysis: tests, fits, PRF localisation, figures, build_paper.py
docs/PACKAGE_README.md         Run order and environment
SHA256SUMS                     Checksums of every file
```

### Reproducing

All inputs are public: SPOC 2-min light curves and TCE statistics tables (MAST), TESS-SPOC FFI light curves and TESScut cutouts, and the ExoFOP TOI and CTOI tables. Run order and environment are in [`docs/PACKAGE_README.md`](docs/PACKAGE_README.md). The scripts expect a working directory at `/tmp/hunt`. A full re-run downloads about 2.5 GB of binned light curves and takes several CPU-hours.

## Use of AI

The search, vetting, analysis code, figures and first draft of this text were produced by Claude (Anthropic), an AI model, working under the author's direction. The author is responsible for the content. All code and intermediate results are released so the analysis can be checked independently.

## Citation

If you use these candidates, please cite the paper (see [`CITATION.cff`](CITATION.cff)):

> Singh, S. (2026). *Two Earth-sized transiting planet candidates from unpromoted TESS detections: an inner companion to TOI-1630 b and a planet around TIC 260608820.* Zenodo preprint. https://doi.org/10.5281/zenodo.25258097

The code and data in this repository are archived separately as https://doi.org/10.5281/zenodo.25257904.

For the GJ 237 A candidate, cite Fraser (2026), 10.5281/zenodo.23249265.

## License

- Text, figures and data: [CC BY 4.0](LICENSE)
- Code in `scripts/`: [MIT](LICENSE-CODE)

## Acknowledgements

This work uses TESS data from MAST, SPOC data products (Jenkins et al. 2016), the ExoFOP-TESS archive, the NASA Exoplanet Archive, and Gemini/'Alopeke speckle data (PI Howell) via ExoFOP. It uses the open-source packages lightkurve, wotan, batman, emcee, astropy, astroquery and TRICERATOPS. We thank S. Fraser and the authors of ahrazzle/exoplanets for making their work public.
