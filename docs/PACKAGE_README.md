# Run order and environment

Environment: Python 3.11 with lightkurve 2.6, wotan, batman-package, emcee 3.1.6, astropy, astroquery,
numba, triceratops and setuptools<70 (TRICERATOPS needs pkg_resources). PDF: pandoc 3.1 + weasyprint
(`scripts/style.css`). All scripts use `/tmp/hunt` as the working directory.

1. Build the sample
   - `index.py`: TIC → sector → URL index from the MAST bulk-download scripts
   - `hdr.py`, `sel.py`: stellar parameters from FITS headers; select dwarfs with Tmag < 10 and ≥ 8 sectors
   - `known.py`, `mklist.py`: TOI and CTOI tables from ExoFOP; known-signal list
2. Prepare light curves: `prep.py` (download, bin to 10 min, 1-d biweight detrend)
3. Searches
   - A, single transits: `search.py` → `agg.py` → `char.py` → `rank_single.py`
     (flipped-data null: `FLIP=1 search.py`, `agg_flip.py`, `char_flip.py`, `rank_flip.py`)
   - B, unpromoted SPOC TCEs: `tce.py` → `tcec.py` → `vet_tce.py` → `foldchk.py`
   - C, BLS on TOI hosts: `BLS=1 search.py` → `blsrank.py`, `bls1.py`
4. Vetting: `vetting/vet.py` (vetting sheets, set `VNAME` for the title) and `vetting/fpp.py`
   (TRICERATOPS; contrast curve in `data/supporting/`)
5. Confidence checks
   - `fap2.py`: per-sector scramble false-alarm test (`EXTRA="P:t0:durh"` masks other signals)
   - `mcmc.py`: emcee transit fit with free stellar density
   - `redetect.py`: re-detection across 5 reductions, cameras and time halves
   - `nb.py`, `idnb.py`, `nbmatch.py`: neighbour cross-match within 150″
   - `duo.py`, `duofit.py`, `ffi_duo.py`, `ffi_cov.py`, `diffimg.py`: duo analysis and difference imaging
6. Release tables and figures: `release_numbers.py`, `plot.py`, `foldplot.py`, `plot3.py`, `figfap.py`

7. Paper (`scripts/paper/`): `pdl.py` downloads all 2-min light curves and pixel files; `stellar.py` derives the
   stellar parameters; `ptests.py` runs the test battery; `pcent*.py` the centroid checks; `pfit.py` the transit fits
   (`ALONE=1 pfit.py <TIC> free` for the free-density check); `ploc.py` the PRF localisation (`SECTORS=` and `NBOOT=`
   optional); `pfig_*.py` the figures; `build_paper.py` fills `paper_template.tex` with numbers from the result files.
   Compile with `pdflatex paper.tex` (twice) using AASTeX 6.31.

8. Watch list: `scripts/paper/wscreen.py` screens the 15 channel-C signals; `scripts/paper/fap2.py <TIC> <P>` runs the per-sector scramble test (outputs `data/supporting/fap2_<TIC>_watch.json`).
