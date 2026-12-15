"""Step 4: TRICERATOPS false-positive probability (Giacalone et al. 2021) for one vetted TOI.

Usage: python fpp.py <TOI> [n_runs]
Reads results/<TOI>/metrics.json (apertures, sectors) and folded.npz (phase-folded light curve),
queries the TIC around the star, computes the transit depth each neighbour would need, and runs
calc_probs n_runs times (default 5, N=1e6 draws each). No high-resolution imaging contrast curve is
used, so FPP values are conservative (bound-companion scenarios are not excluded by imaging).
Only the 4 most recent sectors' apertures are used.
Writes results/<TOI>/fpp.json.
"""
import sys, json, os, warnings
import numpy as np
warnings.filterwarnings('ignore')
import scipy.integrate as si
if not hasattr(si, 'trapz'):
    si.trapz = si.trapezoid
import triceratops.triceratops as tr

toi = sys.argv[1]; nrun = int(sys.argv[2]) if len(sys.argv) > 2 else 5
# optional 3rd argument 'cc': use contrast/<TIC>.csv (from pick_cc.py) and write fpp_cc.json
use_cc = len(sys.argv) > 3 and sys.argv[3] == 'cc'
d = os.path.abspath(f'results/{toi}')
M = json.load(open(f'{d}/metrics.json')); L = np.load(f'{d}/folded.npz')
cc = os.path.abspath(f'contrast/{M["tic"]}.csv') if use_cc else None
if use_cc and not os.path.exists(cc): sys.exit('no contrast curve')
# TessCut writes into the working directory; use local scratch (the shared mount rejects its file names)
os.makedirs('/tmp/tv/fppwork', exist_ok=True); os.chdir('/tmp/tv/fppwork')
# use the 4 most recent sectors' apertures (one TessCut download per sector)
secs = np.array(sorted(int(s) for s in M['apertures'])[-4:])
aps = [np.array(M['apertures'][str(s)]) for s in secs]
# TRICERATOPS downloads a TessCut FFI cutout per sector only to get the WCS of the pixels; that is slow.
# The SPOC light-curve file already carries the WCS and the CCD corner of the target's aperture, so we feed
# triceratops that instead (pixel positions are identical; the images are only used for plots).
import glob, types
from astropy.io import fits
CACHE = os.environ.get('TV_CACHE', '/tmp/tv/cache')
def lc_file(tic, sec):
    pats = [f'{CACHE}/**/*s{sec:04d}*{tic:016d}*lc.fits', f'{CACHE}/**/*{tic:016d}-s{sec:04d}*lc.fits']
    for p in pats:
        g = glob.glob(p, recursive=True)
        if g: return g[0]
class _Cut:
    def __init__(self, sector): self.sector = sector
    def download_all(self, cutout_size=None, **kw):
        h = fits.open(lc_file(M['tic'], int(self.sector)))
        ap = h[2]; ny, nx = ap.data.shape
        one = types.SimpleNamespace(data={'FLUX': np.zeros((1, ny, nx))},
                                    header={'1CRV4P': ap.header['CRVAL1P'], '2CRV4P': ap.header['CRVAL2P']})
        return [types.SimpleNamespace(hdu=[h[0], one, ap])]
tr.lightkurve.search_tesscut = lambda target=None, sector=None, **kw: _Cut(sector)
target = tr.target(ID=M['tic'], sectors=secs, search_radius=10)
depth = float(L['depth'])
# TRICERATOPS returns uniform (meaningless) scenario probabilities when the target's TIC row lacks mass,
# radius, Teff or parallax (e.g. stars TIC flags as binaries). Fill those from the TOI table.
import pandas as pd
toirow = pd.read_csv(os.environ.get('TV_SAMPLE', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sample.csv'))); toirow = toirow[np.isclose(toirow['TOI'], float(toi), rtol=0, atol=1e-3)].iloc[0]
t0row = target.stars.iloc[0]; filled = {}
for col, val in [('mass', M.get('mstar')), ('rad', M.get('rstar')), ('Teff', M.get('teff')),
                 ('plx', 1000 / toirow['Stellar Distance (pc)'] if toirow['Stellar Distance (pc)'] > 0 else np.nan)]:
    if not np.isfinite(t0row[col]) and val is not None and np.isfinite(val):
        target.update_star(M['tic'], col, float(val)); filled[col] = float(val)
target.calc_depths(tdepth=depth, all_ap_pixels=aps)
stars = target.stars
# bin the folded light curve to 5-min to keep the likelihood fast
t, f, e = L['t'], L['f'], L['e']
bw = 5 / 1440; bins = np.arange(t.min(), t.max() + bw, bw); i = np.digitize(t, bins)
c = np.bincount(i); ok = c > 0
tb = np.bincount(i, t)[ok] / c[ok]; fb = np.bincount(i, f)[ok] / c[ok]
eb = np.sqrt(np.bincount(i, e ** 2)[ok]) / c[ok]
sigma = float(np.median(eb))
runs = []
for k in range(nrun):
    target.calc_probs(time=tb, flux_0=fb, flux_err_0=sigma, P_orb=float(L['P']), contrast_curve_file=cc, parallel=True, N=1000000, verbose=0)
    runs.append((float(target.FPP), float(target.NFPP)))
    print(k, runs[-1], flush=True)
runs = np.array(runs)
probs_ = target.probs['prob'].values
if np.ptp(probs_) < 1e-9: print('WARNING: uniform scenario probabilities - TRICERATOPS failed for this target')
probs = target.probs
out = dict(filled_target_params=filled, contrast_curve=cc, toi=toi, tic=M['tic'], n_runs=nrun, FPP_mean=float(runs[:, 0].mean()), FPP_std=float(runs[:, 0].std()),
           NFPP_mean=float(runs[:, 1].mean()), NFPP_std=float(runs[:, 1].std()), runs=runs.tolist(),
           n_neighbours_10px=int(len(stars) - 1),
           neighbours_can_host=int(np.sum((np.asarray(stars['tdepth'][1:]) > 0) & (np.asarray(stars['tdepth'][1:]) < 1))) if 'tdepth' in stars else None,
           degenerate=bool(np.ptp(probs_) < 1e-9), scenarios=probs[['ID', 'scenario', 'prob']].to_dict('records'))
sfx = os.environ.get('TV_FPP_SUFFIX', '')
json.dump(out, open(f'{d}/fpp_cc{sfx}.json' if use_cc else f'{d}/fpp{sfx}.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != 'scenarios'}, indent=0))
