"""Empirical false-alarm test: BLS (0.7-35 d) on real, flipped and per-sector-scrambled light curves.
Reports the max depth-SNR over the grid (excluding the grid edges) and the SNR at the candidate period."""
import sys, json, numpy as np
sys.path.insert(0, '/tmp/hunt/code')
from search import known_mask, robust_std
from astropy.timeseries import BoxLeastSquares
tic, P0, nscr = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
d = np.load(f'/tmp/hunt/lc/{tic}.npz'); t, f, sec = d['t'], d['f'].astype(float), d['sec']
km, _ = known_mask(tic, t)
import os
for ex in filter(None, os.environ.get('EXTRA', '').split(',')):
    Pe, te, de = map(float, ex.split(':')); km |= np.abs(((t - te + 0.5 * Pe) % Pe) - 0.5 * Pe) < de / 24
sd = robust_std(f); ok = ~km & (np.abs(f - 1) < 5 * sd); t, f, sec = t[ok], f[ok], sec[ok]
# 20-min bins
tb = np.floor((t - t[0]) / (20 / 1440.)).astype(int); u, inv, n = np.unique(tb, return_inverse=True, return_counts=True)
T = np.bincount(inv, t) / n; S = np.bincount(inv, sec) / n
base = T.max() - T.min(); fmin, fmax = 1 / 35., 1 / 0.7
N = int(min(250000, 2 * base / (1.0 / 24) * np.log(fmax / fmin))); per = 1 / np.geomspace(fmin, fmax, N)
durs = np.array([1, 1.5, 2.5, 4, 6]) / 24.
def run(ff):
    F = np.bincount(inv, ff) / n; s = robust_std(F)
    r = BoxLeastSquares(T, F, dy=np.full(len(F), s)).power(per, durs, objective='likelihood')
    snr = np.asarray(r.depth_snr); i = np.nanargmax(snr)
    near = np.abs(per / P0 - 1) < 0.002
    band = (per > P0 / 1.6) & (per < P0 * 1.6) & ~near   # period-matched band, candidate period excluded
    return float(snr[i]), float(per[i]), float(np.nanmax(snr[near])) if near.any() else np.nan, float(np.nanmax(snr[band]))
rng = np.random.default_rng(int(tic) % 2**31)
res = {'tic': tic, 'P0': P0, 'N': N}
res['real'] = run(f); res['flip'] = run(2 - f)
sc = []
for i in range(nscr):
    ff = f.copy()
    for s_ in np.unique(sec):
        m = np.where(sec == s_)[0]; ff[m] = np.roll(f[m], rng.integers(len(m) // 5, 4 * len(m) // 5))
    sc.append(run(ff))
res['scr'] = sc
json.dump(res, open(f'/tmp/hunt/conf/fap2_{tic}' + os.environ.get('TAG', '') + '.json', 'w')); print(json.dumps(res))
