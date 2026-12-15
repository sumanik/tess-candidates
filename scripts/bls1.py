import sys, numpy as np
sys.path.insert(0, '/tmp/hunt/code')
from search import known_mask, robust_std
from astropy.timeseries import BoxLeastSquares
tic = sys.argv[1]; Pc = float(sys.argv[2])
d = np.load(f'/tmp/hunt/lc/{tic}.npz'); t, f, sec = d['t'], d['f'].astype(float), d['sec']
sd = robust_std(f); ok = np.abs(f - 1) < 5 * sd; t, f, sec = t[ok], f[ok], sec[ok]
tb = np.floor((t - t[0]) / (20 / 1440.)).astype(int); u, inv, n = np.unique(tb, return_inverse=True, return_counts=True)
T = np.bincount(inv, t) / n; F = np.bincount(inv, f) / n; s = robust_std(F)
per = np.linspace(Pc * 0.998, Pc * 1.002, 4000)
b = BoxLeastSquares(T, F, dy=np.full(len(F), s)); r = b.power(per, np.array([1, 1.5, 2.5, 4, 6]) / 24., objective='likelihood')
i = np.nanargmax(r.depth_snr); P, t0, D = r.period[i], r.transit_time[i], r.duration[i]
st = b.compute_stats(P, D, t0)
print('P', P, 't0', t0, 'dur h', D * 24, 'depth ppm', r.depth[i] * 1e6, 'snr', r.depth_snr[i])
tt = np.asarray(st['transit_times']); c = np.asarray(st['per_transit_count']); ll = np.asarray(st['per_transit_log_likelihood'])
for a, bb, cc in zip(tt, c, ll):
    if bb > 0: print(f'  {a:.2f} n={bb} logL={cc:.1f}')
