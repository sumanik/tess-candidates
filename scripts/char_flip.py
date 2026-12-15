"""Characterise single events: shape, centroid, background, edge proximity, TCE match."""
import pandas as pd, numpy as np, json, sys
d = pd.read_csv('/tmp/hunt/flipdata/events.csv')
tces = pd.read_csv('/tmp/hunt/data/tces.csv')
tg = {k: v for k, v in tces.groupby('ticid')}
def rs(x): return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan
cache = {}
out = []
for _, e in d.iterrows():
    if e.tic not in cache:
        cache.clear(); cache[e.tic] = dict(np.load(f'/tmp/hunt/lc/{e.tic}.npz'))
    L = cache[e.tic]; t = L['t']; f = 2 - L['f']; L = dict(L); L['fr'] = 2 - L['fr']
    D = e.dur / 24; tc = e.tc
    inb = np.abs(t - tc) < D / 2
    loc = (np.abs(t - tc) < max(1.0, 3 * D)) & ~(np.abs(t - tc) < D)
    x = 1 - f[inb]
    r = {}
    r['n_in'] = int(inb.sum())
    r['med_depth'] = float(np.median(x) * 1e6) if len(x) else np.nan
    r['frac_pos'] = float(np.mean(x > 0)) if len(x) else np.nan
    r['top1_share'] = float(np.max(x) / np.sum(x)) if len(x) and np.sum(x) > 0 else np.nan
    h1 = (t >= tc - D / 2) & (t < tc); h2 = (t >= tc) & (t < tc + D / 2)
    r['asym'] = float((np.mean(1 - f[h1]) - np.mean(1 - f[h2])) / max(e.depth * 1e-6, 1e-9)) if h1.any() and h2.any() else np.nan
    sl = rs(f[loc])
    r['loc_std'] = float(sl * 1e6)
    # raw (undetrended) flux depth relative to local linear trend
    fr = L['fr']
    if loc.sum() > 10:
        p = np.polyfit(t[loc] - tc, fr[loc], 2); r['raw_depth'] = float(np.mean(np.polyval(p, t[inb] - tc) - fr[inb]) * 1e6)
        for c in ['cx', 'cy']:
            v = L[c]; s0 = rs(v[loc]); r[c + '_jit'] = float(np.std(v[inb]) / s0) if s0 > 0 else 0.
        for c in ['cx', 'cy', 'bk']:
            v = L[c]; s = rs(v[loc]); r[c + '_sig'] = float((np.mean(v[inb]) - np.median(v[loc])) / (s / np.sqrt(max(inb.sum(), 1)))) if s > 0 else 0.
    # distance to nearest data gap > 0.25 d
    gaps = np.where(np.diff(t) > 0.25)[0]
    edges = np.concatenate([t[gaps], t[gaps + 1], [t[0], t[-1]]])
    r['gap_dist'] = float(np.min(np.abs(edges - tc)))
    # TCE match: any TCE on this TIC with a transit within dur of tc
    m = ''
    if e.tic in tg:
        for _, q in tg[e.tic].iterrows():
            if q.tce_period > 0 and np.isfinite(q.tce_time0bt):
                ph = ((tc - q.tce_time0bt + 0.5 * q.tce_period) % q.tce_period) - 0.5 * q.tce_period
                if abs(ph) < max(D, q.tce_duration / 24):
                    m = f'{q.file[24:35]}:{q.tce_plnt_num}:P={q.tce_period:.3f}'; break
    r['tce'] = m
    out.append(r)
d = pd.concat([d, pd.DataFrame(out)], axis=1)
d['n_comp'] = [int(((d.tic == r.tic) & (d.snr > 0.6 * r.snr)).sum() - 1) for r in d.itertuples()]
d.to_csv('/tmp/hunt/flipdata/events_char.csv', index=False)
print(len(d))
