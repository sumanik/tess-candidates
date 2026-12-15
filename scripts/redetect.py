"""Re-measure a candidate at a fixed ephemeris under several independent reductions.
Box depth and SNR (red-noise inflated) for: PDCSAP+biweight 0.5/1.0/1.5 d, PDCSAP+hspline, SAP+biweight 1.0 d;
plus per-camera and per-year splits (PDCSAP biweight 1.0)."""
import sys, glob, json, numpy as np, warnings; warnings.filterwarnings('ignore')
from astropy.io import fits
from wotan import flatten
tic, P, t0, dur = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]) / 24
K = json.load(open('/tmp/hunt/data/known.json'))
fns = sorted(glob.glob(f'/tmp/hunt/vet/cache/mastDownload/TESS/*{int(tic):016d}*/*lc.fits'))
def ph(t, t0, P): return ((t - t0 + 0.5 * P) % P) - 0.5 * P
def rs(x): return 1.4826 * np.median(np.abs(x - np.median(x)))
data = []
for fn in fns:
    h = fits.open(fn); d = h[1].data; cam = h[0].header['CAMERA']; s = h[0].header['SECTOR']
    t = d['TIME']; ok = np.isfinite(t) & (d['QUALITY'] == 0)
    for col in ['PDCSAP_FLUX', 'SAP_FLUX']: ok &= np.isfinite(d[col])
    t = t[ok]; pdc = d['PDCSAP_FLUX'][ok].astype(float); sap = d['SAP_FLUX'][ok].astype(float)
    data.append(dict(sec=s, cam=cam, t=t, pdc=pdc / np.median(pdc), sap=sap / np.median(sap)))
def mask_other(t):
    m = np.zeros(len(t), bool)
    for k in K.get(str(tic), []):
        if k['p'] and k['t0'] is not None: m |= np.abs(ph(t, k['t0'], k['p'])) < (k['dur'] or 3) / 24
    return m
def measure(rows):
    T = np.concatenate([r[0] for r in rows]); F = np.concatenate([r[1] for r in rows])
    m = ~mask_other(T) & np.isfinite(F); T, F = T[m], F[m]
    sd = rs(F); F = np.where(np.abs(F - 1) < 6 * sd, F, np.nan); g = np.isfinite(F); T, F = T[g], F[g]
    x = ph(T, t0, P); inn = np.abs(x) < dur / 2
    if inn.sum() < 5: return None
    oot = ~inn & (np.abs(x) < 3 * dur + 0.3)
    dep = np.median(F[oot]) - np.mean(F[inn])
    # red noise: std of means of random off-transit windows of the same length & count
    npt = max(int(inn.sum()), 1); ntr = len(np.unique(np.round((T[inn] - t0) / P)))
    rng = np.random.default_rng(0); sims = []
    off = np.abs(x) > 2 * dur
    for _ in range(300):
        sh = rng.uniform(0.1, 0.9) * P
        y = ph(T, t0 + sh, P); w = (np.abs(y) < dur / 2) & off
        if w.sum() > 0.5 * npt: sims.append(np.median(F[off]) - np.mean(F[w]))
    sig = np.std(sims) if len(sims) > 30 else sd / np.sqrt(npt)
    return dict(depth_ppm=round(dep * 1e6, 1), err_ppm=round(sig * 1e6, 1), snr=round(dep / sig, 2), n_tr=ntr)
def flat(t, f, how):
    if how == 'hspline': return flatten(t, f, method='hspline', window_length=1.0, break_tolerance=0.3)
    return flatten(t, f, method='biweight', window_length=how, break_tolerance=0.3)
out = {}
for name, col, how in [('pdc_bw0.5', 'pdc', 0.5), ('pdc_bw1.0', 'pdc', 1.0), ('pdc_bw1.5', 'pdc', 1.5), ('pdc_hspline', 'pdc', 'hspline'), ('sap_bw1.0', 'sap', 1.0)]:
    rows = []
    for r in data:
        # mask the candidate itself while detrending (standard practice)
        mt = np.abs(ph(r['t'], t0, P)) < dur
        fl = r[col].copy(); tr = np.full(len(fl), np.nan)
        _, trd = flatten(r['t'][~mt], r[col][~mt], method='biweight' if how != 'hspline' else 'hspline', window_length=how if how != 'hspline' else 1.0, return_trend=True, break_tolerance=0.3)
        ok = np.isfinite(trd); tr = np.interp(r['t'], r['t'][~mt][ok], trd[ok])
        rows.append((r['t'], fl / tr, r['sec'], r['cam']))
    out[name] = measure(rows)
    if name == 'pdc_bw1.0':
        for c in sorted(set(r[3] for r in rows)): out[f'camera{c}'] = measure([x for x in rows if x[3] == c])
        secs = sorted(set(r[2] for r in rows)); half = secs[len(secs) // 2]
        out['early_sectors'] = measure([x for x in rows if x[2] < half]); out['late_sectors'] = measure([x for x in rows if x[2] >= half])
print(tic, 'sectors', [r['sec'] for r in data])
for k, v in out.items(): print(f'  {k:14s} {v}')
json.dump(out, open(f'/tmp/hunt/conf/redetect_{tic}.json', 'w'))
