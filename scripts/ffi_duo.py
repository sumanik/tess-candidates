import lightkurve as lk, numpy as np, warnings; warnings.filterwarnings('ignore')
from wotan import flatten
sr = lk.search_lightcurve('TIC 367853801', author='TESS-SPOC')
out = {}
T, F, S = [], [], []
for i, m in enumerate(sr.table['mission']):
    s = int(m.split()[-1])
    if s < 61: continue
    lc = sr[i].download(download_dir='/tmp/hunt/dl/ffi', quality_bitmask='hard').remove_nans()
    t = lc.time.value; f = np.asarray(lc.flux.value / np.nanmedian(lc.flux.value), float)
    q = np.isfinite(f); t, f = t[q], f[q]
    fl = flatten(t, f, method='biweight', window_length=1.0, break_tolerance=0.3)
    T.append(t); F.append(fl); S.append(np.full(len(t), s)); print(s, t.min(), t.max(), len(t), np.nanstd(fl) * 1e6)
t, f, sec = map(np.concatenate, (T, F, S)); np.savez('/tmp/hunt/conf/ffi_367853801.npz', t=t, f=f, sec=sec)
for P in [311.52, 467.28, 934.56]:
    for k in range(-10, 10):
        tc = 2853.402 + k * P
        m = np.abs(t - tc) < 4 / 24; mo = (np.abs(t - tc) < 1.0) & ~(np.abs(t - tc) < 6 / 24)
        if m.sum() > 5:
            sd = np.nanstd(f[mo]) if mo.sum() > 10 else np.nanstd(f)
            print(f'P={P} epoch {tc:.2f}: n_in={m.sum()} depth={(1-np.nanmean(f[m]))*1e6:.0f} ppm +- {sd/np.sqrt(m.sum())*1e6:.0f}  (expected ~1100)')
