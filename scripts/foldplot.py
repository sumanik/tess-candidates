"""foldplot.py out.png tic:P:t0:dur ...  -> folded at P, at phase 0.5, and individual transits stack"""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]; items = sys.argv[2:]
fig, axs = plt.subplots(len(items), 3, figsize=(16, 3 * len(items)), squeeze=False)
def binit(x, y, w):
    b = np.arange(x.min(), x.max() + w, w); i = np.digitize(x, b)
    m = np.array([np.mean(y[i == k]) if np.sum(i == k) > 2 else np.nan for k in range(1, len(b))]); return b[:-1] + w / 2, m
for row, it in zip(axs, items):
    tic, P, t0, dur = it.split(':'); P, t0, dur = float(P), float(t0), float(dur) / 24
    d = np.load(f'/tmp/hunt/lc/{tic}.npz'); t, f = d['t'], d['f']
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    w = np.abs(ph) < 3 * dur
    row[0].plot(ph[w] * 24, f[w], '.', color='0.7', ms=1); x, m = binit(ph[w] * 24, f[w], dur * 24 / 6); row[0].plot(x, m, 'o', color='C3', ms=4)
    row[0].set_title(f'TIC {tic} P={P:.5f} fold (h)', fontsize=9); row[0].set_ylim(np.nanmin(m) - 3 * np.nanstd(m), np.nanmax(m) + 3 * np.nanstd(m))
    ph2 = ((t - t0 - P / 2 + 0.5 * P) % P) - 0.5 * P; w2 = np.abs(ph2) < 3 * dur
    x2, m2 = binit(ph2[w2] * 24, f[w2], dur * 24 / 6); row[1].plot(x2, m2, 'o', color='C0', ms=4); row[1].set_ylim(row[0].get_ylim()); row[1].set_title('phase 0.5', fontsize=9)
    ep = np.round((t - t0) / P).astype(int); eps = np.unique(ep[np.abs(ph) < dur / 2])
    off = 0; step = 4 * (1 - np.nanmin(m)) if np.nanmin(m) < 1 else 0.002
    for k in eps[:25]:
        mm = (ep == k) & w
        row[2].plot(ph[mm] * 24, f[mm] - off, '.', ms=2); off += step
    row[2].set_title(f'{len(eps)} individual events', fontsize=9)
    for a in row: a.axvspan(-dur * 12, dur * 12, color='C1', alpha=0.15)
plt.tight_layout(); plt.savefig(out, dpi=65)
