"""Plot candidate events: plot.py out.png tic:tc:dur[:label] ..."""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]; evs = sys.argv[2:]
fig, axs = plt.subplots(len(evs), 4, figsize=(18, 2.6 * len(evs)), squeeze=False)
for row, ev in zip(axs, evs):
    p = ev.split(':'); tic, tc, dur = p[0], float(p[1]), float(p[2]); lab = p[3] if len(p) > 3 else ''
    d = np.load(f'/tmp/hunt/lc/{tic}.npz')
    t = d['t']; w = np.abs(t - tc) < 2.0; w1 = np.abs(t - tc) < max(0.6, 3 * dur / 24)
    sec = d['sec'][w][0] if w.any() else -1
    row[0].plot(t[w], d['fr'][w], 'k.', ms=2); row[0].set_title(f'TIC {tic} S{sec} raw PDCSAP {lab}', fontsize=8)
    row[1].plot(t[w1], d['f'][w1], 'k.', ms=3)
    tb = t[w1]; fb = d['f'][w1]
    if len(tb) > 6:
        k = np.floor((tb - tb[0]) / (30 / 1440)).astype(int); u, inv, n = np.unique(k, return_inverse=True, return_counts=True)
        row[1].plot(np.bincount(inv, tb) / n, np.bincount(inv, fb) / n, 'o', color='C3', ms=4)
    row[1].set_title(f'detrended tc={tc:.3f} dur={dur:.1f}h', fontsize=8)
    for a in row[:2]: a.axvspan(tc - dur / 48, tc + dur / 48, color='C1', alpha=0.2)
    row[2].plot(t[w], d['cx'][w] - np.median(d['cx'][w]), '.', ms=2, label='cx'); row[2].plot(t[w], d['cy'][w] - np.median(d['cy'][w]), '.', ms=2, label='cy'); row[2].legend(fontsize=6)
    row[3].plot(t[w], d['bk'][w], 'g.', ms=2); row[3].set_title('background', fontsize=8)
    for a in row[2:]: a.axvspan(tc - dur / 48, tc + dur / 48, color='C1', alpha=0.2)
plt.tight_layout(); plt.savefig(out, dpi=70)
