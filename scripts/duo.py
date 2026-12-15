import numpy as np, sys
tic, t1, t2, dur = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]) / 24
d = np.load(f'/tmp/hunt/lc/{tic}.npz'); t, f = d['t'], d['f'].astype(float)
sd = 1.4826 * np.median(np.abs(f - np.median(f)))
gap = t2 - t1
print('gap', gap, 'sectors', np.unique(d['sec']))
for n in range(1, 60):
    P = gap / n
    if P < 10: break
    ks = np.arange(-int((t1 - t.min()) / P) - 1, int((t.max() - t1) / P) + 2)
    cov = []; deps = []
    for k in ks:
        tc = t1 + k * P
        if abs(tc - t1) < 1 or abs(tc - t2) < 1: continue
        m = np.abs(t - tc) < dur / 2
        if m.sum() > 0.5 * dur / (10 / 1440):
            cov.append(tc); deps.append((1 - np.mean(f[m])) / (sd / np.sqrt(m.sum())))
    status = 'ALLOWED' if not cov else ('excluded' if max(np.abs(deps) if deps else [0]) < 100 and min(deps) < 3 else 'ambig')
    if not cov or min(deps) > 3:
        print(f'n={n} P={P:.2f} covered={len(cov)} snr_at_covered={np.round(deps,1)} -> {"ALLOWED" if not cov else "signal?"}')
