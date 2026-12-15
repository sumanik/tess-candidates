import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
a = np.load('/tmp/hunt/lc/367853801.npz'); b = np.load('/tmp/hunt/conf/ffi_367853801.npz')
fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
def binit(x, y, w=0.02):
    k = np.floor((x - x.min()) / w).astype(int); u, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    return np.bincount(inv, x) / n, np.bincount(inv, y) / n
for i, (tc, t, f, lab) in enumerate([(1918.857, a['t'], a['f'], 'S22 2-min'), (2853.402, a['t'], a['f'], 'S56 2-min'), (3476.44, b['t'], b['f'], 'S79 FFI 200-s (predicted P=311.52)')]):
    m = np.abs(t - tc) < 1.2
    ax[i].plot((t[m] - tc) * 24, f[m], '.', color='0.7', ms=2); x, y = binit(t[m], f[m]); ax[i].plot((x - tc) * 24, y, 'o', color='C3', ms=3)
    ax[i].set_title(f'{lab}  tc={tc}', fontsize=9); ax[i].set_ylim(0.9975, 1.0015); ax[i].set_xlabel('hours')
    ax[3].plot((x - tc) * 24, y - 0.0015 * i, 'o', ms=3, label=lab)
ax[3].legend(fontsize=6); ax[3].set_title('stacked', fontsize=9)
plt.tight_layout(); plt.savefig('/tmp/hunt/plots/duo_third.png', dpi=70)
