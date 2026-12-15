import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for a, (tic, lab) in zip(ax, [(317597583, 'TOI-1630 inner (P = 4.5738 d)'), (260608820, 'TIC 260608820 (P = 4.3756 d)')]):
    r = json.load(open(f'/tmp/hunt/conf/fap2_{tic}_v2.json')); s = np.array(r['scr'])
    a.hist(s[:, 3], bins=12, color='0.6', label='20 scrambled light curves:\nmax SNR within P/1.6–1.6P')
    a.hist(s[:, 2], bins=12, color='C0', alpha=0.6, label='scrambled: SNR at candidate P')
    a.axvline(r['real'][2], color='C3', lw=2, label=f'real data at P: {r["real"][2]:.1f}')
    a.set_xlabel('BLS depth SNR'); a.set_title(lab, fontsize=10); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig('/mnt/project-files/research/tess-hunt/release/figures/fig4_scramble_test.png', dpi=110)
