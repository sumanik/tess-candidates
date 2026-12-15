# Figure: pixel-level localisation (difference image of the clearest sector + sky-plane fit with bootstrap)
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats
cases = [('317597583', 'TOI1630b', 'TOI-1630 b (control), 12.06 d'),
         ('317597583', 'cand', 'TOI-1630 inner candidate, 4.57 d'),
         ('260608820', 'cand', 'TIC 260608820 candidate, 4.38 d')]
fig, ax = plt.subplots(2, 3, figsize=(12, 8.2))
for j, (tic, lab, title) in enumerate(cases):
    J = json.load(open(f'/tmp/hunt/paper/loc_{tic}_{lab}.json')); Z = np.load(f'/tmp/hunt/paper/loc_{tic}_{lab}.npz')
    g = np.genfromtxt(f'/tmp/hunt/paper/gaia_nb_{tic}.csv', delimiter=',', names=True)
    b = np.nan_to_num(g['bp_rp'], nan=1.0); T = g['phot_g_mean_mag'] - 0.00522555*b**3 + 0.0891337*b**2 - 0.633923*b + 0.0324473
    ra0, de0 = {'317597583': (352.0166728, 75.5526021), '260608820': (97.5087464, -56.5466877), '167303382': (97.9856932, -68.7118628)}[tic]
    E = (g['ra'] - ra0)*np.cos(np.radians(de0))*3600; N = (g['dec'] - de0)*3600
    # sector with the clearest signal
    secs = J['sectors']
    snr = [np.nansum(Z[f'D{s}']/Z[f'S{s}']**2)/np.sqrt(np.nansum(1/Z[f'S{s}']**2)) for s in secs]
    s = secs[int(np.argmax(snr))]
    D, S, C = Z[f'D{s}'], Z[f'S{s}'], Z[f'C{s}']
    a = ax[0, j]
    im = a.imshow(D/S, origin='lower', cmap='viridis')
    plt.colorbar(im, ax=a, fraction=0.046, label='difference / noise')
    inb = (C[0] > -0.5) & (C[0] < D.shape[1] - 0.5) & (C[1] > -0.5) & (C[1] < D.shape[0] - 0.5) & (T < 17)
    a.scatter(C[0][inb], C[1][inb], s=np.clip(60*10**(-0.2*(T[inb] - 10)), 3, 80), facecolors='none', edgecolors='w', lw=0.7)
    it = np.argmin(np.hypot(E, N) + 10*(T > 12))
    a.plot(C[0][it], C[1][it], '*', color='r', ms=12, mec='k')
    # fitted position: linear map from (E,N) to pixels using nearby stars
    near = np.hypot(E, N) < 150
    A = np.column_stack([E[near], N[near], np.ones(near.sum())])
    cx = np.linalg.lstsq(A, C[0][near], rcond=None)[0]; cy = np.linalg.lstsq(A, C[1][near], rcond=None)[0]
    be = J['best_EN_arcsec']
    a.plot(cx @ [be[0], be[1], 1], cy @ [be[0], be[1], 1], 'x', color='lime', ms=12, mew=2.5)
    a.set_title(f'{title}\nS{s}, {J["n_transits"][secs.index(s)]} transits', fontsize=9)
    a.set_xlabel('column (pixel)'); a.set_ylabel('row (pixel)')
    a.set_xlim(-0.5, D.shape[1] - 0.5); a.set_ylim(-0.5, D.shape[0] - 0.5)
    # sky panel
    a = ax[1, j]
    bs = np.load(f'/tmp/hunt/paper/loc_{tic}_{lab}.npz')['bs']
    a.plot(bs[:, 0], bs[:, 1], '.', color='0.7', ms=2, zorder=1)
    Cv = np.array(J['cov']); w, v = np.linalg.eigh(Cv); ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    for k in (1, 3):
        a.add_patch(Ellipse(be, 2*k*np.sqrt(w[1]), 2*k*np.sqrt(w[0]), angle=ang, fill=False, color='g', lw=1.2))
    a.plot(*be, 'x', color='g', ms=8, mew=2)
    a.plot(0, 0, '+', color='b', ms=14, mew=2)
    able_ids = {n['source_id']: n for n in J['neighbours']}
    for i in range(len(g)):
        if i == it or np.hypot(E[i], N[i]) > 45: continue
        sid = str(int(g['source_id'][i]))
        nb = next((n for n in J['neighbours'] if abs(n['dE'] - E[i]) < 0.05 and abs(n['dN'] - N[i]) < 0.05), None)
        if nb is None:
            a.plot(E[i], N[i], 'o', mfc='none', mec='0.75', ms=4)
        else:
            a.plot(E[i], N[i], 'o', color='C3' if nb['excluded'] else 'C1', ms=4 + max(0, 18 - T[i])*0.6)
            a.annotate(f"{nb['mahal_sigma']:.1f}σ", (E[i], N[i]), xytext=(3, 3), textcoords='offset points', fontsize=7)
    a.set_xlim(45, -45); a.set_ylim(-45, 45); a.set_aspect('equal')
    a.set_xlabel('Δα cos δ (arcsec, east left)'); a.set_ylabel('Δδ (arcsec)')
    a.set_title(f"fitted source {J['target_mahal_sigma']:.1f}σ from target; detection {J['detection_sigma_calibrated']:.1f}σ", fontsize=9)
plt.tight_layout()
plt.savefig('/tmp/hunt/paper/fig_pixel.pdf'); plt.savefig('/tmp/hunt/paper/fig_pixel.png', dpi=110)
