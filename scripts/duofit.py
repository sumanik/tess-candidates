import numpy as np, batman, sys
from scipy.optimize import least_squares
tic = '367853801'; t1, t2 = 1918.877, 2853.439
d = np.load(f'/tmp/hunt/lc/{tic}.npz'); t, f = d['t'], d['f'].astype(float)
m = (np.abs(t - t1) < 1.2) | (np.abs(t - t2) < 1.2)
t, f = t[m], f[m]; sd = 1.4826 * np.median(np.abs(f - np.median(f)))
G = 6.674e-11; Rs, Ms = 0.942, 1.0
def mod(th, P):
    a1, a2, rp, b, ars = th
    out = np.ones_like(t)
    for tc, sel in [(a1, np.abs(t - t1) < 1.2), (a2, np.abs(t - t2) < 1.2)]:
        p = batman.TransitParams(); p.t0 = tc; p.per = P; p.rp = rp; p.a = ars; p.inc = np.degrees(np.arccos(min(b / ars, 1))); p.ecc = 0; p.w = 90; p.u = [0.38, 0.22]; p.limb_dark = 'quadratic'
        out[sel] = batman.TransitModel(p, t[sel], supersample_factor=3, exp_time=10 / 1440).light_curve(p)
    return out
for P in [311.52, 467.28, 934.56]:
    ars0 = (G * Ms * 1.989e30 * (P * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / (Rs * 6.957e8)
    best = None
    for b0 in [0.1, 0.5, 0.8]:
        r = least_squares(lambda x: (f - mod(x, P)) / sd, [t1, t2, 0.03, b0, ars0], bounds=([t1 - .2, t2 - .2, 0.005, 0, 5], [t1 + .2, t2 + .2, 0.2, 1.1, 2000]))
        if best is None or r.cost < best.cost: best = r
    a1, a2, rp, b, ars = best.x
    rho = 3 * np.pi * ars ** 3 / (G * (P * 86400) ** 2) / 1000
    J = best.jac; cov = np.linalg.pinv(J.T @ J); e = np.sqrt(np.diag(cov))
    print(f'P={P}: tc1={a1:.4f} tc2={a2:.4f} rp/rs={rp:.4f}±{e[2]:.4f} Rp={rp*Rs*109.1:.2f} Re b={b:.2f}±{e[3]:.2f} a/Rs={ars:.0f}±{e[4]:.0f} (circ expect {ars0:.0f}) rho_fit={rho:.2f} (TIC~{Ms*1.41/Rs**3:.2f}) chi2={2*best.cost:.0f}/{len(f)}')
# depth per event
for tc in [t1, t2]:
    mm = np.abs(t - tc) < 0.12; print('event', tc, 'mean depth ppm', (1 - f[mm].mean()) * 1e6, '+-', sd / np.sqrt(mm.sum()) * 1e6)
print('--- constrained b<=0.7, P=934.56')
P = 934.56
for bmax in [0.5, 0.7, 0.85]:
    r = least_squares(lambda x: (f - mod(x, P)) / sd, [t1, t2, 0.03, bmax/2, 300], bounds=([t1 - .2, t2 - .2, 0.005, 0, 5], [t1 + .2, t2 + .2, 0.2, bmax, 2000]))
    a1, a2, rp, b, ars = r.x; rho = 3 * np.pi * ars ** 3 / (G * (P * 86400) ** 2) / 1000
    print(f'bmax={bmax}: b={b:.2f} rp={rp*Rs*109.1:.2f}Re a/Rs={ars:.0f} rho={rho:.2f} chi2={2*r.cost:.1f} (dchi2 vs best {2*r.cost-2*best.cost:.1f})')
