"""emcee fit of a periodic candidate on the 10-min detrended light curve (transit windows only).
Free: t0, P, k=Rp/Rs, b, log10 rho* (uniform), jitter. Quadratic LD fixed. Circular orbit.
Compares the photometric stellar density with the TIC density."""
import sys, json, numpy as np, batman, emcee
sys.path.insert(0, '/tmp/hunt/code'); from search import known_mask
tic, P0, t00, dur, Rs, Ms, teff = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]) / 24, float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
d = np.load(f'/tmp/hunt/lc/{tic}.npz'); t, f = d['t'], d['f'].astype(float)
km, _ = known_mask(tic, t); t, f = t[~km], f[~km]
x = ((t - t00 + 0.5 * P0) % P0) - 0.5 * P0; w = np.abs(x) < 2.5 * dur; t, f = t[w], f[w]
nmid = np.round((np.median(t) - t00) / P0); t0g = t00 + nmid * P0
sd = 1.4826 * np.median(np.abs(f - np.median(f)))
u = [float(np.interp(teff, [3000, 4000, 5000, 5800, 6500], [0.2, 0.45, 0.45, 0.38, 0.3])), float(np.interp(teff, [3000, 4000, 5000, 5800, 6500], [0.4, 0.2, 0.2, 0.22, 0.25]))]
G = 6.674e-8
pm = batman.TransitParams(); pm.t0 = t0g; pm.per = P0; pm.rp = 0.03; pm.a = 30; pm.inc = 89; pm.ecc = 0; pm.w = 90; pm.u = u; pm.limb_dark = 'quadratic'
M = batman.TransitModel(pm, t, supersample_factor=5, exp_time=10 / 1440)
def model(th):
    t0, P, k, b, lrho, lj = th
    a = (G * 10 ** lrho * (P * 86400) ** 2 / (3 * np.pi)) ** (1 / 3)
    pm.t0, pm.per, pm.rp, pm.a = t0, P, k, a; pm.inc = np.degrees(np.arccos(b / a))
    return M.light_curve(pm), a
def lnp(th):
    t0, P, k, b, lrho, lj = th
    if not (abs(t0 - t0g) < 0.1 and abs(P / P0 - 1) < 1e-3 and 0.002 < k < 0.3 and 0 <= b < 1 + k and -1.5 < lrho < 2 and -6 < lj < -2): return -np.inf
    m, a = model(th)
    if a < 1.5: return -np.inf
    s2 = sd ** 2 * 0 + (10 ** lj) ** 2 + (np.std(f) * 0) ** 2
    s2 = np.full(len(f), sd ** 2) + (10 ** lj) ** 2
    return -0.5 * np.sum((f - m) ** 2 / s2 + np.log(s2))
dep = 1 - np.mean(f[np.abs(((t - t0g + 0.5 * P0) % P0) - 0.5 * P0) < dur / 2])
p0 = np.array([t0g, P0, np.sqrt(max(dep, 1e-5)), 0.3, np.log10(Ms / Rs ** 3 * 1.41), -5])
nw = 32; pos = p0 + 1e-4 * np.random.default_rng(1).normal(size=(nw, 6)) * np.array([1, P0 * 1e-3, 0.1, 1, 1, 1])
pos[:, 3] = np.abs(pos[:, 3])
S = emcee.EnsembleSampler(nw, 6, lnp); S.run_mcmc(pos, 6000, progress=False)
ch = S.get_chain(discard=2000, thin=10, flat=True)
q = lambda v: [float(np.percentile(v, 16)), float(np.percentile(v, 50)), float(np.percentile(v, 84))]
rho = 10 ** ch[:, 4]; rho_tic = Ms / Rs ** 3 * 1.41
out = dict(tic=tic, P=q(ch[:, 1]), t0=q(ch[:, 0]), k=q(ch[:, 2]), rp_re=q(ch[:, 2] * Rs * 109.1), b=q(ch[:, 3]), rho=q(rho), rho_tic=rho_tic,
           rho_ratio=q(rho / rho_tic), acc=float(np.mean(S.acceptance_fraction)))
# fraction of posterior with rho within factor 2 of TIC; and posterior b with rho fixed near TIC
near = np.abs(np.log10(rho / rho_tic)) < np.log10(1.5)
out['frac_rho_within_1.5x'] = float(near.mean()); out['b_if_rho_tic'] = q(ch[near, 3]) if near.sum() > 50 else None
print(json.dumps(out)); json.dump(out, open(f'/tmp/hunt/conf/mcmc_{tic}.json', 'w'))
