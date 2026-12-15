# Transit fit for the paper: batman + emcee, circular, stellar-density prior, Kipping q1/q2 priors, per-season noise scale.
# Usage: python pfit.py <TIC> [free]   ('free' = flat prior on log rho, check fit)
import sys, json, numpy as np, batman, emcee
from multiprocessing import Pool
sys.path.insert(0, '/tmp/hunt/code')
from ptests import CAND, load, in_window, seasons

tic = int(sys.argv[1]); FREE = len(sys.argv) > 2 and sys.argv[2] == 'free'
NSTEP = int(sys.argv[3]) if len(sys.argv) > 3 else (4000 if FREE else 8000)
c = CAND[tic]
st = json.load(open('/tmp/hunt/paper/stellar.json'))[str(tic)]
LD = {317597583: (0.372, 0.328), 260608820: (0.348, 0.314), 167303382: (0.397, 0.341)}[tic]
L, meta = load(tic, c, masked=True)
t, f = L['t'], L['f']
import os
ALONE = os.environ.get('ALONE') == '1'
pl = [dict(P=c['P'], t0=c['t0'], T14=c['T14'], name='candidate')] + ([] if ALONE else [dict(k, name=k['name']) for k in c['known']])
win = np.zeros_like(t, bool)
for p in pl:
    win |= in_window(t, p['P'], p['t0'], 3*p['T14'])
if ALONE:
    for k in c['known']: win &= ~in_window(t, k['P'], k['t0'], 0.75*k['T14'])
t, f, sec = t[win], f[win], L['sec'][win]
# overlapping transits of the candidate and TOI-1630 b are kept (joint model)
seas = seasons(sorted(set(sec.astype(int))))
sidx = np.zeros(len(t), int)
for i, g in enumerate(seas):
    sidx[np.isin(sec, g)] = i
sig0 = np.array([1.4826*np.median(np.abs(f[sidx == i] - np.median(f[sidx == i]))) for i in range(len(seas))])
NS = len(seas); NP = len(pl)
# reference epochs near the data middle
for p in pl:
    n = np.round((np.median(t) - p['t0'])/p['P']); p['t0r'] = p['t0'] + n*p['P']
params = []
models = []
for p in pl:
    bp = batman.TransitParams(); bp.t0 = 0; bp.per = p['P']; bp.rp = 0.01; bp.a = 15; bp.inc = 89; bp.ecc = 0; bp.w = 90
    bp.limb_dark = 'quadratic'; bp.u = [0.4, 0.2]
    params.append(bp); models.append(batman.TransitModel(bp, t - p['t0r']))
names = []
for j, p in enumerate(pl):
    names += [f'P{j}', f't0{j}', f'k{j}', f'b{j}']
names += ['logrho', 'q1', 'q2'] + [f'lns{i}' for i in range(NS)]
rho_mu, rho_sd = st['rho']


def unpack(x):
    return x


def lnprob(x):
    i = 4*NP
    logrho, q1, q2 = x[i:i+3]; lns = x[i+3:]
    if not (0 < q1 < 1 and 0 < q2 < 1 and -1 < logrho < 1.5): return -np.inf
    rho = 10**logrho
    lp = -0.5*((q1 - LD[0])/0.15)**2 - 0.5*((q2 - LD[1])/0.15)**2
    if not FREE: lp += -0.5*((rho - rho_mu)/rho_sd)**2
    if np.any(np.abs(lns) > 1): return -np.inf
    u1 = 2*np.sqrt(q1)*q2; u2 = np.sqrt(q1)*(1 - 2*q2)
    mod = np.ones_like(t)
    for j, p in enumerate(pl):
        P, dt0, k, b = x[4*j:4*j+4]
        if not (0 < k < 0.2 and 0 <= b < 1 + k): return -np.inf
        a = (rho*1000*6.674e-11*(P*86400)**2/(3*np.pi))**(1/3)
        if b >= a: return -np.inf
        bp = params[j]; bp.per = P; bp.rp = k; bp.a = a; bp.inc = np.degrees(np.arccos(b/a)); bp.u = [u1, u2]
        # epoch offset handled by shifting time: model built on t - t0r; P change handled via batman per
        bp.t0 = dt0
        mod *= models[j].light_curve(bp)
    s = sig0[sidx]*np.exp(lns[sidx])
    return lp - 0.5*np.sum(((f - mod)/s)**2 + 2*np.log(s))


x0 = []
for p in pl:
    x0 += [p['P'], 0.0, {317597583: 0.0113, 260608820: 0.0091, 167303382: 0.0068}[tic] if p['name'] == 'candidate' else {317597583: 0.028, 167303382: 0.0085}[tic], 0.4]
x0 += [np.log10(rho_mu), LD[0], LD[1]] + [0.0]*NS
x0 = np.array(x0)
scl = []
for p in pl:
    scl += [2e-5, 2e-3, 1e-3, 0.05]
scl += [0.05, 0.05, 0.05] + [0.01]*NS
ndim = len(x0); nw = max(32, 2*ndim + 2)
rng = np.random.default_rng(tic)
p0 = x0 + rng.normal(0, 1, (nw, ndim))*np.array(scl)
for w in p0:
    for j in range(NP): w[4*j+3] = abs(w[4*j+3])
with Pool(4) as pool:
    S = emcee.EnsembleSampler(nw, ndim, lnprob, pool=pool)
    S.run_mcmc(p0, NSTEP, progress=False)
burn = NSTEP//3
ch = S.get_chain(discard=burn, flat=True)
try:
    tau = S.get_autocorr_time(discard=burn, tol=0)
except Exception:
    tau = np.full(ndim, np.nan)
G = 6.674e-11; Rsun = 6.957e8; Re = 6.371e6; AU = 1.496e11
rngs = np.random.default_rng(5)
Rs = rngs.normal(st['R'][0], st['R'][1], len(ch)); Ms = rngs.normal(st['M'][0], st['M'][1], len(ch)); Ls = rngs.normal(st['L'][0], st['L'][1], len(ch))
q = lambda v: [float(np.percentile(v, 50)), float(np.percentile(v, 50) - np.percentile(v, 16)), float(np.percentile(v, 84) - np.percentile(v, 50))]
out = dict(tic=tic, free=FREE, nwalkers=nw, nsteps=NSTEP, burn=burn, tau_max=float(np.nanmax(tau)), tau=dict(zip(names, map(float, tau))),
           n_points=int(len(t)), seasons=[[int(x) for x in g] for g in seas], planets={})
logrho = ch[:, 4*NP]; rho = 10**logrho
out['rho'] = q(rho); out['rho_prior'] = [rho_mu, rho_sd]
out['q1'] = q(ch[:, 4*NP+1]); out['q2'] = q(ch[:, 4*NP+2])
out['noise_scale'] = [q(np.exp(ch[:, 4*NP+3+i])) for i in range(NS)]
for j, p in enumerate(pl):
    P, dt0, k, b = ch[:, 4*j], ch[:, 4*j+1], ch[:, 4*j+2], ch[:, 4*j+3]
    aR = (rho*1000*G*(P*86400)**2/(3*np.pi))**(1/3)
    inc = np.arccos(b/aR)
    T14 = P/np.pi*np.arcsin(np.sqrt((1 + k)**2 - b**2)/(aR*np.sin(inc)))*24
    Rp = k*Rs*Rsun/Re
    a_au = ((G*Ms*1.989e30*(P*86400)**2/(4*np.pi**2))**(1/3))/AU
    S_ = Ls/a_au**2; Teq = 278.6*S_**0.25
    Mp = np.where(Rp < 1.23, Rp**(1/0.279), (Rp/1.008)**(1/0.589))  # Chen & Kipping 2017 (Terran / Neptunian)
    K = 0.0895*Mp*(P/365.25)**(-1/3)*Ms**(-2/3)
    out['planets'][p['name']] = dict(P=q(P), T0_BTJD=q(p['t0r'] + dt0), epoch_ref=float(p['t0r']), k=q(k), depth_ppm=q(1e6*k**2), b=q(b), aR=q(aR),
                                     inc_deg=q(np.degrees(inc)), T14_h=q(T14), Rp=q(Rp), a_au=q(a_au), S=q(S_), Teq=q(Teq), Mp_pred=q(Mp), K_pred=q(K))
tag = ('free' if FREE else 'adopted') + ('_alone' if ALONE else '')
np.save(f'/tmp/hunt/paper/chain_{tic}_{tag}.npy', ch[::10])
json.dump(out, open(f'/tmp/hunt/paper/fit_{tic}_{tag}.json', 'w'), indent=1, default=float)
np.save(f'/tmp/hunt/paper/chain_{tic}_{tag}.npy', ch[::10])
print(json.dumps(out, indent=1))
