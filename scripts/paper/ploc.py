# Pixel-level localisation: fit the TESS PRF to transit difference images (all sectors jointly), bootstrap from null images.
# Usage: python ploc.py <TIC> <label> <P> <t0_BTJD> <T14_h> [mask P:t0:T14h,...]
import sys, glob, json, warnings, numpy as np
import lightkurve as lk
from PRF import TESS_PRF
from scipy.optimize import minimize
from scipy import stats
from astropy.time import Time
warnings.filterwarnings('ignore')
tic = int(sys.argv[1]); label = sys.argv[2]; P, t0, T14 = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])/24
masks = [tuple(map(float, m.split(':'))) for m in (sys.argv[6].split(',') if len(sys.argv) > 6 and sys.argv[6] else [])]
masks = [(p, tt, d/24) for p, tt, d in masks] + [(P, t0, T14)]
import os as _o
NBOOT = int(_o.environ.get('NBOOT', 300)); NNULL = 60
rng = np.random.default_rng(tic % 100000 + int(P*1000))
g = np.genfromtxt(f'/tmp/hunt/paper/gaia_nb_{tic}.csv', delimiter=',', names=True)
bprp = np.nan_to_num(g['bp_rp'], nan=1.0)
Tm = g['phot_g_mean_mag'] - 0.00522555*bprp**3 + 0.0891337*bprp**2 - 0.633923*bprp + 0.0324473
pmra = np.nan_to_num(g['pmra']); pmde = np.nan_to_num(g['pmdec'])
# target = brightest within 3"
ra0 = {317597583: 352.0166728, 260608820: 97.5087464, 167303382: 97.9856932}[tic]; de0 = {317597583: 75.5526021, 260608820: -56.5466877, 167303382: -68.7118628}[tic]
sep = np.hypot((g['ra'] - ra0)*np.cos(np.radians(de0)), g['dec'] - de0)*3600
itg = int(np.argmin(sep + 10*(Tm > 12)))
Ttg = Tm[itg]


def inwin(t, p, tt, half):
    return np.abs((t - tt + 0.5*p) % p - 0.5*p) < half


def sky_offsets(ra, de):
    return (ra - g['ra'][itg])*np.cos(np.radians(g['dec'][itg]))*3600, (de - g['dec'][itg])*3600


secdata = []
import os
SECS = [int(x) for x in os.environ.get('SECTORS', '').split(',') if x]
for fn in sorted(glob.glob(f'/tmp/hunt/paper/raw/{tic}/s*_tp.fits')):
    if SECS and int(fn.split('/s')[-1][:3]) not in SECS: continue
    tpf = lk.read(fn, quality_bitmask='hard')
    t = tpf.time.value; F = tpf.flux.value
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1) & (tpf.quality == 0)
    t, F = t[ok], F[ok].astype(float)
    ny, nx = F.shape[1:]
    # transits with full coverage
    n = np.round((t - t0)/P); ep = []
    for k in np.unique(n):
        tc = t0 + k*P; dt = t - tc
        ii = np.abs(dt) < 0.4*T14; oo = (np.abs(dt) > 0.75*T14) & (np.abs(dt) < 1.75*T14)
        other = np.zeros_like(ii)
        for p, tt, d in masks[:-1]: other |= inwin(t, p, tt, 0.6*d + 0.5*T14) & (ii | oo)
        if ii.sum() > 0.8*0.8*T14*720 and oo.sum() > 0.8*2*T14*720 and not other.any():
            ep.append(tc)
    if not ep:
        continue
    def diff_at(tc):
        dt = t - tc
        ii = np.abs(dt) < 0.4*T14; oo = (np.abs(dt) > 0.75*T14) & (np.abs(dt) < 1.75*T14)
        if ii.sum() < 0.6*0.8*T14*720 or oo.sum() < 0.6*2*T14*720: return None
        return F[oo].mean(0) - F[ii].mean(0)
    D = np.mean([diff_at(tc) for tc in ep], 0)
    # null epochs: avoid all signals and gaps
    cand = rng.uniform(t.min() + 2*T14, t.max() - 2*T14, 4000)
    bad = np.zeros(len(cand), bool)
    for p, tt, d in masks: bad |= inwin(cand, p, tt, d + 2*T14)
    nulls_single = []
    for tc in cand[~bad]:
        x = diff_at(tc)
        if x is not None: nulls_single.append(x)
        if len(nulls_single) >= 400: break
    nulls_single = np.array(nulls_single)
    nulls = np.array([nulls_single[rng.choice(len(nulls_single), len(ep), replace=False)].mean(0) for _ in range(NNULL)])
    sig = nulls.std(0)
    oot = ~np.zeros(len(t), bool)
    for p, tt, d in masks: oot &= ~inwin(t, p, tt, d)
    M = F[oot].mean(0)
    # star positions at sector epoch
    yr = Time(np.median(t) + 2457000, format='jd').jyear
    dy = yr - 2016.0
    ra = g['ra'] + pmra*dy/3.6e6/np.cos(np.radians(g['dec'])); de = g['dec'] + pmde*dy/3.6e6
    col, row = tpf.wcs.world_to_pixel_values(ra, de)
    cam, ccd = tpf.camera, tpf.ccd
    prf = TESS_PRF(cam, ccd, tpf.sector, tpf.column + nx/2, tpf.row + ny/2)
    # registration: common shift, free fluxes for stars brighter than Ttg+5 within stamp+3
    sel = (Tm < Ttg + 5) & (col > -3) & (col < nx + 2) & (row > -3) & (row < ny + 2)
    idx = np.where(sel)[0]
    w = 1/np.sqrt(np.maximum(M, 1) + 100.)
    def regchi(sh):
        A = np.column_stack([prf.locate(col[i] + sh[0], row[i] + sh[1], (ny, nx)).ravel() for i in idx] + [np.ones(nx*ny)])
        c, *_ = np.linalg.lstsq(A*w.ravel()[:, None], M.ravel()*w.ravel(), rcond=None)
        return np.sum(((A @ c - M.ravel())*w.ravel())**2), c
    best = min(((regchi((a, b))[0], (a, b)) for a in np.arange(-1, 1.01, 0.25) for b in np.arange(-1, 1.01, 0.25)))
    r = minimize(lambda s: regchi(s)[0], best[1], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-3))
    shift = r.x; cfl = regchi(shift)[1]
    ftg = cfl[list(idx).index(itg)] if itg in idx else M.sum()
    # local linear map sky offset (arcsec) -> pixel, around target
    eps = 1/3600
    c0, r0 = tpf.wcs.world_to_pixel_values(ra[itg], de[itg])
    c1, r1 = tpf.wcs.world_to_pixel_values(ra[itg] + eps/np.cos(np.radians(de[itg])), de[itg])
    c2, r2 = tpf.wcs.world_to_pixel_values(ra[itg], de[itg] + eps)
    J = np.array([[c1 - c0, c2 - c0], [r1 - r0, r2 - r0]])
    secdata.append(dict(sector=int(tpf.sector), n=len(ep), D=D, sig=sig, nulls=nulls, prf=prf, shape=(ny, nx),
                        p0=np.array([c0 + shift[0], r0 + shift[1]]), J=J, ftg=float(ftg), shift=shift.tolist(), M=M,
                        col=col + shift[0], row=row + shift[1]))
    print(f'S{tpf.sector}: {len(ep)} transits, shift {shift.round(3)}, D/sig peak {np.max(D/sig):.1f}', flush=True)

S = len(secdata)


def model_chi(pos, data=None, ret=False):
    """pos = (E, N) arcsec offset from target. Linear: common alpha (>=0) times ftg_s * PRF, plus constant per sector."""
    rows = []; ys = []; ws = []; blocks = []
    for j, s in enumerate(secdata):
        pc = s['p0'] + s['J'] @ np.asarray(pos)
        m = s['prf'].locate(pc[0], pc[1], s['shape']).ravel()*s['ftg']
        y = (data[j] if data is not None else s['D']).ravel(); w = 1/s['sig'].ravel()
        blocks.append((m, y, w))
    # solve alpha and constants: minimise sum_s |w(y - a m - c_s)|^2
    # for fixed a, c_s = weighted mean of (y - a m); plug in -> 1D linear in a
    num = 0; den = 0
    for m, y, w in blocks:
        w2 = w**2; sw = w2.sum()
        mc = m - (w2*m).sum()/sw; yc = y - (w2*y).sum()/sw
        num += (w2*mc*yc).sum(); den += (w2*mc*mc).sum()
    a = max(num/den, 0)
    chi = 0
    for m, y, w in blocks:
        w2 = w**2; sw = w2.sum(); c = (w2*(y - a*m)).sum()/sw
        chi += (((y - a*m - c)*w)**2).sum()
    return (chi, a) if ret else chi


def fit(data=None, start=None):
    if start is None:
        grid = [(model_chi((x, y), data), (x, y)) for x in np.arange(-60, 61, 6) for y in np.arange(-60, 61, 6)]
        start = min(grid)[1]
    start = np.asarray(start, float)
    simplex = np.array([start, start + [3, 0], start + [0, 3]])
    r = minimize(lambda p: model_chi(p, data), start, method='Nelder-Mead', options=dict(xatol=0.05, fatol=0.01, initial_simplex=simplex))
    return r.x, r.fun


best, chimin = fit()
_, alpha = model_chi(best, ret=True)
chi_target = model_chi((0, 0))
# detection significance of the difference signal (alpha>0 vs alpha=0)
chi0 = 0
for s in secdata:
    y = s['D'].ravel(); w = 1/s['sig'].ravel(); w2 = w**2; c = (w2*y).sum()/w2.sum(); chi0 += (((y - c)*w)**2).sum()
print('best', best, 'alpha', alpha, 'dchi2 detection', chi0 - chimin, flush=True)
# bootstrap
bmods = []
for s in secdata:
    pc = s['p0'] + s['J'] @ best
    m = s['prf'].locate(pc[0], pc[1], s['shape'])*s['ftg']*alpha
    bmods.append(m)
bs = []; dch = []
for b in range(NBOOT):
    data = [bmods[j] + secdata[j]['nulls'][rng.integers(NNULL)] for j in range(S)]
    st = best + rng.uniform(-6, 6, 2)
    x, cm = fit(data, st)
    bs.append(x); dch.append(model_chi(best, data) - cm)
bs = np.array(bs); C = np.cov(bs.T); Ci = np.linalg.inv(C)
calib = float(np.median(dch)/stats.chi2.median(2))
# neighbours able to produce the signal
depth = float(sys.argv[7])*1e-6 if len(sys.argv) > 7 else 1e-4
able = []
for i in range(len(g)):
    if i == itg: continue
    dT = Tm[i] - Ttg
    need = depth*10**(0.4*dT)*(1 + 0)  # eclipse depth needed in the star's own light (ignoring other dilution)
    if need >= 1: continue
    e, nn = sky_offsets(g['ra'][i], g['dec'][i])
    if np.hypot(e, nn) > 80: continue
    v = np.array([e, nn]) - best
    md = float(min(np.sqrt(v @ Ci @ v), 30))
    sig_m = float(stats.norm.isf(stats.chi2.sf(md**2, 2)/2)) if md > 0 else 0.0
    dc = (model_chi((e, nn)) - chimin)/calib
    sig_c = float(stats.norm.isf(stats.chi2.sf(max(dc, 0), 2)/2))
    able.append(dict(source_id=str(int(g['source_id'][i])), T=float(Tm[i]), dE=float(e), dN=float(nn), sep=float(np.hypot(e, nn)),
                     eclipse_needed=float(need), mahal_sigma=sig_m, chi2_sigma=sig_c, excluded=bool(sig_m >= 3 and sig_c >= 3)))
vt = -best
md_t = float(np.sqrt(vt @ Ci @ vt)); sig_mt = float(stats.norm.isf(stats.chi2.sf(md_t**2, 2)/2))
sig_ct = float(stats.norm.isf(stats.chi2.sf(max((chi_target - chimin)/calib, 0), 2)/2))
det_sig = float(stats.norm.isf(stats.chi2.sf((chi0 - chimin)/calib, 1)/2))
out = dict(tic=tic, label=label, P=P, sectors=[s['sector'] for s in secdata], n_transits=[s['n'] for s in secdata],
           best_EN_arcsec=best.tolist(), cov=C.tolist(), sig_EN=np.sqrt(np.diag(C)).tolist(), calib=calib,
           target_mahal_sigma=sig_mt, target_chi2_sigma=sig_ct, detection_sigma_calibrated=det_sig,
           detection_dchi2=float(chi0 - chimin), shifts={s['sector']: s['shift'] for s in secdata},
           neighbours=sorted(able, key=lambda a: a['sep']))
out['n_able'] = len(able); out['n_excluded'] = sum(a['excluded'] for a in able)
json.dump(out, open(f'/tmp/hunt/paper/loc_{tic}_{label}.json', 'w'), indent=1)
np.savez(f'/tmp/hunt/paper/loc_{tic}_{label}.npz', bs=bs, **{f'D{s["sector"]}': s['D'] for s in secdata}, **{f'S{s["sector"]}': s['sig'] for s in secdata},
         **{f'M{s["sector"]}': s['M'] for s in secdata}, **{f'C{s["sector"]}': np.vstack([s['col'], s['row']]) for s in secdata})
print(json.dumps({k: v for k, v in out.items() if k not in ('neighbours', 'cov')}, indent=1))
for a in out['neighbours'][:12]: print(a)
