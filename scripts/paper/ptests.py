# Uniform signal tests for the paper (Fraser-2026-style test battery).
# Usage: python ptests.py <TIC>   -> /tmp/hunt/paper/tests_<TIC>.json and lc_<TIC>.npz
import sys, glob, json, numpy as np
from astropy.io import fits
from wotan import flatten
from scipy import stats

CAND = {
    317597583: dict(P=4.5738229, t0=2899.77472, T14=2.28/24,
                    known=[dict(name='TOI-1630 b', P=12.0557353, t0=2460654.567185-2457000, T14=1.959/24)]),
    260608820: dict(P=4.3755809, t0=2174.34422, T14=2.78/24, known=[]),
    167303382: dict(P=5.66994, t0=1325.38, T14=1.56/24,
                    known=[dict(name='TOI-802.01', P=3.6939120, t0=3854.027434, T14=1.853/24)]),
}
RAW = '/tmp/hunt/paper/raw'
CAD = 2/1440


def in_window(t, P, t0, half):
    ph = (t - t0 + 0.5*P) % P - 0.5*P
    return np.abs(ph) < half


def load(tic, c, masked=True, col='PDCSAP_FLUX'):
    """Per-sector normalised, detrended flux. masked=True: transits of all signals masked when computing the trend."""
    out = {k: [] for k in ['t', 'f', 'e', 'sec', 'cam', 'c1', 'c2']}
    meta = {}
    win = max(0.75, 3*c['T14'])
    sigs = [dict(P=c['P'], t0=c['t0'], T14=c['T14'])] + c['known']
    for fn in sorted(glob.glob(f'{RAW}/{tic}/s*_lc.fits')):
        h = fits.open(fn)
        d = h[1].data; hd = h[1].header
        sec = h[0].header['SECTOR']; cam = h[0].header['CAMERA']
        q = d['QUALITY']; t = d['TIME']; f = d[col]; e = d[col+'_ERR']
        c1 = d['MOM_CENTR1']; c2 = d['MOM_CENTR2']
        ok = (q == 0) & np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & np.isfinite(c1) & np.isfinite(c2)
        t, f, e, c1, c2 = t[ok], f[ok], e[ok], c1[ok], c2[ok]
        med = np.nanmedian(f); f = f/med; e = e/med
        m = np.ones_like(t, bool)
        if masked:
            for s in sigs:
                m &= ~in_window(t, s['P'], s['t0'], 0.75*s['T14'])
        def detr(y):
            tr = flatten(t[m], y[m], method='biweight', window_length=win, return_trend=True, break_tolerance=0.5)[1]
            g = np.isfinite(tr)
            return np.interp(t, t[m][g], tr[g])
        tr = detr(f)
        fd = f/tr
        c1d = c1 - detr(c1); c2d = c2 - detr(c2)
        # upward outliers
        r = fd - 1; s = 1.4826*np.nanmedian(np.abs(r - np.nanmedian(r)))
        keep = np.isfinite(fd) & (r < 5*s)
        for k, v in zip(['t', 'f', 'e', 'sec', 'cam', 'c1', 'c2'], [t, fd, e, np.full(len(t), sec), np.full(len(t), cam), c1d, c2d]):
            out[k].append(v[keep])
        meta[int(sec)] = dict(cam=int(cam), ccd=int(h[0].header['CCD']), crowdsap=float(hd.get('CROWDSAP', np.nan)),
                              flfrcsap=float(hd.get('FLFRCSAP', np.nan)), scatter_ppm=float(1e6*s))
    return {k: np.concatenate(v) for k, v in out.items()}, meta


def box_epochs(t, f, P, t0, T14, cover=0.6, y=None):
    """Per-epoch box depth: mean out (1-3 T14 either side) minus mean in (central 80%). Vectorised."""
    y = f if y is None else y
    n = np.round((t - t0)/P)
    dt = t - (t0 + n*P)
    adt = np.abs(dt)
    sel = adt <= 3*T14
    n, adt, yy, tt = n[sel], adt[sel], y[sel], t[sel]
    if len(n) == 0:
        return np.zeros((0, 4))
    un, inv = np.unique(n, return_inverse=True)
    ii = adt < 0.4*T14; oo = adt >= T14
    K = len(un)
    ni = np.bincount(inv[ii], minlength=K); no = np.bincount(inv[oo], minlength=K)
    si = np.bincount(inv[ii], yy[ii], K); so = np.bincount(inv[oo], yy[oo], K)
    so2 = np.bincount(inv[oo], yy[oo]**2, K)
    ti = np.bincount(inv[ii], tt[ii], K)
    ok = (ni >= cover*0.8*T14/CAD) & (no >= cover*4*T14/CAD)
    ni, no, si, so, so2, ti, un = ni[ok], no[ok], si[ok], so[ok], so2[ok], ti[ok], un[ok]
    mo = so/no; sig = np.sqrt(np.maximum(so2/no - mo**2, 0))
    err = sig*np.sqrt(1/ni + 1/no)
    return np.column_stack([un, mo - si/ni, err, ti/ni])


def comb(r):
    if len(r) == 0:
        return np.nan, np.nan
    w = 1/r[:, 2]**2
    return float(np.sum(w*r[:, 1])/np.sum(w)), float(np.sqrt(1/np.sum(w)))


def chi2p(r, beta):
    d, e = r[:, 1], r[:, 2]*beta
    w = 1/e**2; m = np.sum(w*d)/np.sum(w)
    c = np.sum(((d - m)/e)**2); dof = len(d) - 1
    return float(c), int(dof), float(stats.chi2.sf(c, dof))


def seasons(secs):
    """Group sectors into observing seasons (runs of nearly consecutive sectors)."""
    secs = sorted(secs); g = [[secs[0]]]
    for s in secs[1:]:
        (g[-1].append(s) if s - g[-1][-1] <= 3 else g.append([s]))
    return g


def run(tic):
    c = CAND[tic]; P, t0, T14 = c['P'], c['t0'], c['T14']
    L, meta = load(tic, c, masked=True)
    Ls, _ = load(tic, c, masked=True, col='SAP_FLUX')
    Lu, _ = load(tic, c, masked=False)
    t, f = L['t'], L['f']
    # mask known other signals
    km = np.ones_like(t, bool)
    for s in c['known']:
        km &= ~in_window(t, s['P'], s['t0'], 1.0*s['T14'] + 0.5*T14)
    t, f, sec = t[km], f[km], L['sec'][km]
    c1, c2 = L['c1'][km], L['c2'][km]
    R = {'tic': tic, 'P': P, 't0': t0, 'T14_h': T14*24, 'sectors': sorted(meta), 'meta': meta}
    ep = box_epochs(t, f, P, t0, T14)
    d, e = comb(ep)
    R['n_transits'] = len(ep); R['box_depth_ppm'] = 1e6*d; R['box_err_white_ppm'] = 1e6*e
    # full-phase beta: depth S/N at every phase away from transit
    shifts = np.arange(2*T14, P - 2*T14, T14/4)
    snrs = []; deps = []
    for sh in shifts:
        r = box_epochs(t, f, P, t0 + sh, T14)
        dd, ee = comb(r); snrs.append(dd/ee); deps.append(dd)
    snrs = np.array(snrs); deps = np.array(deps)
    beta_fp = float(np.std(snrs))
    # time-averaging beta on out-of-transit residuals
    oot = ~in_window(t, P, t0, T14)
    bt = []
    for s in np.unique(sec):
        m = oot & (sec == s)
        tt, rr = t[m], f[m] - 1
        nb = int(round(T14/CAD))
        edges = np.arange(tt.min(), tt.max(), T14)
        idx = np.digitize(tt, edges)
        bm = np.array([rr[idx == i].mean() for i in np.unique(idx) if (idx == i).sum() > 0.8*nb])
        if len(bm) < 10: continue
        s1 = np.std(rr); M = len(bm)
        exp = s1/np.sqrt(nb)*np.sqrt(M/(M - 1))
        bt.append(np.std(bm)/exp)
    beta_ta = float(max(1.0, np.median(bt)))
    R.update(beta_full_phase=beta_fp, beta_time_avg=beta_ta,
             snr_white=d/e, snr_fp=d/(e*beta_fp), snr_ta=d/(e*beta_ta),
             deepest_elsewhere_sigma=float(np.max(snrs)/beta_fp),
             phase_of_deepest=float(((shifts[np.argmax(snrs)])/P) % 1))
    # random phases
    rng = np.random.default_rng(1)
    rp = rng.uniform(1.5*T14, P - 1.5*T14, 3000)
    rd = np.array([comb(box_epochs(t, f, P, t0 + x, T14))[0] for x in rp])
    R['random_phase_sigma'] = float((d - np.mean(rd))/np.std(rd)); R['random_phase_deeper'] = int(np.sum(rd >= d))
    R['independent_trials'] = float(P/T14)
    # per-transit and per-season consistency
    R['per_transit_chi2'] = dict(zip(['fp', 'ta'], [chi2p(ep, beta_fp), chi2p(ep, beta_ta)]))
    epsec = np.array([sec[np.argmin(np.abs(t - x))] for x in ep[:, 3]])
    seas = seasons(sorted(set(epsec)))
    sr = []
    for g in seas:
        m = np.isin(epsec, g)
        dd, ee = comb(ep[m]); sr.append((len(sr), dd, ee, 0.0))
    sr = np.array(sr)
    R['seasons'] = [dict(sectors=[int(x) for x in g], n=int(np.isin(epsec, g).sum()), depth_ppm=1e6*sr[i, 1], err_fp_ppm=1e6*sr[i, 2]*beta_fp) for i, g in enumerate(seas)]
    R['per_season_chi2'] = dict(zip(['fp', 'ta'], [chi2p(sr, beta_fp), chi2p(sr, beta_ta)]))
    # per camera
    R['per_camera'] = {}
    for cam in sorted(set(meta[s]['cam'] for s in meta)):
        m = np.isin(epsec, [s for s in meta if meta[s]['cam'] == cam])
        dd, ee = comb(ep[m]); R['per_camera'][int(cam)] = dict(n=int(m.sum()), depth_ppm=1e6*dd, err_fp_ppm=1e6*ee*beta_fp)
    # odd / even
    od = ep[ep[:, 0] % 2 == 1]; ev = ep[ep[:, 0] % 2 == 0]
    (do, eo), (de, ee2) = comb(od), comb(ev)
    R['odd'] = [1e6*do, 1e6*eo*beta_fp]; R['even'] = [1e6*de, 1e6*ee2*beta_fp]
    R['odd_even_sigma'] = float(abs(do - de)/np.hypot(eo, ee2)/beta_fp)
    # phase 0.5
    dh, eh = comb(box_epochs(t, f, P, t0 + P/2, T14))
    R['phase05_ppm'] = [1e6*dh, 1e6*eh*beta_fp]
    # aliases P/2..P/10: extra epochs
    al = {}
    for k in range(2, 11):
        rs = [box_epochs(t, f, P, t0 + j*P/k, T14) for j in range(1, k)]
        r = np.vstack([x for x in rs if len(x)])
        dd, ee = comb(r); al[k] = float(dd/ee/beta_fp)
    R['alias_sigma'] = al; R['alias_max_sigma'] = max(al.values())
    # SAP
    ts, fs, ss = Ls['t'], Ls['f'], Ls['sec']
    kms = np.ones_like(ts, bool)
    for s in c['known']:
        kms &= ~in_window(ts, s['P'], s['t0'], 1.0*s['T14'] + 0.5*T14)
    eps = box_epochs(ts[kms], fs[kms], P, t0, T14)
    dsap, esap = comb(eps)
    crowd = np.nanmean([meta[s]['crowdsap'] for s in meta])
    R['sap_ppm'] = [1e6*dsap, 1e6*esap*beta_fp]; R['sap_over_crowdsap_ppm'] = [1e6*dsap/crowd, 1e6*esap*beta_fp/crowd]
    R['crowdsap_mean'] = float(crowd); R['flfrcsap_mean'] = float(np.nanmean([meta[s]['flfrcsap'] for s in meta]))
    R['scatter_2min_ppm'] = float(np.median([meta[s]['scatter_ppm'] for s in meta]))
    # centroids
    for nm, cc in [('col', c1), ('row', c2)]:
        r = box_epochs(t, f, P, t0, T14, y=cc)
        dd, ee = comb(r); R[f'centroid_{nm}_sigma'] = float(dd/ee/beta_fp); R[f'centroid_{nm}_mpix'] = 1e3*dd
    # blind BLS search on unmasked-trend light curve, 10-min bins, other signals masked
    from astropy.timeseries import BoxLeastSquares
    tu, fu = Lu['t'], Lu['f']
    kmu = np.ones_like(tu, bool)
    for s in c['known']:
        kmu &= ~in_window(tu, s['P'], s['t0'], 1.0*s['T14'] + 0.5*T14)
    tu, fu = tu[kmu], fu[kmu]
    b = np.floor(tu/(20/1440)); ub, inv = np.unique(b, return_inverse=True)
    cnt = np.bincount(inv); tb = np.bincount(inv, tu)/cnt; fb = np.bincount(inv, fu)/cnt
    g = cnt >= 5; tb, fb = tb[g], fb[g]
    sd = 1.4826*np.median(np.abs(fb - np.median(fb)))
    bls = BoxLeastSquares(tb, fb, dy=np.full(len(fb), sd))
    base = tb.max() - tb.min(); pmax = 40.0
    N = int(min(250000, 2*base/(1/24)*np.log(pmax/1.0)))
    per = 1/np.geomspace(1/pmax, 1.0, N)
    res = bls.power(per, [0.6*T14, 0.8*T14, 1.0*T14, 1.3*T14], objective='likelihood')
    pw = np.asarray(res.depth_snr)
    # peaks: local maxima, distinct (> 1% apart)
    order = np.argsort(pw)[::-1]; peaks = []
    for i in order:
        if all(abs(per[i]/p - 1) > 0.01 for p, _ in peaks):
            peaks.append((float(per[i]), float(pw[i])))
        if len(peaks) >= 10: break
    rank = next((j + 1 for j, (p, _) in enumerate(peaks) if abs(p/P - 1) < 0.002), None)
    R['bls_peaks'] = peaks; R['bls_rank'] = rank; R['bls_range'] = [1.0, pmax]
    json.dump(R, open(f'/tmp/hunt/paper/tests_{tic}.json', 'w'), indent=1, default=float)
    np.savez(f'/tmp/hunt/paper/lc_{tic}.npz', t=t, f=f, e=L['e'][km], sec=sec, ep=ep, rp=rp, rd=rd, shifts=shifts, snrs=snrs,
             tb=tb, fb=fb, per=per, pw=pw)
    print(json.dumps({k: v for k, v in R.items() if k not in ('meta', 'bls_peaks')}, indent=1, default=float))


if __name__ == '__main__':
    run(int(sys.argv[1]))
