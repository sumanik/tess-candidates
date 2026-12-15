"""Step 3: photometric vetting of one TOI.

Usage:  python vet.py <TOI number, e.g. 1063.01> [sample.csv]

For the TOI it
  1. downloads all SPOC 2-min light curves (fallback: TESS-SPOC FFI) from MAST via lightkurve,
  2. detrends PDCSAP flux with a wotan biweight filter, transits masked,
  3. fits a batman (Mandel-Agol) transit model: T0, P, Rp/Rs, b, a/Rs (quadratic LD fixed by Teff),
  4. runs these tests on our own photometry:
       odd/even depth difference, secondary eclipse scan over all phases,
       per-sector depth consistency (aperture / contamination changes),
       single-event dominance (largest per-transit share of the total SNR^2),
       stellar density implied by the fit vs TIC density,
       flux-weighted centroid shift in vs out of transit (MOM_CENTR columns),
  5. parses the latest multi-sector SPOC DV XML report for the star (difference-image
     centroid offsets, ghost diagnostic, DV odd/even and weak-secondary statistics),
  6. writes results/<TOI>/metrics.json, folded.npz (for TRICERATOPS) and vet.png.
"""
import sys, os, json, glob, warnings, urllib.request
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import lightkurve as lk
import batman
from wotan import flatten
from scipy.optimize import least_squares
from astropy.io import fits
import xml.etree.ElementTree as ET
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

CACHE = os.environ.get('TV_CACHE', '/tmp/tv/cache')
TOI_TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/toi_2026-12-09.csv')
MAXSEC = 20
G = 6.674e-11


def ld_quad(teff):
    # rough TESS-band quadratic LD (Claret 2017 trend); fixed, only weakly affects the tests
    t = np.clip(teff, 3000, 7500)
    u1 = np.interp(t, [3000, 4000, 5000, 5800, 6500, 7500], [0.20, 0.45, 0.45, 0.38, 0.30, 0.22])
    u2 = np.interp(t, [3000, 4000, 5000, 5800, 6500, 7500], [0.40, 0.20, 0.20, 0.22, 0.25, 0.28])
    return [float(u1), float(u2)]


def load(tic):
    for author, exp in [('SPOC', 120), ('TESS-SPOC', None)]:
        sr = lk.search_lightcurve(f'TIC {tic}', author=author, exptime=exp) if exp else \
            lk.search_lightcurve(f'TIC {tic}', author=author)
        if len(sr):
            break
    if not len(sr):
        return None, None
    # one product per sector, keep the most recent MAXSEC sectors
    tab = sr.table.to_pandas()
    tab['i'] = range(len(tab)); tab['sec'] = [int(m.split()[-1]) for m in tab['mission']]
    tab = tab.sort_values('exptime').drop_duplicates('sec').sort_values('sec').tail(MAXSEC)
    out = []
    for i in tab['i']:
        try:
            lc = sr[int(i)].download(download_dir=CACHE, flux_column='pdcsap_flux')
        except Exception as e:
            print('download failed', e); continue
        if lc is None:
            continue
        fn = lc.meta['FILENAME']; sec = int(lc.meta['SECTOR'])
        h = fits.open(fn)
        ap = h[2].data; c0, r0 = h[2].header['CRVAL1P'], h[2].header['CRVAL2P']
        rows, cols = np.where(ap & 2)
        pix = np.c_[cols + c0, rows + r0]
        lc = lc.remove_nans()
        arr = lambda v: np.ma.filled(np.ma.asarray(v, dtype=float), np.nan).astype(float)
        t = arr(lc.time.value); f = arr(lc.flux.value); e = arr(lc.flux_err.value)
        cx = arr(lc['mom_centr1'].value) if 'mom_centr1' in lc.columns else np.full_like(t, np.nan)
        cy = arr(lc['mom_centr2'].value) if 'mom_centr2' in lc.columns else np.full_like(t, np.nan)
        med = np.nanmedian(f)
        out.append(dict(sec=sec, t=t, f=f / med, e=e / med, cx=cx, cy=cy, pix=pix.tolist(),
                        exptime=float(np.nanmedian(np.diff(t))) * 86400))
    return out, author


def tmask(t, t0, p, dur, k=1.0):
    ph = ((t - t0 + 0.5 * p) % p) - 0.5 * p
    return np.abs(ph) < k * dur / 2


def model(theta, t, u, exp):
    t0, p, rp, b, ars = theta
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a = t0, p, rp, ars
    pm.inc = np.degrees(np.arccos(min(b / ars, 1)))
    pm.ecc, pm.w, pm.u, pm.limb_dark = 0., 90., u, 'quadratic'
    ss = 7 if exp > 300 else 1
    m = batman.TransitModel(pm, t, supersample_factor=ss, exp_time=exp / 86400.)
    return m.light_curve(pm)


def fit(t, f, e, guess, u, exp, fix=None):
    """least squares fit. fix: dict of index->value of fixed parameters"""
    fix = fix or {}
    free = [i for i in range(5) if i not in fix]
    lo = np.array([guess[0] - 0.2, guess[1] * 0.999, 1e-3, 0, 1.5])
    hi = np.array([guess[0] + 0.2, guess[1] * 1.001, 0.5, 1.2, 300])
    def full(x):
        th = np.array(guess, float); th[free] = x
        for k, v in fix.items(): th[k] = v
        return th
    def res(x):
        return (f - model(full(x), t, u, exp)) / e
    x0 = np.clip(np.array(guess, float)[free], lo[free] + 1e-9, hi[free] - 1e-9)
    r = least_squares(res, x0, bounds=(lo[free], hi[free]), x_scale='jac')
    th = full(r.x)
    try:
        J = r.jac; cov = np.linalg.inv(J.T @ J) * max(1, np.sum(r.fun ** 2) / (len(f) - len(free)))
        err = np.zeros(5); err[free] = np.sqrt(np.diag(cov))
    except Exception:
        err = np.full(5, np.nan)
    return th, err


def depth_only(t, f, e, th, u, exp):
    """fit only a depth scale (Rp/Rs^2 proxy) with shape fixed: returns depth, err in ppm"""
    m = 1 - model(th, t, u, exp)
    if np.sum(m) <= 0:
        return np.nan, np.nan
    w = 1 / e ** 2
    a = np.sum(w * m * (1 - f)) / np.sum(w * m * m)
    ea = 1 / np.sqrt(np.sum(w * m * m))
    d0 = m.max()
    return a * d0 * 1e6, ea * d0 * 1e6


def beta_factor(t, r, dur):
    """time-correlated noise inflation: rms of residuals binned at transit duration vs white expectation"""
    bins = np.arange(t.min(), t.max() + dur, dur)
    idx = np.digitize(t, bins)
    n = np.bincount(idx); s = np.bincount(idx, r)
    ok = n > 3
    means = s[ok] / n[ok]
    nb = np.median(n[ok])
    exp = np.std(r) / np.sqrt(nb)
    return max(1.0, np.std(means) / exp) if len(means) > 5 else 1.0


def parse_dv(tic, toi, P=None):
    from astroquery.mast import Observations
    try:
        obs = Observations.query_criteria(target_name=str(tic), obs_collection='TESS', dataproduct_type='timeseries')
        p = Observations.get_product_list(obs)
    except Exception as ex:
        return {'error': str(ex)}
    fns = sorted(set(f for f in p['productFilename'] if f.endswith('_dvr.xml')))
    if not fns:
        return {'error': 'no DV report'}
    def span(f):
        a = f.split('-'); s0, s1 = int(a[1][1:]), int(a[2][1:]); return (s1, s1 - s0, f)
    fn = max(fns, key=span)
    local = os.path.join(CACHE, fn)
    if not os.path.exists(local):
        urllib.request.urlretrieve('https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/' + fn, local)
    root = ET.parse(local).getroot()
    st = lambda e: e.tag.split('}')[-1]
    def find(e, name):
        for c in e.iter():
            if st(c) == name: return c
    out = {'dv_file': fn}
    def period(pr):
        af = find(pr, 'allTransitsFit')
        for mp in af.iter():
            if st(mp) == 'modelParameter' and mp.attrib.get('name') == 'orbitalPeriodDays':
                return float(mp.attrib['value'])
        return np.nan
    prs = [pr for pr in root if st(pr) == 'planetResults']
    match = [pr for pr in prs if pr.attrib.get('toiId') == toi]
    if not match and P:
        # SPOC TCE not labelled with this TOI: match on period (or 2x / 0.5x) within 0.5%
        for pr in prs:
            pp = period(pr)
            for fac in (1, 2, 0.5):
                if abs(pp / (P * fac) - 1) < 0.005:
                    match = [pr]; out['dv_period_match_factor'] = fac; break
            if match: break
    for pr in match:
        out['dv_period'] = period(pr)
        af = find(pr, 'allTransitsFit'); out['dv_snr'] = float(af.attrib['modelFitSnr'])
        oe = find(pr, 'oddEvenTransitDepthComparisonStatistic')
        out['dv_oddeven_sig'] = float(oe.attrib['significance'])
        ms = find(pr, 'msTicCentroidOffsets')
        if ms is not None:
            so = find(ms, 'meanSkyOffset')
            v, u = float(so.attrib['value']), float(so.attrib['uncertainty'])
            out['dv_centroid_offset_arcsec'] = v; out['dv_centroid_offset_sigma'] = v / u if u > 0 else np.nan
        dif = [d for d in pr.iter() if st(d) == 'differenceImageResults']
        out['dv_n_diff_images'] = len(dif)
        gh = find(pr, 'ghostDiagnosticResults')
        if gh is not None:
            c = find(gh, 'coreApertureCorrelationStatistic'); h = find(gh, 'haloApertureCorrelationStatistic')
            out['dv_ghost_core'] = float(c.attrib['value']); out['dv_ghost_halo'] = float(h.attrib['value'])
        ws = find(pr, 'weakSecondary')
        if ws is not None:
            out['dv_sec_maxmes'] = float(ws.attrib['maxMes'])
            out['dv_sec_phase_days'] = float(ws.attrib['maxMesPhaseInDays'])
            d = find(ws, 'depthPpm'); out['dv_sec_depth_ppm'] = float(d.attrib['value'])
        pc = find(pr, 'planetCandidate')
        out['dv_suspected_eb'] = pc.attrib.get('suspectedEclipsingBinary')
    if 'dv_snr' not in out:
        out['error'] = f'TOI {toi} not matched in {fn}'
    return out


def main(toi, sample='sample.csv'):
    s = pd.read_csv(sample); r = s[np.isclose(s['TOI'], float(toi), rtol=0, atol=1e-3)].iloc[0]
    tic = int(r['TIC ID']); P = float(r['Period (days)']); T0 = float(r['Epoch (BJD)']) - 2457000
    dur = float(r['Duration (hours)']) / 24; dep = float(r['Depth (ppm)']) * 1e-6
    teff = float(r['Stellar Eff Temp (K)']) if np.isfinite(r['Stellar Eff Temp (K)']) else 5500
    Rs = float(r['Stellar Radius (R_Sun)']); Ms = r['Stellar Mass (M_Sun)']
    star_fallback = False
    if not np.isfinite(Rs):  # main-sequence radius from Teff when the TOI table has none
        Rs = float(np.interp(teff, [3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000], [0.15, 0.35, 0.58, 0.70, 0.80, 0.90, 1.05, 1.25, 1.5]))
        star_fallback = True
    Ms = float(Ms) if np.isfinite(Ms) else float(np.interp(Rs, [0.15, 0.35, 0.6, 0.8, 1.0, 1.5], [0.15, 0.35, 0.62, 0.85, 1.0, 1.3]))
    outdir = f'results/{toi}'; os.makedirs(outdir, exist_ok=True)
    M = {'star_fallback': star_fallback, 'toi': toi, 'tic': tic, 'tmag': float(r['TESS Mag']), 'P_toi': P, 'rp_toi': float(r['Planet Radius (R_Earth)']),
         'teff': teff, 'rstar': Rs, 'mstar': Ms}
    secs, author = load(tic)
    if not secs:
        M['error'] = 'no light curves'; json.dump(M, open(f'{outdir}/metrics.json', 'w'), indent=1); return M
    M['lc_author'] = author; M['sectors'] = [x['sec'] for x in secs]
    exp = float(np.median([x['exptime'] for x in secs]))
    # detrend each sector with transits masked
    T, F, E, S, CX, CY = [], [], [], [], [], []
    win = max(3 * dur, 0.75)
    for x in secs:
        t, f = x['t'], x['f']
        m = tmask(t, T0, P, dur, 1.5)
        try:
            _, tr = flatten(t[~m], f[~m], method='biweight', window_length=win, return_trend=True, break_tolerance=0.5)
            ok = np.isfinite(tr)
            trend = np.interp(t, t[~m][ok], tr[ok])
        except Exception:
            continue
        fl = f / trend
        good = np.isfinite(fl)
        # clip upward outliers and >6 sigma downward points outside transit
        sd = 1.4826 * np.nanmedian(np.abs(fl[good] - 1))
        good &= fl < 1 + 4 * sd
        good &= ~((fl < 1 - 6 * sd) & ~m)
        T.append(t[good]); F.append(fl[good]); E.append(np.full(good.sum(), sd)); S.append(np.full(good.sum(), x['sec']))
        CX.append(x['cx'][good]); CY.append(x['cy'][good])
    t, f, e, sec = map(np.concatenate, (T, F, E, S)); cx, cy = np.concatenate(CX), np.concatenate(CY)
    # remove transits of other TOIs on the same star (full ExoFOP TOI table)
    allt = pd.read_csv(TOI_TABLE)
    others = allt[(allt['TIC ID'] == tic) & ~np.isclose(allt['TOI'], float(toi), rtol=0, atol=1e-3)]
    keep = np.ones(len(t), bool)
    for _, o in others.iterrows():
        if np.isfinite(o['Period (days)']) and o['Period (days)'] > 0:
            keep &= ~tmask(t, o['Epoch (BJD)'] - 2457000, o['Period (days)'], o['Duration (hours)'] / 24, 1.5)
    M['other_tois_masked'] = [float(x) for x in others['TOI']]
    t, f, e, sec, cx, cy = t[keep], f[keep], e[keep], sec[keep], cx[keep], cy[keep]
    # local linear baseline for each transit window (out-of-transit points within +-2.5 durations)
    nn = np.round((t - T0) / P)
    for k in np.unique(nn):
        mk = np.abs(t - (T0 + k * P)) < 2.5 * dur
        oot = mk & (np.abs(t - (T0 + k * P)) > 0.75 * dur)
        if oot.sum() > 20:
            c = np.polyfit(t[oot] - (T0 + k * P), f[oot], 1)
            f[mk] /= np.polyval(c, t[mk] - (T0 + k * P))
    u = ld_quad(teff)
    # fit in windows around transits
    w = tmask(t, T0, P, dur, 5)
    ars0 = (G * Ms * 1.989e30 * (P * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / (Rs * 6.957e8)
    guess = [T0, P, np.sqrt(dep), 0.3, ars0]
    # move T0 to the middle of the data to decorrelate P and T0
    n_mid = np.round((np.median(t) - T0) / P); guess[0] = T0 + n_mid * P
    th, er = fit(t[w], f[w], e[w], guess, u, exp)
    th, er = fit(t[w], f[w], e[w], th, u, exp)
    t0, p, rp, b, ars = th
    resid = f - model(th, t, u, exp)
    mod = model(th, t, u, exp)
    depth = (1 - mod.min()) * 1e6 if np.any(mod < 1) else np.nan
    intr = tmask(t, t0, p, dur, 1.0)
    T14 = p / np.pi * np.arcsin(np.sqrt((1 + rp) ** 2 - b ** 2) / ars / np.sin(np.arccos(b / ars))) if b < 1 + rp else dur
    beta = beta_factor(t[w & ~intr], resid[w & ~intr], T14)
    M["beta_global"] = beta_factor(t[~intr], resid[~intr], T14)
    e_eff = e * beta
    d_all, de_all = depth_only(t[w], f[w], e_eff[w], th, u, exp)
    M.update(dict(t0_btjd=t0, P=p, P_err=er[1], rp_rs=rp, b=b, b_err=er[3], a_rs=ars, a_rs_err=er[4], depth_ppm=depth,
                  depth_fit_ppm=d_all, depth_err_ppm=de_all, snr=d_all / de_all, beta=beta, T14_hr=T14 * 24,
                  rp_re=rp * Rs * 109.1, n_points=len(t), exptime_s=exp))
    # stellar density from a/Rs vs TIC
    rho_fit = 3 * np.pi * ars ** 3 / (G * (p * 86400) ** 2) / 1000  # g/cc
    rho_tic = Ms * 1.989e33 / (4 / 3 * np.pi * (Rs * 6.957e10) ** 3)
    rho_fit_err = 3 * rho_fit * er[4] / ars if np.isfinite(er[4]) else np.nan
    M.update(rho_fit=rho_fit, rho_fit_err=rho_fit_err, rho_tic=rho_tic)
    # transit number
    n = np.round((t - t0) / p).astype(int)
    # odd / even
    od = w & (n % 2 == 1); ev = w & (n % 2 == 0)
    do, deo = depth_only(t[od], f[od], e_eff[od], th, u, exp)
    de, dee = depth_only(t[ev], f[ev], e_eff[ev], th, u, exp)
    M.update(depth_odd=do, depth_odd_err=deo, depth_even=de, depth_even_err=dee,
             oddeven_sigma=abs(do - de) / np.hypot(deo, dee))
    # per transit SNR, single-event dominance
    pts = []
    for k in np.unique(n[w]):
        mk = w & (n == k)
        if np.sum(mk & intr) < 3: continue
        dk, ek = depth_only(t[mk], f[mk], e_eff[mk], th, u, exp)
        pts.append((k, float(np.median(t[mk])), dk, ek))
    pts = np.array(pts)
    if len(pts):
        snr2 = np.clip(pts[:, 2] / pts[:, 3], 0, None) ** 2
        M['n_transits'] = int(len(pts)); M['max_single_snr2_frac'] = float(snr2.max() / snr2.sum()) if snr2.sum() > 0 else np.nan
        chi = np.sum(((pts[:, 2] - d_all) / pts[:, 3]) ** 2)
        M['transit_depth_chi2_dof'] = float(chi / max(1, len(pts) - 1))
    # per sector depth
    sd_ = []
    for sc in np.unique(sec):
        ms = w & (sec == sc)
        if np.sum(ms & intr) < 3: continue
        d1, e1 = depth_only(t[ms], f[ms], e_eff[ms], th, u, exp)
        sd_.append((int(sc), d1, e1))
    sd_ = np.array(sd_)
    if len(sd_) > 1:
        chi = np.sum(((sd_[:, 1] - d_all) / sd_[:, 2]) ** 2); dof = len(sd_) - 1
        from scipy.stats import chi2 as C2
        M['sector_depth_chi2'] = float(chi); M['sector_depth_dof'] = dof; M['sector_depth_p'] = float(C2.sf(chi, dof))
    M['sector_depths'] = sd_.tolist()
    # secondary eclipse scan: box of width T14 at all phases outside primary
    ph = ((t - t0) / p) % 1
    grid = np.arange(0, 1, max(T14 / p / 4, 1e-3))
    scan = []
    for g in grid:
        dphi = ((ph - g + 0.5) % 1) - 0.5
        if min(abs(g), abs(1 - g)) < 1.5 * T14 / p: continue
        inb = np.abs(dphi) < T14 / p / 2
        oob = (np.abs(dphi) > T14 / p) & (np.abs(dphi) < 3 * T14 / p) & ~intr
        if inb.sum() < 5 or oob.sum() < 10: continue
        d = np.mean(f[oob]) - np.mean(f[inb])
        err = np.sqrt(np.sum(e[inb] ** 2)) / inb.sum() * M["beta_global"]
        scan.append((g, d * 1e6, err * 1e6))
    scan = np.array(scan)
    if len(scan):
        snr = scan[:, 1] / scan[:, 2]
        i5 = np.argmin(np.abs(scan[:, 0] - 0.5))
        M.update(sec_depth_ph05=scan[i5, 1], sec_err_ph05=scan[i5, 2], sec_snr_ph05=snr[i5],
                 sec_max_snr=float(snr.max()), sec_max_phase=float(scan[np.argmax(snr), 0]), sec_max_depth=float(scan[np.argmax(snr), 1]),
                 sec_min_snr=float(snr.min()))
        # max physically possible reflected-light depth (Ag = 1)
        M['sec_max_reflect_ppm'] = float((rp / ars) ** 2 * 1e6)
    # centroid shift, per sector, flux-weighted MOM_CENTR
    cen = []
    for sc in np.unique(sec):
        ms = (sec == sc) & np.isfinite(cx) & np.isfinite(cy)
        if np.sum(ms & intr) < 5: continue
        res = []
        for c in (cx, cy):
            tt, cc = t[ms], c[ms]
            m_ = tmask(tt, t0, p, T14, 1.5)
            try:
                _, tr = flatten(tt[~m_], cc[~m_], method='median', window_length=max(3 * T14, 0.75), return_trend=True, break_tolerance=0.5)
                ok = np.isfinite(tr); cd = cc - np.interp(tt, tt[~m_][ok], tr[ok])
            except Exception:
                res = None; break
            it = tmask(tt, t0, p, T14, 0.8); oo = tmask(tt, t0, p, T14, 3) & ~tmask(tt, t0, p, T14, 1.5)
            sd = 1.4826 * np.median(np.abs(cd[~m_] - np.median(cd[~m_])))
            bt = beta_factor(tt[~m_], cd[~m_], T14)
            res.append((np.mean(cd[it]) - np.mean(cd[oo]), sd * bt * np.sqrt(1 / it.sum() + 1 / oo.sum())))
        if res: cen.append((int(sc), res[0][0], res[0][1], res[1][0], res[1][1]))
    cen = np.array(cen)
    if len(cen):
        chi = np.sum((cen[:, 1] / cen[:, 2]) ** 2 + (cen[:, 3] / cen[:, 4]) ** 2); dof = 2 * len(cen)
        from scipy.stats import chi2 as C2
        M['centroid_chi2'] = float(chi); M['centroid_dof'] = dof; M['centroid_p'] = float(C2.sf(chi, dof))
        # implied offset of the transit source from the flux centroid: dC / depth (pixels -> arcsec)
        wx = 1 / cen[:, 2] ** 2; wy = 1 / cen[:, 4] ** 2
        mshift = np.hypot(np.sum(wx * cen[:, 1]) / wx.sum(), np.sum(wy * cen[:, 3]) / wy.sum())
        M['centroid_implied_offset_arcsec'] = float(mshift / (d_all * 1e-6) * 21) if d_all > 0 else np.nan
    M['centroid_per_sector'] = cen.tolist()
    # SPOC DV diagnostics
    try:
        M.update(parse_dv(tic, f'{float(toi):.2f}', P))
    except Exception as ex:
        M['dv_error'] = str(ex)
    # save folded light curve for TRICERATOPS (days from mid-transit, within 3 durations)
    phd = ((t - t0 + 0.5 * p) % p) - 0.5 * p
    k = np.abs(phd) < 3 * T14
    np.savez_compressed(f'{outdir}/folded.npz', t=phd[k], f=f[k], e=e_eff[k], P=p, depth=d_all * 1e-6)
    M['apertures'] = {str(x['sec']): x['pix'] for x in secs}
    # plot
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    a = ax[0, 0]; a.plot(t, f, ',k', alpha=.3); a.plot(t[intr], f[intr], ',r'); a.set_title(f'{os.environ.get("VNAME", "TOI-" + str(toi))}  TIC {tic}  detrended ({author}, {len(np.unique(sec))} sectors)'); a.set_xlabel('BTJD')
    hb = 15 / 1440 if exp < 300 else exp / 86400
    def binned(x, y, wdt):
        if len(x) < 3: return np.array([]), np.array([])
        bins = np.arange(x.min(), x.max() + wdt, wdt); i = np.digitize(x, bins)
        c = np.bincount(i); sy = np.bincount(i, y); ok = c > 2
        return (bins[np.clip(np.nonzero(ok)[0] - 1, 0, len(bins) - 1)] + wdt / 2), sy[ok] / c[ok]
    xx = phd[k] * 24
    a = ax[0, 1]; a.plot(xx, (f[k] - 1) * 1e6, '.', ms=1, color='0.7')
    bx, by = binned(phd[k], f[k], hb); a.plot(bx * 24, (by - 1) * 1e6, 'o', ms=3, color='C0')
    tm = np.linspace(-3 * T14, 3 * T14, 600); th0 = th.copy(); th0[0] = 0
    a.plot(tm * 24, (model(th0, tm, u, exp) - 1) * 1e6, 'r'); a.set_xlabel('hours from mid-transit'); a.set_ylabel('ppm')
    a.set_ylim(-2.2 * d_all, 1.2 * d_all); a.set_title(f'P={p:.5f} d  depth={d_all:.0f}±{de_all:.0f} ppm  Rp={rp*Rs*109.1:.2f} Re  b={b:.2f}')
    a = ax[0, 2]
    for sel, lab, col, off in [(n % 2 == 1, f'odd {do:.0f}±{deo:.0f}', 'C1', 0), (n % 2 == 0, f'even {de:.0f}±{dee:.0f}', 'C2', 0)]:
        kk = k & sel; bx, by = binned(phd[kk], f[kk], hb); a.plot(bx * 24, (by - 1) * 1e6, 'o', ms=3, color=col, label=lab)
    a.axhline(-d_all, color='k', ls=':'); a.legend(); a.set_title(f'odd/even: {M["oddeven_sigma"]:.1f} sigma'); a.set_xlabel('hours'); a.set_ylim(-2.2 * d_all, 1.2 * d_all)
    a = ax[1, 0]
    if len(scan):
        a.plot(scan[:, 0], scan[:, 1], '-', color='C0', lw=.8); a.fill_between(scan[:, 0], -3 * scan[:, 2], 3 * scan[:, 2], color='0.85')
        a.axvline(0.5, color='k', ls=':'); a.set_title(f'secondary scan: SNR(0.5)={M["sec_snr_ph05"]:.1f}, max={M["sec_max_snr"]:.1f} @ {M["sec_max_phase"]:.2f}')
        a.set_xlabel('phase'); a.set_ylabel('box depth (ppm), grey=3 sigma')
    a = ax[1, 1]
    if len(sd_):
        a.errorbar(sd_[:, 0], sd_[:, 1], sd_[:, 2], fmt='o'); a.axhline(d_all, color='r')
        a.set_title(f'depth per sector, p(chi2)={M.get("sector_depth_p", np.nan):.2g}'); a.set_xlabel('sector'); a.set_ylabel('ppm')
    a = ax[1, 2]
    if len(cen):
        a.errorbar(cen[:, 1] * 1e3, cen[:, 3] * 1e3, xerr=cen[:, 2] * 1e3, yerr=cen[:, 4] * 1e3, fmt='o')
        a.axhline(0, color='k', lw=.5); a.axvline(0, color='k', lw=.5)
        a.set_title(f'in-out centroid shift per sector (mpix), p={M["centroid_p"]:.2g}\nDV offset: {M.get("dv_centroid_offset_arcsec", np.nan):.1f}" ({M.get("dv_centroid_offset_sigma", np.nan):.1f} sigma)')
        a.set_xlabel('column'); a.set_ylabel('row')
    plt.tight_layout(); plt.savefig(f'{outdir}/vet.png', dpi=90); plt.close()
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer): return int(o)
        return o
    json.dump(clean(M), open(f'{outdir}/metrics.json', 'w'), indent=1)
    return M


if __name__ == '__main__':
    M = main(sys.argv[1], *(sys.argv[2:3]))
    print(json.dumps({k: v for k, v in M.items() if k not in ('apertures', 'centroid_per_sector', 'sector_depths')}, default=str, indent=0))
