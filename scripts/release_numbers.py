"""Build the data tables for the release: candidate parameters, observed transits (Table B1), upcoming transits."""
import json, numpy as np, pandas as pd
from astropy.time import Time
R = '/mnt/project-files/research/tess-hunt/release/data'
C = [dict(name='TOI-1630 (inner candidate)', tic=317597583, vet='90002.01', teff=5427., rs=0.83121198, ms=0.873408985, tmag=8.9943, fpp_tag='fpp_cc.json'),
     dict(name='TIC 260608820', tic=260608820, vet='90003.01', teff=5652.64, rs=0.93865502, ms=0.953991265, tmag=9.9756, fpp_tag='fpp.json')]
rows, obs, up = [], [], []
now = Time('2026-12-11').jd - 2457000
for c in C:
    m = json.load(open(f'/tmp/hunt/conf/mcmc_{c["tic"]}.json')); v = json.load(open(f'/tmp/hunt/vet/relvet/results/{c["vet"]}/metrics.json'))
    fp = json.load(open(f'/tmp/hunt/vet/results/{c["vet"]}/{c["fpp_tag"]}')); fa = json.load(open(f'/tmp/hunt/conf/fap2_{c["tic"]}_v2.json'))
    P = m['P'][1]; eP = (m['P'][2] - m['P'][0]) / 2; t0 = m['t0'][1]; et0 = (m['t0'][2] - m['t0'][0]) / 2
    L = c['rs'] ** 2 * (c['teff'] / 5772) ** 4; a = (c['ms'] * (P / 365.25) ** 2) ** (1 / 3); S = L / a ** 2
    scr = np.array(fa['scr'])
    rows.append(dict(candidate=c['name'], TIC=c['tic'], Tmag=c['tmag'], Teff_K=c['teff'], Rstar_Rsun=round(c['rs'], 3), Mstar_Msun=round(c['ms'], 3),
        period_d=round(P, 7), period_err_d=round(eP, 7), epoch_BTJD=round(t0, 5), epoch_BJD_TDB=round(t0 + 2457000, 5), epoch_err_d=round(et0, 5),
        depth_ppm=round(v['depth_fit_ppm'], 1), depth_err_ppm=round(v['depth_err_ppm'], 1), duration_h=round(v['T14_hr'], 2),
        rp_over_rs=round(m['k'][1], 5), rp_Rearth=round(m['rp_re'][1], 2), rp_err_lo=round(m['rp_re'][1] - m['rp_re'][0], 2), rp_err_hi=round(m['rp_re'][2] - m['rp_re'][1], 2),
        impact_b=round(m['b'][1], 2), rho_ratio_fit_over_TIC=round(m['rho_ratio'][1], 2), insolation_Searth=round(S, 0), Teq_K_albedo0=round(278.3 * S ** 0.25, 0),
        snr_vet=round(v['snr'], 1), n_sectors=len(v['sectors']), sectors=' '.join(map(str, v['sectors'])),
        FPP=round(fp['FPP_mean'], 4), FPP_std=round(fp['FPP_std'], 4), NFPP=round(fp['NFPP_mean'], 4), contrast_curve=fp.get('contrast_curve') is not None,
        bls_snr_at_P=round(fa['real'][2], 2), scrambled_band_max_of_20=round(scr[:, 3].max(), 2), oddeven_sigma=round(v['oddeven_sigma'], 2),
        secondary_snr_ph05=round(v['sec_snr_ph05'], 2), dv_centroid_offset_arcsec=round(v['dv_centroid_offset_arcsec'], 1), dv_centroid_offset_sigma=round(v['dv_centroid_offset_sigma'], 2)))
    # observed transits with data
    d = np.load(f'/tmp/hunt/lc/{c["tic"]}.npz'); t, f = d['t'], d['f'].astype(float)
    D = v['T14_hr'] / 24
    for n in range(int(np.floor((t.min() - t0) / P)), int(np.ceil((t.max() - t0) / P)) + 1):
        tc = t0 + n * P; w = np.abs(t - tc) < D / 2; o = (np.abs(t - tc) < 3 * D) & ~(np.abs(t - tc) < D)
        if w.sum() >= 0.6 * D / (10 / 1440) and o.sum() > 10:
            sd = 1.4826 * np.median(np.abs(f[o] - np.median(f[o])))
            obs.append(dict(candidate=c['name'], TIC=c['tic'], epoch=n, tc_BTJD=round(tc, 4), sector=int(d['sec'][w][0]), n_points_10min=int(w.sum()),
                            depth_ppm=round((np.median(f[o]) - f[w].mean()) * 1e6, 1), err_ppm=round(sd / np.sqrt(w.sum()) * 1e6, 1)))
    n0 = int(np.ceil((now - t0) / P))
    for n in range(n0, n0 + 400):
        tc = t0 + n * P
        if tc > now + 120: break
        s = np.sqrt(et0 ** 2 + (n * eP) ** 2)
        up.append(dict(candidate=c['name'], TIC=c['tic'], epoch=n, tc_BJD_TDB=round(tc + 2457000, 4), tc_UTC=Time(tc + 2457000, format='jd', scale='tdb').utc.iso[:16],
                       sigma_minutes=round(s * 1440, 0), duration_h=round(v['T14_hr'], 2)))
pd.DataFrame(rows).to_csv(f'{R}/candidates.csv', index=False)
pd.DataFrame(obs).to_csv(f'{R}/observed_transits.csv', index=False)
pd.DataFrame(up).to_csv(f'{R}/upcoming_transits_120d.csv', index=False)
print(pd.DataFrame(rows).T.to_string()); print(len(obs), 'observed transits'); print(pd.DataFrame(up).groupby('candidate').head(3).to_string())
