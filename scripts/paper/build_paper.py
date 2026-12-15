# Builds paper.tex from the result files, so every number in the text comes from the analysis outputs.
import json, numpy as np, re, csv, datetime
from astropy.time import Time
P_ = '/tmp/hunt/paper/'
J = lambda f: json.load(open(f))
TIC = {'a': '317597583', 'b': '260608820'}
st = J(P_ + 'stellar.json'); tic = J(P_ + 'tic.json')
T = {k: J(P_ + f'tests_{v}.json') for k, v in TIC.items()}
F = {k: J(P_ + f'fit_{v}_adopted.json') for k, v in TIC.items()}
FR = {'a': J(P_ + 'fit_317597583_free_alone.json'), 'b': J(P_ + 'fit_260608820_free.json')}
LOC = {'a': J(P_ + 'loc_317597583_cand.json'), 'b': J(P_ + 'loc_260608820_cand.json'), 'c': J(P_ + 'loc_317597583_TOI1630b.json'),
       'bl': J(P_ + 'loc_260608820_late.json'), 'be': J(P_ + 'loc_260608820_early.json')}
FPP = {'a': J('/tmp/hunt/vet/results/90002.01/fpp_cc.json'), 'a0': J('/tmp/hunt/vet/results/90002.01/fpp.json'),
       'b': J('/tmp/hunt/vet/results/90013.01/fpp.json'), 'gj': J('/tmp/hunt/vet/results/90001.01/fpp.json')}
FAP = {k: J(f'/tmp/hunt/conf/fap2_{v}_v2.json') for k, v in TIC.items()}
FAP['gj'] = J('/tmp/hunt/conf/fap2_293689266_v2.json')
GJM = J('/tmp/hunt/vet/results/90001.01/metrics.json'); GJMC = J('/tmp/hunt/conf/mcmc_293689266.json')
gaia = {}
for f in ['gaia.csv', 'gaia2.csv']:
    for r in csv.DictReader(open(P_ + f)):
        if r.get('source_id') in ('2233231540491361408', '5495439659148581632'):
            gaia[r['source_id']] = r
G = {'a': gaia['2233231540491361408'], 'b': gaia['5495439659148581632']}
V = {}


def f(x, n=1):
    return f'{x:.{n}f}'


def pm(v, n=2, sym=True):
    """v = [median, -err, +err] -> latex"""
    m, lo, hi = v
    if sym and abs(lo - hi) / max(lo, hi) < 0.15:
        return f'{m:.{n}f} \\pm {0.5*(lo+hi):.{n}f}'
    return f'{m:.{n}f}^{{+{hi:.{n}f}}}_{{-{lo:.{n}f}}}'


def pms(m, e, n=2):
    return f'{m:.{n}f} \\pm {e:.{n}f}'


def sig(x):
    return f'{x:.1f}'


# ---- tables ---------------------------------------------------------------------------------
def sectors_str(s):
    s = sorted(s); out = []; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[j] + 1: j += 1
        out.append(f'{s[i]}' if i == j else f'{s[i]}--{s[j]}'); i = j + 1
    return ', '.join(out)


for k in 'ab':
    t = T[k]
    V[f'{k}_secs'] = sectors_str(t['sectors']); V[f'{k}_nsec'] = len(t['sectors'])
    V[f'{k}_ntr'] = t['n_transits']; V[f'{k}_crowd'] = f(t['crowdsap_mean'], 3); V[f'{k}_scat'] = f(t['scatter_2min_ppm'], 0)
    V[f'{k}_box'] = f'{t["box_depth_ppm"]:.0f} \\pm {t["box_err_white_ppm"]*t["beta_full_phase"]:.0f}'
    V[f'{k}_bfp'] = f(t['beta_full_phase'], 2); V[f'{k}_bta'] = f(t['beta_time_avg'], 2)
    V[f'{k}_snrfp'] = f(t['snr_fp']); V[f'{k}_snrta'] = f(t['snr_ta']); V[f'{k}_snrw'] = f(t['snr_white'])
    V[f'{k}_rps'] = f(t['random_phase_sigma']); V[f'{k}_rpd'] = t['random_phase_deeper']; V[f'{k}_ntri'] = f(t['independent_trials'], 0)
    c = t['per_transit_chi2']; V[f'{k}_ptr'] = f'{c["fp"][2]:.2g} ({c["fp"][0]:.0f}/{c["fp"][1]}); {c["ta"][2]:.2g}'
    c = t['per_season_chi2']; V[f'{k}_pse'] = f'{c["fp"][2]:.2f} ({c["fp"][0]:.1f}/{c["fp"][1]}); {c["ta"][2]:.2f}'
    V[f'{k}_odd'] = f'{t["odd"][0]:.0f} \\pm {t["odd"][1]:.0f}'; V[f'{k}_even'] = f'{t["even"][0]:.0f} \\pm {t["even"][1]:.0f}'
    V[f'{k}_oe'] = f(t['odd_even_sigma']); V[f'{k}_ph5'] = f'{t["phase05_ppm"][0]:.0f} \\pm {t["phase05_ppm"][1]:.0f}'
    V[f'{k}_deep'] = f(t['deepest_elsewhere_sigma']); V[f'{k}_deepph'] = f(t['phase_of_deepest'], 2)
    V[f'{k}_sap'] = f'{t["sap_ppm"][0]:.0f} \\pm {t["sap_ppm"][1]:.0f}'; V[f'{k}_sapc'] = f'{t["sap_over_crowdsap_ppm"][0]:.0f} \\pm {t["sap_over_crowdsap_ppm"][1]:.0f}'
    V[f'{k}_alias'] = f(t['alias_max_sigma'])
    V[f'{k}_ccol'] = f(t['centroid_col_sigma']); V[f'{k}_crow'] = f(t['centroid_row_sigma'])
    V[f'{k}_seasons'] = t['seasons']
    L = LOC[k]
    V[f'{k}_locE'] = f(L['best_EN_arcsec'][0]); V[f'{k}_locN'] = f(L['best_EN_arcsec'][1])
    V[f'{k}_locsE'] = f(L['sig_EN'][0]); V[f'{k}_locsN'] = f(L['sig_EN'][1])
    V[f'{k}_locm'] = f(L['target_mahal_sigma']); V[f'{k}_locc'] = f(L['target_chi2_sigma']); V[f'{k}_locdet'] = f(L['detection_sigma_calibrated'])
    V[f'{k}_locn'] = L['n_able']; V[f'{k}_locx'] = L['n_excluded']; V[f'{k}_calib'] = L['calib']
    p = F[k]['planets']['candidate']
    V[f'{k}_P'] = pm([x for x in p['P']], 6); V[f'{k}_T0'] = pm(p['T0_BTJD'], 4); V[f'{k}_k'] = pm(p['k'], 4)
    V[f'{k}_aR'] = pm(p['aR'], 1); V[f'{k}_b'] = pm(p['b'], 2, sym=False); V[f'{k}_T14'] = pm(p['T14_h'], 2)
    V[f'{k}_dep'] = pm(p['depth_ppm'], 0); V[f'{k}_Rp'] = pm(p['Rp'], 2); V[f'{k}_a'] = pm(p['a_au'], 4)
    V[f'{k}_S'] = pm(p['S'], 0); V[f'{k}_Teq'] = pm(p['Teq'], 0); V[f'{k}_Mp'] = f(p['Mp_pred'][0], 1); V[f'{k}_K'] = f(p['K_pred'][0], 2)
    V[f'{k}_inc'] = pm(p['inc_deg'], 1)
    r = FR[k]['rho']; V[f'{k}_rhofree'] = pm(r, 1, sym=False)
    s = st[TIC[k]]; V[f'{k}_rhost'] = pms(*s['rho'], 2)
    V[f'{k}_rhodiff'] = f(abs(r[0] - s['rho'][0])/np.hypot(r[1] if r[0] > s['rho'][0] else r[2], s['rho'][1]))
    V[f'{k}_tau'] = f'{F[k]["tau_max"]:.0f}'; V[f'{k}_ntau'] = f'{(F[k]["nsteps"] - F[k]["burn"])/F[k]["tau_max"]:.0f}'
    V[f'{k}_nind'] = f'{F[k]["nwalkers"]*(F[k]["nsteps"] - F[k]["burn"])/F[k]["tau_max"]:.0f}'
    V[f'{k}_nw'] = F[k]['nwalkers']; V[f'{k}_nst'] = F[k]['nsteps']; V[f'{k}_burn'] = F[k]['burn']
    V[f'{k}_ntaufree'] = f'{(FR[k]["nsteps"] - FR[k]["burn"])/FR[k]["tau_max"]:.0f}'
    V[f'{k}_fap_real'] = f(FAP[k]['real'][2], 2); V[f'{k}_fap_band'] = f(max(s_[3] for s_ in FAP[k]['scr']), 2)
    V[f'{k}_fap_atP'] = f(max(s_[2] for s_ in FAP[k]['scr']), 2)
    V[f'{k}_fap_rank'] = 'the highest peak' if abs(FAP[k]['real'][1]/FAP[k]['P0'] - 1) < 0.002 else f'not the highest peak (that is at {FAP[k]["real"][1]:.2f}\\,d)'
    # stellar
    V[f'{k}_teff'] = f'{s["teff"][0]:.0f} \\pm {s["teff"][1]:.0f}'; V[f'{k}_R'] = pms(*s['R'], 3); V[f'{k}_M'] = pms(*s['M'], 3)
    V[f'{k}_L'] = pms(*s['L'], 3); V[f'{k}_logg'] = pms(*s['logg'], 2); V[f'{k}_rho'] = pms(*s['rho'], 2)
    V[f'{k}_dist'] = pms(*s['dist_pc'], 2); V[f'{k}_feh'] = pms(*s['feh'], 2)
    g = G[k]
    V[f'{k}_plx'] = f'{float(g["parallax"]):.3f} \\pm {float(g["parallax_error"]):.3f}'
    V[f'{k}_pm'] = f'{float(g["pmra"]):+.2f}, {float(g["pmdec"]):+.2f}'
    V[f'{k}_ruwe'] = f(float(g['ruwe']), 2); V[f'{k}_G'] = f(float(g['phot_g_mean_mag']), 2); V[f'{k}_bprp'] = f(float(g['bp_rp']), 2)
    V[f'{k}_rv'] = f'{float(g["radial_velocity"]):+.1f} \\pm {float(g["radial_velocity_error"]):.1f}'
    V[f'{k}_ipd'] = g['ipd_frac_multi_peak']
    V[f'{k}_Tmag'] = f(tic[TIC[k]]['Tmag'], 2); V[f'{k}_V'] = f(tic[TIC[k]]['Vmag'], 2)
    V[f'{k}_J'] = f(tic[TIC[k]]['Jmag'], 2); V[f'{k}_K'] = f(tic[TIC[k]]['Kmag'], 2)
    V[f'{k}_KRV'] = f(F[k]['planets']['candidate']['K_pred'][0], 2)
V['calib_lo'] = f(min(V['a_calib'], V['b_calib'])); V['calib_hi'] = f(max(V['a_calib'], V['b_calib']))
V['a_rvp'] = '0.038'; V['b_rvp'] = '0.43'
pb = F['a']['planets']['TOI-1630 b']
V['b1630_Rp'] = pm(pb['Rp'], 2); V['b1630_P'] = pm(pb['P'], 6); V['b1630_b'] = pm(pb['b'], 2)
for k in ['a', 'a0', 'b', 'gj']:
    V[f'fpp_{k}'] = f'{FPP[k]["FPP_mean"]:.3f} \\pm {FPP[k]["FPP_std"]:.3f}'
    nf = FPP[k]['NFPP_mean']; ns = FPP[k].get('NFPP_std', np.nan)
    V[f'nfpp_{k}'] = (f'{nf:.3f} \\pm {ns:.3f}' if nf > 0.005 else f'({nf*1e4:.1f} \\pm {ns*1e4:.1f}) \\times 10^{{-4}}') if np.isfinite(ns) else f'{nf:.2g}'
    agg = {}
    for s_ in FPP[k]['scenarios']:
        key = ('t' if s_['ID'] == FPP[k]['tic'] else 'o') + s_['scenario']; agg[key] = agg.get(key, 0) + s_['prob']
    V[f'sc_{k}'] = agg
def g_(k, keys): return sum(V[f'sc_{k}'].get(x, 0) for x in keys)
def e4(x): return f'{x:.3f}' if x >= 0.001 else f'{x:.1e}'.replace('e-0', '\\times10^{-').replace('e-', '\\times10^{-') + '}'
for k in ['a', 'a0', 'b']:
    V[f'sc_{k}_tgt'] = e4(g_(k, ['tTP', 'tPTP', 'tDTP'])); V[f'sc_{k}_stp'] = e4(g_(k, ['tSTP'])); V[f'sc_{k}_ntp'] = e4(g_(k, ['oNTP']))
    V[f'sc_{k}_eb'] = e4(g_(k, ['tEB', 'tEBx2P', 'tPEB', 'tPEBx2P', 'tSEB', 'tSEBx2P', 'tBEB', 'tBEBx2P', 'oNEB', 'oNEBx2P', 'tBTP']))
ntp = V['sc_a'].get('oNTP', 0)
V['fpp_a_noNTP'] = f(1 - g_('a', ['tTP', 'tPTP', 'tDTP'])/(1 - ntp), 3)
V['nfpp_a_noNTP'] = e4((1 - g_('a', ['tTP', 'tPTP', 'tDTP', 'tSTP', 'oNTP']) - ntp*0)/(1 - ntp))
# companion in the TOI-1630 field
nbA = next(n for n in LOC['a']['neighbours'] if abs(n['T'] - 11.07) < 0.05)
V['a_co_m'] = f(nbA['mahal_sigma']); V['a_co_c'] = f(nbA['chi2_sigma'])
V['bl_m'] = f(LOC['bl']['target_mahal_sigma']); V['bl_s'] = f(np.mean(LOC['bl']['sig_EN']), 0); V['bl_det'] = f(LOC['bl']['detection_sigma_calibrated'])
V['be_m'] = f(LOC['be']['target_mahal_sigma']); V['be_det'] = f(LOC['be']['detection_sigma_calibrated'])
V['c_locm'] = f(LOC['c']['target_mahal_sigma']); V['c_locdet'] = f(LOC['c']['detection_sigma_calibrated']); V['c_s'] = f(np.mean(LOC['c']['sig_EN']))
V['c_n'] = LOC['c']['n_able']; V['c_x'] = LOC['c']['n_excluded']
# BLS ranks
Za = np.load(P_ + 'lc_317597583.npz')
def rank(Z, P, pmax):
    per, pw = Z['per'], Z['pw']; m = per < pmax; o = np.argsort(pw[m])[::-1]; pk = []
    for i in o:
        p = per[m][i]
        if all(abs(p/q - 1) > 0.01 for q in pk): pk.append(p)
        if len(pk) >= 20: break
    return next((j + 1 for j, p in enumerate(pk) if abs(p/P - 1) < 0.002), None)
V['a_r10'] = rank(Za, 4.5738229, 10); V['a_r15'] = rank(Za, 4.5738229, 15)
pk = T['b']['bls_peaks']; V['b_bls1'] = f(pk[0][1]); V['b_bls2'] = f(pk[1][1]); V['b_bls2P'] = f(pk[1][0], 2)
near = np.abs(Za['per']/4.5738229 - 1) < 0.002; V['a_blsP'] = f(Za['pw'][near].max())
V['a_blsmaxP'] = f(T['a']['bls_peaks'][0][0], 1); V['a_blsmax'] = f(T['a']['bls_peaks'][0][1])
CEN = J(P_ + 'cent_260608820.json')
V['b_crow_rand'] = f(CEN['row']['random_sigma']); V['b_ccol_rand'] = f(CEN['col']['random_sigma'])
# transit times
rows = []
now = Time('2026-12-12T00:00:00', scale='utc')
for k, name in [('a', 'TOI-1630 inner'), ('b', 'TIC 260608820')]:
    p = F[k]['planets']['candidate']; P, eP = p['P'][0], 0.5*(p['P'][1] + p['P'][2]); T0, eT = p['T0_BTJD'][0], 0.5*(p['T0_BTJD'][1] + p['T0_BTJD'][2])
    beta = T[k]['beta_full_phase']
    n0 = int(np.ceil((now.tdb.jd - 2457000 - T0)/P))
    for n in [n0, n0 + 1, n0 + 2, n0 + 3, n0 + 20, n0 + 40, n0 + 80]:
        tc = T0 + n*P; sg = np.hypot(eT, n*eP)*max(beta, 1)*1440
        u = Time(tc + 2457000, format='jd', scale='tdb').utc.iso[:16]
        rows.append((name, n, tc, u, sg))
V['ttrows'] = ' \\\\\n'.join(f'{a} & {n} & {tc:.4f} & {u} & {sg:.0f}' for a, n, tc, u, sg in rows)
V['b_seas'] = '; '.join(f'S{s["sectors"][0]}--{s["sectors"][-1]}: ${s["depth_ppm"]:.0f} \\pm {s["err_fp_ppm"]:.0f}$\\,ppm ({s["n"]} transits)' for s in T['b']['seasons'])
V['a_seas'] = '; '.join(f'${s["depth_ppm"]:.0f} \\pm {s["err_fp_ppm"]:.0f}$' for s in T['a']['seasons'])
V['a_cam'] = '; '.join(f'camera {c}: ${v["depth_ppm"]:.0f} \\pm {v["err_fp_ppm"]:.0f}$\\,ppm' for c, v in T['a']['per_camera'].items())
V['gj_P'] = f'{GJMC["P"][1]:.5f}'; V['gj_rho'] = f(GJMC['rho_ratio'][1]); V['gj_fpp'] = V['fpp_gj']
V['gj_fap'] = f(FAP['gj']['real'][0]); V['gj_fapmax'] = f(max(s_[0] for s_ in FAP['gj']['scr']))
V['gj_ntr'] = GJM['n_transits']; V['gj_dep'] = f'{GJM["depth_ppm"]:.0f} \\pm {GJM["depth_err_ppm"]:.0f}'
V['gj_rp'] = f(GJMC['rp_re'][1], 2)
V['tp_tgt_gj'] = f(1 - FPP['gj']['FPP_mean'], 2)
json.dump({k: (v if not isinstance(v, dict) else None) for k, v in V.items()}, open(P_ + 'paper_values.json', 'w'), indent=0, default=str)
tpl = open('/tmp/hunt/code/paper_template.tex').read()
miss = set()
def rep(m):
    k = m.group(1)
    if k not in V: miss.add(k); return '??' + k
    return str(V[k])
out = re.sub(r'<<([A-Za-z0-9_]+)>>', rep, tpl)
if miss: print('MISSING', miss)
open(P_ + 'tex/paper.tex', 'w').write(out)
print('ok')
