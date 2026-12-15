"""Channel C: multi-sector SPOC TCEs on sample stars that match no TOI/CTOI."""
import pandas as pd, numpy as np, glob, json
cols = ['ticid', 'tce_plnt_num', 'tce_period', 'tce_time0bt', 'tce_duration', 'tce_depth', 'tce_model_snr', 'tce_num_transits',
        'tce_prad', 'tce_ror', 'tce_impact', 'tce_bin_oedp_stat', 'tce_dicco_msky', 'tce_dicco_msky_err', 'tce_dicco_msky', 'tce_dicco_msky_err',
        'tce_hap_stat', 'tce_cap_stat', 'tce_max_mult_ev', 'tce_max_sngle_ev', 'tce_chisq2', 'tce_dof2', 'tce_robstat', 'boot_fap', 'tce_sradius', 'tce_ntoi']
cols = list(dict.fromkeys(cols)); L = []
for fn in glob.glob('/tmp/hunt/tce/*tcestats.csv'):
    a, b = [int(x[1:5]) for x in fn.split('/')[-1].split('-')[1:3]]
    if b - a < 5: continue
    d = pd.read_csv(fn, comment='#'); d = d[[c for c in cols if c in d.columns]]; d['run'] = f's{a}-s{b}'; d['runlen'] = b - a; L.append(d)
T = pd.concat(L)
samp = pd.read_csv('/tmp/hunt/data/sample.csv')
T = T[T.ticid.isin(samp.tic)]
K = json.load(open('/tmp/hunt/data/known.json'))
def match(r):
    for k in K.get(str(r.ticid), []):
        if k['p'] and k['p'] > 0:
            for m in [1, 2, 3, 0.5, 1/3]:
                if abs(r.tce_period / (k['p'] * m) - 1) < 0.01: return k['name']
        if k['t0'] is not None and r.tce_period > 0:
            ph = ((k['t0'] - r.tce_time0bt + 0.5 * r.tce_period) % r.tce_period) - 0.5 * r.tce_period
            if abs(ph) < r.tce_duration / 24: return k['name'] + '(epoch)'
    return ''
T['match'] = [match(r) for r in T.itertuples()]
u = T[T.match == ''].copy()
# keep most recent/longest run per (tic, period)
u['pkey'] = np.round(np.log(u.tce_period) / 0.01)
u = u.sort_values('runlen', ascending=False).drop_duplicates(['ticid', 'pkey'])
# how many runs saw this signal
cnt = T[T.match == ''].assign(pkey=lambda x: np.round(np.log(x.tce_period) / 0.01)).groupby(['ticid', 'pkey']).size().rename('nruns')
u = u.join(cnt, on=['ticid', 'pkey'])
u.to_csv('/tmp/hunt/data/tce_unmatched.csv', index=False)
print(len(T), 'TCEs on sample stars;', (T.match != '').sum(), 'match known;', len(u), 'unmatched unique')
g = u[(u.tce_model_snr > 9) & (u.tce_num_transits >= 3) & (u.tce_prad < 8) & (u.tce_prad > 0) & (u.tce_period > 0.6)]
g = g[(g.tce_dicco_msky / g.tce_dicco_msky_err < 3) | g.tce_dicco_msky_err.isna() | (g.tce_dicco_msky_err <= 0)]
print(len(g), 'pass basic cuts')
pd.set_option('display.width', 250)
print(g.sort_values('tce_model_snr', ascending=False)[['ticid', 'run', 'tce_period', 'tce_depth', 'tce_duration', 'tce_model_snr', 'tce_num_transits', 'tce_prad', 'tce_bin_oedp_stat', 'tce_dicco_msky', 'tce_dicco_msky_err', 'tce_hap_stat', 'tce_robstat', 'nruns']].head(60).to_string())
g.to_csv('/tmp/hunt/data/tce_cands.csv', index=False)
