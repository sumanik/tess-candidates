import pandas as pd, glob
L = []
for fn in glob.glob('/tmp/hunt/tce/*tcestats.csv'):
    try:
        d = pd.read_csv(fn, comment='#', usecols=['ticid', 'tce_plnt_num', 'sectors', 'tce_period', 'tce_time0bt', 'tce_duration', 'tce_depth', 'tce_model_snr', 'tce_num_transits'])
        d['file'] = fn.split('/')[-1][:40]; L.append(d)
    except Exception as e: print(fn, e)
d = pd.concat(L); d.to_csv('/tmp/hunt/data/tces.csv', index=False); print(len(d), d.ticid.nunique())
