import pandas as pd, numpy as np, sys, os
sys.path.insert(0, '/tmp/hunt/code'); from foldchk import check
g = pd.read_csv('/tmp/hunt/data/tce_cands.csv')
rows = []
for r in g.itertuples():
    fn = f'/tmp/hunt/lc/{r.ticid}.npz'
    if not os.path.exists(fn): continue
    d = np.load(fn)
    if 'empty' in d: continue
    m = check(d['t'], d['f'].astype(float), r.tce_period, r.tce_time0bt, r.tce_duration)
    rows.append(dict(tic=r.ticid, run=r.run, P=r.tce_period, t0=r.tce_time0bt, dur=r.tce_duration, tdepth=r.tce_depth, tsnr=r.tce_model_snr, prad=r.tce_prad, nruns=r.nruns, dicco=r.tce_dicco_msky, dicco_e=r.tce_dicco_msky_err, **m))
o = pd.DataFrame(rows); o.to_csv('/tmp/hunt/data/tce_vet.csv', index=False); print(len(o))
