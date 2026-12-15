import json, glob, pandas as pd, numpy as np, sys
sys.path.insert(0, '/tmp/hunt/code'); from foldchk import check
from search import known_mask
rows = []
for fn in glob.glob('/tmp/hunt/outb/*.jsonl'):
    for l in open(fn):
        r = json.loads(l)
        for b in r.get('bls', []):
            rows.append(dict(tic=r['tic'], known=';'.join(r['known']), **b))
d = pd.DataFrame(rows)
tces = pd.read_csv('/tmp/hunt/data/tces.csv')
out = []
for r in d[(d.sde > 7) & (d.snr > 7)].itertuples():
    L = np.load(f'/tmp/hunt/lc/{r.tic}.npz'); t, f = L['t'], L['f'].astype(float)
    km, _ = known_mask(r.tic, t); t, f = t[~km], f[~km]
    m = check(t, f, r.P, r.t0, r.dur)
    tt = tces[tces.ticid == r.tic]
    tm = tt[np.abs(tt.tce_period / r.P - 1) < 0.01]
    out.append(dict(tic=r.tic, known=r.known, P=r.P, t0=r.t0, dur=r.dur, bls_depth=r.depth, bls_snr=r.snr, sde=r.sde, tce=len(tm), **m))
o = pd.DataFrame(out); o.to_csv('/tmp/hunt/data/bls_cands.csv', index=False)
pd.set_option('display.width', 250)
g = o[(o.pt_chi2r < 3) & ((o.oe_sig < 4) | o.oe_sig.isna()) & (o.dchi_box > 2 * o.dchi_sin) & (o.h1_snr > 2) & (o.h2_snr > 2) & (o.n_tr >= 3)]
print(len(d), len(o), len(g))
print(g.sort_values('snr_red', ascending=False)[['tic', 'known', 'P', 't0', 'dur', 'depth', 'snr_red', 'sde', 'n_tr', 'pt_chi2r', 'oe_sig', 'sec_snr', 'h1_snr', 'h2_snr', 'tce']].head(30).to_string())
