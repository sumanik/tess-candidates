"""For each candidate, list TIC neighbours within 150" (Tmag<16) that have a TCE/TOI/CTOI with a matching period/epoch."""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
from astroquery.mast import Catalogs
tces = pd.read_csv('/tmp/hunt/data/tces.csv'); K = json.load(open('/tmp/hunt/data/known.json'))
cands = [(293689266, 29.28552, 1490.01), (317597583, 4.57381, 1765.48), (260608820, 4.37556, 1325.49), (367853801, 311.52, 1918.857)]
for tic, P, t0 in cands:
    for a in range(5):
        try: nb = Catalogs.query_object(f'TIC {tic}', radius=150 / 3600, catalog='TIC'); break
        except Exception: nb = None
    if nb is None: print(tic, 'query failed'); continue
    nb = nb[(nb['Tmag'] < 16) & (nb['ID'] != str(tic))]
    hits = []
    for r in nb:
        n = int(r['ID'])
        for q in tces[tces.ticid == n].itertuples():
            for m in [0.5, 1, 2, 3, 1/3]:
                if abs(q.tce_period / (P * m) - 1) < 0.01: hits.append((n, float(r['Tmag']), float(r['dstArcSec']), 'TCE', q.tce_period, q.tce_depth))
        for k in K.get(str(n), []):
            if k['p'] and any(abs(k['p'] / (P * m) - 1) < 0.01 for m in [0.5, 1, 2, 3, 1/3]): hits.append((n, float(r['Tmag']), float(r['dstArcSec']), k['name'], k['p'], k['depth']))
    print(tic, f'{len(nb)} neighbours <150", Tmag<16; matches:', sorted(set(hits))[:6])
