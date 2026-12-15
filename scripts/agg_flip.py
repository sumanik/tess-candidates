import json, glob, pandas as pd, numpy as np
rows = []
for fn in glob.glob('/tmp/hunt/outflip/*.jsonl'):
    for l in open(fn):
        r = json.loads(l)
        for e in r['singles']:
            rows.append(dict(tic=r['tic'], nsec=r['nsec'], noise=r['noise_ppm'], known=';'.join(r['known']), **e))
d = pd.DataFrame(rows)
# common-mode systematics: how many *other* stars have an event within 0.25 d
tc = np.sort(d.tc.values)
d['ncoinc'] = [np.searchsorted(tc, x + 0.25) - np.searchsorted(tc, x - 0.25) - 1 for x in d.tc]
d.to_csv('/tmp/hunt/flipdata/events.csv', index=False)
print(len(d), d.tic.nunique()); print(d.ncoinc.describe())
