"""Known signals per TIC: all TOIs and CTOIs (epoch, period, duration) for masking/cross-matching."""
import pandas as pd, numpy as np, json
toi = pd.read_csv('/tmp/hunt/data/toi.csv'); ctoi = pd.read_csv('/tmp/hunt/data/ctoi.csv')
K = {}
for _, r in toi.iterrows():
    K.setdefault(int(r['TIC ID']), []).append(dict(name='TOI-%s' % r['TOI'], t0=r['Epoch (BJD)'] - 2457000, p=r['Period (days)'], dur=r['Duration (hours)'], disp=str(r['TFOPWG Disposition']), depth=r['Depth (ppm)']))
for _, r in ctoi.iterrows():
    K.setdefault(int(r['TIC ID']), []).append(dict(name='CTOI-%s' % r['CTOI'], t0=r['Transit Epoch (BJD)'] - 2457000 if r['Transit Epoch (BJD)'] > 2e6 else r['Transit Epoch (BJD)'], p=r['Period (days)'], dur=r['Duration (hrs)'], disp=str(r['User Disposition']), depth=r['Depth ppm']))
for v in K.values():
    for k in v:
        for x in ['t0', 'p', 'dur', 'depth']:
            k[x] = None if pd.isna(k[x]) else float(k[x])
json.dump(K, open('/tmp/hunt/data/known.json', 'w'))
print(len(K))
