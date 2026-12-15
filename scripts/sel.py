import pandas as pd, numpy as np
h = pd.read_csv('data/hdr.csv')
toi = pd.read_csv('data/toi.csv'); ctoi = pd.read_csv('data/ctoi.csv')
print(h.describe().T[['count','mean']])
dw = h[(h.LOGG > 4.1) & (h.RADIUS < 1.3) & (h.RADIUS > 0.1) & (h.TEFF < 6500) & (h.TEFF > 2800)]
print('dwarfs', len(dw))
for tm in [9, 10, 11, 12]:
    s = dw[dw.TESSMAG < tm]
    print(tm, len(s), 'with TOI', s.tic.isin(toi['TIC ID']).sum(), 'nsec>=15', (s.nsec >= 15).sum(), 'sum sectors', s.nsec.sum())
