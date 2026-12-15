import pandas as pd
h = pd.read_csv('/tmp/hunt/data/hdr.csv')
dw = h[(h.LOGG > 4.1) & (h.RADIUS < 1.3) & (h.RADIUS > 0.1) & (h.TEFF < 6500) & (h.TEFF > 2800) & (h.TESSMAG < 10)].sort_values('TESSMAG')
dw.to_csv('/tmp/hunt/data/sample.csv', index=False)
open('/tmp/hunt/data/list.txt', 'w').write('\n'.join(map(str, dw.tic)) + '\n')
print(len(dw))
