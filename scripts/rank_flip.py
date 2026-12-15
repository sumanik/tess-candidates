import pandas as pd, numpy as np
pd.set_option('display.width', 250)
d = pd.read_csv('/tmp/hunt/flipdata/events_char.csv')
s = pd.read_csv('/tmp/hunt/data/sample.csv').set_index('tic')
d['Tmag'] = d.tic.map(s.TESSMAG); d['Rs'] = d.tic.map(s.RADIUS); d['Teff'] = d.tic.map(s.TEFF)
# sector of event & common-mode excess
import glob
sec = {}
d['rp'] = np.sqrt(np.clip(d.depth, 0, None) * 1e-6) * d.Rs * 109.1
tc = np.sort(d.tc.values)
w = d.tc.values
# expected coincidences: density of events within +-5 d
dens = (np.searchsorted(tc, w + 5) - np.searchsorted(tc, w - 5)) / 10.
d['coinc_x'] = d.ncoinc - dens * 0.5
c = d[(d.snr > 8) & (d.dur >= 1.5) & (d.med_depth > 0.6 * d.depth) & (d.top1_share < 0.25) & (d.depth < 25000)
      & (d.gap_dist > 0.25) & (d.coinc_x < 3) & (d.cx_jit < 2) & (d.cy_jit < 2) & (d.n_comp <= 1) & (d.beta < 1.6)
      & (d.raw_depth > 0.4 * d.depth) & (d.raw_depth < 2.5 * d.depth) & (d.known.isna()) & (abs(d.asym) < 0.6)].copy()
c = c.sort_values('snr', ascending=False)
c.to_csv('/tmp/hunt/flipdata/single_cands.csv', index=False)
print(len(c), c.tic.nunique())
print(c[['tic', 'Tmag', 'Rs', 'Teff', 'nsec', 'tc', 'snr', 'dur', 'depth', 'rp', 'raw_depth', 'asym', 'cx_sig', 'cy_sig', 'cx_jit', 'cy_jit', 'bk_sig', 'beta', 'n_comp', 'coinc_x', 'tce']].head(60).to_string())
