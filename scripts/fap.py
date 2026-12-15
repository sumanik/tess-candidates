"""Empirical false-alarm test for a periodic candidate.
Runs the same BLS on (a) the real data, (b) flipped flux (2-f), (c) N 'scrambled' copies where each sector's
data are circularly time-shifted by a random amount (keeps noise, destroys a coherent period).
The candidate's own transits are NOT masked in (b)/(c) -- flipping/scrambling destroys them anyway.
Usage: fap.py tic P nscr"""
import sys, json, numpy as np
sys.path.insert(0, '/tmp/hunt/code')
from search import bls_search, known_mask, robust_std
tic, P0, nscr = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
d = np.load(f'/tmp/hunt/lc/{tic}.npz'); t, f, e, sec = d['t'], d['f'].astype(float), d['e'].astype(float), d['sec']
km, _ = known_mask(tic, t)
sd = robust_std(f); ok = ~km & (f < 1 + 4 * sd); t, f, e, sec = t[ok], f[ok], e[ok], sec[ok]
rng = np.random.default_rng(int(tic) % 2**31)
def top(ff):
    r = bls_search(t, ff, e); return max(x['snr'] for x in r), r[0]
res = {'tic': tic}
s, r0 = top(f); res['real'] = dict(snr=s, P=r0['P'], sde=r0['sde'])
s, r1 = top(2 - f); res['flip'] = dict(snr=s, P=r1['P'])
sc = []
for i in range(nscr):
    ff = f.copy()
    for s_ in np.unique(sec):
        m = np.where(sec == s_)[0]; ff[m] = np.roll(f[m], rng.integers(len(m) // 5, 4 * len(m) // 5))
    s, _ = top(ff); sc.append(s)
res['scr'] = sc
json.dump(res, open(f'/tmp/hunt/conf/fap_{tic}.json', 'w'))
print(json.dumps(res))
