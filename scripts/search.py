"""Single-event (monotransit) box search on detrended 10-min light curves, plus a masked periodic BLS.
Usage: search.py <tic> ...   -> appends JSON lines to /tmp/hunt/out/events_<pid>.jsonl"""
import sys, os, json, numpy as np, warnings
warnings.filterwarnings('ignore')
from astropy.timeseries import BoxLeastSquares
KNOWN = json.load(open('/tmp/hunt/data/known.json'))
DURS = np.array([1, 1.5, 2, 3, 4, 6, 8, 11]) / 24.
DT = 10 / 1440.

def known_mask(tic, t):
    m = np.zeros(len(t), bool); names = []
    for k in KNOWN.get(str(tic), []):
        if k['t0'] is None: continue
        w = max((k['dur'] or 4) / 24 * 1.5, 0.1)
        if k['p'] and k['p'] > 0:
            ph = ((t - k['t0'] + 0.5 * k['p']) % k['p']) - 0.5 * k['p']
        else:
            ph = t - k['t0']
        mm = np.abs(ph) < w
        m |= mm; names.append(k['name'])
    return m, names

def robust_std(x):
    return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))

def grid_series(t, f, sec):
    """put binned data on a regular 10-min grid per sector, NaN in gaps"""
    i = np.round((t - t[0]) / DT).astype(int)
    g = np.full(i.max() + 1, np.nan); g[i] = f
    s = np.full(i.max() + 1, -1, int); s[i] = sec
    return t[0] + np.arange(len(g)) * DT, g, s

def single_search(t, f, sec, tic):
    tg, fg, sg = grid_series(t, f, sec)
    res = 1 - fg
    good = np.isfinite(res)
    r0 = np.where(good, res, 0.)
    cs = np.concatenate([[0], np.cumsum(r0)]); cn = np.concatenate([[0], np.cumsum(good)])
    # per-sector noise
    sig = np.full(len(fg), np.nan)
    for s in np.unique(sg[sg >= 0]):
        mm = sg == s
        sig[mm] = robust_std(fg[mm & good])
    events = []
    for D in DURS:
        n = max(int(round(D / DT)), 1)
        # box sums centred at each grid point
        a = np.arange(len(fg)) - n // 2; b = a + n
        ok = (a >= 0) & (b <= len(fg))
        a, b = np.clip(a, 0, len(fg)), np.clip(b, 0, len(fg))
        S = cs[b] - cs[a]; N = cn[b] - cn[a]
        # red-noise factor per sector at this timescale
        beta = np.ones(len(fg))
        for s in np.unique(sg[sg >= 0]):
            mm = (sg == s) & ok & (N >= 0.8 * n)
            if mm.sum() > 20:
                dd = S[mm] / N[mm]
                beta[sg == s] = max(1., robust_std(dd) / (np.nanmedian(sig[mm]) / np.sqrt(n)))
        with np.errstate(invalid='ignore', divide='ignore'):
            depth = S / N
            snr = depth / (sig * beta / np.sqrt(N))
        snr[~ok | (N < 0.75 * n) | ~np.isfinite(snr)] = 0
        # coverage on both sides (not at gap edges)
        lo = np.clip(a - n, 0, len(fg)); hi = np.clip(b + n, 0, len(fg))
        side = np.minimum(cn[a] - cn[lo], cn[hi] - cn[b])
        snr[side < 0.5 * n] = 0
        for j in np.where(snr > 7)[0]:
            events.append((snr[j], tg[j], D, depth[j], beta[j], sig[j]))
    if not events: return []
    events.sort(reverse=True)
    out = []
    for e in events:
        if all(abs(e[1] - o['tc']) > 1.0 for o in out):
            out.append(dict(tc=float(e[1]), snr=float(e[0]), dur=float(e[2] * 24), depth=float(e[3] * 1e6), beta=float(e[4]), sig=float(e[5] * 1e6)))
        if len(out) >= 8: break
    return out

def bls_search(t, f, e):
    tb = np.floor((t - t[0]) / (20 / 1440.)).astype(int)
    u, inv, n = np.unique(tb, return_inverse=True, return_counts=True)
    T = np.bincount(inv, t) / n; F = np.bincount(inv, f) / n
    sd = robust_std(F); ok = np.abs(F - 1) < 6 * sd
    T, F = T[ok], F[ok]
    base = T.max() - T.min()
    pmax = min(base / 2, 40.)
    model = BoxLeastSquares(T, F, dy=np.full(len(F), sd))
    durs = np.array([1, 1.5, 2.5, 4, 6]) / 24.
    fmin, fmax = 1 / pmax, 1 / 0.5
    N = int(min(400000, 2 * base / (1.0 / 24) * np.log(fmax / fmin)))
    freq = np.geomspace(fmin, fmax, N)
    r = model.power(1 / freq, durs, objective='likelihood')
    snr = np.asarray(r.depth_snr)
    # normalise: running median/MAD of SNR vs log period (removes the rise toward long periods)
    w = 2001
    from scipy.ndimage import median_filter
    med = median_filter(snr, w, mode='nearest'); mad = median_filter(np.abs(snr - med), w, mode='nearest') * 1.4826
    sde = (snr - med) / mad
    out = []
    pw = sde.copy()
    for _ in range(3):
        j = int(np.nanargmax(pw))
        P = float(r.period[j]); t0 = float(r.transit_time[j]); D = float(r.duration[j])
        st = model.compute_stats(P, D, t0)
        out.append(dict(P=P, t0=t0, dur=D * 24, depth=float(r.depth[j] * 1e6), snr=float(snr[j]), sde=float(sde[j]),
                        n_tr=int(np.sum(np.asarray(st['per_transit_count']) > 0)),
                        odd=float(st['depth_odd'][0] * 1e6), odd_e=float(st['depth_odd'][1] * 1e6),
                        even=float(st['depth_even'][0] * 1e6), even_e=float(st['depth_even'][1] * 1e6)))
        for k in [1/4, 1/3, 0.5, 2/3, 1, 1.5, 2, 3, 4]:
            pw[np.abs(r.period / (P * k) - 1) < 0.003] = np.nan
    return out

def run(tic):
    d = np.load(f'/tmp/hunt/lc/{tic}.npz')
    if 'empty' in d: return None
    t, f, e, sec = d['t'], d['f'].astype(float), d['e'].astype(float), d['sec']
    if os.environ.get('FLIP'): f = 2 - f
    km, names = known_mask(tic, t)
    # clip upward outliers (flares) and extreme points
    sd = robust_std(f)
    ok = ~km & np.isfinite(f) & (f < 1 + 4 * sd)
    t, f, e, sec = t[ok], f[ok], e[ok], sec[ok]
    rec = dict(tic=int(tic), npts=int(len(t)), nsec=int(len(np.unique(sec))), known=names, noise_ppm=float(sd * 1e6))
    rec['singles'] = single_search(t, f, sec, tic)
    if os.environ.get('BLS'): rec['bls'] = bls_search(t, f, e)
    return rec

if __name__ == '__main__':
    os.makedirs('/tmp/hunt/out', exist_ok=True)
    fo = open(os.environ.get('OUTD', '/tmp/hunt/out') + f'/ev_{os.getpid()}.jsonl', 'a')
    for tic in sys.argv[1:]:
        try:
            r = run(tic)
            if r: fo.write(json.dumps(r) + '\n'); fo.flush()
        except Exception as ex:
            print('fail', tic, repr(ex), flush=True)
