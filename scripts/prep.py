"""Download all 2-min SPOC PDCSAP light curves for a star, keep good-quality points,
detrend each sector (wotan biweight, 1.0 d window), bin to 10 min, save compact npz."""
import sys, os, json, re, io, numpy as np, requests, warnings
warnings.filterwarnings('ignore')
from astropy.io import fits
from wotan import flatten
IDX = json.load(open('/tmp/hunt/index.json'))
OUT = '/tmp/hunt/lc'
S = requests.Session()
def arch(url):
    fn = url.split('/')[-1]
    m = re.search(r'-s(\d{4})-(\d{16})-', fn); s, tic = m.group(1), m.group(2)
    return f'https://archive.stsci.edu/missions/tess/tid/s{s}/{tic[:4]}/{tic[4:8]}/{tic[8:12]}/{tic[12:]}/{fn}'
def binlc(t, cols, dt=10 / 1440):
    k = np.floor((t - t[0]) / dt).astype(int)
    u, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    out = [np.bincount(inv, c) / n for c in [t] + cols]
    return out, n
def one(tic):
    fn = f'{OUT}/{tic}.npz'
    if os.path.exists(fn): return
    secs = IDX[str(tic)]
    T, F, FR, E, SEC, CX, CY, BK = [], [], [], [], [], [], [], []
    for s in sorted(secs, key=int):
        for _ in range(3):
            try:
                r = S.get(arch(secs[s]), timeout=120); r.raise_for_status(); break
            except Exception: r = None
        if r is None: continue
        try:
            h = fits.open(io.BytesIO(r.content)); d = h[1].data
        except Exception: continue
        t = d['TIME']; f = d['PDCSAP_FLUX']; e = d['PDCSAP_FLUX_ERR']; q = d['QUALITY']
        ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (q == 0)
        if ok.sum() < 500: continue
        t, f, e = t[ok].astype(float), f[ok].astype(float), e[ok].astype(float)
        cx, cy, bk = [np.nan_to_num(d[c][ok].astype(float)) for c in ['MOM_CENTR1', 'MOM_CENTR2', 'SAP_BKG']]
        med = np.nanmedian(f); f /= med; e /= med
        (tb, frb, eb, cxb, cyb, bkb), n = binlc(t, [f, e ** 2, cx, cy, bk])
        fl = flatten(tb, frb, method='biweight', window_length=1.0, edge_cutoff=0., break_tolerance=0.3)
        g = np.isfinite(fl)
        tb, fb, frb, eb, cxb, cyb, bkb, n = tb[g], fl[g], frb[g], eb[g], cxb[g], cyb[g], bkb[g], n[g]
        eb = np.sqrt(eb / n)
        T.append(tb); F.append(fb); FR.append(frb); E.append(eb); SEC.append(np.full(len(tb), int(s), np.int16))
        CX.append(cxb); CY.append(cyb); BK.append(bkb)
    if not T:
        np.savez_compressed(fn, empty=1); return
    c = lambda L, dt=np.float32: np.concatenate(L).astype(dt)
    np.savez_compressed(fn + f'.{os.getpid()}.tmp.npz', t=c(T, np.float64), f=c(F), fr=c(FR), e=c(E), sec=c(SEC, np.int16), cx=c(CX), cy=c(CY), bk=c(BK)); os.replace(fn + f'.{os.getpid()}.tmp.npz', fn)
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for tic in sys.argv[1:]:
        try: one(tic)
        except Exception as ex: print('fail', tic, ex, flush=True)
