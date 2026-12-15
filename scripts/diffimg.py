"""Difference image (out - in transit) for a transit event in a TPF/cutout. Reports the flux-weighted
position of the deficit relative to the target's out-of-transit centroid, in pixels and arcsec,
and the positions of known neighbours."""
import sys, numpy as np, lightkurve as lk, warnings, json; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tic, sec, tc, dur = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]) / 24
kind = sys.argv[5] if len(sys.argv) > 5 else 'tpf'
if kind == 'tpf':
    sr = lk.search_targetpixelfile(f'TIC {tic}', sector=sec, author='SPOC', exptime=120)
    tpf = sr[0].download(download_dir='/tmp/hunt/dl/tpf', quality_bitmask='default')
else:
    sr = lk.search_tesscut(f'TIC {tic}', sector=sec); tpf = sr[0].download(cutout_size=11, download_dir='/tmp/hunt/dl/tpf', quality_bitmask='hard')
t = tpf.time.value; im = np.asarray(tpf.flux.value, float)
if kind != 'tpf':  # FFI cutouts: subtract a per-frame background (median of the faintest half of pixels)
    flat = im.reshape(len(t), -1); bk = np.nanpercentile(flat, 30, axis=1); im = im - bk[:, None, None]
good = np.all(np.isfinite(im.reshape(len(t), -1)), axis=1) & np.isfinite(t); t, im = t[good], im[good]
inn = np.abs(t - tc) < 0.35 * dur
oot = (np.abs(t - tc) > 0.75 * dur) & (np.abs(t - tc) < 0.75 * dur + max(dur, 0.4))
# remove slow trend per pixel with a linear fit to out-of-transit
X = np.c_[np.ones(oot.sum()), t[oot] - tc]
coef = np.linalg.lstsq(X, im[oot].reshape(oot.sum(), -1), rcond=None)[0]
pred_in = (np.c_[np.ones(inn.sum()), t[inn] - tc] @ coef).reshape(inn.sum(), *im.shape[1:])
diff = (pred_in - im[inn]).mean(0)                      # positive = flux deficit in transit
resid_oot = im[oot] - (X @ coef).reshape(oot.sum(), *im.shape[1:])
err = resid_oot.std(0) / np.sqrt(inn.sum())
ref = np.median(im[oot], 0)
ny, nx = ref.shape; yy, xx = np.mgrid[:ny, :nx]
def cen(img, w=None):
    img = np.clip(img, 0, None) if w is None else img
    return (img * xx).sum() / img.sum(), (img * yy).sum() / img.sum()
# restrict to 5x5 around brightest pixel of ref
j = np.unravel_index(np.argmax(ref), ref.shape); sl = (slice(max(j[0] - 2, 0), j[0] + 3), slice(max(j[1] - 2, 0), j[1] + 3))
def cen_sl(img):
    a = np.clip(img[sl], 0, None); return (a * xx[sl]).sum() / a.sum(), (a * yy[sl]).sum() / a.sum()
cr = cen_sl(ref); cd = cen_sl(diff)
# bootstrap the diff centroid using oot noise
rng = np.random.default_rng(1); bs = []
for _ in range(300):
    bs.append(cen_sl(diff + rng.normal(0, 1, diff.shape) * err))
bs = np.array(bs); e = bs.std(0)
off = np.hypot(cd[0] - cr[0], cd[1] - cr[1])
# expected target pixel from WCS
try:
    from astropy.coordinates import SkyCoord
    px = tpf.wcs.world_to_pixel(SkyCoord(tpf.ra, tpf.dec, unit='deg'))
except Exception: px = (np.nan, np.nan)
depth = diff[sl].sum() / ref[sl].sum()
res = dict(tic=tic, sec=sec, n_in=int(inn.sum()), n_oot=int(oot.sum()), depth_ppm=float(depth * 1e6), ref_cen=[float(x) for x in cr], diff_cen=[float(x) for x in cd],
           diff_cen_err=[float(x) for x in e], offset_px=float(off), offset_arcsec=float(off * 21), offset_sigma=float(off / np.hypot(*e)), wcs_target_px=[float(px[0]), float(px[1])])
from astroquery.mast import Catalogs
from astropy.coordinates import SkyCoord
for a_ in range(4):
    try:
        nb = Catalogs.query_object(f'TIC {tic}', radius=60 / 3600, catalog='TIC'); break
    except Exception: nb = None
res['neighbours'] = []
if nb is not None:
    for r in nb:
        if r['Tmag'] < 18:
            p = tpf.wcs.world_to_pixel(SkyCoord(r['ra'], r['dec'], unit='deg'))
            res['neighbours'].append(dict(tic=int(r['ID']), tmag=float(r['Tmag']), sep=float(r['dstArcSec']), px=float(p[0]), py=float(p[1]),
                                          dist_to_diff_px=float(np.hypot(p[0] - cd[0], p[1] - cd[1]))))
print(json.dumps(res))
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, img, tt in zip(ax, [ref, diff, diff / err], ['out of transit', 'difference (deficit)', 'difference SNR']):
    a.imshow(img, origin='lower'); a.plot(*cr, 'w+', ms=12); a.plot(cd[0], cd[1], 'rx', ms=10); a.plot(px[0], px[1], 'co', mfc='none', ms=12); a.set_title(tt, fontsize=9)
plt.suptitle(f'TIC {tic} S{sec} tc={tc}  offset={off*21:.1f}" ({off/np.hypot(*e):.1f} sigma)')
plt.savefig(f'/tmp/hunt/plots/diff_{tic}_s{sec}.png', dpi=70)
json.dump(res, open(f'/tmp/hunt/conf/diff_{tic}_s{sec}.json', 'w'))
