import lightkurve as lk, numpy as np, warnings; warnings.filterwarnings('ignore')
from astroquery.mast import Catalogs
from astropy.coordinates import SkyCoord
tpf = lk.read(sorted(__import__('glob').glob('/tmp/hunt/dl/tpf/**/*s0022*367853801*tp.fits', recursive=True))[0])
for a in range(4):
    try: nb = Catalogs.query_object('TIC 367853801', radius=200 / 3600, catalog='TIC'); break
    except Exception as e: nb = None
nb = nb[nb['Tmag'] < 14]
for r in nb:
    p = tpf.wcs.world_to_pixel(SkyCoord(r['ra'], r['dec'], unit='deg'))
    print(r['ID'], round(float(r['Tmag']), 2), round(float(r['dstArcSec']), 1), 'px', round(float(p[0]), 2), round(float(p[1]), 2), r['Teff'], r['rad'])
