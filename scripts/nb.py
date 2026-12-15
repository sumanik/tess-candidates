from astroquery.mast import Catalogs
import sys, numpy as np
for tic in sys.argv[1:]:
    for a in range(4):
        try:
            r = Catalogs.query_object(f'TIC {tic}', radius=0.02, catalog='TIC'); break
        except Exception as e: r = None
    if r is None: print(tic, 'fail'); continue
    r.sort('dstArcSec')
    r2 = r['ID', 'Tmag', 'dstArcSec', 'plx', 'pmRA', 'pmDEC', 'Teff'][:4]; r2.pprint(max_width=200); continue; print(r['ID', 'Tmag', 'Teff', 'rad', 'dstArcSec', 'plx', 'pmRA', 'pmDEC', 'GAIA', 'disposition', 'gaiabp', 'gaiarp'][:6])
