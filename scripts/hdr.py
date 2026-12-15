import json, re, requests, pandas as pd, sys
from concurrent.futures import ThreadPoolExecutor
idx = json.load(open('/tmp/hunt/index.json'))
MIN = int(sys.argv[1])
def arch(url):
    fn = url.split('/')[-1]
    m = re.search(r'-s(\d{4})-(\d{16})-', fn); s, tic = m.group(1), m.group(2)
    return f'https://archive.stsci.edu/missions/tess/tid/s{s}/{tic[:4]}/{tic[4:8]}/{tic[8:12]}/{tic[12:]}/{fn}'
S = requests.Session()
keys = ['TESSMAG', 'TEFF', 'LOGG', 'RADIUS', 'RA_OBJ', 'DEC_OBJ', 'MH']
def get(item):
    tic, secs = item
    url = arch(secs[max(secs, key=int)])
    for _ in range(3):
        try:
            r = S.get(url, headers={'Range': 'bytes=0-5759'}, timeout=60)
            h = r.content.decode('ascii', 'ignore')
            d = {'tic': int(tic), 'nsec': len(secs)}
            for i in range(0, len(h), 80):
                card = h[i:i+80]; k = card[:8].strip()
                if k in keys:
                    v = card[10:].split('/')[0].strip()
                    try: d[k] = float(v)
                    except: d[k] = None
            return d
        except Exception as e:
            err = e
    return {'tic': int(tic), 'nsec': len(secs)}
items = [(k, v) for k, v in idx.items() if len(v) >= MIN]
with ThreadPoolExecutor(32) as ex:
    rows = list(ex.map(get, items))
pd.DataFrame(rows).to_csv('/tmp/hunt/data/hdr.csv', index=False)
print(len(rows))
