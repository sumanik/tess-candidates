# download SPOC 2-min LC and TPF for the paper targets
import json, os, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
d=json.load(open('/tmp/hunt/index.json'))
jobs=[]
for t in (sys.argv[1:] or ['317597583','260608820']):
    os.makedirs(f'/tmp/hunt/paper/raw/{t}',exist_ok=True)
    for s,u in d[t].items():
        for kind in ['lc','tp']:
            fn=u.split('product/')[1].replace('_lc.fits',f'_{kind}.fits'); tid=fn.split('-')[2]; sec=fn.split('-')[1]
            uu=f'https://archive.stsci.edu/missions/tess/tid/{sec}/{tid[0:4]}/{tid[4:8]}/{tid[8:12]}/{tid[12:16]}/{fn}'
            out=f'/tmp/hunt/paper/raw/{t}/s{int(s):03d}_{kind}.fits'
            if not os.path.exists(out): jobs.append((uu,out))
def get(j):
    uu,out=j
    for i in range(4):
        r=subprocess.run(['curl','-sf','--max-time','600','-o',out+'.tmp',uu])
        if r.returncode==0: os.rename(out+'.tmp',out); return 0
    print('FAIL',uu,flush=True); return 1
with ThreadPoolExecutor(6) as ex: print(sum(ex.map(get,jobs)),'failures of',len(jobs))
