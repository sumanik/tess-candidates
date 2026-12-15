import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/hunt/code')
import ptests
from ptests import box_epochs, comb, chi2p
from search import known_mask
ptests.CAD = 10/1440
o=pd.read_csv('data/bls_cands.csv')
g=o[(o.pt_chi2r<3)&((o.oe_sig<4)|o.oe_sig.isna())&(o.dchi_box>2*o.dchi_sin)&(o.h1_snr>2)&(o.h2_snr>2)&(o.n_tr>=3)].copy()
res=[]
for _,r in g.iterrows():
    tic=str(int(r.tic)); d=np.load(f'lc/{tic}.npz'); t,f,sec=d['t'],d['f'].astype(float),d['sec']
    km,_=known_mask(tic,t); t,f,sec=t[~km],f[~km],sec[~km]
    P,t0,T14=r.P,r.t0,r.dur/24
    ep=box_epochs(t,f,P,t0,T14); dd,ee=comb(ep)
    sh=np.arange(2*T14,P-2*T14,T14/4); sn=np.array([ (lambda x: x[0]/x[1])(comb(box_epochs(t,f,P,t0+s,T14))) for s in sh]); sn=sn[np.isfinite(sn)]
    beta=np.std(sn); rng=np.random.default_rng(1); rp=rng.uniform(1.5*T14,P-1.5*T14,1000)
    rd=np.array([comb(box_epochs(t,f,P,t0+x,T14))[0] for x in rp]); rd=rd[np.isfinite(rd)]
    od=comb(ep[ep[:,0]%2==1]); ev=comb(ep[ep[:,0]%2==0])
    res.append(dict(tic=tic,known=r.known,P=round(P,4),dur_h=r.dur,n_tr=len(ep),depth_ppm=round(1e6*dd),snr_fp=round(dd/ee/beta,2),beta=round(beta,2),
        rand_sigma=round((dd-rd.mean())/rd.std(),2),rand_deeper=int((rd>=dd).sum()),maxelse=round(sn.max()/beta,2),
        pt_p=round(chi2p(ep,beta)[2],3),oe=round(abs(od[0]-ev[0])/np.hypot(od[1],ev[1])/beta,2)))
    print(res[-1],flush=True)
pd.DataFrame(res).to_csv('/tmp/hunt/more/watchlist_screen.csv',index=False)
