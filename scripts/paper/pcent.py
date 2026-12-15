import sys, json, numpy as np
sys.path.insert(0,'/tmp/hunt/code')
from ptests import CAND, load, box_epochs, comb, in_window
tic=int(sys.argv[1]); c=CAND[tic]; P,t0,T14=c['P'],c['t0'],c['T14']
L,meta=load(tic,c,masked=True)
t,f,sec=L['t'],L['f'],L['sec']
km=np.ones_like(t,bool)
for s in c['known']: km&=~in_window(t,s['P'],s['t0'],s['T14']+0.5*T14)
t,f,sec,c1,c2=t[km],f[km],sec[km],L['c1'][km],L['c2'][km]
rng=np.random.default_rng(2); rp=rng.uniform(1.5*T14,P-1.5*T14,1000)
out={}
for nm,y in [('col',c1),('row',c2)]:
    d0=comb(box_epochs(t,f,P,t0,T14,y=y))[0]
    rd=np.array([comb(box_epochs(t,f,P,t0+x,T14,y=y))[0] for x in rp])
    out[nm]=dict(shift_mpix=1e3*d0, random_sigma=float((d0-rd.mean())/rd.std()), frac_larger=float(np.mean(np.abs(rd-rd.mean())>=abs(d0-rd.mean()))))
    # per season
    ep=box_epochs(t,f,P,t0,T14,y=y)
    print(nm,out[nm])
# flux per-transit outliers
ep=box_epochs(t,f,P,t0,T14); d,e=comb(ep)
z=(ep[:,1]-d)/ep[:,2]; o=np.argsort(-np.abs(z))[:8]
for i in o: print('epoch',int(ep[i,0]),'t',round(ep[i,3],3),'sec',int(sec[np.argmin(abs(t-ep[i,3]))]),'depth',round(1e6*ep[i,1]),'z',round(z[i],2))
# robust: drop |z|>4 and recompute
m=np.abs(z)<4; print('dropping',(~m).sum(),'depth',1e6*comb(ep[m])[0],1e6*comb(ep[m])[1])
json.dump(out,open(f'/tmp/hunt/paper/cent_{tic}.json','w'),indent=1)
