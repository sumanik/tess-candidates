import sys, numpy as np
sys.path.insert(0,'/tmp/hunt/code')
from ptests import CAND, load, box_epochs, comb, in_window, seasons
tic=int(sys.argv[1]); c=CAND[tic]; P,t0,T14=c['P'],c['t0'],c['T14']
if len(sys.argv)>2: P,t0,T14=float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4])/24
L,meta=load(tic,c,masked=False)
t,f,sec,c1,c2=L['t'],L['f'],L['sec'],L['c1'],L['c2']
for nm,y in [('col',c1),('row',c2)]:
    ep=box_epochs(t,f,P,t0,T14,y=y); fe=box_epochs(t,f,P,t0,T14)
    es=np.array([sec[np.argmin(abs(t-x))] for x in ep[:,3]])
    print(nm,'all',round(1e3*comb(ep)[0],3),'+-',round(1e3*comb(ep)[1],3),'mpix; flux depth',round(1e6*comb(fe)[0]))
    for g in seasons(sorted(set(es))):
        m=np.isin(es,g); d,e=comb(ep[m]); print('   ',g[0],'-',g[-1],m.sum(),round(1e3*d,3),'+-',round(1e3*e,3))
