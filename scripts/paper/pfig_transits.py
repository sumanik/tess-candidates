import json, sys, numpy as np, batman, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/tmp/hunt/code')
from ptests import seasons
C=[('317597583','TOI-1630 inner candidate'),('260608820','TIC 260608820 candidate')]
fig=plt.figure(figsize=(12,8.4)); gs=fig.add_gridspec(5,2,height_ratios=[3,1,1.0,3,1],hspace=0.05,wspace=0.22)
for i,(tic,lab) in enumerate(C):
    F=json.load(open(f'/tmp/hunt/paper/fit_{tic}_adopted.json')); p=F['planets']['candidate']
    Z=np.load(f'/tmp/hunt/paper/lc_{tic}.npz'); t,f,sec=Z['t'],Z['f'],Z['sec']
    P=p['P'][0]; T0=p['T0_BTJD'][0]
    ph=((t-T0+P/2)%P-P/2)*24; m=np.abs(ph)<8; ph,ff,ss=ph[m],f[m],sec[m]
    bp=batman.TransitParams(); bp.t0=0; bp.per=P; bp.rp=p['k'][0]; bp.a=p['aR'][0]; bp.inc=p['inc_deg'][0]; bp.ecc=0; bp.w=90
    q1,q2=F['q1'][0],F['q2'][0]; bp.u=[2*np.sqrt(q1)*q2,np.sqrt(q1)*(1-2*q2)]; bp.limb_dark='quadratic'
    tm=np.linspace(-8,8,800); mod=batman.TransitModel(bp,tm/24).light_curve(bp)
    # left: per season, 30-min bins, offset
    r0=3*i
    a=fig.add_subplot(gs[r0:r0+2,0])
    seas=seasons(sorted(set(ss.astype(int))))
    for k,g in enumerate(seas):
        mm=np.isin(ss,g); e=np.arange(-8,8.01,0.5); c=0.5*(e[1:]+e[:-1])
        y=np.array([np.mean(ff[mm][(ph[mm]>=e[j])&(ph[mm]<e[j+1])])-1 for j in range(len(c))])*1e6
        OFF={'167303382':250}.get(tic,400); off=-k*OFF
        a.plot(c,y+off,'o',ms=3.5,color='k'); a.plot(tm,(mod-1)*1e6+off,'r',lw=1)
        a.text(7.8,off+90,f'S{g[0]}–{g[-1]}' if len(g)>1 else f'S{g[0]}',ha='right',fontsize=8)
    a.set_ylabel('flux − 1 (ppm) + offset'); a.set_ylim(-len(seas)*{'167303382':250}.get(tic,400)+150,300); a.set_title(lab+': each season, 30-min bins',fontsize=9)
    a.set_xlabel('hours from mid-transit')
    # right: all
    a=fig.add_subplot(gs[r0,1]); r=fig.add_subplot(gs[r0+1,1],sharex=a)
    a.plot(ph,(ff-1)*1e6,',',color='0.8',rasterized=True)
    e=np.arange(-8,8.01,0.25); c=0.5*(e[1:]+e[:-1])
    y=np.array([np.mean(ff[(ph>=e[j])&(ph<e[j+1])])-1 for j in range(len(c))])*1e6
    yerr=np.array([np.std(ff[(ph>=e[j])&(ph<e[j+1])])/np.sqrt(((ph>=e[j])&(ph<e[j+1])).sum()) for j in range(len(c))])*1e6
    a.errorbar(c,y,yerr,fmt='o',ms=3,color='k'); a.plot(tm,(mod-1)*1e6,'r',lw=1.5)
    a.set_ylim(-450 if tic!='167303382' else -250,300 if tic!='167303382' else 180); a.set_ylabel('flux − 1 (ppm)'); plt.setp(a.get_xticklabels(),visible=False)
    a.set_title(f"all {len(Z['ep'])} transits: 2-min (grey), 15-min bins (black), model (red)",fontsize=9)
    mi=np.interp(c,tm,(mod-1)*1e6); r.errorbar(c,y-mi,yerr,fmt='o',ms=3,color='k'); r.axhline(0,color='r'); r.set_ylim(-120,120) if tic!='167303382' else r.set_ylim(-80,80)
    r.set_ylabel('res.'); r.set_xlabel('hours from mid-transit')
plt.savefig('/tmp/hunt/paper/fig_transits.pdf',bbox_inches='tight'); plt.savefig('/tmp/hunt/paper/fig_transits.png',dpi=100,bbox_inches='tight')
