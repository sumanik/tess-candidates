import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
C=[('317597583','TOI-1630 inner (4.574 d)',4.5738229),('260608820','TIC 260608820 (4.376 d)',4.3755809)]
fig,ax=plt.subplots(2,3,figsize=(12,6.4))
for i,(tic,lab,P) in enumerate(C):
    R=json.load(open(f'/tmp/hunt/paper/tests_{tic}.json')); Z=np.load(f'/tmp/hunt/paper/lc_{tic}.npz')
    b=R['beta_full_phase']
    a=ax[i,0]; ph=(Z['shifts']/P)%1
    a.plot(ph, Z['snrs']/b,'.',ms=3,color='0.4'); a.axhline(R['snr_fp'],color='r',ls='--',lw=0.8); a.axhline(0,color='k',lw=.5)
    a.plot([0],[R['snr_fp']],'o',color='r'); a.set_xlim(-0.02,1.02)
    a.set_ylabel('box depth S/N (full-phase β)'); a.set_xlabel('orbital phase of the box'); a.set_title(lab+': phase scan',fontsize=9)
    a=ax[i,1]; rd=Z['rd']*1e6
    a.hist(rd,bins=50,color='C0',alpha=.7,label='3,000 random phases'); a.axvline(R['box_depth_ppm'],color='r',label='candidate ephemeris')
    a.set_xlabel('box depth (ppm)'); a.set_ylabel('number'); a.legend(fontsize=7); a.set_title(f"{R['random_phase_sigma']:.1f}σ; {R['random_phase_deeper']} of 3,000 deeper",fontsize=9)
    a=ax[i,2]; F=json.load(open(f'/tmp/hunt/conf/fap2_{tic}_v2.json' if tic!='167303382' else '/tmp/hunt/conf/fap2_167303382_watch.json'))
    sc=np.array([s[3] for s in F['scr']]); scP=np.array([s[2] for s in F['scr']])
    bins=np.linspace(min(sc.min(),scP.min())-0.5,max(sc.max(),F['real'][2])+0.5,25)
    a.hist(sc,bins=bins,color='0.6',label='scrambled: max S/N in P/1.6–1.6P'); a.hist(scP,bins=bins,color='C0',alpha=.6,label='scrambled: S/N at P')
    a.axvline(F['real'][2],color='r',label='real data at P'); a.legend(fontsize=7); a.set_xlabel('BLS depth S/N'); a.set_title('per-sector scramble test (20 copies)',fontsize=9)
plt.tight_layout(); plt.savefig('/tmp/hunt/paper/fig_methods.pdf'); plt.savefig('/tmp/hunt/paper/fig_methods.png',dpi=100)
