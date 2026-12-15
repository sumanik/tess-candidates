import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=pd.read_csv('/tmp/hunt/paper/ps.csv')
fig,a=plt.subplots(figsize=(6,4.4))
a.scatter(d.pl_orbper,d.pl_rade,s=3,color='0.75',label='transiting planets')
m=(d.st_teff>5000)&(d.st_teff<6000)&(d.sy_vmag<11)
a.scatter(d.pl_orbper[m],d.pl_rade[m],s=10,color='C0',label='host 5000–6000 K, V < 11')
fits={}
for tic,lab,c in [('317597583','TOI-1630 inner','C3'),('260608820','TIC 260608820','C1')]:
    F=json.load(open(f'/tmp/hunt/paper/fit_{tic}_adopted.json'))['planets']['candidate']
    a.errorbar(F['P'][0],F['Rp'][0],yerr=[[F['Rp'][1]],[F['Rp'][2]]],fmt='*',ms=14,color=c,mec='k',label=lab)
F=json.load(open('/tmp/hunt/paper/fit_317597583_adopted.json'))['planets']['TOI-1630 b']
a.plot(F['P'][0],F['Rp'][0],'s',color='C3',mec='k',ms=7,label='TOI-1630 b')
a.set_xscale('log'); a.set_yscale('log'); 

a.set_xlim(0.3,400); a.set_ylim(0.25,25)
a.set_xlabel('orbital period (d)'); a.set_ylabel('planet radius (R$_\\oplus$)'); a.legend(fontsize=7,loc='upper left')
plt.tight_layout(); plt.savefig('/tmp/hunt/paper/fig_context.pdf'); plt.savefig('/tmp/hunt/paper/fig_context.png',dpi=110)
