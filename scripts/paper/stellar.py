# Stellar parameters: L from Gaia G + parallax + BC_G (Andrae+2018), R from Stefan-Boltzmann, M from Torres+2010. Monte Carlo.
import numpy as np, json
rng=np.random.default_rng(0); N=200000
S={
 317597583: dict(G=9.48766, plx=15.14980, eplx=0.01114, teff=5472, eteff=110, feh=-0.058, efeh=0.08, logg0=4.64, ebv=0.0, src='TRES/SPC (two spectra, ExoFOP)'),
 167303382: dict(G=8.042465, plx=35.63648, eplx=0.01815, teff=5264, eteff=105, feh=-0.435, efeh=0.08, logg0=4.56, ebv=0.0, src='CHIRON (two spectra, ExoFOP)'),
 260608820: dict(G=10.424524, plx=8.18020, eplx=0.01166, teff=5653, eteff=113, feh=-0.06, efeh=0.15, logg0=4.49, ebv=0.027, src='TIC v8.2 (photometric)'),
}
a=[6.000e-02,6.731e-05,-6.647e-08,2.859e-11,-7.197e-15]
out={}
for tic,s in S.items():
    teff=rng.normal(s['teff'],s['eteff'],N); plx=rng.normal(s['plx'],s['eplx'],N); feh=rng.normal(s['feh'],s['efeh'],N)
    G=s['G']+rng.normal(0,0.01,N); AG=2.7*s['ebv']*(1+rng.normal(0,0.3,N))
    MG=G-AG+5*np.log10(plx/1000)+5
    x=teff-5772; BC=sum(c*x**i for i,c in enumerate(a))+rng.normal(0,0.02,N)
    L=10**(-0.4*(MG+BC-4.74))
    R=np.sqrt(L)*(5772/teff)**2
    logg=np.full(N,s['logg0'])
    for _ in range(20):
        X=np.log10(teff)-4.1
        logM=1.5689+1.3787*X+0.4243*X**2+1.139*X**3-0.1425*logg**2+0.01969*logg**3+0.1010*feh
        M=10**(logM+rng.normal(0,0.027,N)*0) 
        logg=4.438+np.log10(M)-2*np.log10(R)
    M=10**(logM+rng.normal(0,0.027,N))
    logg=4.438+np.log10(M)-2*np.log10(R)
    rho=1.41*M/R**3
    q=lambda v:[float(np.median(v)),float(np.std(v))]
    out[tic]=dict(teff=q(teff),feh=[s['feh'],s['efeh']],dist_pc=q(1000/plx),MG=q(MG),L=q(L),R=q(R),M=q(M),logg=q(logg),rho=q(rho),teff_src=s['src'],ebv=s['ebv'])
    print(tic,{k:(v if isinstance(v,str) else [round(z,4) for z in v] if isinstance(v,list) else v) for k,v in out[tic].items()})
json.dump(out,open('/tmp/hunt/paper/stellar.json','w'),indent=1)
