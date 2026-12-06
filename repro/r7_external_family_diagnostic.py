"""R7: full-information diagnostic on frozen external profiles, not a sparse predictor.
Run in a disposable copy after external_profiles.py; do not overwrite frozen evidence.
Uses the same scale, bounds, Jacobian and three-start TRF budget as the scalar benchmark.
"""
from pathlib import Path
import hashlib, io, zipfile
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit
ROOT=Path(__file__).resolve().parent
D=np.arange(1,16,dtype=float)/100
MASK=np.array([2,6,10,14]); H=np.setdiff1d(np.arange(15),MASK)

def solve(y,ids):
    d=D[ids]; obs=y[ids]
    def f(p,x):
        a,k,b=p; return x*a*expit(np.clip(k*(x-b),-20,20))
    def jac(p):
        a,k,b=p; u=k*(d-b); s=expit(np.clip(u,-20,20)); g=s*(1-s)*(np.abs(u)<20)
        return np.column_stack([d*s,d*a*g*(d-b),-d*a*k*g])/1000
    a0=max(201.,float(np.max(obs/np.maximum(d,.01)))*1.4)
    fits=[least_squares(lambda p:(f(p,d)-obs)/1000,[a0,k,b],jac=jac,bounds=([100,5,0],[np.inf,np.inf,.1]),loss='linear',f_scale=.05,x_scale=[10000,40,.05],ftol=1e-7,xtol=1e-7,gtol=1e-7,max_nfev=100) for k,b in [(12,.02),(45,.06),(110,.09)]]
    win=min(fits,key=lambda a:a.cost)
    return f(win.x,D),win.x,win.success,sum(a.nfev for a in fits)

def main():
    src=ROOT/'fem_fabric_dataset.csv'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='73f5f628b3a29b74f1c36be75d1f1857e313017f7aae7a39d11fd0fb692c9ee5'
    with zipfile.ZipFile(ROOT/'benchmark_verified.zip') as z:
        name=next(n for n in z.namelist() if n.replace('\\','/').endswith('/splits.npz'))
        train=np.load(io.BytesIO(z.read(name)))['train']
    assert np.array_equal(train,np.random.default_rng(20261127).permutation(2000)[:1500])
    anchor=np.median(pd.read_csv(src).values[train,-1]); print('Training terminal-force anchor',anchor)
    assert hashlib.sha256((ROOT/'aligned_fiber.xlsx').read_bytes()).hexdigest()=='408bf3d5c50a3062c9371c0a238deba65d13fc260a42bb67c824d33bb817cc28'
    ext=np.load(ROOT/'results/external_profiles.npz',allow_pickle=False)
    scores=pd.read_csv(ROOT/'results/external.csv')
    rows=[]
    for j,(name,clean) in enumerate(zip(ext['id'],ext['original'])):
        scale=anchor/clean[-1]; y=clean*scale
        sparse,_,_,_=solve(y,MASK)
        # Guard against an unintended change to the original four-observation protocol.
        assert np.allclose(sparse/scale,ext['trf'][j],rtol=1e-5,atol=1e-5),name
        pred,p,ok,nev=solve(y,np.arange(15)); pred/=scale
        peak=max(1e-9,np.max(np.abs(clean)))
        err=lambda ids:100*np.sqrt(np.mean((pred[ids]-clean[ids])**2))/peak
        r=scores[scores.profile==name].groupby('model').hidden_pct.mean()
        rows.append(dict(profile=name,full_fit_nrmse=err(np.arange(15)),full_fit_hidden_nrmse=err(H),smartneuma_hidden_nrmse=r['hard'],trf_hidden_nrmse=r['trf'],pchip_hidden_nrmse=r['pchip'],A=p[0],k=p[1],b=p[2],success=bool(ok),total_nfev=nev))
    df=pd.DataFrame(rows); out=ROOT/'r7_external_family_results.csv';df.to_csv(out,index=False)
    print(df.to_string(index=False));print(df.select_dtypes('number').mean().to_string());print('R7 DIAGNOSTIC COMPLETE:',len(df),'profiles;',df.success.sum(),'selected fits successful')
if __name__=='__main__':main()
