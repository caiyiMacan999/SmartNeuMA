"""R6-4 supplementary diagnostic; no training and no change to prior results.
Run in repro_verified with benchmark.py, benchmark_verified.zip and diagnostics_verified.zip.
Only the original numerical functions are extracted from the hash-verified local source,
so importing the training module (and its PyTorch initialization) is unnecessary.
"""
import ast, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'r6_mismatch_noise_results'
EXPECTED={'benchmark.py':'1c6fb67d1a27d131e2dc0c696c06d1e792be7072e956becaf460077e5a8bcc00','benchmark_verified.zip':'2a8d795d8cbfe2a8e267224d7097f5d933b6e7761e2c67ae3245d76a8508f743'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,value in EXPECTED.items():
    assert sha(ROOT/name)==value, f'Input hash mismatch: {name}'
D=np.arange(1,16,dtype=float)/100
source=ast.parse((ROOT/'benchmark.py').read_text(encoding='utf-8'))
funcs=ast.Module(body=[f for f in source.body if isinstance(f,ast.FunctionDef) and f.name in ('formula','jac','direct')],type_ignores=[])
assert len(funcs.body)==3
exec(compile(funcs,'<verified benchmark.py>','exec'))
with zipfile.ZipFile(ROOT/'benchmark_verified.zip') as z:
    def load(suffix):
        names=[n for n in z.namelist() if n.replace('\\','/').endswith(suffix)]
        assert len(names)==1
        return np.load(io.BytesIO(z.read(names[0])))
    a=load('example_gauss40_hard.npz'); F=a['clean']; mask=a['mask']; obs40=a['obs']; obs10=load('example_gauss10_hard.npz')['obs']
assert F.shape==(200,15) and np.array_equal(mask,[2,6,10,14])
P=F.max(1)
assert np.all(P>0)
fit=np.array([direct(row,np.arange(15))[0] for row in F]); rms=lambda v:100*np.sqrt(np.mean(v*v,axis=1))/P
full=rms(fit-F); mismatch=fit[:,mask]-F[:,mask]; mis=rms(mismatch)
with zipfile.ZipFile(ROOT/'diagnostics_verified.zip') as z:
    old=pd.read_csv(io.BytesIO(z.read('family_fits.csv'))); old=old[old.family=='lattice'].sort_values('id')
    oldnoise=pd.read_csv(io.BytesIO(z.read('input_noise.csv')))
assert np.allclose(full,old.rmse_pct,rtol=1e-5,atol=1e-7)
rows=[]
for seed in (13,29,43,67,89):
    draw=np.random.default_rng(10000+seed).standard_normal(F.shape)[:,mask]
    for sigma in (.1,.4):
        e=F[:,mask]*sigma*draw
        if seed==13:
            assert np.allclose(F[:,mask]+e,obs10 if sigma==.1 else obs40,rtol=1e-12,atol=1e-10)
        nr=rms(e); ref=rms(mismatch-e)
        check=oldnoise[(oldnoise.seed==seed)&(oldnoise.sigma==sigma)].sort_values('id')
        assert np.allclose(nr,check.input_rms_pct,rtol=1e-8,atol=1e-8)
        for i in range(len(F)):
            rows.append((seed,sigma,i,full[i],mis[i],nr[i],ref[i]))
df=pd.DataFrame(rows,columns=['seed','sigma','test_index','full_fit_nrmse_pct','observed_mismatch_rms_pct','input_noise_rms_pct','reference_observation_residual_rms_pct'])
OUT.mkdir(exist_ok=True)
df.to_csv(OUT/'scores.csv',index=False)
s=df.groupby('sigma').mean(numeric_only=True).drop(columns=['seed','test_index'])
s.to_csv(OUT/'summary.csv')
(OUT/'config.json').write_text(json.dumps({'inputs':{n:sha(ROOT/n) for n in (*EXPECTED,'diagnostics_verified.zip')},'n':200,'seeds':[13,29,43,67,89],'scope':'Full-information reference, not sparse prediction error; no additive RMS decomposition'},indent=2))
print(s.to_string());print('R6 DIAGNOSTIC COMPLETE: 200 full fits; 2000 paired records')
