"""E09-A: independent crimped-fiber equilibrium generator; numerical pilot only.
Run beside the frozen benchmark.py and fem_fabric_dataset.csv.
No change to the original SmartNeuMA or existing results.
"""
import hashlib, json, platform, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
EXPECTED = {'benchmark.py':'1c6fb67d1a27d131e2dc0c696c06d1e792be7072e956becaf460077e5a8bcc00',
'fem_fabric_dataset.csv':'73f5f628b3a29b74f1c36be75d1f1857e313017f7aae7a39d11fd0fb692c9ee5'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import scipy
# All geometry in original simulation length units; force is uncalibrated simulation force.
SPAN = 31 * .5 / 32
X0 = SPAN / 2
NF = 64
PILOT_SEED = 93001
DATA_SEED = 93002
SPLIT_SEED = 93003
N_PILOT = 24
D = np.arange(1,16,dtype=float)/100
MASK = np.array([2,6,10,14])

def sample(n, seed):
    """Independent specimen-level parameters and within-bundle variability."""
    rng = np.random.default_rng(seed)
    base_k = np.exp(rng.uniform(np.log(100.),np.log(700.),(n,1)))
    base_theta = rng.uniform(15.,35.,(n,1))
    base_eta = np.exp(rng.uniform(np.log(.04),np.log(.25),(n,1)))
    ka = base_k*rng.uniform(.8,1.2,(n,NF))
    theta0 = np.deg2rad(base_theta+rng.uniform(-5,5,(n,NF)))
    eta = base_eta*rng.uniform(.8,1.2,(n,NF))
    kt = eta*ka*X0**2
    return np.concatenate((base_k,base_theta,base_eta),axis=1),ka,theta0,kt

def state(ka,theta0,kt,d,iterations=60):
    """Energy U=ka*(r-L)^2 + .5*kt*(theta-theta0)^2 per two-arm fiber.
    r=x/cos(theta), x=(SPAN+d)/2, L=X0/cos(theta0).
    Tension branch theta in [acos(min(1,x/L)),theta0].
    Solve dU/dtheta=0 with bracketed bisection (unique on this branch).
    Returns per-fiber force, energy, angle and torque residual.
    """
    x=(SPAN+float(d))/2
    L=X0/np.cos(theta0)
    if d == 0:
        return np.zeros_like(ka),np.zeros_like(ka),theta0.copy(),np.zeros_like(ka)
    lo=np.minimum(theta0,np.arccos(np.minimum(1.,x/L)))
    hi=theta0.copy()
    for _ in range(iterations):
        mid=(lo+hi)/2
        r=x/np.cos(mid)
        g=2*ka*(r-L)*r*np.tan(mid)+kt*(mid-theta0)
        lo=np.where(g<0,mid,lo)
        hi=np.where(g>=0,mid,hi)
    theta=(lo+hi)/2
    r=x/np.cos(theta)
    force=ka*(r-L)/np.cos(theta)
    energy=ka*(r-L)**2+.5*kt*(theta-theta0)**2
    residual=2*ka*(r-L)*r*np.tan(theta)+kt*(theta-theta0)
    return force,energy,theta,residual

def generate(ka,theta0,kt,coords=D,iterations=60):
    fs=[]; es=[]; angles=[]; residuals=[]
    for d in coords:
        f,e,theta,g=state(ka,theta0,kt,d,iterations)
        fs.append(f.sum(1)); es.append(e.sum(1)); angles.append(theta); residuals.append(np.max(np.abs(g),axis=1))
    return np.stack(fs,1),np.stack(es,1),np.stack(angles,1),np.stack(residuals,1)

def main():
    start=time.perf_counter()
    for p,h in EXPECTED.items():
        if not (ROOT/p).is_file() or sha(ROOT/p)!=h: raise ValueError('Frozen input mismatch: '+p)
    import benchmark as b
    if not np.array_equal(D,b.D) or not np.array_equal(MASK,b.LAYOUTS['four']): raise ValueError('Coordinate mismatch')
    out=ROOT/'e09_crimp_pilot_results'; out.mkdir(exist_ok=True)
    base,ka,theta0,kt=sample(N_PILOT,PILOT_SEED)
    coords=np.r_[0.,D]
    y,e,theta,g=generate(ka,theta0,kt,coords)
    y32,_,_,_=generate(ka,theta0,kt,coords,32)
    # Independent scalar root solver for a deterministic subset of fibers/states.
    root_err=[]; fd_err=[]
    for i in [0,7,15,23]:
        for j in [0,15,31,63]:
            k,a,h=ka[i,j],theta0[i,j],kt[i,j]; L=X0/np.cos(a)
            for d in [.01,.07,.15]:
                x=(SPAN+d)/2
                def torque(t):
                    r=x/np.cos(t)
                    return 2*k*(r-L)*r*np.tan(t)+h*(t-a)
                t=brentq(torque,0.,a,xtol=1e-14)
                f=k*(x/np.cos(t)-L)/np.cos(t)
                root_err.append(abs(f-state(ka[i:i+1,j:j+1],theta0[i:i+1,j:j+1],kt[i:i+1,j:j+1],d)[0].item()))
        for d in [.01,.07,.15]:
            eps=1e-6
            f=state(ka[i:i+1],theta0[i:i+1],kt[i:i+1],d)[0].sum()
            up=state(ka[i:i+1],theta0[i:i+1],kt[i:i+1],d+eps)[1].sum()
            dn=state(ka[i:i+1],theta0[i:i+1],kt[i:i+1],d-eps)[1].sum()
            fd_err.append(abs((up-dn)/(2*eps)-f)/max(abs(f),1.))
    z=np.zeros_like(theta0)
    straight=generate(ka,z,kt,coords)[0]
    straight_expected=ka.sum(1)[:,None]*coords[None,:]/2
    true=y[:,1:]
    hidden=np.setdiff1d(np.arange(15),MASK)
    peak=true.max(1)
    def nrmse(pred,ids): return 100*np.sqrt(((pred[:,ids]-true[:,ids])**2).mean(1))/peak
    fits=[b.direct(row,np.arange(15)) for row in true]
    sparse=[b.direct(row[MASK],MASK) for row in true]
    poly=np.stack([b.monotone(row[MASK],MASK) for row in true])
    fullpred=np.stack([f[0] for f in fits]); sparsepred=np.stack([f[0] for f in sparse])
    diag=pd.DataFrame({'specimen':np.arange(N_PILOT),'base_ka':base[:,0],'base_theta_deg':base[:,1], 'base_eta':base[:,2],
      'peak_force':peak,'min_force_increment':np.diff(y,axis=1).min(1),'max_torque_residual':g.max(1),
      'full_fit_nrmse_pct':nrmse(fullpred,np.arange(15)), 'sparse_trf_hidden_nrmse_pct':nrmse(sparsepred,hidden),
      'pchip_hidden_nrmse_pct':nrmse(poly,hidden),'full_fit_success':[f[2] for f in fits], 'full_fit_nfev':[f[3] for f in fits],
      'sparse_fit_success':[f[2] for f in sparse], 'sparse_fit_nfev':[f[3] for f in sparse]})
    data=pd.DataFrame({'specimen':np.repeat(np.arange(N_PILOT),16),'displacement':np.tile(coords,N_PILOT),'force':y.ravel(),'energy':e.ravel(), 'max_torque_residual':g.ravel()})
    # Compare scales with original TRAIN split only; never rescale or exclude specimens.
    original=pd.read_csv(ROOT/'fem_fabric_dataset.csv').values[:,2:]
    train=np.random.default_rng(20261127).permutation(len(original))[:1500]
    q=[.05,.5,.95]
    checks={'origin_max_abs_force':float(np.max(np.abs(y[:,0]))),'straight_limit_max_abs_error':float(np.max(np.abs(straight-straight_expected))),
       'scalar_root_force_max_abs_difference':float(max(root_err)), 'energy_derivative_max_relative_difference':float(max(fd_err)),
       'max_torque_residual':float(g.max()),'bisection_32_60_peak_normalized_max_difference':float(np.max(np.abs(y-y32)/peak[:,None])),
       'minimum_force':float(y.min()),'minimum_force_increment':float(np.diff(y,axis=1).min()),
       'maximum_angle_increase':float(np.diff(theta,axis=1).max()),'finite':bool(all(np.isfinite(a).all() for a in [y,e,theta,g,fullpred,sparsepred]))}
    gate=bool(checks['finite'] and checks['origin_max_abs_force']<1e-10 and checks['straight_limit_max_abs_error']<1e-9 and checks['scalar_root_force_max_abs_difference']<1e-8 and checks['energy_derivative_max_relative_difference']<1e-6 and checks['max_torque_residual']<1e-8 and checks['bisection_32_60_peak_normalized_max_difference']<1e-7 and checks['minimum_force']>=-1e-10 and checks['minimum_force_increment']>=-1e-10 and checks['maximum_angle_increase']<=1e-10)
    diag.to_csv(out/'diagnostics.csv',index=False)
    data.to_csv(out/'reactions.csv',index=False)
    np.savez_compressed(out/'pilot_arrays.npz',base=base,ka=ka,theta0=theta0,kt=kt,coords=coords,mask=MASK,force=y,energy=e,theta=theta,residual=g,full_fit=fullpred,sparse_fit=sparsepred,pchip=poly)
    config={'stage':'E09-A pilot only','input_sha256':EXPECTED,'script_sha256':sha(Path(__file__)),'seed':PILOT_SEED,'reserved_formal_seed':DATA_SEED,'reserved_split_seed':SPLIT_SEED,
      'n_specimens':N_PILOT,'fibers':NF,'span':SPAN,'displacements':D.tolist(),'observed_indices':MASK.tolist(), 'parameter_distribution':{'base_ka':'log-uniform [100,700]','base_theta_deg':'uniform [15,35]','base_eta':'log-uniform [.04,.25]','ka_multiplier':'uniform [.8,1.2]','theta_jitter_deg':'uniform [-5,5]','eta_multiplier':'uniform [.8,1.2]','kt':'eta*ka*(span/2)^2'},
      'checks':checks,'numerical_gate_pass':gate,'peak_quantiles_05_50_95':{'original_train':np.quantile(original[train,-1],q).tolist(),'pilot':np.quantile(peak,q).tolist()},
      'fit_diagnostic_summary':{c:{'mean':float(diag[c].mean()),'max':float(diag[c].max())} for c in ['full_fit_nrmse_pct','sparse_trf_hidden_nrmse_pct','pchip_hidden_nrmse_pct']},'fit_errors_not_gate':True,
      'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__},'output_sha256':{p:sha(out/p) for p in ['diagnostics.csv','reactions.csv','pilot_arrays.npz']}}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(json.dumps({'checks':checks,'peak_quantiles':config['peak_quantiles_05_50_95'],'fit_diagnostics':config['fit_diagnostic_summary']},indent=2),flush=True)
    print(f'E09 A COMPLETE: {N_PILOT} specimens; {len(data)} states (including origin); numerical_gate={gate}; elapsed {time.perf_counter()-start:.2f} s',flush=True)
    if not gate: raise SystemExit(1)

if __name__=='__main__': main()
