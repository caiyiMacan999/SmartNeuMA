"""E08-B2: biaxial aggregate reaction reconstruction, frozen FEM dataset."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares, nnls
from scipy.special import expit
import torch
from torch import nn
import e08_membrane_pilot as pilot
ROOT=Path(__file__).resolve().parent
INPUTS={'e08_membrane_pilot.py':'6067ad339602a7a20f0738397e354a03a1fc9c39fa5443afd2a00f5e6b6d585a','e08_membrane_dataset.py':'008f0700eb6de60f44cfc0cd4ab77dba9176cbd0c8176663f107e863d2845495','e08_membrane_dataset_results/config.json':'c9118cdd1196f7cdee4fcbd80b184b612396ebafafdcc5926eee9d045ec8891f','e08_membrane_dataset_results/dataset.npz':'5ca04e957b0bd4197526ce6aef29cfa1800611b3cd1f39ab8b52f2b713c113ee'}
SEEDS=[13,29,43,67,89]; CONDITIONS={'clean':0.,'gauss10':.1,'gauss40':.4}
METHODS=['hard2d','learned2d','trf2d','huber_trf2d','poly_nnls']
LO=np.r_[pilot.LOW,0.]; HI=np.r_[pilot.HIGH,1.5]
STARTS=np.array([[a,k,b,a,k,b,c,.02] for a,k,b,c in [(0.3,2,.3,.05),(.6,5,.5,.1),(.2,.5,.1,.04),(.8,12,.8,.02)]])
MAX_NFEV=300; HUBER_SCALE=.05; TOL=1e-8; SHAPE_TOL=1e-8

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    for k,v in INPUTS.items():
        if sha(ROOT/k)!=v: raise RuntimeError('Input SHA-256 mismatch: '+k)
    c=json.loads((ROOT/'e08_membrane_dataset_results/config.json').read_text())
    assert c['mesh_qc_gate_pass'] and c['specimens']==1000 and not c['smoke']
    with np.load(ROOT/'e08_membrane_dataset_results/dataset.npz',allow_pickle=False) as z:
        a={k:z[k] for k in ('loads','forces','train','val','test','obs8','hidden')}
    assert a['forces'].shape==(1000,25,2) and np.array_equal(a['loads'],pilot.LOADS) and np.array_equal(a['obs8'],pilot.OBS8)
    assert len(np.unique(np.concatenate([a[k] for k in ('train','val','test')])))==1000
    assert np.array_equal(np.setdiff1d(np.arange(25),a['obs8']),a['hidden'])
    return a

class Estimator(nn.Module):
    def __init__(self,name,loads):
        super().__init__(); self.name=name
        self.register_buffer('s',torch.as_tensor(loads/pilot.D_MAX,dtype=torch.float32))
        self.register_buffer('lo',torch.tensor(LO,dtype=torch.float32)); self.register_buffer('hi',torch.tensor(HI,dtype=torch.float32))
        width=64 if name=='hard2d' else 56
        self.encoder=nn.Sequential(nn.Linear(16,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,8))
        if name=='hard2d':
            # Same central initialization as one of the predetermined numerical starts.
            p=(STARTS[1]-LO)/(HI-LO)
            with torch.no_grad(): self.encoder[-1].bias.copy_(torch.tensor(np.log(p/(1-p)),dtype=torch.float32))
        else: self.decoder=nn.Sequential(nn.Linear(10,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))
    def forward(self,obs):
        z=self.encoder(obs.reshape(-1,16)); x,y=self.s.T
        if self.name=='hard2d':
            p=self.lo+(self.hi-self.lo)*torch.sigmoid(z)
            Ax,kx,bx,Ay,ky,by,c1,c3=p[:,:,None].unbind(1); t=x+y; q=c1*t+c3*t**3
            f=torch.stack([Ax*x*torch.sigmoid(torch.clamp(kx*(x-bx),-20,20))+q,Ay*y*torch.sigmoid(torch.clamp(ky*(y-by),-20,20))+q],dim=-1)
            return f,p
        f=self.decoder(torch.cat([z[:,None,:].expand(-1,len(x),-1),self.s[None,:,:].expand(len(z),-1,-1)],-1))
        return f,z

def train(name,loads,obs,yt,yv,seed,steps):
    torch.manual_seed(seed); model=Estimator(name,loads); opt=torch.optim.Adam(model.parameters(),lr=.002)
    rng=np.random.default_rng(seed+1000)
    xt=torch.tensor(yt*(1+.1*rng.standard_normal(yt.shape)),dtype=torch.float32)
    xv=torch.tensor(yv*(1+.1*rng.standard_normal(yv.shape)),dtype=torch.float32)
    best=float('inf'); chosen=0; state=None; history=[]; start=time.perf_counter()
    for step in range(1,steps+1):
        model.train(); y=xt[rng.integers(0,len(xt),96)]; pred,_=model(y); loss=(pred[:,obs]-y).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step%50==0:
            model.eval()
            with torch.no_grad(): vl=float((model(xv)[0][:,obs]-xv).square().mean())
            if not np.isfinite(vl): raise RuntimeError('Nonfinite validation loss')
            history.append(dict(model=name,seed=seed,step=step,val_noisy_mse=vl))
            if vl<best: best=vl;chosen=step;state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    return model,dict(model=name,seed=seed,parameters=sum(p.numel() for p in model.parameters()),selected_step=chosen,best_val_noisy_mse=best,train_seconds=time.perf_counter()-start),history

def jac(loads,p):
    x,y=(loads/pilot.D_MAX).T; j=np.zeros((len(x),2,8)); t=x+y
    for i,s,offset in [(0,x,0),(1,y,3)]:
        A,k,b=p[offset:offset+3]; v=k*(s-b); sig=expit(np.clip(v,-20,20)); g=sig*(1-sig)*(abs(v)<20)
        j[:,i,offset]=s*sig; j[:,i,offset+1]=A*s*g*(s-b); j[:,i,offset+2]=-A*s*g*k
    j[:,:,6]=t[:,None]; j[:,:,7]=t[:,None]**3
    return j.reshape(-1,8)

def fit(loads,y,robust):
    results=[]
    for p in STARTS:
        f=least_squares(lambda q:(pilot.decoder(loads,q)-y).ravel(),p,jac=lambda q:jac(loads,q),bounds=(LO,HI),method='trf',loss='huber' if robust else 'linear',f_scale=HUBER_SCALE,x_scale='jac',max_nfev=MAX_NFEV,ftol=TOL,xtol=TOL,gtol=TOL)
        if not np.isfinite(f.cost) or not np.isfinite(f.x).all(): raise RuntimeError('Nonfinite TRF result')
        results.append(f)
    # Retain all finite candidates, even budget-limited fits; no specimen exclusion.
    best=min(results,key=lambda v:v.cost)
    return best.x,int(best.success),sum(int(f.success) for f in results),sum(f.nfev for f in results),int(best.status)

def poly_design(loads):
    x,y=(loads/pilot.D_MAX).T;t=x+y; z=np.zeros_like(x)
    return np.stack([np.stack([x,x**3,z,z,t,t**3],-1),np.stack([z,z,y,y**3,t,t**3],-1)],1).reshape(-1,6)

def metrics(f,y,hidden):
    grid=f.reshape(5,5,2)
    return dict(hidden_nrmse_pct=pilot.nrmse(f,y,hidden),full_nrmse_pct=pilot.nrmse(f,y,np.arange(25)),negative=int(f.min()<-SHAPE_TOL),own_monotonic_violation=int(np.min(np.diff(grid[:,:,0],axis=0))<-SHAPE_TOL or np.min(np.diff(grid[:,:,1],axis=1))<-SHAPE_TOL),cross_monotonic_violation=int(np.min(np.diff(grid[:,:,0],axis=1))<-SHAPE_TOL or np.min(np.diff(grid[:,:,1],axis=0))<-SHAPE_TOL),origin_abs_max=float(np.max(abs(f[0]))))

def bootstrap(scores,seeds,test,draws):
    rows=[]; diffs=[]; rng=np.random.default_rng(82031)
    for condition in CONDITIONS:
        frame=scores[scores.condition==condition].pivot(index=['seed','specimen'],columns='model',values='hidden_nrmse_pct').reindex(pd.MultiIndex.from_product([seeds,test],names=['seed','specimen']))
        assert not frame.isna().any().any()
        # Same sampled seeds and specimens across methods within each condition.
        si=rng.integers(0,len(seeds),(draws,len(seeds))); ci=rng.integers(0,len(test),(draws,len(test)))
        for name in METHODS[1:]:
            d=(frame.hard2d-frame[name]).to_numpy().reshape(len(seeds),len(test)); boot=d[si[:,:,None],ci[:,None,:]].mean((1,2)); lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(condition=condition,baseline=name,mean_difference_pp=d.mean(),ci_low_pp=lo,ci_high_pp=hi,draws=draws))
            diffs.extend(dict(condition=condition,baseline=name,seed=s,mean_difference_pp=v) for s,v in zip(seeds,d.mean(1)))
    return pd.DataFrame(rows),pd.DataFrame(diffs)

def run(smoke):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    a=verify(); out=ROOT/('e08_membrane_train_smoke' if smoke else 'e08_membrane_train_results')
    if out.exists() and any(out.iterdir()):raise RuntimeError('Output already exists: '+str(out))
    out.mkdir(exist_ok=True); start=time.perf_counter()
    loads,F,obs,hidden=a['loads'],a['forces'],a['obs8'],a['hidden']; train_ids,val_ids,test=a['train'],a['val'],a['test']
    seeds=SEEDS; steps=450; draws=10000
    if smoke: train_ids=train_ids[:24];val_ids=val_ids[:8];test=test[:3];seeds=SEEDS[:1];steps=50;draws=100
    yt=F[train_ids][:,obs];yv=F[val_ids][:,obs];truth=F[test]
    predictions=np.empty((len(seeds),len(CONDITIONS),len(METHODS),len(test),25,2)); noisy=np.empty((len(seeds),len(CONDITIONS),len(test),8,2)); coeff=np.full((len(seeds),len(CONDITIONS),len(METHODS),len(test),8),np.nan)
    scores=[]; training=[]; history=[]; solvers=[]; pdesign=poly_design(loads); pobs=poly_design(loads[obs])
    for si,seed in enumerate(seeds):
        models={}
        for name in METHODS[:2]:
            model,rec,hist=train(name,loads,obs,yt,yv,seed,steps); models[name]=model;training.append(rec);history+=hist;print('Trained',name,seed,rec,flush=True)
        # Paired Gaussian draws at the two amplitudes, independent of training noise.
        eps=np.random.default_rng(seed+2000).standard_normal((len(test),8,2))
        for ci,(condition,sigma) in enumerate(CONDITIONS.items()):
            y=truth[:,obs]*(1+sigma*eps); noisy[si,ci]=y
            for mi,name in enumerate(METHODS):
                if name in models:
                    with torch.no_grad(): pred,p=models[name](torch.tensor(y,dtype=torch.float32));pred=pred.numpy();p=p.numpy()
                    if name=='hard2d': coeff[si,ci,mi]=p
                else:
                    pred=[]
                    for k,yy in enumerate(y):
                        if name=='poly_nnls':
                            p,_=nnls(pobs,yy.ravel());pred.append((pdesign@p).reshape(25,2));coeff[si,ci,mi,k,:6]=p
                        else:
                            p,success,n_success,nfev,status=fit(loads[obs],yy,name=='huber_trf2d');pred.append(pilot.decoder(loads,p));coeff[si,ci,mi,k]=p
                            solvers.append(dict(seed=seed,condition=condition,model=name,specimen=int(test[k]),selected_success=success,converged_starts=n_success,total_nfev=nfev,selected_status=status))
                    pred=np.array(pred)
                if not np.isfinite(pred).all():raise RuntimeError('Nonfinite predictions')
                predictions[si,ci,mi]=pred
                scores.extend(dict(model=name,seed=seed,condition=condition,specimen=int(sid),**metrics(f,g,hidden)) for sid,f,g in zip(test,pred,truth))
                print('Evaluated',seed,condition,name,flush=True)
    scores=pd.DataFrame(scores); assert len(scores)==len(seeds)*len(CONDITIONS)*len(METHODS)*len(test) and not scores.duplicated(['model','seed','condition','specimen']).any()
    cols=['hidden_nrmse_pct','full_nrmse_pct','negative','own_monotonic_violation','cross_monotonic_violation','origin_abs_max']
    sm=scores.groupby(['model','condition','seed'],sort=False)[cols].mean().reset_index()
    summary=sm.groupby(['model','condition'],sort=False)[cols].agg(['mean','std']);summary.columns=['_'.join(k) for k in summary.columns];summary=summary.reset_index()
    paired,diffs=bootstrap(scores,seeds,test,draws)
    # Full-information fit is a diagnostic only, not a test-time comparator; one fit per specimen.
    oracle=[]
    for sid,y in zip(test,truth):
        p,success,ns,nfev,status=fit(loads,y,False); pp,_=nnls(pdesign,y.ravel());oracle.append(dict(specimen=int(sid),sigmoid_full_fit_nrmse_pct=pilot.nrmse(pilot.decoder(loads,p),y,np.arange(25)),poly_full_fit_nrmse_pct=pilot.nrmse((pdesign@pp).reshape(25,2),y,np.arange(25)),selected_success=success,converged_starts=ns,total_nfev=nfev))
    for name,df in [('scores',scores),('training',pd.DataFrame(training)),('validation_history',pd.DataFrame(history)),('solver_records',pd.DataFrame(solvers)),('seed_means',sm),('summary',summary),('paired_bootstrap',paired),('paired_seed_differences',diffs),('oracle',pd.DataFrame(oracle))]:df.to_csv(out/(name+'.csv'),index=False)
    np.savez_compressed(out/'predictions.npz',predictions=predictions,noisy_observations=noisy,truth=truth,coefficients=coeff,loads=loads,obs8=obs,hidden=hidden,seeds=np.array(seeds),conditions=np.array(list(CONDITIONS)),methods=np.array(METHODS),test=test)
    config=dict(stage='E08-B2',smoke=smoke,input_sha256=INPUTS,source_sha256=sha(Path(__file__)),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,seeds=seeds,conditions=CONDITIONS,methods=METHODS,train_size=len(train_ids),val_size=len(val_ids),test_size=len(test),steps=steps,batch_size=96,learning_rate=.002,train_sigma=.1,validation_every=50,low=LO.tolist(),high=HI.tolist(),starts=STARTS.tolist(),max_nfev=MAX_NFEV,huber_scale=HUBER_SCALE,solver_tol=TOL,shape_tol=SHAPE_TOL,bootstrap_draws=draws,bootstrap_seed=82031,elapsed_seconds=time.perf_counter()-start,output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8');print(f'E08 B2 {"SMOKE" if smoke else "COMPLETE"}: {len(scores)} scores; {len(training)} trained models; {len(paired)} paired comparisons',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');run(p.parse_args().smoke)
