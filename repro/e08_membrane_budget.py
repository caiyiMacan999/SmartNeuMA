"""E08-B3: paired solver-budget sensitivity, using frozen E08-B2 predictions.
Run beside e08_membrane_train.py; never overwrites E08-B2. --smoke is diagnostic only.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares
import e08_membrane_train as b2

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'e08_membrane_train_results'
SOURCE_SHA='9d071d88bcb76c53a5adfa4ad9522c5333d0e2767c51171db0d0469d6c9bbede'
CONFIG_SHA='ddf70ac3cb1acbe2a56919f21685a5ba429de8cc76bf4e6302459a62b8eea1aa'
BUDGET=3000
SOLVERS=['trf2d','huber_trf2d']
METHODS=['hard2d','trf2d_300','trf2d_3000','huber_trf2d_300','huber_trf2d_3000']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def verify():
    require(sha(ROOT/'e08_membrane_train.py')==SOURCE_SHA,'B2 source SHA-256 mismatch')
    require(sha(OLD/'config.json')==CONFIG_SHA,'B2 config SHA-256 mismatch')
    c=json.loads((OLD/'config.json').read_text())
    require(not c['smoke'] and c['stage']=='E08-B2' and c['max_nfev']==300,'Not frozen B2 full run')
    require(c['source_sha256']==SOURCE_SHA and c['input_sha256']==b2.INPUTS,'B2 provenance mismatch')
    require(c['seeds']==b2.SEEDS and c['methods']==b2.METHODS and c['conditions']==b2.CONDITIONS,'B2 protocol mismatch')
    for key,value in [('low',b2.LO),('high',b2.HI),('starts',b2.STARTS)]:
        require(np.array_equal(c[key],value),'B2 '+key+' mismatch')
    require(c['solver_tol']==b2.TOL and c['huber_scale']==b2.HUBER_SCALE and c['shape_tol']==b2.SHAPE_TOL,'B2 tolerance mismatch')
    for name,digest in c['output_sha256'].items():
        require(sha(OLD/name)==digest,'B2 output SHA-256 mismatch: '+name)
    a=b2.verify()
    with np.load(OLD/'predictions.npz',allow_pickle=False) as z: p={k:z[k] for k in z.files}
    for key in ['loads','obs8','hidden','test']:
        require(np.array_equal(p[key],a[key]),'B2 dataset index mismatch: '+key)
    require(np.array_equal(p['truth'],a['forces'][a['test']]),'B2 truth mismatch')
    require(p['predictions'].shape==(5,3,5,100,25,2) and np.isfinite(p['predictions']).all(),'B2 prediction array invalid')
    require(list(p['seeds'])==c['seeds'] and list(p['conditions'])==list(c['conditions']) and list(p['methods'])==c['methods'],'B2 array axes mismatch')
    for i,seed in enumerate(p['seeds']):
        eps=np.random.default_rng(int(seed)+2000).standard_normal((100,8,2))
        require(np.array_equal(p['noisy_observations'][i,2],p['truth'][:,p['obs8']]*(1+.4*eps)),'B2 noise mismatch')
    scores=pd.read_csv(OLD/'scores.csv'); scores=scores[scores.condition=='gauss40'].set_index(['model','seed','specimen'],verify_integrity=True)
    sol=pd.read_csv(OLD/'solver_records.csv'); sol=sol[sol.condition=='gauss40'].set_index(['model','seed','specimen'],verify_integrity=True)
    require(len(sol)==1000 and len(scores)==2500,'B2 record count mismatch')
    return c,p,scores,sol

def objective(loads,y,coeff,robust):
    r=(b2.pilot.decoder(loads,coeff)-y).ravel()
    if not robust: return float(.5*np.dot(r,r))
    h=b2.HUBER_SCALE; u=np.abs(r)
    return float(np.where(u<=h,.5*r*r,h*(u-.5*h)).sum())

def fit(loads,y,robust):
    results=[]
    for start in b2.STARTS:
        f=least_squares(lambda q:(b2.pilot.decoder(loads,q)-y).ravel(),start.copy(),
            jac=lambda q:b2.jac(loads,q),bounds=(b2.LO,b2.HI),method='trf',
            loss='huber' if robust else 'linear',f_scale=b2.HUBER_SCALE,x_scale='jac',
            max_nfev=BUDGET,ftol=b2.TOL,xtol=b2.TOL,gtol=b2.TOL)
        require(np.isfinite(f.cost) and np.isfinite(f.x).all(),'Nonfinite TRF candidate')
        require(np.isclose(f.cost,objective(loads,y,f.x,robust),rtol=1e-10,atol=1e-12),'Objective mismatch')
        results.append(f)
    # Identical selection rule to B2, regardless of termination status.
    best=min(range(len(results)),key=lambda i:results[i].cost)
    return results,best

def run(smoke):
    t0=time.perf_counter(); c,p,old_scores,old_sol=verify()
    out=ROOT/('e08_membrane_budget_smoke' if smoke else 'e08_membrane_budget_results')
    require(not out.exists() or not any(out.iterdir()),'Output already exists: '+str(out))
    out.mkdir(exist_ok=True)
    seeds=p['seeds'][:1] if smoke else p['seeds']; test=p['test'][:3] if smoke else p['test']
    ns,nt=len(seeds),len(test); loads,obs,hidden=p['loads'],p['obs8'],p['hidden']; truth=p['truth'][:nt]
    noisy=p['noisy_observations'][:ns,2,:nt]; pred=np.empty((ns,5,nt,25,2)); coeff=np.empty((ns,2,nt,8)); old_coeff=np.empty_like(coeff)
    rows=[]; solrows=[]; startrows=[]
    for si,seed in enumerate(seeds):
        for k,sid in enumerate(test):
            y=noisy[si,k]; pred[si,0,k]=p['predictions'][si,2,0,k]
            for j,name in enumerate(SOLVERS):
                mi=b2.METHODS.index(name); iold=1+2*j; inew=iold+1; robust=name=='huber_trf2d'
                pred[si,iold,k]=p['predictions'][si,2,mi,k]; op=p['coefficients'][si,2,mi,k]; old_coeff[si,j,k]=op
                require(np.allclose(b2.pilot.decoder(loads,op),pred[si,iold,k],rtol=1e-12,atol=1e-12),'Old coefficient/prediction mismatch')
                rec=old_sol.loc[(name,seed,sid)]; oldcost=objective(loads[obs],y,op,robust)
                results,ix=fit(loads[obs],y,robust); best=results[ix]; coeff[si,j,k]=best.x; pred[si,inew,k]=b2.pilot.decoder(loads,best.x)
                solrows.append(dict(model=name,seed=int(seed),specimen=int(sid),old_selected_success=int(rec.selected_success),new_selected_success=int(best.success),old_selected_status=int(rec.selected_status),new_selected_status=int(best.status),old_converged_starts=int(rec.converged_starts),new_converged_starts=sum(int(f.success) for f in results),old_total_nfev=int(rec.total_nfev),new_total_nfev=sum(f.nfev for f in results),new_selected_start=ix,old_cost=oldcost,new_cost=float(best.cost),cost_delta=float(best.cost-oldcost),cost_increased=int(best.cost>oldcost+max(1e-12,1e-9*abs(oldcost))),new_optimality=float(best.optimality)))
                for i,f in enumerate(results):
                    startrows.append(dict(model=name,seed=int(seed),specimen=int(sid),start=i,selected=int(i==ix),success=int(f.success),status=int(f.status),nfev=int(f.nfev),njev=f.njev,cost=float(f.cost),optimality=float(f.optimality)))
            for mi,name in enumerate(METHODS):
                m=b2.metrics(pred[si,mi,k],truth[k],hidden)
                if name=='hard2d' or name.endswith('_300'):
                    base=name if name=='hard2d' else name[:-4]
                    prev=old_scores.loc[(base,seed,sid)]
                    require(all(np.isclose(m[x],prev[x],rtol=1e-12,atol=1e-12) for x in m),'Old score mismatch')
                rows.append(dict(model=name,seed=int(seed),specimen=int(sid),**m))
            if (k+1)%10==0 or k+1==nt: print(f'Seed {seed}: {k+1}/{nt} specimens',flush=True)
    scores=pd.DataFrame(rows); sol=pd.DataFrame(solrows); starts=pd.DataFrame(startrows)
    require(len(scores)==ns*nt*5 and len(sol)==ns*nt*2 and len(starts)==ns*nt*8,'Record count mismatch')
    require(not scores.duplicated(['model','seed','specimen']).any() and np.isfinite(pred).all(),'Invalid result')
    metrics=list(b2.metrics(pred[0,0,0],truth[0],hidden))
    sm=scores.groupby(['model','seed'],sort=False)[metrics].mean().reset_index()
    summary=sm.groupby('model',sort=False)[metrics].agg(['mean','std']);summary.columns=['_'.join(k) for k in summary.columns];summary=summary.reset_index()
    sr=[]
    for name,g in sol.groupby('model',sort=False):
        sr.append(dict(model=name,records=len(g),old_selected_success=int(g.old_selected_success.sum()),new_selected_success=int(g.new_selected_success.sum()),old_all_starts_failed=int((g.old_converged_starts==0).sum()),new_all_starts_failed=int((g.new_converged_starts==0).sum()),old_budget_limited=int((g.old_selected_status==0).sum()),new_budget_limited=int((g.new_selected_status==0).sum()),old_mean_total_nfev=g.old_total_nfev.mean(),new_mean_total_nfev=g.new_total_nfev.mean(),mean_cost_delta=g.cost_delta.mean(),cost_increased_records=int(g.cost_increased.sum())))
    # Replicate the B2 Gaussian-40 bootstrap sampling (advance past clean and 10%).
    draws=100 if smoke else c['bootstrap_draws']; rng=np.random.default_rng(c['bootstrap_seed'])
    for _ in range(3):
        si=rng.integers(0,ns,(draws,ns)); ci=rng.integers(0,nt,(draws,nt))
    frame=scores.pivot(index=['seed','specimen'],columns='model',values='hidden_nrmse_pct').reindex(pd.MultiIndex.from_product([seeds,test],names=['seed','specimen']))
    require(not frame.isna().any().any(),'Incomplete paired grid')
    pairs=[]; diffs=[]
    for name in SOLVERS:
        for lhs,rhs in [('hard2d',name+'_300'),('hard2d',name+'_3000'),(name+'_3000',name+'_300')]:
            d=(frame[lhs]-frame[rhs]).to_numpy().reshape(ns,nt); boot=d[si[:,:,None],ci[:,None,:]].mean((1,2)); lo,hi=np.quantile(boot,[.025,.975])
            pairs.append(dict(lhs=lhs,rhs=rhs,mean_difference_pp=d.mean(),ci_low_pp=lo,ci_high_pp=hi,draws=draws))
            diffs.extend(dict(lhs=lhs,rhs=rhs,seed=int(s),mean_difference_pp=v) for s,v in zip(seeds,d.mean(1)))
    for name,df in [('scores',scores),('solver_records',sol),('start_records',starts),('seed_means',sm),('summary',summary),('solver_summary',pd.DataFrame(sr)),('paired_bootstrap',pd.DataFrame(pairs)),('paired_seed_differences',pd.DataFrame(diffs))]:
        df.to_csv(out/(name+'.csv'),index=False)
    np.savez_compressed(out/'predictions.npz',predictions=pred,new_coefficients=coeff,old_coefficients=old_coeff,noisy_observations=noisy,truth=truth,loads=loads,obs8=obs,hidden=hidden,seeds=seeds,test=test,methods=np.array(METHODS),solvers=np.array(SOLVERS))
    config=dict(stage='E08-B3',smoke=smoke,condition='gauss40',seeds=seeds.tolist(),test_size=nt,old_max_nfev=c['max_nfev'],new_max_nfev=BUDGET,starts=c['starts'],low=c['low'],high=c['high'],huber_scale=c['huber_scale'],solver_tol=c['solver_tol'],shape_tol=c['shape_tol'],bootstrap_draws=draws,bootstrap_seed=c['bootstrap_seed'],source_sha256=sha(Path(__file__)),b2_source_sha256=SOURCE_SHA,b2_config_sha256=CONFIG_SHA,b2_output_sha256=c['output_sha256'],input_sha256=c['input_sha256'],python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,elapsed_seconds=time.perf_counter()-t0,output_sha256={f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()})
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(summary[['model','hidden_nrmse_pct_mean','hidden_nrmse_pct_std']].to_string(index=False));print(pd.DataFrame(sr).to_string(index=False));print(pd.DataFrame(pairs).to_string(index=False))
    print(f'E08 B3 {"SMOKE" if smoke else "COMPLETE"}: {len(sol)} refits; {len(starts)} starts; {len(scores)} scores; {len(pairs)} paired comparisons',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');run(ap.parse_args().smoke)
