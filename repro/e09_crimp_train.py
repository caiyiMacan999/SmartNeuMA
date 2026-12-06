"""E09-B: independent crimped-fiber generator; unchanged 1D models.
Run beside accepted E09-A, benchmark and E07 files. Never overwrites prior outputs.
"""
import argparse,hashlib,json,platform,time,zipfile
from pathlib import Path
import benchmark as b
import e09_crimp_pilot as p
import supplement_structured as s
import numpy as np
import pandas as pd
import torch,scipy
ROOT=Path(__file__).resolve().parent
EXPECTED={**p.EXPECTED,'e09_crimp_pilot.py':'89efb03641863ea03e0b4f22aedde4088bf7eeafe6d2e7570b9fe24c53025ec1','e09_crimp_pilot_verified.zip':'8d614703e3736b82823448501d768b16612e85e08943f7c0d9c66100790d0e20','supplement_structured.py':'63dc3cb7bf43bc52e86a1909eac625579745864a1fac3062ab7f4d5a18cd7c63','results/splits.npz':'293c4fa8e33b4cd3755699c91ee6ea612d26166122a2ed42622941ea8a22ac96','results/scores.csv.gz':'364adf12b83d32f25eaa628e756305dad73094cb9d213977ec2e8e3ddf60ddd4','supplement_structured_results/scores.csv.gz':'f94e9d9b6a506af2e508db332dd46f6b73c36d8aad31acdc9a441f2e632cdf23'}
NEURAL=list(b.NAMES)+['gnn','transformer']; DIRECT=['trf','trf_huber','pchip']; REGIMES=['lattice','crimp']
METHODS=[f'{r}/{m}' for r in REGIMES for m in NEURAL]+[f'no_train/{m}' for m in DIRECT]
CASES=['clean','gauss10','gauss40','t10','gain10']; MASK=np.array(b.LAYOUTS['four'])
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def observations(y,seed):
    rng=np.random.default_rng(10000+seed);g=rng.standard_normal(y.shape)[:,MASK];t=rng.standard_t(3,y.shape)[:,MASK]/np.sqrt(3);gain=rng.normal(size=(len(y),1));x=y[:,MASK]
    return np.stack([x,x*(1+.1*g),x*(1+.4*g),x*(1+.1*t),x*(1+.1*gain)])
def train(name,y,v,seed,steps):
    torch.manual_seed(seed)
    model=s.StructuredEstimator(name,MASK) if name in ('gnn','transformer') else b.Estimator(name,MASK)
    opt=torch.optim.Adam(model.parameters(),lr=.002);rng=np.random.default_rng(seed+1000)
    x=b.t(y[:,MASK]*(1+.1*rng.standard_normal((len(y),len(MASK)))));xv=b.t(v[:,MASK]*(1+.1*rng.standard_normal((len(v),len(MASK)))))
    best=float('inf');state=None;chosen=0;hist=[];start=time.perf_counter()
    for step in range(1,steps+1):
        obs=x[rng.integers(0,len(x),96)];pred,aux=model(obs);loss=b.error_loss(pred,obs,MASK,aux,name)[0]
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0 or step==steps:
            with torch.no_grad():
                pp,aa=model(xv);val=b.error_loss(pp,xv,MASK,aa,name)[0].item()
            if not np.isfinite(val): raise RuntimeError('Nonfinite validation loss')
            hist.append((step,val))
            if val<best: best=val;chosen=step;state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state);model.eval()
    return model,dict(selected_step=chosen,val_loss=best,weights=sum(x.numel() for x in model.parameters()),train_seconds=time.perf_counter()-start),hist
def infer(model,obs):
    with torch.no_grad(): return model(b.t(obs))[0].numpy()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--quick',action='store_true');args=ap.parse_args();start=time.perf_counter()
    for k,h in EXPECTED.items():
        actual=sha(ROOT/k)
        if actual!=h: raise ValueError(f'Frozen input mismatch: {k}\nExpected {h}\nActual {actual}')
        print('Verified',k,flush=True)
    with zipfile.ZipFile(ROOT/'e09_crimp_pilot_verified.zip') as z:
        assert z.testzip() is None
        files={n.replace('\\','/').split('/')[-1]:n for n in z.namelist() if not n.endswith('/')};pc=json.loads(z.read(files['config.json']))
        assert pc['numerical_gate_pass'] and pc['reserved_formal_seed']==p.DATA_SEED and pc['reserved_split_seed']==p.SPLIT_SEED
        for k,h in pc['output_sha256'].items(): assert hashlib.sha256(z.read(files[k])).hexdigest()==h
    old=pd.read_csv(ROOT/'fem_fabric_dataset.csv').values[:,2:];assert old.shape==(2000,15) and np.isfinite(old).all()
    oa,ov,oe=np.split(np.random.default_rng(20261127).permutation(len(old)),[1500,1800])
    with np.load(ROOT/'results/splits.npz') as sp:
        for k,i in [('train',oa),('valid',ov),('test',oe)]: assert np.array_equal(sp[k],i)
    n,nt,nv=(45,32,10) if args.quick else (2000,1500,300);seeds=b.SEEDS[:1] if args.quick else b.SEEDS;steps=5 if args.quick else 450
    base,ka,theta0,kt=p.sample(n,p.DATA_SEED);coords=np.r_[0.,b.D];force,energy,angle,residual=p.generate(ka,theta0,kt,coords)
    assert all(np.isfinite(x).all() for x in [base,ka,theta0,kt,force,energy,angle,residual])
    assert np.all(force[:,0]==0) and np.min(force)>=-1e-10 and np.min(np.diff(force,axis=1))>=-1e-10 and residual.max()<1e-8 and np.diff(angle,axis=1).max()<=1e-10
    coarse=p.generate(ka,theta0,kt,coords,32)[0];bisect=float(np.max(abs(force-coarse)/force[:,[-1]]));assert bisect<1e-7
    pilotbase=p.sample(p.N_PILOT,p.PILOT_SEED)[0];assert len(np.unique(base,axis=0))==n and not np.any(np.all(base[:,None,:]==pilotbase[None,:,:],axis=2))
    a,v,e=np.split(np.random.default_rng(p.SPLIT_SEED).permutation(n),[nt,nt+nv]);y=force[:,1:];test=y[e];nc=len(e)
    if args.quick: oa,ov,oe=oa[:nt],ov[:nv],oe[:nc]
    sources={'lattice':(old[oa],old[ov]),'crimp':(y[a],y[v])};out=ROOT/('e09_crimp_train_quick' if args.quick else 'e09_crimp_train_results');out.mkdir(exist_ok=False)
    np.savez_compressed(out/'dataset.npz',base=base,ka=ka,theta0=theta0,kt=kt,coords=coords,force=force,energy=energy,max_residual=residual,train=a,valid=v,test=e,mask=MASK)
    obs=np.stack([observations(test,seed) for seed in seeds]);predictions=np.empty((len(METHODS),len(seeds),len(CASES),nc,15),dtype=np.float64)
    training=[];history=[];anchors=[];solver=[];oracle=[]
    if not args.quick:
        oldscore=pd.read_csv(ROOT/'results/scores.csv.gz');oldscore=oldscore[(oldscore.layout=='four') & oldscore.case.isin(CASES) & oldscore.model.isin(b.NAMES)]
        newscore=pd.read_csv(ROOT/'supplement_structured_results/scores.csv.gz');newscore=newscore[newscore.case.isin(CASES)&newscore.model.isin(['gnn','transformer'])]
        reference=pd.concat([oldscore,newscore],ignore_index=True).set_index(['seed','case','model','test_index']).hidden_pct
    for si,seed in enumerate(seeds):
        source_obs=observations(old[oe],seed)
        for regime in REGIMES:
            for name in NEURAL:
                model,rec,hist=train(name,*sources[regime],seed,steps);training.append(dict(regime=regime,model=name,seed=seed,**rec))
                history.extend(dict(regime=regime,model=name,seed=seed,step=step,val_loss=val) for step,val in hist);mi=METHODS.index(f'{regime}/{name}')
                for ci,case in enumerate(CASES):
                    predictions[mi,si,ci]=infer(model,obs[si,ci])
                    if regime=='lattice' and not args.quick:
                        h=b.summarize(infer(model,source_obs[ci]),old[oe],MASK)[0];ref=np.array([reference.loc[(seed,case,name,i)] for i in range(nc)])
                        anchors.append(dict(model=name,seed=seed,case=case,new_mean=h.mean(),old_mean=ref.mean(),mean_delta_pp=(h-ref).mean(),max_abs_delta_pp=np.abs(h-ref).max()))
                print(f'Trained {regime}/{name} seed={seed} checkpoint={rec["selected_step"]}',flush=True)
        for ci,case in enumerate(CASES):
            for name in DIRECT:
                mi=METHODS.index(f'no_train/{name}')
                if name=='pchip': predictions[mi,si,ci]=np.stack([b.monotone(row,MASK) for row in obs[si,ci]])
                else:
                    fits=[b.direct(row,MASK,name=='trf_huber') for row in obs[si,ci]];predictions[mi,si,ci]=np.stack([x[0] for x in fits])
                    solver.extend(dict(model=name,seed=seed,case=case,test_index=i,dataset_row=int(e[i]),A=f[1][0],k=f[1][1],b=f[1][2],selected_success=f[2],total_nfev=f[3]) for i,f in enumerate(fits))
            print(f'Direct fits seed={seed} case={case}',flush=True)
    for i,row in enumerate(test):
        pred,params,success,nfev=b.direct(row,np.arange(15));_,allerr,_,mx=b.summarize(pred[None,:],row[None,:],MASK)
        oracle.append(dict(test_index=i,dataset_row=int(e[i]),full_fit_nrmse_pct=allerr[0],full_fit_max_pct=mx[0],A=params[0],k=params[1],b=params[2],selected_success=success,total_nfev=nfev))
    assert np.isfinite(predictions).all()
    np.savez_compressed(out/'predictions.npz',pred=predictions,clean=test,obs=obs,methods=np.array(METHODS),seeds=np.array(seeds),cases=np.array(CASES),test_rows=e,mask=MASK,coords=b.D)
    rows=[]
    for mi,method in enumerate(METHODS):
        regime,name=method.split('/')
        for si,seed in enumerate(seeds):
            for ci,case in enumerate(CASES):
                pred=predictions[mi,si,ci];h,allerr,mse,mx=b.summarize(pred,test,MASK);neg=(pred<-1e-6).any(1);nonmono=(np.diff(pred,axis=1)<-1e-6).any(1)
                rows.extend(dict(method=method,regime=regime,model=name,seed=seed,case=case,test_index=i,dataset_row=int(e[i]),hidden_pct=h[i],all_pct=allerr[i],mse=mse[i],max_pct=mx[i],negative=bool(neg[i]),nonmonotone=bool(nonmono[i])) for i in range(nc))
    df=pd.DataFrame(rows);assert len(df)==len(METHODS)*len(seeds)*len(CASES)*nc and not df.duplicated(['method','seed','case','test_index']).any()
    assert not df[df.model.isin(['hard','hard_huber','trf','trf_huber','pchip'])][['negative','nonmonotone']].any().any()
    df.to_csv(out/'scores.csv.gz',index=False)
    for filename,records in [('training.csv',training),('validation_history.csv',history),('solver_records.csv',solver),('oracle.csv',oracle)]: pd.DataFrame(records).to_csv(out/filename,index=False)
    sm=df.groupby(['method','regime','model','seed','case'],as_index=False).agg(hidden_pct=('hidden_pct','mean'),all_pct=('all_pct','mean'),negative_fraction=('negative','mean'),nonmonotone_fraction=('nonmonotone','mean'));sm.to_csv(out/'seed_means.csv',index=False)
    sm.groupby(['method','regime','model','case'],as_index=False).agg(hidden_mean=('hidden_pct','mean'),hidden_sd=('hidden_pct','std'),all_mean=('all_pct','mean'),negative_fraction=('negative_fraction','mean'),nonmonotone_fraction=('nonmonotone_fraction','mean')).to_csv(out/'summary.csv',index=False)
    stats=[];diffrows=[];j=0
    for case in ('gauss10','gauss40'):
        pivot=df[df.case==case].pivot(index=['seed','test_index'],columns='method',values='hidden_pct')
        pairs=[(f'{r}/hard',f'{r}/{m}') for r in REGIMES for m in NEURAL if m!='hard']+[(f'{r}/hard',f'no_train/{m}') for r in REGIMES for m in DIRECT]+[(f'crimp/{m}',f'lattice/{m}') for m in NEURAL]
        for left,right in pairs:
            delta=(pivot[left]-pivot[right]).unstack('test_index').loc[seeds].to_numpy();rngseed=93004+j;j+=1;lo,hi=s.crossed_ci(delta,np.random.default_rng(rngseed),n=10000)
            stats.append(dict(case=case,left=left,right=right,mean_delta_pp=delta.mean(),ci_low=lo,ci_high=hi,bootstrap_seed=rngseed))
            diffrows.extend(dict(case=case,left=left,right=right,seed=seed,delta_pp=delta[i].mean()) for i,seed in enumerate(seeds))
    pd.DataFrame(stats).to_csv(out/'paired_bootstrap.csv',index=False);pd.DataFrame(diffrows).to_csv(out/'paired_seed_differences.csv',index=False)
    ac=pd.DataFrame(anchors,columns=['model','seed','case','new_mean','old_mean','mean_delta_pp','max_abs_delta_pp']);ac.to_csv(out/'source_anchor_check.csv',index=False);anchor_max=float(ac.mean_delta_pp.abs().max()) if len(ac) else None
    cfg=dict(stage='E09-B',quick=args.quick,input_sha256=EXPECTED,script_sha256=sha(Path(__file__)),n_specimens=n,split_sizes=[len(a),len(v),len(e)],data_seed=p.DATA_SEED,split_seed=p.SPLIT_SEED,source_split_seed=20261127,parameter_distribution=pc['parameter_distribution'],seeds=seeds,methods=METHODS,cases=CASES,mask=MASK.tolist(),steps=steps,batch_size=96,learning_rate=.002,training_noise=.1,validation_interval=50,force_scale=1000,solver_starts=[[12,.02],[45,.06],[110,.09]],solver_max_nfev=100,bootstrap_reps=10000,bootstrap_unadjusted=True,source_anchor_max_abs_seed_mean_delta_pp=anchor_max,source_anchor_within_0_001_pp=(None if anchor_max is None else anchor_max<=.001),checks=dict(origin_max_abs=float(abs(force[:,0]).max()),max_torque_residual=float(residual.max()),min_force_increment=float(np.diff(force,axis=1).min()),max_angle_increase=float(np.diff(angle,axis=1).max()),bisection_32_60_max_normalized_difference=bisect),environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,torch=torch.__version__,platform=platform.platform(),threads=1),output_sha256={x.name:sha(x) for x in sorted(out.iterdir())})
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(f'E09 B COMPLETE: {n} specimens; {len(training)} trained models; {len(df)} scores; {len(stats)} paired comparisons; elapsed {time.perf_counter()-start:.2f} s',flush=True)
    if anchor_max is not None: print('Source anchor max absolute seed-mean difference (pp):',anchor_max,flush=True)
    if anchor_max is not None and anchor_max>.001: print('WARNING: source anchor difference exceeds 0.001 pp; investigate before acceptance.',flush=True)
if __name__=='__main__': main()
