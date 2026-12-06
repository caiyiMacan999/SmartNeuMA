"""STEP10.4C: formal isolated reproduction and independent audit. Python 3.9+.
Place at STEP10.3 root; run without flags on the historical Windows stack.
--resume RUN_DIR reuses completed task outputs after checking recorded hashes.
"""
import os,sys, argparse, json, hashlib, datetime, uuid, shutil, zipfile, re, traceback
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
TOL=1e-4
TASKS={'E08-B2':('E08','e08_membrane_train_results',7500),'E08-B3':('E08-budget','e08_membrane_budget_results',2500),'E09':('E09','e09_crimp_train_results',95000)}
TIMING={'train_seconds','elapsed_seconds','seconds'}

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=True,allow_nan=False),encoding='utf-8')
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def npz(p):
    import numpy as np
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def check_config(a,b):
    x,y=load(a/'config.json'),load(b/'config.json')
    for k,h in x['output_sha256'].items():require(sha(a/k)==h,'Output hash mismatch '+k)
    require(set(x['output_sha256'])==set(y['output_sha256']),'Output list mismatch')
    skip={'output_sha256','elapsed_seconds','environment','python','numpy','scipy','torch','checks','source_anchor_max_abs_seed_mean_delta_pp'}
    require({k:v for k,v in x.items() if k not in skip}=={k:v for k,v in y.items() if k not in skip},'Protocol mismatch')
    return x

def delta(a,b,exact=False):
    import numpy as np
    a,b=np.asarray(a),np.asarray(b)
    require(a.shape==b.shape,'Shape mismatch')
    if a.dtype.kind not in 'fc' or b.dtype.kind not in 'fc':return {'status':'PASS' if np.array_equal(a,b) else 'REVIEW','exact':bool(np.array_equal(a,b)),'max_abs_difference':None}
    require(np.array_equal(np.isnan(a),np.isnan(b)) and not np.isinf(a).any() and not np.isinf(b).any(),'Invalid nonfinite pattern')
    m=float(np.max(np.abs(a-b)[~np.isnan(a)],initial=0.))
    return {'status':'PASS' if m<=(0. if exact else TOL) else 'REVIEW','exact':m==0.,'max_abs_difference':m}
def compare_csv(a,b):
    import pandas as pd
    x,y=pd.read_csv(a),pd.read_csv(b);require(x.shape==y.shape and list(x)==list(y),'CSV schema mismatch '+a.name)
    out={}
    for k in x:
        if k in TIMING:continue
        out[k]=delta(x[k].to_numpy(),y[k].to_numpy())
    return {'rows':len(x),'columns':out,'status':'PASS' if all(v['status']=='PASS' for v in out.values()) else 'REVIEW'}
def compare_npz(a,b):
    x,y=npz(a),npz(b);require(set(x)==set(y),'NPZ keys mismatch')
    exact={'noisy_observations','truth','loads','obs8','hidden','test','seeds','conditions','methods','solvers','coords','mask','test_rows','base','ka','theta0','kt','train','valid','obs','clean'}
    out={k:delta(x[k],y[k],k in exact) for k in x}
    return {'arrays':out,'status':'PASS' if all(v['status']=='PASS' for v in out.values()) else 'REVIEW'}
def metrics2(p,y,hidden):
    import numpy as np
    scale=np.max(np.abs(y),axis=-2);d=((p-y)/scale[...,None,:])**2
    g=p.reshape(-1,5,5,2);tol=1e-8
    return dict(hidden_nrmse_pct=100*np.sqrt(d[...,hidden,:].mean((-2,-1))),full_nrmse_pct=100*np.sqrt(d.mean((-2,-1))),negative=(p.min((-2,-1))<-tol).astype(int),own_monotonic_violation=((np.diff(g[:,:,:,0],axis=1).min((1,2))<-tol)|(np.diff(g[:,:,:,1],axis=2).min((1,2))<-tol)).astype(int),cross_monotonic_violation=((np.diff(g[:,:,:,0],axis=2).min((1,2))<-tol)|(np.diff(g[:,:,:,1],axis=1).min((1,2))<-tol)).astype(int),origin_abs_max=np.max(abs(p[:,0]),axis=-1))
def law2(loads,c):
    import numpy as np
    from scipy.special import expit
    x,y=(loads/.05).T; c=c[...,None,:]; t=x+y
    q=c[...,6]*t+c[...,7]*t**3
    return np.stack([c[...,0]*x*expit(np.clip(c[...,1]*(x-c[...,2]),-20,20))+q,c[...,3]*y*expit(np.clip(c[...,4]*(y-c[...,5]),-20,20))+q],axis=-1)
def independent(task,d,frozen):
    import numpy as np,pandas as pd
    q=npz(d/'predictions.npz');checks={};cfg=load(d/'config.json')
    def test(name,a,b,exact=False):checks[name]=delta(a,b,exact)
    if task!='E09':
        ds=npz(frozen/'e08_membrane_dataset_results/dataset.npz');p=q['predictions'];truth=q['truth'];test('truth',truth,ds['forces'][ds['test']],True)
        require(ds['forces'].shape==(1000,25,2) and np.isfinite(ds['forces']).all() and np.max(abs(ds['forces'][:,0]))<1e-12 and ds['residuals'].max()<1e-10,'Frozen FEM numerical gate')
        test('FEM_split',np.r_[ds['train'],ds['val'],ds['test']],np.random.default_rng(82029).permutation(1000),True)
        if task=='E08-B2':
            rng=np.random.default_rng(82028);par=np.stack([np.r_[rng.uniform(.6,2.),rng.uniform(.7,2.),rng.uniform(200,1800,2),rng.uniform(50,500),rng.uniform(.2,.55),rng.uniform(0,2*np.pi,2)] for _ in range(1000)])
            test('FEM_sample_parameters',ds['material_parameters'],par,True)
            require(len(np.unique(par,axis=0))==1000,'Duplicate FEM specimens')
            pilot=npz(frozen/'e08_membrane_pilot_results/pilot_arrays.npz');require(not np.any(np.all(par[:,None,:]==pilot['material_parameters'][None,:,:],axis=2)),'FEM pilot overlap')
            rng=np.random.default_rng(82030);qc=np.sort(np.concatenate([rng.choice(ds[k],n,replace=False) for k,n in [('train',12),('val',6),('test',6)]]));test('FEM_QC_selection',qc,ds['qc_specimens'],True)
            ref=ds['forces'][qc];mesh=100*np.sqrt((((ds['qc_coarse_forces']-ref)/np.max(abs(ref),axis=1)[:,None,:])**2).mean((1,2)));md=pd.read_csv(frozen/'e08_membrane_dataset_results/mesh_check.csv').set_index('specimen').loc[qc];test('FEM_mesh_check',mesh,md.mesh_nrmse_pct)
            require(mesh.max()<=2,'FEM mesh QC failed')
        for k in ('loads','obs8','hidden','test'):test(k,q[k],ds[k],True)
        if task=='E08-B2':
            expected=np.stack([np.stack([truth[:,q['obs8']]*(1+s*np.random.default_rng(int(seed)+2000).standard_normal((len(truth),8,2))) for s in (0,.1,.4)]) for seed in q['seeds']]);
            test('noise',q['noisy_observations'],expected,True)
            keys=pd.MultiIndex.from_product([q['seeds'],q['conditions'],q['methods'],q['test']],names=['seed','condition','model','specimen'])
            c=q['coefficients'];lo=np.array(cfg['low']);hi=np.array(cfg['high'])
            for mi in (0,2,3):
                v=c[:,:,mi];require(np.isfinite(v).all() and (v>=lo-1e-8).all() and (v<=hi+1e-8).all(),'Coefficient bounds');test('decoder_'+str(mi),law2(q['loads'],v),p[:,:,mi])
            v=c[:,:,4,:,:6];require((v>=0).all() and np.isnan(c[:,:,4,:,6:]).all() and np.isnan(c[:,:,1]).all(),'Coefficient missing-value policy')
            x,y=(q['loads']/.05).T;t=x+y;v=v[...,None,:];couple=v[...,4]*t+v[...,5]*t**3
            test('poly_decoder',np.stack([v[...,0]*x+v[...,1]*x**3+couple,v[...,2]*y+v[...,3]*y**3+couple],-1),p[:,:,4])
            constrained=[0,2,3,4]
        else:
            old=npz(frozen/'e08_membrane_train_results/predictions.npz');test('frozen_B2_inputs',q['noisy_observations'],old['noisy_observations'][:,2],True)
            for i,j in [(0,0),(1,2),(3,3)]:test('frozen_B2_prediction_'+str(i),p[:,i],old['predictions'][:,2,j],True)
            test('old_coefficients',q['old_coefficients'],old['coefficients'][:,2,[2,3]],True)
            for j,i in enumerate((2,4)):test('new_decoder_'+str(i),law2(q['loads'],q['new_coefficients'][:,j]),p[:,i])
            keys=pd.MultiIndex.from_product([q['seeds'],q['methods'],q['test']],names=['seed','model','specimen']);constrained=list(range(5))
            st=pd.read_csv(d/'start_records.csv');sol=pd.read_csv(d/'solver_records.csv').set_index(['model','seed','specimen']);require(len(st)==4000 and len(sol)==1000 and not st.duplicated(['model','seed','specimen','start']).any(),'Solver row count or keys')
            g=st.groupby(['model','seed','specimen']);selected=st[st.selected==1].set_index(['model','seed','specimen']).reindex(sol.index)
            require((g.size()==4).all() and (g.selected.sum()==1).all() and st.nfev.between(1,3000).all(),'Four-start budget violation')
            for k,a,b in [('selected_cost',selected.cost,sol.new_cost),('selected_minimum',g.cost.min().reindex(sol.index),sol.new_cost),('total_nfev',g.nfev.sum().reindex(sol.index),sol.new_total_nfev),('success',selected.success,sol.new_selected_success),('status',selected.status,sol.new_selected_status),('starts_success',g.success.sum().reindex(sol.index),sol.new_converged_starts),('start_index',selected.start,sol.new_selected_start)]:test(k,a,b,k not in ('selected_cost','selected_minimum'))
            # Independently evaluate selected observed objective with saved coefficients.
            for j,name in enumerate(q['solvers']):
                r=p[:,2+2*j][:,:,q['obs8']]-q['noisy_observations'];u=abs(r);cost=(.5*r*r if j==0 else np.where(u<=.05,.5*r*r,.05*(u-.025))).sum((-2,-1));idx=pd.MultiIndex.from_product([[name],q['seeds'],q['test']],names=sol.index.names);test('objective_'+str(j),cost.ravel(),sol.reindex(idx).new_cost)
            require((sol.cost_increased==0).all(),'Selected observed objective increased')
        flat=p.reshape(-1,25,2);y=np.broadcast_to(truth,p.shape).reshape(flat.shape);m=metrics2(flat,y,q['hidden']);s=pd.read_csv(d/'scores.csv').set_index(keys.names,verify_integrity=True).reindex(keys)
        for k,v in m.items():test('metric_'+k,v,s[k],k in ('negative','own_monotonic_violation','cross_monotonic_violation'))
        # Explicit discrete zero-origin and shape check, distinct from analytic proof.
        cp=np.take(p,constrained,axis=-4);cm=metrics2(cp.reshape(-1,25,2),np.broadcast_to(truth,cp.shape).reshape(-1,25,2),q['hidden'])
        require(all(not cm[k].any() for k in ('negative','own_monotonic_violation','cross_monotonic_violation','origin_abs_max')),'Constrained shape/origin violation')
        # Reciprocal cross increments of the symmetric coupling, at equal grid step.
        # F_x(x,y+h)-F_x(x,y) = F_y(x+h,y)-F_y(x,y) on matching cells.
        cg=cp.reshape(-1,5,5,2);a=np.diff(cg[:,:,:,0],axis=2)[:,:-1,:];b=np.diff(cg[:,:,:,1],axis=1)[:,:,:-1];test('discrete_cross_reciprocity',a,b)
        # Independently recreate bootstrap sampling and pair estimates from fresh scores.
        pair=pd.read_csv(d/'paired_bootstrap.csv');rng=np.random.default_rng(82031)
        frames=[]
        if task=='E08-B2':
            for condition in q['conditions']:
                si=rng.integers(0,5,(10000,5));ci=rng.integers(0,100,(10000,100));frame=s.reset_index();frame=frame[frame.condition==condition].pivot(index=['seed','specimen'],columns='model',values='hidden_nrmse_pct').reindex(pd.MultiIndex.from_product([q['seeds'],q['test']]))
                for _,r in pair[pair.condition==condition].iterrows():frames.append((r,frame.hard2d-frame[r.baseline],si,ci))
        else:
            for _ in range(3):si=rng.integers(0,5,(10000,5));ci=rng.integers(0,100,(10000,100))
            frame=s.reset_index().pivot(index=['seed','specimen'],columns='model',values='hidden_nrmse_pct').reindex(pd.MultiIndex.from_product([q['seeds'],q['test']]))
            for _,r in pair.iterrows():frames.append((r,frame[r.lhs]-frame[r.rhs],si,ci))
        for i,(r,v,si,ci) in enumerate(frames):
            v=v.to_numpy().reshape(5,100);lo,hi=np.quantile(v[si[:,:,None],ci[:,None,:]].mean((1,2)),[.025,.975]);test('bootstrap_'+str(i),[v.mean(),lo,hi],[r.mean_difference_pp,r.ci_low_pp,r.ci_high_pp])
    else:
        ds=npz(d/'dataset.npz');p=q['pred'];truth=q['clean'];mask=q['mask'];test('truth',truth,ds['force'][ds['test'],1:],True);test('test_rows',q['test_rows'],ds['test'],True)
        require(np.array_equal(np.r_[ds['train'],ds['valid'],ds['test']],np.random.default_rng(93003).permutation(2000)),'Crimp split mismatch')
        require(np.isfinite(ds['force']).all() and np.max(abs(ds['force'][:,0]))==0 and np.min(np.diff(ds['force'],axis=1))>=-1e-10 and ds['max_residual'].max()<1e-8,'Crimp physical gate')
        expected=[]
        for seed in q['seeds']:
            rng=np.random.default_rng(int(seed)+10000);g=rng.standard_normal(truth.shape)[:,mask];t=rng.standard_t(3,truth.shape)[:,mask]/np.sqrt(3);gain=rng.normal(size=(len(truth),1));x=truth[:,mask];expected.append(np.stack([x,x*(1+.1*g),x*(1+.4*g),x*(1+.1*t),x*(1+.1*gain)]))
        test('noise',q['obs'],np.stack(expected),True);h=np.setdiff1d(np.arange(15),mask);flat=p.reshape(-1,15);y=np.broadcast_to(truth,p.shape).reshape(flat.shape);sq=(flat-y)**2;peak=np.maximum(np.max(abs(y),axis=1),1e-9)
        keys=pd.MultiIndex.from_product([q['methods'],q['seeds'],q['cases'],np.arange(len(truth))],names=['method','seed','case','test_index']);s=pd.read_csv(d/'scores.csv.gz').set_index(keys.names,verify_integrity=True).reindex(keys)
        for k,v in dict(hidden_pct=100*np.sqrt(sq[:,h].mean(1))/peak,all_pct=100*np.sqrt(sq.mean(1))/peak,mse=sq.mean(1),max_pct=100*np.max(abs(flat-y),axis=1)/peak,negative=(flat<-1e-6).any(1),nonmonotone=(np.diff(flat,axis=1)<-1e-6).any(1)).items():test('metric_'+k,v,s[k],k in ('negative','nonmonotone'))
        require(not s.nonmonotone.any(),'Unexpected E09 discrete decrease');require(not s[s.model.isin(['hard','hard_huber','trf','trf_huber','pchip'])].negative.any(),'Constrained negative force')
        # Direct numerical fits must reconstruct the predictions stored for the selected coefficients.
        from scipy.special import expit
        sol=pd.read_csv(d/'solver_records.csv');require(len(sol)==10000 and not sol.duplicated(['model','seed','case','test_index']).any() and sol.total_nfev.between(1,300).all(),'Crimp solver budget/key mismatch')
        for name in ('trf','trf_huber'):
            ix=pd.MultiIndex.from_product([q['seeds'],q['cases'],np.arange(len(truth))],names=['seed','case','test_index']);r=sol[sol.model==name].set_index(ix.names).reindex(ix);c=r[['A','k','b']].to_numpy();require(np.isfinite(c).all() and (c[:,0]>=100).all() and (c[:,1]>=5).all() and (c[:,2]>=0).all() and (c[:,2]<=.1).all(),'Scalar coefficient bounds');dd=q['coords'];v=c[:,0,None]*dd*expit(np.clip(c[:,1,None]*(dd-c[:,2,None]),-20,20));test('scalar_decoder_'+name,v,p[list(q['methods']).index('no_train/'+name)].reshape(-1,15))
        # Verify saved oracle fits on the full target curves (not sparse predictions).
        o=pd.read_csv(d/'oracle.csv').sort_values('test_index');c=o[['A','k','b']].to_numpy();dd=q['coords'];v=c[:,0,None]*dd*expit(np.clip(c[:,1,None]*(dd-c[:,2,None]),-20,20));e=v-truth;peak=np.max(abs(truth),axis=1);test('oracle_full_error',100*np.sqrt((e*e).mean(1))/peak,o.full_fit_nrmse_pct);test('oracle_max_error',100*np.max(abs(e),axis=1)/peak,o.full_fit_max_pct)
        # Validate independent generator sample identities (no expensive solver rerun here).
        def sample(n,seed):
            rng=np.random.default_rng(seed);bk=np.exp(rng.uniform(np.log(100.),np.log(700.),(n,1)));bt=rng.uniform(15.,35.,(n,1));be=np.exp(rng.uniform(np.log(.04),np.log(.25),(n,1)));ka=bk*rng.uniform(.8,1.2,(n,64));theta=np.deg2rad(bt+rng.uniform(-5,5,(n,64)));kt=be*rng.uniform(.8,1.2,(n,64))*ka*(31*.5/32/2)**2;return np.concatenate((bk,bt,be),axis=1),ka,theta,kt
        base,ka,theta,kt=sample(2000,93002);pilot=sample(24,93001)[0];require(len(np.unique(base,axis=0))==2000 and not np.any(np.all(base[:,None,:]==pilot[None,:,:],axis=2)),'Crimp pilot overlap/duplicates')
        for k,x in [('base',base),('ka',ka),('theta0',theta),('kt',kt)]:test('sample_'+k,ds[k],x,True)
        require(all(np.isfinite(ds[k]).all() for k in ('base','ka','theta0','kt','energy','max_residual')) and cfg['checks']['bisection_32_60_max_normalized_difference']<1e-7 and cfg['checks']['max_angle_increase']<=1e-10,'Crimp bisection/angle gate');test('generator_residual',ds['max_residual'].max(),cfg['checks']['max_torque_residual'],True);test('generator_increment',np.diff(ds['force'],axis=1).min(),cfg['checks']['min_force_increment'],True)
        anchor=pd.read_csv(d/'source_anchor_check.csv');require(len(anchor)==200 and cfg['source_anchor_within_0_001_pp'] and anchor.mean_delta_pp.abs().max()<=.001,'Source anchor failed')
        pair=pd.read_csv(d/'paired_bootstrap.csv');require(len(pair)==56,'Bootstrap count');frame=s.reset_index()
        for i,r in pair.iterrows():
            pivot=frame[frame.case==r.case].pivot(index=['seed','test_index'],columns='method',values='hidden_pct');v=(pivot[r.left]-pivot[r.right]).unstack('test_index').loc[q['seeds']].to_numpy();rng=np.random.default_rng(int(r.bootstrap_seed));boot=[]
            for _ in range(40):
                si=rng.integers(5,size=(250,5,1));ci=rng.integers(200,size=(250,1,200));boot.extend(v[si,ci].mean((1,2)))
            lo,hi=np.quantile(boot,[.025,.975]);test('bootstrap_'+str(i),[v.mean(),lo,hi],[r.mean_delta_pp,r.ci_low,r.ci_high])
    # Independently aggregate fresh per-curve records (not merely compare stored summaries).
    if task=='E09':
        g=s.reset_index().groupby(['method','regime','model','seed','case'],as_index=False).agg(hidden_pct=('hidden_pct','mean'),all_pct=('all_pct','mean'),negative_fraction=('negative','mean'),nonmonotone_fraction=('nonmonotone','mean'));gkeys=['method','regime','model','seed','case'];sm=pd.read_csv(d/'seed_means.csv').set_index(gkeys).sort_index();g=g.set_index(gkeys).sort_index();require(g.index.equals(sm.index),'Seed mean keys');test('seed_means_recomputed',g.to_numpy(),sm[g.columns].to_numpy());ag=g.reset_index().groupby(['method','regime','model','case']).agg(hidden_mean=('hidden_pct','mean'),hidden_sd=('hidden_pct','std'),all_mean=('all_pct','mean'),negative_fraction=('negative_fraction','mean'),nonmonotone_fraction=('nonmonotone_fraction','mean')).sort_index();summ=pd.read_csv(d/'summary.csv').set_index(ag.index.names).sort_index();require(ag.index.equals(summ.index),'Summary keys');test('summary_recomputed',ag.to_numpy(),summ[ag.columns].to_numpy())
    else:
        cols=['hidden_nrmse_pct','full_nrmse_pct','negative','own_monotonic_violation','cross_monotonic_violation','origin_abs_max'];gkeys=['model','condition','seed'] if task=='E08-B2' else ['model','seed'];g=s.reset_index().groupby(gkeys)[cols].mean().sort_index();sm=pd.read_csv(d/'seed_means.csv').set_index(gkeys).sort_index();require(g.index.equals(sm.index),'Seed mean keys');test('seed_means_recomputed',g.to_numpy(),sm[cols].to_numpy());ag=g.reset_index().groupby(gkeys[:-1])[cols].agg(['mean','std']);ag.columns=['_'.join(k) for k in ag.columns];ag=ag.sort_index();summ=pd.read_csv(d/'summary.csv').set_index(gkeys[:-1]).sort_index();require(ag.index.equals(summ.index),'Summary keys');test('summary_recomputed',ag.to_numpy(),summ[ag.columns].to_numpy())
    return {'checks':checks,'predicted_values':int(p.size),'status':'PASS' if all(v['status']=='PASS' for v in checks.values()) else 'REVIEW'}

def table_audit(dirs,frozen):
    """Check all numeric body entries of the ten extension tables against final TeX."""
    import numpy as np,pandas as pd
    b2,b3,e9=[dirs[k] for k in TASKS];s2=pd.read_csv(b2/'summary.csv').set_index(['model','condition']);s3=pd.read_csv(b3/'summary.csv').set_index('model');s9=pd.read_csv(e9/'summary.csv').set_index(['method','case']);p2=pd.read_csv(b2/'paired_bootstrap.csv').set_index(['condition','baseline']);p3=pd.read_csv(b3/'paired_bootstrap.csv').set_index(['lhs','rhs']);p9=pd.read_csv(e9/'paired_bootstrap.csv').set_index(['case','left','right']);ss=pd.read_csv(b3/'solver_summary.csv').set_index('model');o2=pd.read_csv(b2/'oracle.csv');o9=pd.read_csv(e9/'oracle.csv');sc9=pd.read_csv(e9/'solver_records.csv');cfg9=load(e9/'config.json');pilot=load(frozen/'e08_membrane_pilot_results/config.json');ds=load(frozen/'e08_membrane_dataset_results/config.json');mesh=pd.read_csv(frozen/'e08_membrane_dataset_results/mesh_check.csv')
    models2=dict(zip(['SmartNeuMA-2D','Learned decoder','TRF-2D','Huber-TRF-2D','Polynomial-NNLS'],['hard2d','learned2d','trf2d','huber_trf2d','poly_nnls']))
    models9=dict(zip(['SmartNeuMA','SmartNeuMA-Huber','Shared-3','Shared-8','Soft-3','Attention','GNN','Transformer','TRF','Huber-TRF','PCHIP'],['hard','hard_huber','shared3','shared8','soft3','attention','gnn','transformer','trf','trf_huber','pchip']))
    regimes={'Transfer':'lattice','Retrained':'crimp','No training':'no_train'};cases=['clean','gauss10','gauss40','t10','gain10'];noise={'Clean':'clean','10\\%':'gauss10','40\\%':'gauss40'}
    def met2(model,case,key):return float(s2.loc[(model,case),key])
    def met9(regime,model,case,key):return float(s9.loc[(regime+'/'+model,case),key])
    def pair9(name):
        for k,v in regimes.items():
            if name.startswith(k+' '):return v+'/'+models9[name[len(k)+1:]]
        raise ValueError(name)
    def extract(text):
        text=text.replace('2,000','2000')
        # Scientific TeX mantissa x 10^n is one number.
        text=re.sub(r'([+-]?\d+(?:\.\d+)?)\\times10\^\{([+-]?\d+)\}',r'\1e\2',text)
        return re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',text)
    def rendered(value,token):
        if 'e' in token:
            mant,exp=token.split('e');prec=len(mant.partition('.')[2]);return format(float(value)/(10**int(exp)),'.'+str(prec)+'f')==mant
        prec=len(token.partition('.')[2]);return float(format(float(value),'.'+str(prec)+'f'))==float(token)
    audit=[]
    def add(label,i,col,values,text,source='fresh'):
        tokens=extract(text);require(len(tokens)==len(values),f'Table token mismatch {label} row {i} col {col}: {tokens} vs {values}')
        for j,(t,v) in enumerate(zip(tokens,values)):
            audit.append(dict(table=label,row=i,column=col,item=j+1,paper=t,recomputed=float(v),source=source,status='PASS' if rendered(v,t) else 'REVIEW'))
    for label,rows in TABLE_SPECS['rows'].items():
        for i,row in enumerate(rows,1):
            if label=='r2_biaxial':
                m=models2[row[0]]
                for j,c in enumerate(cases[:3],1):add(label,i,j,[met2(m,c,'hidden_nrmse_pct_mean'),met2(m,c,'hidden_nrmse_pct_std')],row[j])
                add(label,i,4,[100*met2(m,'gauss40','negative_mean')],row[4])
            elif label=='r2_biaxial_metrics':
                c=noise[row[0]];m=models2[row[1]];add(label,i,2,[met2(m,c,'full_nrmse_pct_mean'),met2(m,c,'full_nrmse_pct_std')],row[2])
                for j,k in enumerate(('negative_mean','own_monotonic_violation_mean','cross_monotonic_violation_mean'),3):add(label,i,j,[100*met2(m,c,k)],row[j])
                if m!='hard2d':add(label,i,6,p2.loc[(c,m),['ci_low_pp','ci_high_pp']].tolist(),row[6])
            elif label=='r2_biaxial_budget':
                m=models2[row[0]];budget=int(row[1]);tag='old' if budget==300 else 'new';name=m+'_'+str(budget);r=s3.loc[name];sol=ss.loc[m]
                add(label,i,1,[300 if tag=='old' else 3000],row[1]);add(label,i,2,[r.hidden_nrmse_pct_mean,r.hidden_nrmse_pct_std],row[2]);add(label,i,3,[sol[tag+'_selected_success'],sol.records],row[3]);add(label,i,4,[sol[tag+'_all_starts_failed']],row[4]);add(label,i,5,[sol[tag+'_mean_total_nfev']],row[5]);add(label,i,6,p3.loc[('hard2d',name),['ci_low_pp','ci_high_pp']].tolist(),row[6])
            elif label=='r2_biaxial_diag':
                values=[[pilot['patch_max_abs']],[pilot['mesh_max_pct']],[mesh.mesh_nrmse_pct.mean(),mesh.mesh_nrmse_pct.max()],[ds['max_residual']],[pilot['v1_design_oracle_max_pct']],[pilot['v2_check_oracle_max_pct']],[pilot['v2_check_eight_pair_max_pct']],[o2.sigmoid_full_fit_nrmse_pct.mean(),o2.sigmoid_full_fit_nrmse_pct.max()],[o2.poly_full_fit_nrmse_pct.mean(),o2.poly_full_fit_nrmse_pct.max()]]
                add(label,i,2,values[i-1],row[2],'frozen FEM/pilot' if i<=7 else 'fresh')
            elif label=='r2_crimp_accuracy':
                m=models9[row[0]];direct=m in ('trf','trf_huber','pchip')
                for j,(r,c) in enumerate([('lattice','gauss10'),('lattice','gauss40'),('crimp','gauss10'),('crimp','gauss40')],1):
                    if direct and j>2:require(row[j]=='Same','Direct reference not shared');continue
                    r='no_train' if direct else r;add(label,i,j,[met9(r,m,c,'hidden_mean'),met9(r,m,c,'hidden_sd')],row[j])
            elif label=='r2_crimp_all':
                r=regimes[row[0]];m=models9[row[1]]
                for j,c in enumerate(cases,2):add(label,i,j,[met9(r,m,c,'hidden_mean'),met9(r,m,c,'hidden_sd')],row[j])
            elif label=='r2_crimp_shape':
                r=regimes[row[0]];m=models9[row[1]]
                for j,(c,k,scale) in enumerate([('gauss10','all_mean',1),('gauss40','all_mean',1),('gauss10','negative_fraction',100),('gauss40','negative_fraction',100)],2):add(label,i,j,[scale*met9(r,m,c,k)],row[j])
            elif label.startswith('r2_crimp_ci'):
                c='gauss10' if label.endswith('14') else 'gauss40';r=p9.loc[(c,pair9(row[0]),pair9(row[1]))];add(label,i,2,[r.mean_delta_pp],row[2]);add(label,i,3,[r.ci_low,r.ci_high],row[3])
            elif label=='r2_crimp_diag':
                checks=cfg9['checks'];trf=sc9[(sc9.case=='gauss40')&(sc9.model=='trf')];huber=sc9[(sc9.case=='gauss40')&(sc9.model=='trf_huber')];v=[[cfg9['n_specimens']],[checks['origin_max_abs']],[checks['max_torque_residual']],[checks['min_force_increment']],[checks['bisection_32_60_max_normalized_difference']],[o9.full_fit_nrmse_pct.mean(),o9.full_fit_nrmse_pct.max()],[trf.selected_success.sum(),len(trf)],[huber.selected_success.sum(),len(huber)]];add(label,i,1,v[i-1],row[1])
    # Check the five origin-excluded values explicitly reported in the main narrative.
    q=npz(b2/'predictions.npz');h=q['hidden'][q['hidden']!=0];p=q['predictions'][:,2];y=q['truth'];a=100*np.sqrt((((p-y)/np.max(abs(y),axis=1)[:,None,:])**2)[...,h,:].mean((-2,-1)));origin=a.mean((0,2));expected=['7.814','8.948','10.603','10.541','8.986'];narrative=[{'model':str(m),'paper':t,'recomputed':float(v),'status':'PASS' if rendered(v,t) else 'REVIEW'} for m,t,v in zip(q['methods'],expected,origin)]
    # Compare the two budget-change footnote contrasts, not the hard-minus-solver contrast.
    budget_notes=[]
    for m,expected in [('trf2d',['0.000212','-0.000055','0.000823']),('huber_trf2d',['0.000862','0.000068','0.002339'])]:
        r=p3.loc[(m+'_3000',m+'_300')];vals=r[['mean_difference_pp','ci_low_pp','ci_high_pp']].tolist();budget_notes.append({'solver':m,'paper':expected,'recomputed':vals,'status':'PASS' if all(rendered(v,t) for v,t in zip(vals,expected)) else 'REVIEW'})
    return audit,{'table_entries':len(audit),'tables':len(TABLE_SPECS['rows']),'table_mismatches':sum(a['status']!='PASS' for a in audit),'origin_excluded':narrative,'budget_footnotes':budget_notes,'source_sha256':TABLE_SPECS['hashes'],'status':'PASS' if all(a['status']=='PASS' for a in audit+narrative+budget_notes) else 'REVIEW'}

def audit_task(task,actual,frozen):
    folder=TASKS[task][1];ref=frozen/folder;cfg=check_config(actual,ref);files={}
    for k in cfg['output_sha256']:
        if k.endswith('.npz'):files[k]=compare_npz(actual/k,ref/k)
        elif '.csv' in k:files[k]=compare_csv(actual/k,ref/k)
        else:raise RuntimeError('Unhandled file '+k)
    rowfile='scores.csv.gz' if task=='E09' else 'scores.csv';require(files[rowfile]['rows']==TASKS[task][2],'Wrong formal row count')
    indep=independent(task,actual,frozen)
    return {'files':files,'independent':indep,'status':'PASS' if all(v['status']=='PASS' for v in [*files.values(),indep]) else 'REVIEW'}

def main():
    import pandas as pd
    from check_environment import check
    import run_reproduction as rr
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--resume',type=Path);args=ap.parse_args()
    env=check();require(env['profile']=='historical-training-stack' and env['platform']=='Windows' and env['python']=='3.9.25','Use the accepted peml Windows environment; no package upgrade.')
    rr.verify();frozen=ROOT/'repro';inputs=rr.verified_inputs()
    if args.resume:
        batch=args.resume.resolve();require((ROOT/'runs').resolve() in batch.parents and batch.name.startswith('STEP10_4C_') and (batch/'batch.json').is_file(),'Not a STEP10.4C run');prev=load(batch/'batch.json');require(prev['script_sha256']==sha(Path(__file__)) and prev['environment']==env,'Resume script/environment mismatch')
    else:
        batch=ROOT/'runs'/('STEP10_4C_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);batch.mkdir(parents=True);save(batch/'batch.json',{'script_sha256':sha(Path(__file__)),'environment':env})
    print('Batch folder:',batch,flush=True);reports={};dirs={}
    for task,(taskid,folder,n) in TASKS.items():
        dest=batch/task
        try:
            completed=dest/'completed.json'
            if completed.exists():
                meta=load(completed);require(meta['task']==task,'Resume task mismatch');require(all(sha(dest/'output'/k)==v for k,v in meta['output_sha256'].items()),'Resume output changed');print(task,'reuse completed output; no retraining',flush=True)
            else:
                if dest.exists():
                    # Preserve incomplete run; never delete evidence or reuse partial output.
                    dest.rename(batch/(task+'_incomplete_'+uuid.uuid4().hex[:6]))
                rr.execute(taskid,'full',dest,inputs,None)
                save(completed,{'task':task,'output_sha256':{p.name:sha(p) for p in sorted((dest/'output').iterdir()) if p.is_file()}})
            dirs[task]=dest/'output';reports[task]=audit_task(task,dirs[task],frozen);print(task,reports[task]['status'],'rows',n,'prediction values',reports[task]['independent']['predicted_values'],flush=True)
        except Exception as e:
            reports[task]={'status':'FAIL','error':str(e)};print(task,'FAIL',str(e),flush=True)
            with (batch/'errors.log').open('a',encoding='utf-8') as f:f.write(task+'\n'+traceback.format_exc()+'\n')
        save(batch/'audit.json',{'tasks':reports,'environment':env})
    extra={}
    if len(dirs)==3:
        try:
            a=npz(dirs['E08-B2']/'predictions.npz');b=npz(dirs['E08-B3']/'predictions.npz');cross={str(i):delta(a['predictions'][:,2,j],b['predictions'][:,i]) for i,j in [(0,0),(1,2),(3,3)]};extra['fresh_B2_vs_budget_reference']={'checks':cross,'status':'PASS' if all(v['status']=='PASS' for v in cross.values()) else 'REVIEW'}
            rows,tables=table_audit(dirs,frozen);pd.DataFrame(rows).to_csv(batch/'manuscript_table_audit.csv',index=False);extra['tables']=tables;print('Table audit:',tables['tables'],'tables;',tables['table_entries'],'entries;',tables['table_mismatches'],'mismatches',tables['status'],flush=True)
        except Exception as e:extra['cross_table']={'status':'FAIL','error':str(e)};print('Cross/table FAIL:',e,flush=True)
    else:extra['cross_table']={'status':'FAIL','error':'Missing task outputs'}
    try:rr.verify();integrity='PASS'
    except Exception as e:integrity='FAIL';extra['integrity']={'status':'FAIL','error':str(e)}
    states=[x['status'] for x in [*reports.values(),*extra.values()]];status='FAIL' if 'FAIL' in states else 'REVIEW' if 'REVIEW' in states else 'PASS'
    save(batch/'audit.json',{'tasks':reports,'extra':extra,'environment':env,'frozen_integrity':integrity,'status':status,'script_sha256':sha(Path(__file__))})
    output=batch/'STEP10_4C_acceptance.zip';tmp=batch/'acceptance.tmp';
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in ('batch.json','audit.json','errors.log','manuscript_table_audit.csv'):
            if (batch/name).is_file():z.write(batch/name,name)
        for task in TASKS:
            d=batch/task
            for name in ('run.log','completed.json'):
                if (d/name).is_file():z.write(d/name,task+'/'+name)
            if (d/'output').exists():
                for p in sorted((d/'output').iterdir()):
                    if p.is_file():z.write(p,task+'/output/'+p.name)
        z.write(Path(__file__),'audit_extensions.py')
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'Acceptance ZIP CRC failure')
    if output.exists():output.rename(batch/('acceptance_previous_'+uuid.uuid4().hex[:6]+'.zip'))
    tmp.replace(output);print('STEP10.4C AUDIT:',status,flush=True);print('UPLOAD:',output,flush=True)
    return 0 if status=='PASS' else 1

TABLE_SPECS={'hashes': {'main.tex': '1f8dc9e4f1dae2a0e4824cc5abbff7b70d00e6e96077ce85e489e26d0f674a22', 'supplementary.tex': '67b96cf8b6066705ede371973a31a6e452f9bbe485cc15b9277714b83359116f'}, 'rows': {'r2_biaxial': [['SmartNeuMA-2D', '$2.378\\pm 0.093$', '$3.065\\pm 0.107$', '$7.580\\pm 0.549$', '0.0'], ['Learned decoder', '$5.629\\pm 0.973$', '$5.945\\pm 0.847$', '$9.189\\pm 0.624$', '95.8'], ['TRF-2D', '$0.388\\pm 0.000$', '$3.017\\pm 0.146$', '$10.286\\pm 0.198$', '0.0'], ['Huber-TRF-2D', '$0.388\\pm 0.000$', '$3.005\\pm 0.156$', '$10.226\\pm 0.329$', '0.0'], ['Polynomial-NNLS', '$0.011\\pm 0.000$', '$2.523\\pm 0.083$', '$8.718\\pm 0.239$', '0.0']], 'r2_crimp_accuracy': [['SmartNeuMA', '$6.682\\pm 0.394$', '$12.748\\pm 0.443$', '$5.418\\pm 0.205$', '$12.066\\pm 0.408$'], ['SmartNeuMA-Huber', '$6.637\\pm 0.467$', '$13.229\\pm 0.605$', '$4.307\\pm 0.152$', '$12.406\\pm 0.621$'], ['Shared-3', '$7.024\\pm 0.371$', '$13.300\\pm 0.408$', '$6.085\\pm 0.566$', '$13.535\\pm 0.665$'], ['Shared-8', '$7.376\\pm 0.094$', '$13.560\\pm 0.355$', '$6.720\\pm 0.456$', '$13.845\\pm 0.449$'], ['Soft-3', '$7.036\\pm 0.273$', '$13.198\\pm 0.434$', '$5.999\\pm 0.458$', '$12.655\\pm 0.462$'], ['Attention', '$4.977\\pm 0.319$', '$11.692\\pm 0.518$', '$4.553\\pm 0.309$', '$11.945\\pm 0.531$'], ['GNN', '$7.090\\pm 0.358$', '$12.253\\pm 0.509$', '$7.807\\pm 0.383$', '$13.285\\pm 0.431$'], ['Transformer', '$7.392\\pm 0.619$', '$12.893\\pm 0.568$', '$7.371\\pm 0.241$', '$13.336\\pm 0.627$'], ['TRF', '$3.575\\pm 0.105$', '$13.163\\pm 0.457$', 'Same', 'Same'], ['Huber-TRF', '$3.597\\pm 0.117$', '$13.613\\pm 0.436$', 'Same', 'Same'], ['PCHIP', '$3.649\\pm 0.128$', '$13.625\\pm 0.385$', 'Same', 'Same']], 'r2_biaxial_diag': [['Homogeneous patch test (pilot)', 'Max. abs. error', '$1.11\\times10^{-16}$'], ['Pilot mesh comparison (12)', 'Max. NRMSE (\\%)', '0.066260'], ['Formal mesh comparison (24)', 'Mean / max. NRMSE (\\%)', '0.017119 / 0.046551'], ['Formal FE states (25,000)', 'Max. free-DOF residual', '$10.00\\times10^{-11}$'], ['V1 design pilot (6)', 'Max. full-fit NRMSE (\\%)', '7.966474'], ['V2 check pilot (6)', 'Max. full-fit NRMSE (\\%)', '0.490355'], ['V2 check pilot (6)', 'Max. sparse clean NRMSE (\\%)', '0.536955'], ['V2 sigmoid (100 test specimens)', 'Mean / max. full-fit NRMSE (\\%)', '0.357657 / 0.670252'], ['Polynomial (100 test specimens)', 'Mean / max. full-fit NRMSE (\\%)', '0.010560 / 0.031085']], 'r2_biaxial_metrics': [['Clean', 'SmartNeuMA-2D', '$2.663\\pm 0.122$', '0.0', '0.0', '0.0', '--'], ['Clean', 'Learned decoder', '$5.496\\pm 0.778$', '98.0', '0.0', '3.8', '[-4.031, -2.419]'], ['Clean', 'TRF-2D', '$0.378\\pm 0.000$', '0.0', '0.0', '0.0', '[1.797, 2.191]'], ['Clean', 'Huber-TRF-2D', '$0.378\\pm 0.000$', '0.0', '0.0', '0.0', '[1.797, 2.191]'], ['Clean', 'Polynomial-NNLS', '$0.011\\pm 0.000$', '0.0', '0.0', '0.0', '[2.168, 2.576]'], ['10\\%', 'SmartNeuMA-2D', '$3.477\\pm 0.136$', '0.0', '0.0', '0.0', '--'], ['10\\%', 'Learned decoder', '$5.879\\pm 0.676$', '98.0', '0.0', '3.6', '[-3.561, -2.188]'], ['10\\%', 'TRF-2D', '$3.280\\pm 0.144$', '0.0', '0.0', '0.0', '[-0.196, 0.281]'], ['10\\%', 'Huber-TRF-2D', '$3.271\\pm 0.152$', '0.0', '0.0', '0.0', '[-0.188, 0.294]'], ['10\\%', 'Polynomial-NNLS', '$2.869\\pm 0.099$', '0.0', '0.0', '0.0', '[0.347, 0.735]'], ['40\\%', 'SmartNeuMA-2D', '$8.691\\pm 0.666$', '0.0', '0.0', '0.0', '--'], ['40\\%', 'Learned decoder', '$9.516\\pm 0.537$', '95.8', '0.0', '2.4', '[-2.159, -1.100]'], ['40\\%', 'TRF-2D', '$11.325\\pm 0.259$', '0.0', '0.0', '0.0', '[-3.250, -2.129]'], ['40\\%', 'Huber-TRF-2D', '$11.338\\pm 0.333$', '0.0', '0.0', '0.0', '[-3.293, -1.963]'], ['40\\%', 'Polynomial-NNLS', '$10.102\\pm 0.338$', '0.0', '0.0', '0.0', '[-1.531, -0.682]']], 'r2_biaxial_budget': [['TRF-2D', '300', '$10.286338\\pm 0.197919$', '461/500', '24', '244.96', '[-3.250, -2.129]'], ['TRF-2D', '3000', '$10.286550\\pm 0.198060$', '500/500', '0', '867.01', '[-3.250, -2.129]'], ['Huber-TRF-2D', '300', '$10.226094\\pm 0.329430$', '439/500', '37', '265.73', '[-3.293, -1.963]'], ['Huber-TRF-2D', '3000', '$10.226957\\pm 0.329837$', '496/500', '0', '930.30', '[-3.293, -1.964]']], 'r2_crimp_all': [['Transfer', 'SmartNeuMA', '$5.617\\pm 0.398$', '$6.682\\pm 0.394$', '$12.748\\pm 0.443$', '$6.376\\pm 0.481$', '$7.492\\pm 0.473$'], ['Transfer', 'SmartNeuMA-Huber', '$5.530\\pm 0.494$', '$6.637\\pm 0.467$', '$13.229\\pm 0.605$', '$6.290\\pm 0.552$', '$7.448\\pm 0.530$'], ['Transfer', 'Shared-3', '$6.036\\pm 0.445$', '$7.024\\pm 0.371$', '$13.300\\pm 0.408$', '$6.722\\pm 0.418$', '$7.810\\pm 0.341$'], ['Transfer', 'Shared-8', '$6.405\\pm 0.196$', '$7.376\\pm 0.094$', '$13.560\\pm 0.355$', '$7.062\\pm 0.254$', '$8.131\\pm 0.258$'], ['Transfer', 'Soft-3', '$6.051\\pm 0.249$', '$7.036\\pm 0.273$', '$13.198\\pm 0.434$', '$6.744\\pm 0.136$', '$7.828\\pm 0.284$'], ['Transfer', 'Attention', '$3.806\\pm 0.258$', '$4.977\\pm 0.319$', '$11.692\\pm 0.518$', '$4.701\\pm 0.374$', '$5.978\\pm 0.355$'], ['Transfer', 'GNN', '$6.358\\pm 0.374$', '$7.090\\pm 0.358$', '$12.253\\pm 0.509$', '$6.925\\pm 0.458$', '$8.003\\pm 0.413$'], ['Transfer', 'Transformer', '$6.581\\pm 0.576$', '$7.392\\pm 0.619$', '$12.893\\pm 0.568$', '$7.145\\pm 0.524$', '$8.206\\pm 0.471$'], ['Retrained', 'SmartNeuMA', '$4.291\\pm 0.222$', '$5.418\\pm 0.205$', '$12.066\\pm 0.408$', '$5.106\\pm 0.158$', '$6.245\\pm 0.131$'], ['Retrained', 'SmartNeuMA-Huber', '$2.763\\pm 0.247$', '$4.307\\pm 0.152$', '$12.406\\pm 0.621$', '$3.898\\pm 0.108$', '$5.149\\pm 0.259$'], ['Retrained', 'Shared-3', '$4.848\\pm 0.660$', '$6.085\\pm 0.566$', '$13.535\\pm 0.665$', '$5.765\\pm 0.553$', '$6.792\\pm 0.393$'], ['Retrained', 'Shared-8', '$5.596\\pm 0.581$', '$6.720\\pm 0.456$', '$13.845\\pm 0.449$', '$6.428\\pm 0.507$', '$7.410\\pm 0.441$'], ['Retrained', 'Soft-3', '$4.964\\pm 0.453$', '$5.999\\pm 0.458$', '$12.655\\pm 0.462$', '$5.713\\pm 0.460$', '$6.824\\pm 0.285$'], ['Retrained', 'Attention', '$3.174\\pm 0.334$', '$4.553\\pm 0.309$', '$11.945\\pm 0.531$', '$4.269\\pm 0.403$', '$5.597\\pm 0.372$'], ['Retrained', 'GNN', '$7.091\\pm 0.449$', '$7.807\\pm 0.383$', '$13.285\\pm 0.431$', '$7.623\\pm 0.517$', '$8.622\\pm 0.527$'], ['Retrained', 'Transformer', '$6.565\\pm 0.270$', '$7.371\\pm 0.241$', '$13.336\\pm 0.627$', '$7.178\\pm 0.330$', '$8.242\\pm 0.285$'], ['No training', 'TRF', '$0.525\\pm 0.000$', '$3.575\\pm 0.105$', '$13.163\\pm 0.457$', '$2.953\\pm 0.112$', '$4.083\\pm 0.166$'], ['No training', 'Huber-TRF', '$0.525\\pm 0.000$', '$3.597\\pm 0.117$', '$13.613\\pm 0.436$', '$2.923\\pm 0.091$', '$4.083\\pm 0.166$'], ['No training', 'PCHIP', '$0.240\\pm 0.000$', '$3.649\\pm 0.128$', '$13.625\\pm 0.385$', '$2.980\\pm 0.123$', '$3.929\\pm 0.170$']], 'r2_crimp_shape': [['Transfer', 'SmartNeuMA', '6.958', '13.365', '0.0', '0.0'], ['Transfer', 'SmartNeuMA-Huber', '6.898', '13.912', '0.0', '0.0'], ['Transfer', 'Shared-3', '7.205', '13.849', '31.2', '37.6'], ['Transfer', 'Shared-8', '7.540', '14.101', '38.1', '43.6'], ['Transfer', 'Soft-3', '7.245', '13.747', '26.1', '32.0'], ['Transfer', 'Attention', '5.208', '12.407', '35.4', '46.3'], ['Transfer', 'GNN', '7.468', '12.812', '59.6', '55.8'], ['Transfer', 'Transformer', '7.695', '13.409', '43.5', '44.6'], ['Retrained', 'SmartNeuMA', '5.649', '12.777', '0.0', '0.0'], ['Retrained', 'SmartNeuMA-Huber', '4.580', '13.316', '0.0', '0.0'], ['Retrained', 'Shared-3', '6.061', '14.010', '88.3', '78.1'], ['Retrained', 'Shared-8', '6.639', '14.283', '93.5', '81.6'], ['Retrained', 'Soft-3', '6.064', '13.174', '90.9', '87.1'], ['Retrained', 'Attention', '4.717', '12.666', '49.4', '59.4'], ['Retrained', 'GNN', '7.664', '13.555', '98.8', '92.0'], ['Retrained', 'Transformer', '7.285', '13.641', '96.6', '87.1'], ['No training', 'TRF', '3.891', '14.035', '0.0', '0.0'], ['No training', 'Huber-TRF', '3.922', '14.583', '0.0', '0.0'], ['No training', 'PCHIP', '4.198', '15.494', '0.0', '0.0']], 'r2_crimp_ci14': [['Transfer SmartNeuMA', 'Transfer SmartNeuMA-Huber', '0.045', '[-0.334, 0.477]'], ['Transfer SmartNeuMA', 'Transfer Shared-3', '-0.341', '[-0.987, 0.259]'], ['Transfer SmartNeuMA', 'Transfer Shared-8', '-0.694', '[-1.085, -0.321]'], ['Transfer SmartNeuMA', 'Transfer Soft-3', '-0.353', '[-0.699, 0.031]'], ['Transfer SmartNeuMA', 'Transfer Attention', '1.705', '[1.323, 2.072]'], ['Transfer SmartNeuMA', 'Transfer GNN', '-0.408', '[-0.891, 0.081]'], ['Transfer SmartNeuMA', 'Transfer Transformer', '-0.710', '[-1.104, -0.321]'], ['Retrained SmartNeuMA', 'Retrained SmartNeuMA-Huber', '1.111', '[0.810, 1.448]'], ['Retrained SmartNeuMA', 'Retrained Shared-3', '-0.667', '[-1.148, -0.233]'], ['Retrained SmartNeuMA', 'Retrained Shared-8', '-1.302', '[-1.701, -0.933]'], ['Retrained SmartNeuMA', 'Retrained Soft-3', '-0.581', '[-0.931, -0.201]'], ['Retrained SmartNeuMA', 'Retrained Attention', '0.865', '[0.452, 1.258]'], ['Retrained SmartNeuMA', 'Retrained GNN', '-2.388', '[-2.896, -1.851]'], ['Retrained SmartNeuMA', 'Retrained Transformer', '-1.952', '[-2.360, -1.521]'], ['Transfer SmartNeuMA', 'No training TRF', '3.107', '[2.479, 3.761]'], ['Transfer SmartNeuMA', 'No training Huber-TRF', '3.086', '[2.475, 3.728]'], ['Transfer SmartNeuMA', 'No training PCHIP', '3.033', '[2.377, 3.746]'], ['Retrained SmartNeuMA', 'No training TRF', '1.843', '[1.387, 2.353]'], ['Retrained SmartNeuMA', 'No training Huber-TRF', '1.822', '[1.378, 2.330]'], ['Retrained SmartNeuMA', 'No training PCHIP', '1.769', '[1.251, 2.345]'], ['Retrained SmartNeuMA', 'Transfer SmartNeuMA', '-1.264', '[-1.778, -0.745]'], ['Retrained SmartNeuMA-Huber', 'Transfer SmartNeuMA-Huber', '-2.330', '[-2.816, -1.818]'], ['Retrained Shared-3', 'Transfer Shared-3', '-0.938', '[-1.333, -0.555]'], ['Retrained Shared-8', 'Transfer Shared-8', '-0.656', '[-0.987, -0.267]'], ['Retrained Soft-3', 'Transfer Soft-3', '-1.036', '[-1.562, -0.597]'], ['Retrained Attention', 'Transfer Attention', '-0.425', '[-0.610, -0.228]'], ['Retrained GNN', 'Transfer GNN', '0.716', '[0.438, 1.023]'], ['Retrained Transformer', 'Transfer Transformer', '-0.021', '[-0.630, 0.591]']], 'r2_crimp_ci15': [['Transfer SmartNeuMA', 'Transfer SmartNeuMA-Huber', '-0.481', '[-0.841, -0.069]'], ['Transfer SmartNeuMA', 'Transfer Shared-3', '-0.552', '[-1.102, -0.020]'], ['Transfer SmartNeuMA', 'Transfer Shared-8', '-0.812', '[-1.292, -0.362]'], ['Transfer SmartNeuMA', 'Transfer Soft-3', '-0.450', '[-0.790, -0.011]'], ['Transfer SmartNeuMA', 'Transfer Attention', '1.056', '[0.614, 1.499]'], ['Transfer SmartNeuMA', 'Transfer GNN', '0.495', '[-0.044, 1.075]'], ['Transfer SmartNeuMA', 'Transfer Transformer', '-0.145', '[-0.556, 0.332]'], ['Retrained SmartNeuMA', 'Retrained SmartNeuMA-Huber', '-0.339', '[-0.838, 0.116]'], ['Retrained SmartNeuMA', 'Retrained Shared-3', '-1.469', '[-1.830, -1.103]'], ['Retrained SmartNeuMA', 'Retrained Shared-8', '-1.779', '[-2.225, -1.338]'], ['Retrained SmartNeuMA', 'Retrained Soft-3', '-0.589', '[-0.847, -0.350]'], ['Retrained SmartNeuMA', 'Retrained Attention', '0.122', '[-0.302, 0.560]'], ['Retrained SmartNeuMA', 'Retrained GNN', '-1.219', '[-1.759, -0.665]'], ['Retrained SmartNeuMA', 'Retrained Transformer', '-1.270', '[-1.786, -0.773]'], ['Transfer SmartNeuMA', 'No training TRF', '-0.415', '[-0.978, 0.175]'], ['Transfer SmartNeuMA', 'No training Huber-TRF', '-0.865', '[-1.458, -0.233]'], ['Transfer SmartNeuMA', 'No training PCHIP', '-0.877', '[-1.584, -0.152]'], ['Retrained SmartNeuMA', 'No training TRF', '-1.096', '[-1.567, -0.601]'], ['Retrained SmartNeuMA', 'No training Huber-TRF', '-1.547', '[-2.148, -0.889]'], ['Retrained SmartNeuMA', 'No training PCHIP', '-1.558', '[-2.173, -0.920]'], ['Retrained SmartNeuMA', 'Transfer SmartNeuMA', '-0.681', '[-1.082, -0.270]'], ['Retrained SmartNeuMA-Huber', 'Transfer SmartNeuMA-Huber', '-0.823', '[-1.311, -0.309]'], ['Retrained Shared-3', 'Transfer Shared-3', '0.236', '[-0.182, 0.689]'], ['Retrained Shared-8', 'Transfer Shared-8', '0.285', '[-0.009, 0.601]'], ['Retrained Soft-3', 'Transfer Soft-3', '-0.543', '[-0.937, -0.201]'], ['Retrained Attention', 'Transfer Attention', '0.253', '[0.029, 0.496]'], ['Retrained GNN', 'Transfer GNN', '1.032', '[0.700, 1.417]'], ['Retrained Transformer', 'Transfer Transformer', '0.443', '[-0.140, 1.045]']], 'r2_crimp_diag': [['Formal specimens', '2,000'], ['Origin maximum absolute force', '0.0'], ['Maximum torque residual', '2.276e-14'], ['Minimum adjacent force increment', '1.862072'], ['32/60 bisection normalized difference', '4.426e-11'], ['Full-information fit mean / max NRMSE (\\%)', '0.477151 / 3.091745'], ['TRF selected success at 40\\%', '998/1000'], ['Huber-TRF selected success at 40\\%', '998/1000']]}}

if __name__=="__main__": raise SystemExit(main())
