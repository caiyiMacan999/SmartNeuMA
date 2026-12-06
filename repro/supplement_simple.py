"""E03: simple amortized estimators, matched sparse protocol and a separate dense-supervised reference."""
import benchmark as b
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def affine_models(mask, train_y, valid_y, seed, quick):
    # Same decoder, scaling, noisy observation loss, batch size, and optimizer as hard.
    torch.manual_seed(seed)
    model = b.Estimator('hard', mask)
    model.encoder = nn.Linear(len(mask), 3)
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    rng = np.random.default_rng(seed+1000)
    x = b.t(train_y[:,mask]*(1+.1*rng.standard_normal((len(train_y),len(mask)))))
    xv = b.t(valid_y[:,mask]*(1+.1*rng.standard_normal((len(valid_y),len(mask)))))
    best = float('inf'); state = None; chosen = None; snapshots = {}
    limits = (5,10) if quick else (450,2000)
    for step in range(1,limits[-1]+1):
        obs = x[rng.integers(0,len(x),96)]
        pred,aux = model(obs)
        loss = b.error_loss(pred,obs,mask,aux,'hard')[0]
        opt.zero_grad(); loss.backward(); opt.step()
        if step%50==0 or step in limits:
            with torch.no_grad():
                pred,aux=model(xv)
                score=b.error_loss(pred,xv,mask,aux,'hard')[0].item()
            if score<best:
                best=score; chosen=step; state={k:w.detach().clone() for k,w in model.state_dict().items()}
        if step in limits:
            m=b.Estimator('hard',mask); m.encoder=nn.Linear(len(mask),3)
            m.load_state_dict(state); m.eval()
            snapshots[step]=(m,chosen,best)
    return snapshots


def ridge_fit(x,y,lam):
    # Center training values; intercept is unpenalized. Ridge objective is mean squared error + lambda*||W||^2.
    mx=x.mean(0); my=y.mean(0); xc=x-mx; yc=y-my
    if lam==0:
        w=np.linalg.lstsq(xc,yc,rcond=None)[0]
    else:
        w=np.linalg.solve(xc.T@xc+len(x)*lam*np.eye(x.shape[1]),xc.T@yc)
    return w,my-mx@w


def ridge_models(mask, train_y, valid_y, seed):
    rng=np.random.default_rng(seed+1000)
    x=train_y[:,mask]*(1+.1*rng.standard_normal((len(train_y),len(mask))))/1000
    xv=valid_y[:,mask]*(1+.1*rng.standard_normal((len(valid_y),len(mask))))/1000
    # Three fixed polynomial basis functions, F(0)=0; fit only at four observed points.
    d=b.D/.15
    basis=np.column_stack([d,d*d,d*d*d])
    q,r=np.linalg.qr(basis[mask])
    dense_basis=np.linalg.solve(r.T,basis.T).T
    targets={'masked_ridge': x@q, 'dense_ridge':train_y/1000}
    grid=[0.,1e-6,1e-5,1e-4,1e-3,1e-2,.1,1.]
    models={}
    for name,y in targets.items():
        best=float('inf')
        for lam in grid:
            w,c=ridge_fit(x,y,lam)
            val=xv@w+c
            if name=='masked_ridge':
                val=val@dense_basis.T
                score=np.mean((val[:,mask]-xv)**2)
            else:
                # Privileged dense clean training and validation supervision; not a matched comparison.
                score=np.mean((val-valid_y/1000)**2)
            if score<best:
                best=float(score); selected=(w,c,lam,best)
        w,c,lam,best=selected
        if name=='masked_ridge':
            w=w@dense_basis.T; c=c@dense_basis.T
        models[name]=(w,c,lam,best)
    return models


def main():
    p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true');args=p.parse_args()
    root=Path(__file__).resolve().parent
    src=root/'fem_fabric_dataset.csv'; datahash=sha(src); benchhash=sha(root/'benchmark.py')
    if datahash!='73f5f628b3a29b74f1c36be75d1f1857e313017f7aae7a39d11fd0fb692c9ee5': raise ValueError('Dataset hash mismatch')
    if benchhash!='1c6fb67d1a27d131e2dc0c696c06d1e792be7072e956becaf460077e5a8bcc00': raise ValueError('Benchmark hash mismatch')
    y=pd.read_csv(src).values[:,2:]
    a,v,e=np.split(np.random.default_rng(20261127).permutation(len(y)),[1500,1800])
    with np.load(root/'results'/'splits.npz') as split:
        for k,idx in [('train',a),('valid',v),('test',e)]:
            if not np.array_equal(split[k],idx):raise ValueError('Split mismatch: '+k)
    out=root/('supplement_simple_quick' if args.quick else 'supplement_simple_results');out.mkdir(exist_ok=False)
    mask=np.array(b.LAYOUTS['four']);seeds=b.SEEDS[:1] if args.quick else b.SEEDS
    test=y[e];intact,broken=b.fibers(len(e),71029)
    rows=[]; training=[]; start=time.perf_counter()
    for seed in seeds:
        hard,step,_=b.train('hard',mask,y[a],y[v],seed)
        models={'hard':hard};training.append(dict(seed=seed,model='hard',selected_step=step,weights=sum(x.numel() for x in hard.parameters()),ridge_lambda=np.nan,validation_loss=np.nan,supervision='sparse_noisy'))
        for limit,(m,step,vl) in affine_models(mask,y[a],y[v],seed,args.quick).items():
            name='affine450' if limit in (5,450) else 'affine2000';models[name]=m
            training.append(dict(seed=seed,model=name,selected_step=step,weights=sum(x.numel() for x in m.parameters()),ridge_lambda=np.nan,validation_loss=vl,supervision='sparse_noisy'))
        ridges=ridge_models(mask,y[a],y[v],seed)
        for name,(w,c,lam,vl) in ridges.items():
            training.append(dict(seed=seed,model=name,selected_step=np.nan,weights=15 if name=='masked_ridge' else 75,ridge_lambda=lam,validation_loss=vl,supervision='sparse_noisy' if name=='masked_ridge' else 'dense_clean_privileged'))
        rng=np.random.default_rng(10000+seed); gauss=rng.standard_normal(test.shape)[:,mask];heavy=rng.standard_t(3,test.shape)[:,mask]/np.sqrt(3);drift=rng.normal(size=(len(test),1))
        cases={'clean':(test,test[:,mask]),'gauss10':(test,test[:,mask]*(1+.1*gauss)),'gauss40':(test,test[:,mask]*(1+.4*gauss)),'t10':(test,test[:,mask]*(1+.1*heavy)),'gain10':(test,test[:,mask]*(1+.1*drift)),'intact':(intact,intact[:,mask]),'rupture':(broken,broken[:,mask])}
        for case,(clean,obs) in cases.items():
            preds={}
            with torch.no_grad():
                for name,m in models.items():preds[name]=m(b.t(obs))[0].numpy()
            for name,(w,c,_,_) in ridges.items():preds[name]=(obs/1000@w+c)*1000
            for name,pred in preds.items():
                h,allerr,mse,maximum=b.summarize(pred,clean,mask)
                bad=(np.diff(pred,axis=1)<-1e-6).any(1)
                neg=(pred<-1e-6).any(1)
                rows.extend(dict(seed=seed,case=case,model=name,test_index=i,hidden_pct=h[i],all_pct=allerr[i],mse=mse[i],max_pct=maximum[i],nonmonotone=bool(bad[i]),negative=bool(neg[i])) for i in range(len(clean)))
        print(f'Finished seed={seed}, rows={len(rows)}',flush=True)
    df=pd.DataFrame(rows); assert len(df)==len(seeds)*7*5*200 and not df.duplicated(['seed','case','model','test_index']).any()
    assert np.isfinite(df[['hidden_pct','all_pct','mse','max_pct']]).all().all()
    df.to_csv(out/'scores.csv.gz',index=False);pd.DataFrame(training).to_csv(out/'training.csv',index=False)
    sm=df.groupby(['seed','case','model'],as_index=False).agg(hidden_pct=('hidden_pct','mean'),all_pct=('all_pct','mean'),nonmonotone_fraction=('nonmonotone','mean'),negative_fraction=('negative','mean'))
    sm.to_csv(out/'seed_means.csv',index=False)
    sm.groupby(['case','model'],as_index=False).agg(hidden_mean=('hidden_pct','mean'),hidden_sd=('hidden_pct','std'),all_mean=('all_pct','mean'),nonmonotone_fraction=('nonmonotone_fraction','mean'),negative_fraction=('negative_fraction','mean')).to_csv(out/'summary.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(dataset_sha256=datahash,benchmark_sha256=benchhash,script_sha256=sha(Path(__file__)),seeds=seeds,mask=mask.tolist(),torch=torch.__version__,threads=torch.get_num_threads(),training_noise=.1,affine_steps=[5,10] if args.quick else [450,2000],dense_ridge='Privileged dense clean labels in training and validation; not a matched sparse-only comparison.',quick=args.quick),indent=2))
    print(f'E03 COMPLETE: {len(df)} rows; elapsed {time.perf_counter()-start:.2f} s',flush=True)

if __name__=='__main__':main()
