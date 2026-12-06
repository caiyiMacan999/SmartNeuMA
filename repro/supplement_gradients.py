"""E02: paired training gradient diagnostics, using the frozen benchmark protocol."""
import benchmark as b
import numpy as np
import pandas as pd
import torch
import hashlib, json, argparse
from pathlib import Path


def norm(g):
    return float(g.norm())


def main():
    p=argparse.ArgumentParser(); p.add_argument('--quick',action='store_true'); args=p.parse_args()
    root=Path(__file__).resolve().parent
    out=root/('supplement_gradients_quick' if args.quick else 'supplement_gradients_results')
    out.mkdir(exist_ok=False)
    src=root/'fem_fabric_dataset.csv'
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if digest!='73f5f628b3a29b74f1c36be75d1f1857e313017f7aae7a39d11fd0fb692c9ee5': raise ValueError('Dataset hash mismatch')
    y=pd.read_csv(src).values[:,2:]
    a,v,e=np.split(np.random.default_rng(20261127).permutation(len(y)),[1500,1800])
    with np.load(root/'results'/'splits.npz') as split:
        for k,idx in [('train',a),('valid',v),('test',e)]:
            if not np.array_equal(split[k],idx): raise ValueError('Split mismatch: '+k)
    mask=np.array(b.LAYOUTS['four']); rows=[]; checks=[]
    seeds=b.SEEDS[:1] if args.quick else b.SEEDS
    steps=5 if args.quick else 450
    for seed in seeds:
        for name in ['hard','soft3','shared3']:
            torch.manual_seed(seed); model=b.Estimator(name,mask)
            opt=torch.optim.Adam(model.parameters(),lr=.002)
            rng=np.random.default_rng(seed+1000)
            x=b.t(y[a][:,mask]*(1+.1*rng.standard_normal((len(a),len(mask)))))
            xv=b.t(y[v][:,mask]*(1+.1*rng.standard_normal((len(v),len(mask)))))
            best=float('inf'); ck=None; chosen=0
            enc=list(model.encoder.parameters())
            for step in range(1,steps+1):
                obs=x[rng.integers(0,len(x),96)]; pred,aux=model(obs)
                loss,data,pen=b.error_loss(pred,obs,mask,aux,name)
                g1=torch.cat([g.detach().flatten() for g in torch.autograd.grad(data,enc,retain_graph=True)])
                pn=cos=ratio=np.nan
                if name=='soft3':
                    g2=torch.cat([g.detach().flatten() for g in torch.autograd.grad(.5*pen,enc,retain_graph=True)])
                    pn=norm(g2); dn=norm(g1)
                    if dn>0 and pn>0: cos=float(torch.dot(g1,g2)/(g1.norm()*g2.norm()))
                    if dn>0: ratio=pn/dn
                opt.zero_grad(); loss.backward()
                total=torch.cat([w.grad.detach().flatten() for w in enc])
                allg=torch.cat([w.grad.detach().flatten() for w in model.parameters()])
                rows.append(dict(seed=seed,model=name,step=step,loss=float(loss.detach()),data_loss=float(data.detach()),weighted_penalty=float(.5*pen.detach()) if name=='soft3' else np.nan,data_grad_norm=norm(g1),penalty_grad_norm=pn,encoder_grad_norm=norm(total),all_grad_norm=norm(allg),cosine=cos,penalty_data_ratio=ratio))
                opt.step()
                if step%50==0 or (args.quick and step==steps):
                    with torch.no_grad():
                        pred,aux=model(xv); score=b.error_loss(pred,xv,mask,aux,name)[0].item()
                    if score<best: best=score; chosen=step; ck={k:w.detach().clone() for k,w in model.state_dict().items()}
            model.load_state_dict(ck); model.eval()
            g=np.random.default_rng(10000+seed).standard_normal(y[e].shape)[:,mask]
            for sigma in [.1,.4]:
                obs=y[e][:,mask]*(1+sigma*g)
                with torch.no_grad(): pred=model(b.t(obs))[0].numpy()
                err=b.summarize(pred,y[e],mask)[0]
                checks.append(dict(seed=seed,model=name,sigma=sigma,selected_step=chosen,hidden_pct=float(err.mean())))
            print(f'Finished seed={seed}, model={name}, steps={steps}',flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==len(seeds)*3*steps and not df.duplicated(['seed','model','step']).any()
    assert np.isfinite(df[['loss','data_loss','data_grad_norm','encoder_grad_norm','all_grad_norm']].values).all()
    df.to_csv(out/'gradient_steps.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'reconstruction_check.csv',index=False)
    summary=[]
    for (seed,name),g in df.groupby(['seed','model']):
        c=g.cosine.dropna()
        summary.append(dict(seed=seed,model=name,median_encoder_grad=g.encoder_grad_norm.median(),p95_encoder_grad=g.encoder_grad_norm.quantile(.95),max_encoder_grad=g.encoder_grad_norm.max(),median_data_grad=g.data_grad_norm.median(),median_penalty_grad=g.penalty_grad_norm.median() if name=='soft3' else np.nan,negative_cosine_fraction=float((c<0).mean()) if len(c) else np.nan,valid_cosine_steps=len(c)))
    pd.DataFrame(summary).to_csv(out/'gradient_summary.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(dataset_sha256=digest,benchmark_sha256=hashlib.sha256((root/'benchmark.py').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seeds=list(seeds),steps=steps,training_noise=.1,mask=mask.tolist(),threads=torch.get_num_threads(),torch=torch.__version__,note='Gradient norms depend on parameterization and scaling; negative cosine indicates opposing encoder gradient components, not proof of optimization failure.'),indent=2))
    print(f'E02 COMPLETE: {len(df)} rows',flush=True)

if __name__=='__main__': main()
