"""E04: near-parameter-matched decoder ablation and soft-penalty sensitivity."""
import benchmark as b
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

# name, benchmark architecture, compact head, fixed penalty coefficient
SPECS = [
    ('hard', 'hard', False, 0.),
    ('compact_shared3', 'shared3', True, 0.),
    ('compact_soft05', 'soft3', True, .5),
    ('shared3', 'shared3', False, 0.),
    ('soft001', 'soft3', False, .01),
    ('soft01', 'soft3', False, .1),
    ('soft05', 'soft3', False, .5),
    ('soft1', 'soft3', False, 1.),
    ('soft10', 'soft3', False, 10.),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def objective(model, obs, mask, label, weight):
    pred, aux = model(obs)
    data = ((pred[:, mask] - obs)/1000).square().mean()
    physics = ((pred-aux)/1000).square().mean() if label == 'soft3' else data.new_zeros(())
    return data + weight*physics, data, physics


def train(spec, mask, train_y, valid_y, seed, steps):
    name, label, compact, weight = spec
    torch.manual_seed(seed)
    model = b.Estimator(label, mask)
    if compact:
        # Same 4-64-64-3 encoder, but only 121 additional head parameters.
        model.head = nn.Sequential(nn.Linear(4,8), nn.SiLU(), nn.Linear(8,8),
                                   nn.SiLU(), nn.Linear(8,1))
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    rng = np.random.default_rng(seed+1000)
    x = b.t(train_y[:,mask]*(1+.1*rng.standard_normal((len(train_y),len(mask)))))
    xv = b.t(valid_y[:,mask]*(1+.1*rng.standard_normal((len(valid_y),len(mask)))))
    best, chosen, checkpoint = float('inf'), 0, None
    for step in range(1, steps+1):
        obs = x[rng.integers(0, len(x), 96)]
        loss, _, _ = objective(model, obs, mask, label, weight)
        opt.zero_grad(); loss.backward(); opt.step()
        if step%50 == 0 or step == steps:
            with torch.no_grad():
                score, vd, vp = objective(model, xv, mask, label, weight)
                score = score.item()
            # Within each preset weight, follow its own validation objective as in benchmark.
            if score < best:
                best, chosen = score, step
                checkpoint = {k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(checkpoint); model.eval()
    with torch.no_grad():
        val, data, physics = objective(model, xv, mask, label, weight)
    rec = dict(seed=seed, model=name, architecture=label, compact=compact, penalty_weight=weight,
               weights=sum(p.numel() for p in model.parameters()), selected_step=chosen,
               val_objective=val.item(), val_data=data.item(),
               val_physics=physics.item() if label=='soft3' else np.nan)
    return model, rec


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--quick', action='store_true'); args=parser.parse_args()
    root=Path(__file__).resolve().parent
    src=root/'fem_fabric_dataset.csv'; datahash=sha(src); benchhash=sha(root/'benchmark.py')
    if datahash!='73f5f628b3a29b74f1c36be75d1f1857e313017f7aae7a39d11fd0fb692c9ee5': raise ValueError('Dataset hash mismatch')
    if benchhash!='1c6fb67d1a27d131e2dc0c696c06d1e792be7072e956becaf460077e5a8bcc00': raise ValueError('Benchmark hash mismatch')
    y=pd.read_csv(src).values[:,2:]
    a,v,e=np.split(np.random.default_rng(20261127).permutation(len(y)),[1500,1800])
    with np.load(root/'results'/'splits.npz') as split:
        for key,idx in [('train',a),('valid',v),('test',e)]:
            if not np.array_equal(split[key],idx): raise ValueError('Split mismatch: '+key)
    out=root/('supplement_ablation_quick' if args.quick else 'supplement_ablation_results')
    out.mkdir(exist_ok=False)
    seeds=b.SEEDS[:1] if args.quick else b.SEEDS
    steps=5 if args.quick else 450
    mask=np.array(b.LAYOUTS['four']); test=y[e]; intact,broken=b.fibers(len(e),71029)
    rows=[]; training=[]; start=time.perf_counter()
    for seed in seeds:
        rng=np.random.default_rng(10000+seed)
        gauss=rng.standard_normal(test.shape)[:,mask]
        heavy=rng.standard_t(3,test.shape)[:,mask]/np.sqrt(3)
        drift=rng.normal(size=(len(test),1))
        cases={'clean':(test,test[:,mask]),'gauss10':(test,test[:,mask]*(1+.1*gauss)),
               'gauss40':(test,test[:,mask]*(1+.4*gauss)), 't10':(test,test[:,mask]*(1+.1*heavy)),
               'gain10':(test,test[:,mask]*(1+.1*drift)), 'intact':(intact,intact[:,mask]),'rupture':(broken,broken[:,mask])}
        for spec in SPECS:
            name,label,compact,weight=spec
            model,record=train(spec,mask,y[a],y[v],seed,steps); training.append(record)
            for case,(clean,obs) in cases.items():
                with torch.no_grad(): pred,aux=model(b.t(obs)); pred=pred.numpy()
                h,allerr,mse,maximum=b.summarize(pred,clean,mask)
                bad=(np.diff(pred,axis=1)<-1e-6).any(1); neg=(pred<-1e-6).any(1)
                rows.extend(dict(seed=seed,case=case,model=name,test_index=i,hidden_pct=h[i],all_pct=allerr[i],
                                 mse=mse[i],max_pct=maximum[i],nonmonotone=bool(bad[i]),negative=bool(neg[i])) for i in range(len(clean)))
            print(f'Finished seed={seed}, model={name}, rows={len(rows)}',flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==len(seeds)*len(SPECS)*len(cases)*len(e)
    assert not df.duplicated(['seed','case','model','test_index']).any()
    assert np.isfinite(df[['hidden_pct','all_pct','mse','max_pct']]).all().all()
    df.to_csv(out/'scores.csv.gz',index=False)
    pd.DataFrame(training).to_csv(out/'training.csv',index=False)
    sm=df.groupby(['seed','case','model'],as_index=False).agg(hidden_pct=('hidden_pct','mean'),all_pct=('all_pct','mean'),nonmonotone_fraction=('nonmonotone','mean'),negative_fraction=('negative','mean'))
    sm.to_csv(out/'seed_means.csv',index=False)
    sm.groupby(['case','model'],as_index=False).agg(hidden_mean=('hidden_pct','mean'),hidden_sd=('hidden_pct','std'),all_mean=('all_pct','mean'),nonmonotone_fraction=('nonmonotone_fraction','mean'),negative_fraction=('negative_fraction','mean')).to_csv(out/'summary.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(dataset_sha256=datahash,benchmark_sha256=benchhash,script_sha256=sha(Path(__file__)),seeds=seeds,mask=mask.tolist(),torch=torch.__version__,threads=torch.get_num_threads(),training_noise=.1,steps=steps,batch=96,learning_rate=.002,specs=SPECS,checkpoint='Within each preset weight: lowest matching sparse validation objective; no test selection of lambda.',quick=args.quick),indent=2))
    print(f'E04 COMPLETE: {len(df)} rows; elapsed {time.perf_counter()-start:.2f} s',flush=True)

if __name__=='__main__': main()
