"""E07: task-matched graph and Transformer baselines (CPU, fixed split)."""
import benchmark as b  # sets CPU threading and deterministic algorithms
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    'benchmark.py': '1c6fb67d1a27d131e2dc0c696c06d1e792be7072e956becaf460077e5a8bcc00',
    'fem_fabric_dataset.csv': '73f5f628b3a29b74f1c36be75d1f1857e313017f7aae7a39d11fd0fb692c9ee5',
    'results/splits.npz': '293c4fa8e33b4cd3755699c91ee6ea612d26166122a2ed42622941ea8a22ac96',
    'results/scores.csv.gz': '364adf12b83d32f25eaa628e756305dad73094cb9d213977ec2e8e3ddf60ddd4',
}
NAMES = ['hard', 'shared3', 'attention', 'gnn', 'transformer']
ANCHORS = NAMES[:3]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class GraphBlock(nn.Module):
    """Shared message update on a chain; mean of adjacent nodes, residual + LayerNorm."""
    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(2*width, width)
        self.norm = nn.LayerNorm(width)
    def forward(self, x, adjacency):
        msg = adjacency @ x
        return self.norm(x + F.silu(self.mix(torch.cat((x, msg), dim=-1))))

class StructuredEstimator(nn.Module):
    """Same token features and coordinate-conditioned readout for both new encoders."""
    def __init__(self, kind, mask):
        super().__init__()
        self.kind = kind
        width = 24
        n = len(mask)
        self.register_buffer('locations', b.COORD[:, mask]/.15)
        self.token = nn.Linear(2, width)
        if kind == 'gnn':
            adj = torch.zeros(n, n)
            for i in range(n-1):
                adj[i, i+1] = adj[i+1, i] = 1.
            self.register_buffer('adj', adj / adj.sum(1, keepdim=True).clamp_min(1.))
            self.blocks = nn.ModuleList([GraphBlock(width) for _ in range(3)])
        elif kind == 'transformer':
            self.block = nn.TransformerEncoderLayer(d_model=width, nhead=4,
                dim_feedforward=48, dropout=0., activation='gelu', batch_first=True,
                norm_first=False)
        else:
            raise ValueError(kind)
        # Ordered concatenation retains all four observed positions. No dense labels.
        self.pool = nn.Sequential(nn.Linear(n*width, 16), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(17,24), nn.SiLU(), nn.Linear(24,1))
    def forward(self, obs):
        features = obs/1000
        x = self.token(torch.stack((self.locations.expand_as(features), features), -1))
        if self.kind == 'gnn':
            for block in self.blocks:
                x = block(x, self.adj)
        else:
            x = self.block(x)
        z = self.pool(x.flatten(1))
        q = (b.COORD/.15).expand(len(obs), -1)
        pred = self.head(torch.cat((z[:,None,:].expand(-1,15,-1),q[:,:,None]),-1)).squeeze(-1)*1000
        return pred, None

def train(name, mask, train_y, valid_y, seed, steps):
    # Exact benchmark training protocol (including RNG draw order and sparse validation).
    torch.manual_seed(seed)
    model = b.Estimator(name, mask) if name in ANCHORS else StructuredEstimator(name, mask)
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    rng = np.random.default_rng(seed+1000)
    x = b.t(train_y[:,mask]*(1+.1*rng.standard_normal((len(train_y),len(mask)))))
    xv = b.t(valid_y[:,mask]*(1+.1*rng.standard_normal((len(valid_y),len(mask)))))
    best, chosen, state = float('inf'), 0, None
    start = time.perf_counter()
    for step in range(1,steps+1):
        obs = x[rng.integers(0,len(x),96)]
        pred, aux = model(obs)
        loss = b.error_loss(pred,obs,mask,aux,name)[0]
        if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite training loss: {name}, {seed}, {step}')
        opt.zero_grad(); loss.backward(); opt.step()
        if step%50 == 0 or step == steps:
            with torch.no_grad():
                p, a = model(xv)
                val = b.error_loss(p,xv,mask,a,name)[0].item()
            if not np.isfinite(val): raise RuntimeError(f'Nonfinite validation loss: {name}, {seed}, {step}')
            if val < best:
                best, chosen = val, step
                state = {k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    return model, dict(seed=seed, model=name, weights=sum(p.numel() for p in model.parameters()),
                       selected_step=chosen, val_loss=best, train_seconds=time.perf_counter()-start)

def cases_for(test, mask, seed):
    rng = np.random.default_rng(10000+seed)
    gauss = rng.standard_normal(test.shape)[:,mask]
    heavy = rng.standard_t(3,test.shape)[:,mask]/np.sqrt(3)
    drift = rng.normal(size=(len(test),1))
    intact, broken = b.fibers(len(test),71029)
    return {'clean':(test,test[:,mask]), 'gauss10':(test,test[:,mask]*(1+.1*gauss)),
            'gauss40':(test,test[:,mask]*(1+.4*gauss)), 't10':(test,test[:,mask]*(1+.1*heavy)),
            'gain10':(test,test[:,mask]*(1+.1*drift)), 'intact':(intact,intact[:,mask]),
            'rupture':(broken,broken[:,mask])}

def crossed_ci(matrix, rng, n=10000):
    # Crossed resampling of five paired seed rows and 200 paired curve columns.
    # Same column draw for all sampled rows; fixed split, descriptive intervals.
    s, c = matrix.shape
    boot = np.empty(n)
    for i in range(0,n,250):
        j = min(i+250,n)
        si = rng.integers(s,size=(j-i,s,1))
        ci = rng.integers(c,size=(j-i,1,c))
        boot[i:j] = matrix[si,ci].mean(axis=(1,2))
    return np.quantile(boot,[.025,.975])

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--quick',action='store_true'); args=parser.parse_args()
    for rel,expected in EXPECTED.items():
        actual=sha(ROOT/rel)
        if actual!=expected: raise ValueError(f'Input SHA-256 mismatch: {rel}\nExpected: {expected}\nActual: {actual}')
        print(f'Verified {rel}',flush=True)
    data=pd.read_csv(ROOT/'fem_fabric_dataset.csv')
    assert data.shape==(2000,17) and np.isfinite(data.values).all()
    y=data.values[:,2:]
    a,v,e=np.split(np.random.default_rng(20261127).permutation(len(y)),[1500,1800])
    with np.load(ROOT/'results/splits.npz') as split:
        for key,idx in [('train',a),('valid',v),('test',e)]:
            if not np.array_equal(split[key],idx): raise ValueError('Split mismatch: '+key)
    mask=np.array(b.LAYOUTS['four']); seeds=b.SEEDS[:1] if args.quick else b.SEEDS
    steps=5 if args.quick else 450
    out=ROOT/('supplement_structured_quick' if args.quick else 'supplement_structured_results')
    out.mkdir(exist_ok=False)
    rows=[]; records=[]; start=time.perf_counter()
    for seed in seeds:
        cases=cases_for(y[e],mask,seed)
        for name in NAMES:
            model,rec=train(name,mask,y[a],y[v],seed,steps); records.append(rec)
            for case,(clean,obs) in cases.items():
                with torch.no_grad(): pred=model(b.t(obs))[0].numpy()
                if pred.shape!=clean.shape or not np.isfinite(pred).all(): raise RuntimeError('Invalid prediction')
                h,allerr,mse,maximum=b.summarize(pred,clean,mask)
                nonmono=(np.diff(pred,axis=1)<-1e-6).any(1); neg=(pred<-1e-6).any(1)
                rows.extend(dict(seed=seed,case=case,model=name,test_index=i,dataset_row=int(e[i]) if case not in ('intact','rupture') else -1,
                    hidden_pct=h[i],all_pct=allerr[i],mse=mse[i],max_pct=maximum[i],nonmonotone=bool(nonmono[i]),negative=bool(neg[i])) for i in range(len(clean)))
            print(f'Finished seed={seed}, model={name}, weights={rec["weights"]}, selected_step={rec["selected_step"]}, rows={len(rows)}',flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==len(seeds)*len(NAMES)*7*200
    assert not df.duplicated(['seed','case','model','test_index']).any()
    assert np.isfinite(df[['hidden_pct','all_pct','mse','max_pct']]).all().all()
    assert not df.loc[df.model=='hard',['negative','nonmonotone']].any().any()
    df.to_csv(out/'scores.csv.gz',index=False)
    pd.DataFrame(records).to_csv(out/'training.csv',index=False)
    sm=df.groupby(['seed','case','model'],as_index=False).agg(hidden_pct=('hidden_pct','mean'),all_pct=('all_pct','mean'),nonmonotone_fraction=('nonmonotone','mean'),negative_fraction=('negative','mean'))
    sm.to_csv(out/'seed_means.csv',index=False)
    summary=sm.groupby(['case','model'],as_index=False).agg(hidden_mean=('hidden_pct','mean'),hidden_sd=('hidden_pct','std'),all_mean=('all_pct','mean'),nonmonotone_fraction=('nonmonotone_fraction','mean'),negative_fraction=('negative_fraction','mean'))
    summary.to_csv(out/'summary.csv',index=False)
    if not args.quick:
        keys=['seed','case','model','test_index']
        old=pd.read_csv(ROOT/'results/scores.csv.gz'); old=old[(old.layout=='four') & old.model.isin(ANCHORS)]
        match=df[df.model.isin(ANCHORS)].merge(old[keys+['hidden_pct']],on=keys,suffixes=('_new','_old'),validate='one_to_one')
        assert len(match)==len(old)==21000
        match['delta']=match.hidden_pct_new-match.hidden_pct_old
        check=match.groupby(['case','model','seed'],as_index=False).agg(new_mean=('hidden_pct_new','mean'),old_mean=('hidden_pct_old','mean'),mean_delta_pp=('delta','mean'),max_abs_delta_pp=('delta',lambda x:x.abs().max()))
        check.to_csv(out/'reconstruction_check.csv',index=False)
        print('Anchor maximum absolute seed-mean delta (pp):',check.mean_delta_pp.abs().max(),flush=True)
        stats=[]; seed_diffs=[]
        for case in ('gauss10','gauss40'):
            subset=df[df.case==case].pivot(index=['seed','test_index'],columns='model',values='hidden_pct')
            for ix,name in enumerate(NAMES[1:]):
                delta=(subset['hard']-subset[name]).unstack('test_index').loc[seeds].to_numpy()
                lo,hi=crossed_ci(delta,np.random.default_rng(70700+ix+100*(case=='gauss40')))
                stats.append(dict(case=case,comparison='hard_minus_'+name,mean_difference_pp=delta.mean(),ci_low_pp=lo,ci_high_pp=hi,n_seeds=len(seeds),n_curves=delta.shape[1],bootstrap_replicates=10000))
                seed_diffs.extend(dict(case=case,comparison='hard_minus_'+name,seed=seed,mean_difference_pp=d) for seed,d in zip(seeds,delta.mean(1)))
        pd.DataFrame(stats).to_csv(out/'paired_bootstrap.csv',index=False)
        pd.DataFrame(seed_diffs).to_csv(out/'paired_seed_differences.csv',index=False)
    config=dict(input_sha256=EXPECTED,script_sha256=sha(Path(__file__)),seeds=seeds,mask=mask.tolist(),coordinates=b.D[mask].tolist(),steps=steps,batch=96,learning_rate=.002,optimizer='Adam',training_noise=.1,checkpoint='Minimum noisy observed-point validation MSE at every 50 steps',quick=args.quick,models=NAMES,graph='4 load-coordinate nodes, bidirectional adjacent-coordinate chain, 3 residual mean-neighbor blocks, width 24',transformer='1 standard TransformerEncoderLayer, width 24, 4 heads, FFN 48, GELU, no dropout',new_readout='Ordered concatenation, Linear(96,16), SiLU, coordinate head 17-24-1',metrics='Hidden peak-normalized RMSE per curve; discrete violation threshold 1e-6; no origin point in discrete metrics',bootstrap='Crossed paired seed and curve resampling, percentile 95% CI, fixed split, unadjusted comparisons',python=platform.python_version(),platform=platform.platform(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,threads=torch.get_num_threads())
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(summary[summary.case.isin(['gauss10','gauss40'])].to_string(index=False),flush=True)
    print(f'E07 {"QUICK " if args.quick else ""}COMPLETE: {len(df)} rows; {len(records)} trained models; elapsed {time.perf_counter()-start:.2f} s',flush=True)

if __name__=='__main__': main()
