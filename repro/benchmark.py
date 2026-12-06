"""Rebuild the revision benchmark with Python, NumPy, pandas, SciPy and CPU PyTorch."""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as fn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
D = np.arange(1, 16, dtype=float) / 100
COORD = torch.tensor(D, dtype=torch.float32).view(1, -1)
LAYOUTS = {"four": [2, 6, 10, 14], "two": [6, 14], "eight": [0, 2, 4, 6, 8, 10, 12, 14],
           "early4": [0, 1, 2, 3], "late4": [11, 12, 13, 14]}
SEEDS = [13, 29, 43, 67, 89]
NAMES = ["hard", "hard_huber", "shared3", "shared8", "soft3", "attention"]
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def physical(z):
    a = 100 + 5000 * fn.softplus(z[:, 0:1])
    k = 5 + 40 * fn.softplus(z[:, 1:2])
    b = .1 * torch.sigmoid(z[:, 2:3])
    return COORD * a * torch.sigmoid(torch.clamp(k * (COORD-b), -20, 20)), torch.cat([a,k,b],1)

class Estimator(nn.Module):
    def __init__(self, label, mask):
        super().__init__()
        self.label = label
        self.register_buffer("locations", COORD[:, mask] / .15)
        width = 8 if label == "shared8" else 3
        if label == "attention":
            self.token = nn.Linear(2, 32)
            self.block = nn.MultiheadAttention(32, 4, batch_first=True, dropout=0.)
            self.query = nn.Linear(1, 32)
            self.head = nn.Sequential(nn.Linear(32,32), nn.SiLU(), nn.Linear(32,1))
        else:
            self.encoder = nn.Sequential(nn.Linear(len(mask),64), nn.SiLU(), nn.Linear(64,64),
                                         nn.SiLU(), nn.Linear(64,width))
            if label in ("shared3","shared8","soft3"):
                self.head = nn.Sequential(nn.Linear(width+1,64),nn.SiLU(),nn.Linear(64,64),
                                          nn.SiLU(),nn.Linear(64,1))

    def forward(self, obs):
        features = obs/1000
        q = (COORD/.15).expand(len(obs),-1)
        if self.label == "attention":
            tokens = torch.stack([self.locations.expand_as(features),features],-1)
            values = self.token(tokens)
            mixed,_ = self.block(values,values,values,need_weights=False)
            query = self.query(q.unsqueeze(-1))
            attended,_ = self.block(query, mixed+values, mixed+values,need_weights=False)
            return self.head(query+attended).squeeze(-1)*1000, None
        z = self.encoder(features)
        if self.label.startswith("hard"):
            return physical(z)
        inputs = torch.cat([z.unsqueeze(1).expand(-1,15,-1),q.unsqueeze(-1)],-1)
        pred = self.head(inputs).squeeze(-1)*1000
        return pred, physical(z)[0] if self.label == "soft3" else None

def error_loss(pred, obs, mask, aux, name):
    residual = (pred[:,mask] - obs)/1000
    data = fn.huber_loss(residual, torch.zeros_like(residual), delta=.05) if name=="hard_huber" else residual.square().mean()
    penalty = ((pred-aux)/1000).square().mean() if name=="soft3" else 0
    return data + .5*penalty, data, penalty

def t(x):
    return torch.as_tensor(x, dtype=torch.float32)

def train(name, mask, train_y, valid_y, seed):
    torch.manual_seed(seed)
    model = Estimator(name,mask)
    optimizer = torch.optim.Adam(model.parameters(),lr=.002)
    rng = np.random.default_rng(seed+1000)
    xtrain=t(train_y[:,mask]*(1+.1*rng.standard_normal((len(train_y),len(mask)))))
    xval=t(valid_y[:,mask]*(1+.1*rng.standard_normal((len(valid_y),len(mask)))))
    best, checkpoint, chosen = float("inf"), None, 0
    for step in range(1,451):
        obs=xtrain[rng.integers(0,len(xtrain),96)]
        pred,aux=model(obs)
        loss,_,_=error_loss(pred,obs,mask,aux,name)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%50==0:
            with torch.no_grad():
                pred,aux=model(xval)
                score=error_loss(pred,xval,mask,aux,name)[0].item()
            if score<best:
                best=score
                chosen=step
                checkpoint={key:value.detach().clone() for key,value in model.state_dict().items()}
    model.load_state_dict(checkpoint)
    model.eval()
    grad=None
    if name=="soft3":
        obs=xval[:96]
        pred,aux=model(obs)
        _,data,penalty=error_loss(pred,obs,mask,aux,name)
        weights=list(model.encoder.parameters())
        g1=torch.cat([v.flatten() for v in torch.autograd.grad(data,weights,retain_graph=True)])
        g2=torch.cat([v.flatten() for v in torch.autograd.grad(.5*penalty,weights)])
        grad=[float(g1.norm()),float(g2.norm()),float(fn.cosine_similarity(g1,g2,dim=0))]
    return model,chosen,grad

def fibers(n,seed):
    rng=np.random.default_rng(seed)
    slack=rng.uniform(0,.11,(n,64,1))
    modulus=rng.uniform(50,400,(n,1,1))*rng.uniform(.7,1.3,(n,64,1))
    rupture=slack+rng.uniform(.035,.10,(n,64,1))
    tension=modulus*np.maximum(D-slack,0)
    return tension.sum(1), (tension*(D<rupture)).sum(1)

def formula(d,p):
    a,k,b=p
    return d*a*expit(np.clip(k*(d-b),-20,20))

def jac(d,p):
    a,k,b=p
    v=k*(d-b)
    s=expit(np.clip(v,-20,20))
    g=(s*(1-s))*(np.abs(v)<20)
    return np.column_stack([d*s,d*a*g*(d-b),-d*a*k*g])

def direct(obs,mask,robust=False):
    d=D[mask]
    start_a=max(201.,float(np.max(obs/np.maximum(d,.01)))*1.4)
    fits=[]
    for k,b in [(12,.02),(45,.06),(110,.09)]:
        fit=least_squares(lambda p:(formula(d,p)-obs)/1000,[start_a,k,b],
                          jac=lambda p:jac(d,p)/1000,bounds=([100,5,0],[np.inf,np.inf,.1]),
                          loss="huber" if robust else "linear",f_scale=.05,x_scale=[10000,40,.05],
                          ftol=1e-7,xtol=1e-7,gtol=1e-7,max_nfev=100)
        fits.append(fit)
    win=min(fits,key=lambda f:f.cost)
    return formula(D,win.x), win.x, bool(win.success), sum(f.nfev for f in fits)

def monotone(obs,mask):
    # Equal-weight pool-adjacent-violators, followed by shape-preserving interpolation.
    blocks=[]
    for y in obs:
        blocks.append([float(y),1])
        while len(blocks)>1 and blocks[-2][0]>blocks[-1][0]:
            b,n=blocks.pop()
            a,m=blocks.pop()
            blocks.append([(a*m+b*n)/(m+n),m+n])
    h=np.maximum(0.,np.repeat([v for v,_ in blocks],[n for _,n in blocks]))
    xp=np.r_[0.,D[mask]]
    yp=np.r_[0.,h]
    return PchipInterpolator(xp,yp)(np.minimum(D,xp[-1]))

def summarize(pred, clean, mask):
    hidden=np.ones(15,bool)
    hidden[mask]=False
    sq=(pred-clean)**2
    peak=np.maximum(np.max(np.abs(clean),axis=1),1e-9)
    return (100*np.sqrt(sq[:,hidden].mean(1))/peak,
            100*np.sqrt(sq.mean(1))/peak, sq.mean(1),
            100*np.max(np.abs(pred-clean),axis=1)/peak)

def main():
    src=ROOT/"fem_fabric_dataset.csv"
    raw=src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != '73f5f628b3a29b74f1c36be75d1f1857e313017f7aae7a39d11fd0fb692c9ee5':
        raise ValueError('Frozen dataset checksum mismatch.')
    df=pd.read_csv(src)
    expected=["True_Stiffness","True_Alpha"]+[f"F_strain_{d:.2f}" for d in D]
    if df.shape!=(2000,17) or list(df.columns)!=expected or not np.isfinite(df.values).all() or df.duplicated().any():
        raise ValueError("Frozen data do not meet the expected schema.")
    order=np.random.default_rng(20261127).permutation(len(df))
    a,v,e=np.split(order,[1500,1800])
    np.savez(OUT/"splits.npz",train=a,valid=v,test=e)
    Y=df.values[:,2:]
    test=Y[e]
    intact,broken=fibers(len(e),71029)
    result=[]; diagnostics=[]; training=[]; speed=[]; hidden_errors=[]
    cache={}; oracle=[]
    for row in test:
        pred,p,ok,nev=direct(row,np.arange(15))
        oracle.append([100*np.sqrt(np.mean((pred-row)**2))/row.max(),100*np.max(np.abs(pred-row))/row.max(),*p,ok,nev])
    pd.DataFrame(oracle,columns=["peak_nrmse","peak_maxerr","A","k","b","converged","total_nfev"]).to_csv(OUT/"oracle.csv",index=False)
    osname=platform.platform()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as processor_key:
            cpu=winreg.QueryValueEx(processor_key,"ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        cpu=platform.processor()
    metadata={"data_sha256":hashlib.sha256(raw).hexdigest(),"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__,"torch":torch.__version__,"hardware":cpu or platform.processor(),"platform":osname,"threads":1}
    (OUT/"environment.json").write_text(json.dumps(metadata,indent=2))
    for layout,mask in LAYOUTS.items():
        mask=np.array(mask)
        names=NAMES if layout=="four" else ["hard"]
        for seed in SEEDS if layout=="four" else SEEDS[:3]:
            rng=np.random.default_rng(10000+seed)
            gauss=rng.standard_normal(test.shape)[:,mask]
            heavy=rng.standard_t(3,test.shape)[:,mask]/np.sqrt(3)
            drift=rng.normal(size=(len(test),1))
            cases={"clean":(test,test[:,mask]),"gauss10":(test,test[:,mask]*(1+.1*gauss)),
                   "gauss40":(test,test[:,mask]*(1+.4*gauss)),"t10":(test,test[:,mask]*(1+.1*heavy)),
                   "gain10":(test,test[:,mask]*(1+.1*drift)),
                   "intact":(intact,intact[:,mask]),"rupture":(broken,broken[:,mask])}
            if layout!="four":
                cases={"gauss10":cases["gauss10"]}
            print(layout,seed,flush=True)
            models={}
            for name in names:
                model,step,grad=train(name,mask,Y[a],Y[v],seed)
                models[name]=model
                training.append([layout,seed,name,step,sum(p.numel() for p in model.parameters()),*(grad or [np.nan]*3)])
            for case,(clean,obs) in cases.items():
                preds={}; params={}
                with torch.no_grad():
                    for name,model in models.items():
                        pred,aux=model(t(obs))
                        preds[name]=pred.numpy()
                        if name=="hard":
                            params[name]=aux.numpy()
                preds["pchip"]=np.stack([monotone(row,mask) for row in obs])
                if layout=="four":
                    for name in ["trf","trf_huber"]:
                        # Clean observations and both independent generators are identical across seeds.
                        key=(case,name,0 if case in ("clean","intact","rupture") else seed)
                        if key not in cache:
                            fits=[direct(row,mask,name=="trf_huber") for row in obs]
                            cache[key]=(np.stack([f[0] for f in fits]),np.stack([f[1] for f in fits]),
                                        np.mean([f[2] for f in fits]),np.median([f[3] for f in fits]))
                        preds[name],params[name],success,evals=cache[key]
                        diagnostics.append([case,seed,name,success,evals])
                for name,pred in preds.items():
                    h,allerr,mse,maximum=summarize(pred,clean,mask)
                    result.extend((layout,case,seed,name,i,*row) for i,row in enumerate(zip(h,allerr,mse,maximum)))
                    if layout=="four":
                        per_point=100*np.abs(pred-clean)/clean.max(1)[:,None]
                        hidden_errors.extend([case,seed,name,float(d),float(err)] for d,err in zip(D,per_point.mean(0)))
                    if layout=="four" and seed==SEEDS[0] and case in ("gauss10","rupture","intact","gauss40") and name in ("hard","trf","shared3","pchip"):
                        np.savez_compressed(OUT/f"example_{case}_{name}.npz",pred=pred,obs=obs,clean=clean,params=params.get(name,[]),mask=mask)
                if layout=="four" and seed==SEEDS[0] and case=="gauss10":
                    for name in ["hard","trf","trf_huber","pchip"]:
                        def call(row):
                            if name=="hard":
                                with torch.no_grad():
                                    return models["hard"](t(row[None,:]))[0].numpy()
                            if name=="pchip":
                                return monotone(row,mask)
                            return direct(row,mask,name=="trf_huber")[0]
                        for r in obs[:20]:
                            call(r)
                        for i,r in enumerate(obs[:100]):
                            start=time.perf_counter_ns()
                            call(r)
                            speed.append([name,i,(time.perf_counter_ns()-start)/1e6])
            pd.DataFrame(result,columns=["layout","case","seed","model","test_index","hidden_pct","all_pct","mse","max_pct"]).to_csv(OUT/"scores.csv.gz",index=False)
    pd.DataFrame(training,columns=["layout","seed","model","step","weights","grad_data","grad_penalty","cosine"]).to_csv(OUT/"training.csv",index=False)
    pd.DataFrame(diagnostics,columns=["case","seed","model","success_rate","median_total_nfev"]).to_csv(OUT/"solvers.csv",index=False)
    pd.DataFrame(speed,columns=["model","test_index","ms"]).to_csv(OUT/"timing.csv",index=False)
    pd.DataFrame(hidden_errors,columns=["case","seed","model","d","mean_point_error_pct"]).to_csv(OUT/"point_errors.csv",index=False)
    print("Complete",flush=True)

if __name__=="__main__":
    main()

