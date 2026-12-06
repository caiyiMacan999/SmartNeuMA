"""Single-thread CPU batch-one latency, clean full-information fits and noise amplitudes."""
import time
import numpy as np
import pandas as pd
import torch
from benchmark import OUT, ROOT, LAYOUTS, NAMES, SEEDS, direct, fibers, monotone, t, train
def main():
    split=np.load(OUT/"splits.npz")
    data=pd.read_csv(ROOT/"fem_fabric_dataset.csv").values[:,2:]
    held=data[split["test"]];mask=np.array(LAYOUTS["four"])
    due=np.random.default_rng(10013).standard_normal(held.shape)[:,mask]
    obs=held[:,mask]*(1+.1*due)
    engines={}; train_times=[]
    for name in NAMES:
        start=time.perf_counter()
        model,step,_=train(name,mask,data[split["train"]],data[split["valid"]],13)
        train_times.append([name,step,time.perf_counter()-start])
        def call(x,model=model):
            with torch.no_grad():
                return model(t(x[None,:]))[0].numpy()
        engines[name]=call
    for name,solver in [("trf",False),("trf_huber",True)]:
        engines[name] = lambda x,solver=solver:direct(x,mask,solver)[0]
    engines["pchip"]=lambda x:monotone(x,mask)
    # Data already reside in system RAM. Neural calls include NumPy-to-tensor conversion,
    # the decoder and the conversion to a NumPy view. Solvers include all three starts.
    for f in engines.values():
        for row in obs[:20]:
            f(row)
    times=[]
    rng=np.random.default_rng(305)
    for i,row in enumerate(obs[:100]):
        for name in rng.permutation(list(engines)):
            start=time.perf_counter_ns()
            engines[name](row)
            times.append([name,i,(time.perf_counter_ns()-start)/1e6])
    pd.DataFrame(times,columns=["model","test_index","ms"]).to_csv(OUT/"latency.csv",index=False)
    pd.DataFrame(train_times,columns=["model","selected_step","seconds"]).to_csv(OUT/"train_walltime.csv",index=False)
    values=[]; comparisons=[]
    for label,curves in zip(["lattice","intact","rupture"],[held,*fibers(len(held),71029)]):
        for i,row in enumerate(curves):
            fit,p,ok,nfev=direct(row,np.arange(15))
            values.append([label,i,100*np.sqrt(np.mean((fit-row)**2))/row.max(),100*np.max(np.abs(fit-row))/row.max(),np.any(np.diff(row)<0)])
    for seed in SEEDS:
        noise=np.random.default_rng(10000+seed).standard_normal(held.shape)[:,mask]
        for sigma in [.1,.4]:
            per=100*np.sqrt(np.mean((held[:,mask]*sigma*noise)**2,axis=1))/held.max(1)
            comparisons.extend([seed,sigma,i,x] for i,x in enumerate(per))
    pd.DataFrame(values,columns=["family","id","rmse_pct","max_pct","decreases"]).to_csv(OUT/"family_fits.csv",index=False)
    pd.DataFrame(comparisons,columns=["seed","sigma","id","input_rms_pct"]).to_csv(OUT/"input_noise.csv",index=False)

if __name__=="__main__":
    main()

