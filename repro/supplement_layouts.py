"""E06: fixed common held-out coordinates for all observation layouts."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmark import D, LAYOUTS, SEEDS, train, t, monotone, summarize

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "supplement_layouts_results"
SEEDS = SEEDS[:3]
SIGMAS = [0.1, 0.4]
COMMON = np.array(sorted(set(range(len(D))) - set().union(*map(set, LAYOUTS.values()))))
EXPECTED_HASH = "73f5f628b3a29b74f1c36be75d1f1857e313017f7aae7a39d11fd0fb692c9ee5"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    source = ROOT / "fem_fabric_dataset.csv"
    if sha(source) != EXPECTED_HASH:
        raise ValueError("Frozen dataset checksum mismatch")
    df = pd.read_csv(source)
    Y = df.values[:, 2:]
    assert Y.shape == (2000, 15) and np.isfinite(Y).all()
    splitfile = ROOT / "results" / "splits.npz"
    with np.load(splitfile) as split:
        a, v, e = (split[k] for k in ("train", "valid", "test"))
    order = np.random.default_rng(20261127).permutation(len(Y))
    assert all(np.array_equal(x, y) for x, y in zip((a,v,e),np.split(order,[1500,1800])))
    assert COMMON.tolist() == [5,7,9]
    test = Y[e]
    peak = np.maximum(np.max(np.abs(test),axis=1),1e-9)
    prior = pd.read_csv(ROOT / "results" / "scores.csv.gz")
    prior = prior[(prior.case=="gauss10") & prior.seed.isin(SEEDS) & prior.model.isin(["hard","pchip"])]
    rows = []
    checks = []
    for layout, mask in LAYOUTS.items():
        mask = np.array(mask)
        for seed in SEEDS:
            model,step,_ = train("hard",mask,Y[a],Y[v],seed)
            noise = np.random.default_rng(10000+seed).standard_normal(test.shape)[:,mask]
            for sigma in SIGMAS:
                obs = test[:,mask]*(1+sigma*noise)
                with torch.no_grad():
                    pred = model(t(obs))[0].numpy()
                preds = {"hard":pred,"pchip":np.stack([monotone(row,mask) for row in obs])}
                for name,pred in preds.items():
                    hidden, allerr, _, _ = summarize(pred,test,mask)
                    common = 100*np.sqrt(((pred[:,COMMON]-test[:,COMMON])**2).mean(axis=1))/peak
                    if not np.isfinite(np.column_stack([hidden,allerr,common])).all():
                        raise ValueError("Nonfinite scores")
                    if sigma == .1:
                        old = prior[(prior.layout==layout)&(prior.seed==seed)&(prior.model==name)].sort_values("test_index")
                        assert old.test_index.tolist() == list(range(len(test)))
                        maxdiff = float(np.max(np.abs(hidden-old.hidden_pct.to_numpy())))
                        alldiff = float(np.max(np.abs(allerr-old.all_pct.to_numpy())))
                        checks.append([layout,seed,name,maxdiff,alldiff])
                        if max(maxdiff,alldiff)>1e-4:
                            raise ValueError(f"Historical score mismatch {layout} {seed} {name}")
                    rows.extend([layout,seed,sigma,name,i,len(mask),h,g,c] for i,(h,g,c) in enumerate(zip(hidden,allerr,common)))
            print(f"Finished {layout} seed={seed}, checkpoint={step}, rows={len(rows)}",flush=True)
    scores = pd.DataFrame(rows,columns=["layout","seed","sigma","model","test_index","n_obs","hidden_pct","all_pct","common_pct"])
    metrics = ["hidden_pct","all_pct","common_pct"]
    keys = ["layout","sigma","model","n_obs"]
    sm = scores.groupby(keys+["seed"],as_index=False)[metrics].mean()
    summary = sm.groupby(keys)[metrics].agg(["mean","std"])
    summary.columns = ["_".join(x) for x in summary.columns]
    summary = summary.reset_index()
    assert len(scores)==12000 and len(sm)==60 and len(summary)==20 and len(checks)==30
    OUT.mkdir(exist_ok=False)
    scores.to_csv(OUT/"scores.csv.gz",index=False)
    sm.to_csv(OUT/"seed_means.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(checks,columns=["layout","seed","model","max_hidden_delta","max_all_delta"]).to_csv(OUT/"reconstruction_check.csv",index=False)
    config = dict(seeds=SEEDS,sigmas=SIGMAS,layouts=LAYOUTS,common_indices_zero_based=COMMON.tolist(),
        common_d=D[COMMON].tolist(),dataset_sha256=sha(source),split_sha256=sha(splitfile),
        benchmark_sha256=sha(ROOT/"benchmark.py"),prior_scores_sha256=sha(ROOT/"results"/"scores.csv.gz"),
        script_sha256=sha(Path(__file__).resolve()),torch=torch.__version__,numpy=np.__version__,
        scope="Same fixed test curves and noise draws; common held-out coordinates primary, all 15 points secondary; layout-specific hidden scores not directly comparable. PCHIP uses existing monotone projection and clamps beyond last observation.")
    (OUT/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(f"E06 COMPLETE: {len(scores)} rows",flush=True)

if __name__ == "__main__":
    main()
