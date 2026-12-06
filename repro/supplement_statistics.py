"""E05: paired crossed seed/curve sensitivity on the fixed split.
No retraining. Intervals are descriptive, not population-level guarantees.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEEDS = [13, 29, 43, 67, 89]
CASES = ["gauss10", "gauss40"]
N = 200
B = 10000
FILES = {
    "R1": "results/scores.csv.gz",
    "E01": "supplement_trf_results/scores_latency.csv",
    "E03": "supplement_simple_results/scores.csv.gz",
    "E04": "supplement_ablation_results/scores.csv.gz",
}
MODELS = {
    "R1": ["trf", "trf_huber", "pchip", "shared3", "shared8", "soft3", "attention", "hard_huber"],
    "E01": ["trf_single", "huber_single"],
    "E03": ["affine450", "affine2000", "masked_ridge", "dense_ridge"],
    "E04": ["compact_shared3", "compact_soft05", "soft001", "soft01", "soft1", "soft10"],
}

def load(source):
    d = pd.read_csv(ROOT / FILES[source])
    if source == "R1":
        d = d[d.layout == "four"].copy()
    if source == "E01":
        d["case"] = d.sigma.map({.1:"gauss10", .4:"gauss40"})
    d = d[d.case.isin(CASES)].copy()
    keys = ["case", "model", "seed", "test_index"]
    if d.duplicated(keys).any() or not np.isfinite(d.hidden_pct).all():
        raise ValueError("Invalid score records: " + source)
    return d

def matrix(d, case, model):
    p = d[(d.case == case) & (d.model == model)].pivot(index="seed", columns="test_index", values="hidden_pct")
    if p.index.tolist() != SEEDS or p.columns.tolist() != list(range(N)) or not np.isfinite(p.to_numpy()).all():
        raise ValueError(f"Incomplete paired matrix: {case}, {model}")
    return p.to_numpy()

def ci(x):
    return np.quantile(x,[.025,.975]).tolist()

def main():
    data = {s:load(s) for s in FILES}
    out = ROOT / "supplement_statistics_results"
    out.mkdir(exist_ok=False)
    rng = np.random.default_rng(20261201)
    # Crossed resampling: the same seed indices and the same curve indices
    # are used for both methods and for every comparison.
    seed_w = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1/len(SEEDS)), size=B) / len(SEEDS)
    curve_w = rng.multinomial(N, np.full(N, 1/N), size=B) / N
    summary, seed_rows = [], []
    for source, models in MODELS.items():
        for case in CASES:
            ref = matrix(data[source],case,"hard")
            ref_base = matrix(data["R1"],case,"hard")
            # E01 uses per-sample inference; rounding can differ slightly from batch inference.
            if not np.allclose(ref, ref_base, atol=1e-4, rtol=0):
                raise ValueError("Hard reference mismatch: "+source)
            for model in models:
                delta = ref - matrix(data[source],case,model)
                by_seed = delta.mean(axis=1)
                curve_ci = ci(curve_w @ delta.mean(axis=0))
                seed_ci = ci(seed_w @ by_seed)
                both_ci = ci(np.sum((seed_w @ delta)*curve_w,axis=1))
                supervision = "extra_clean_dense_labels" if model=="dense_ridge" else "matched_sparse_information"
                summary.append(dict(source=source,case=case,baseline=model,supervision=supervision,
                    mean_delta_pp=delta.mean(),seed_sd_pp=by_seed.std(ddof=1),
                    seeds_hard_better=int((by_seed<0).sum()),
                    seed_min_pp=by_seed.min(),seed_max_pp=by_seed.max(),
                    curve_ci_lo=curve_ci[0],curve_ci_hi=curve_ci[1],
                    seed_ci_lo=seed_ci[0],seed_ci_hi=seed_ci[1],
                    crossed_ci_lo=both_ci[0],crossed_ci_hi=both_ci[1]))
                seed_rows.extend(dict(source=source,case=case,baseline=model,seed=seed,delta_pp=x)
                                 for seed,x in zip(SEEDS,by_seed))
            print(f"Finished {source} {case}",flush=True)
    pd.DataFrame(summary).to_csv(out/"paired_sensitivity.csv",index=False)
    pd.DataFrame(seed_rows).to_csv(out/"seed_differences.csv",index=False)
    config=dict(seeds=SEEDS,curves=N,bootstrap_replicates=B,rng_seed=20261201,
        contrast="Hard minus baseline; negative favors Hard",
        scope="Fixed training/validation/test split; crossed seed and test-curve bootstrap. Only five seeds; descriptive unadjusted percentile intervals, no multiple-comparison or population inference.",
        files={s:{"path":p,"sha256":hashlib.sha256((ROOT/p).read_bytes()).hexdigest()} for s,p in FILES.items()},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(f"E05 COMPLETE: {len(summary)} comparisons; {len(seed_rows)} seed differences",flush=True)

if __name__=="__main__":
    main()
