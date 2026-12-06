"""E01: matched single/multistart TRF benchmark; run beside benchmark.py.
No existing results are overwritten. Default: all 5 seeds and 200 test curves.
"""
import benchmark as b  # sets CPU threading before importing numerical libraries
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares
import torch

EXPECTED_SHA = '73f5f628b3a29b74f1c36be75d1f1857e313017f7aae7a39d11fd0fb692c9ee5'
START = (45., .06)  # middle of the three prespecified R1 starts, not test-selected


def single_fit(obs, mask, robust=False):
    d = b.D[mask]
    start_a = max(201., float(np.max(obs / np.maximum(d, .01))) * 1.4)
    fit = least_squares(
        lambda p: (b.formula(d, p) - obs) / 1000,
        [start_a, *START], jac=lambda p: b.jac(d, p) / 1000,
        bounds=([100, 5, 0], [np.inf, np.inf, .1]),
        loss='huber' if robust else 'linear', f_scale=.05,
        x_scale=[10000, 40, .05], ftol=1e-7, xtol=1e-7,
        gtol=1e-7, max_nfev=100)
    return b.formula(b.D, fit.x), bool(fit.success), int(fit.nfev)


def multi_fit(obs, mask, robust=False):
    pred, _, ok, nfev = b.direct(obs, mask, robust)
    return pred, bool(ok), int(nfev)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=200, help='smoke-test limit; leave unchanged for final experiment')
    parser.add_argument('--seed-limit', type=int, default=5, help='smoke-test seed limit; leave unchanged for final experiment')
    parser.add_argument('--output', default='supplement_trf_results')
    args = parser.parse_args()
    if not 1 <= args.limit <= 200 or not 1 <= args.seed_limit <= 5:
        parser.error('limit must be 1..200 and seed-limit 1..5')
    src = b.ROOT / 'fem_fabric_dataset.csv'
    data_hash = hashlib.sha256(src.read_bytes()).hexdigest()
    if data_hash != EXPECTED_SHA:
        raise ValueError('Frozen dataset checksum mismatch')
    df = pd.read_csv(src)
    if df.shape != (2000, 17) or not np.isfinite(df.values).all():
        raise ValueError('Unexpected frozen dataset')
    split = np.load(b.OUT / 'splits.npz')
    a, v, e = [split[k] for k in ('train', 'valid', 'test')]
    expected = np.split(np.random.default_rng(20261127).permutation(len(df)), [1500, 1800])
    if not all(np.array_equal(x, y) for x, y in zip((a, v, e), expected)):
        raise ValueError('Split does not match the verified benchmark')
    y = df.values[:, 2:]
    held = y[e]
    mask = np.array(b.LAYOUTS['four'])
    seeds = b.SEEDS[:args.seed_limit]
    out = b.ROOT / args.output
    out.mkdir(exist_ok=False)  # refuse to overwrite any prior run
    started = time.perf_counter()
    rows = []
    metadata = dict(dataset_sha256=data_hash, benchmark_sha256=hashlib.sha256(Path(b.__file__).read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    python=sys.version, platform=platform.platform(), processor=platform.processor(),
                    numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, torch=torch.__version__,
                    threads=torch.get_num_threads(), seeds=seeds, test_count=args.limit,
                    observation_indices=mask.tolist(), observation_coordinates=b.D[mask].tolist(),
                    fixed_start=list(START), multi_starts=[[12,.02],[45,.06],[110,.09]],
                    warmup_per_method_per_condition=20, timing_order_seed=305,
                    note='Solver success means termination criterion met, not proof of global optimality. Neural solver fields are not applicable.')
    (out / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    order_rng = np.random.default_rng(305)
    for seed in seeds:
        print(f'Training fixed-law model, seed={seed}', flush=True)
        model, step, _ = b.train('hard', mask, y[a], y[v], seed)
        def neural(obs):
            with torch.no_grad():
                pred = model(b.t(obs[None, :]))[0].numpy()[0]
            return pred, None, None
        methods = {
            'hard': neural,
            'trf_single': lambda x: single_fit(x, mask),
            'trf_multi': lambda x: multi_fit(x, mask),
            'huber_single': lambda x: single_fit(x, mask, True),
            'huber_multi': lambda x: multi_fit(x, mask, True),
        }
        # Match benchmark.main: draw noise on all 15 coordinates before selecting observations.
        gauss = np.random.default_rng(10000 + seed).standard_normal(held.shape)[:, mask]
        for sigma in (.1, .4):
            obs = held[:, mask] * (1 + sigma * gauss)
            for f in methods.values():
                for x in obs[:20]:
                    f(x)
            for i in range(args.limit):
                for name in order_rng.permutation(list(methods)):
                    begin = time.perf_counter_ns()
                    pred, ok, nfev = methods[name](obs[i])
                    ms = (time.perf_counter_ns() - begin) / 1e6
                    hidden, full, mse, maximum = b.summarize(pred[None, :], held[i:i+1], mask)
                    rows.append(dict(seed=seed, sigma=sigma, test_index=i, dataset_index=int(e[i]), model=name,
                                     hidden_pct=float(hidden[0]), all_pct=float(full[0]), mse=float(mse[0]),
                                     max_pct=float(maximum[0]), ms=ms, success=ok, total_nfev=nfev,
                                     selected_step=step if name == 'hard' else None))
            print(f'Finished seed={seed}, sigma={sigma:.1f}, rows={len(rows)}', flush=True)
    records = pd.DataFrame(rows)
    required = len(seeds) * 2 * args.limit * 5
    if len(records) != required or records.duplicated(['seed','sigma','test_index','model']).any():
        raise RuntimeError('Unexpected result count or duplicate keys')
    if not np.isfinite(records[['hidden_pct','all_pct','mse','max_pct','ms']].to_numpy()).all():
        raise RuntimeError('Nonfinite result detected')
    records.to_csv(out / 'scores_latency.csv', index=False)
    seed_means = records.groupby(['sigma','model','seed'], as_index=False).agg(hidden_pct=('hidden_pct','mean'), mse=('mse','mean'), median_ms=('ms','median'))
    seed_means.to_csv(out / 'seed_means.csv', index=False)
    stats = seed_means.groupby(['sigma','model']).agg(mean_hidden_pct=('hidden_pct','mean'), sd_hidden_pct=('hidden_pct','std')).join(
        records.groupby(['sigma','model']).agg(median_ms=('ms','median'), p95_ms=('ms',lambda x:x.quantile(.95))))
    solver = records[records.model != 'hard'].copy()
    solver['success'] = solver['success'].astype(float)
    stats = stats.join(solver.groupby(['sigma','model']).agg(success_rate=('success','mean'), median_total_nfev=('total_nfev','median'))).reset_index()
    stats.to_csv(out / 'summary.csv', index=False)
    # Paired seed-level comparisons, preserving the same test specimens across methods.
    wide = seed_means.pivot(index=['sigma','seed'],columns='model',values='hidden_pct')
    pairs = []
    for x in ('trf_single','trf_multi','huber_single','huber_multi'):
        for (sigma, seed), val in (wide['hard'] - wide[x]).items():
            pairs.append(dict(sigma=sigma, seed=seed, comparator=x, hard_minus_other_pp=val))
    pd.DataFrame(pairs).to_csv(out / 'paired_seed_differences.csv', index=False)
    print(stats.to_string(index=False), flush=True)
    print(f'E01 COMPLETE: {len(records)} rows; {time.perf_counter()-started:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
