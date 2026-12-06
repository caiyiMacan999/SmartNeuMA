"""STEP10.4 E02: run the verified full task and audit all frozen diagnostics.
Internal detailed gradient audit; invoke via run_reproduction.py --audit gradients --confirm-full. Does not modify any packaged file.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
TOL = 1e-4  # unchanged STEP10.3 absolute screening tolerance
FILES = {
    'gradient_summary.csv': (15, ['seed','model'], ['valid_cosine_steps']),
    'gradient_steps.csv': (6750, ['seed','model','step'], []),
    'reconstruction_check.csv': (30, ['seed','model','sigma'], ['selected_step']),
}
PRIMARY = {
    'gradient_summary.csv': ['median_encoder_grad','p95_encoder_grad','max_encoder_grad'],
    'gradient_steps.csv': ['loss','data_loss','encoder_grad_norm','all_grad_norm'],
    'reconstruction_check.csv': ['hidden_pct'],
}

def audit(ref, actual):
    import numpy as np
    import pandas as pd
    report = {}; frames = {}; primary_ok = True; extended_ok = True
    for name, (n, keys, discrete) in FILES.items():
        a, b = (pd.read_csv(d/name) for d in (actual, ref))
        if list(a.columns) != list(b.columns): raise ValueError('Column mismatch: '+name)
        for x in (a,b):
            if len(x)!=n or x[keys].isna().any().any() or x.duplicated(keys).any():
                raise ValueError('Invalid count or key: '+name)
        a,b = (x.set_index(keys).sort_index() for x in (a,b))
        if not a.index.equals(b.index): raise ValueError('Key mismatch: '+name)
        frames[name]=(a,b); rec={}
        for col in a.columns:
            av,bv = (x[col].to_numpy(dtype=float) for x in (a,b))
            same_na=bool(np.array_equal(np.isnan(av),np.isnan(bv)))
            finite=bool(not np.isinf(av).any() and not np.isinf(bv).any())
            valid=np.isfinite(av)&np.isfinite(bv)
            diff=np.abs(av[valid]-bv[valid]); maxdiff=float(diff.max()) if diff.size else 0.0
            tol=0 if col in discrete else TOL
            ok=same_na and finite and maxdiff<=tol
            item=dict(max_abs_difference=maxdiff,compared=int(valid.sum()),missing_mask_equal=same_na,finite_or_expected_missing=finite,screening_tolerance=tol,status='PASS' if ok else 'REVIEW')
            if diff.size:
                ix=a.index[np.flatnonzero(valid)[int(diff.argmax())]]
                item['worst_key']=[str(v) for v in (ix if isinstance(ix,tuple) else (ix,))]
            rec[col]=item
            if col in PRIMARY[name]: primary_ok &= ok
            else: extended_ok &= ok
        report[name]=rec
    # Confirm reported summary is derived from each run's own steps, not only copied.
    derived_ok=True
    pooled=[]
    for idx in (0,1):
        g=frames['gradient_steps.csv'][idx].reset_index(); s=frames['gradient_summary.csv'][idx]; out=[]
        for (seed,model),x in g.groupby(['seed','model']):
            c=x.cosine.dropna(); row=dict(median_encoder_grad=x.encoder_grad_norm.median(),p95_encoder_grad=x.encoder_grad_norm.quantile(.95),max_encoder_grad=x.encoder_grad_norm.max(),median_data_grad=x.data_grad_norm.median(),median_penalty_grad=x.penalty_grad_norm.median() if model=='soft3' else np.nan,negative_cosine_fraction=(c<0).mean() if len(c) else np.nan,valid_cosine_steps=len(c))
            out.append(dict(seed=seed,model=model,**row))
        d=pd.DataFrame(out).set_index(['seed','model']).sort_index()
        derived_ok &= bool(np.allclose(s[d.columns].to_numpy(float),d.to_numpy(float),rtol=1e-12,atol=1e-12,equal_nan=True))
        soft=g[g.model=='soft3']; c=soft.cosine.dropna(); r=soft.penalty_data_ratio.dropna()
        pooled.append(dict(models={m:dict(median=float(x.encoder_grad_norm.median()),maximum=float(x.encoder_grad_norm.max())) for m,x in g.groupby('model')},valid_cosine_count=len(c),negative_cosine_count=int((c<0).sum()),median_cosine=float(c.median()),median_penalty_data_ratio=float(r.median()),ratio_above_one_count=int((r>1).sum()),valid_ratio_count=len(r)))
    a,b=frames['gradient_steps.csv']; ca,cb=(x['cosine'].to_numpy(float) for x in (a,b)); valid=np.isfinite(ca)&np.isfinite(cb)
    sign_changes=int(np.count_nonzero((ca[valid]<0)!=(cb[valid]<0)))
    exact_counts=all(pooled[0][k]==pooled[1][k] for k in ['valid_cosine_count','negative_cosine_count','ratio_above_one_count','valid_ratio_count'])
    extended_ok &= derived_ok and exact_counts and sign_changes==0
    # Rounded manuscript figures: this is descriptive, not a replacement for numeric screening.
    def manuscript_round(p):
        return dict(models={k:{m:format(v,'.5f') for m,v in d.items()} for k,d in p['models'].items()},median_cosine=format(p['median_cosine'],'.3f'),negative_count=p['negative_cosine_count'],negative_percent=format(100*p['negative_cosine_count']/p['valid_cosine_count'],'.1f'),median_ratio=format(p['median_penalty_data_ratio'],'.3f'),ratio_above_one_percent=format(100*p['ratio_above_one_count']/p['valid_ratio_count'],'.1f'))
    return dict(primary_screen='PASS' if primary_ok else 'REVIEW',extended_screen='PASS' if extended_ok else 'REVIEW',summary_recomputed_from_steps=bool(derived_ok),negative_cosine_sign_changes=sign_changes,pooled_counts_equal=bool(exact_counts),frozen_pooled=pooled[1],rerun_pooled=pooled[0],manuscript_rounded_frozen=manuscript_round(pooled[1]),manuscript_rounded_rerun=manuscript_round(pooled[0]),manuscript_rounded_equal=manuscript_round(pooled[1])==manuscript_round(pooled[0]),columns=report)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-run',type=Path,help='Audit an existing full E02 run directory without retraining')
    args=p.parse_args()
    runner=ROOT/'run_reproduction.py'; ref=ROOT/'repro/supplement_gradients_results'
    if not runner.is_file(): raise SystemExit('Place this script next to run_reproduction.py.')
    if args.audit_run:
        run=args.audit_run.resolve(); subprocess.run([sys.executable,str(ROOT/'verify_package.py')],cwd=ROOT,check=True)
    else:
        old=set((ROOT/'runs').glob('*/summary.json'))
        rc=subprocess.run([sys.executable,str(runner),'--mode','full','--confirm-full','--tasks','E02'],cwd=ROOT).returncode
        new=set((ROOT/'runs').glob('*/summary.json'))-old
        if len(new)!=1: raise SystemExit('Could not identify exactly one new run; inspect terminal output.')
        run=new.pop().parent
        print('Original runner exit code:',rc,flush=True)
    base=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    if base.get('mode')!='full' or 'E02' not in base.get('tasks',{}): raise SystemExit('Expected full E02 run.')
    actual=run/'E02/output'
    result={'scope':'E02 full rerun only; not full paper reproduction','original_runner':base,'screening_tolerance':TOL}
    try:
        if base['tasks']['E02'].get('status')=='FAIL': raise RuntimeError('Original E02 runner failed')
        result.update(audit(ref,actual))
        c1,c2=(json.loads((d/'config.json').read_text()) for d in (actual,ref))
        keys=['dataset_sha256','benchmark_sha256','script_sha256','seeds','steps','training_noise','mask','threads']
        result['protocol_equal']=all(c1[k]==c2[k] for k in keys)
        result['torch_frozen']=c2['torch'];result['torch_rerun']=c1['torch']
        result['status']='PASS' if base['tasks']['E02']['status']=='PASS' and base.get('frozen_integrity_after_run')=='PASS' and result['primary_screen']==result['extended_screen']=='PASS' and result['protocol_equal'] else 'REVIEW'
    except Exception as e:
        result.update(status='FAIL',error=str(e))
    subprocess.run([sys.executable,str(ROOT/'verify_package.py')],cwd=ROOT,check=True)
    report=run/'E02_audit.json'; report.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    archive=run/'E02_acceptance.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for x in [report,run/'summary.json',run/'E02/run.log',actual/'config.json',*(actual/n for n in FILES)]:
            if x.is_file():z.write(x,x.relative_to(run).as_posix())
    print('E02 AUDIT:',result['status'],flush=True)
    for k in ['primary_screen','extended_screen','protocol_equal','negative_cosine_sign_changes','pooled_counts_equal','manuscript_rounded_equal']:
        print(k,':',result.get(k),flush=True)
    print('UPLOAD:',archive,flush=True)
    if result['status']!='PASS': raise SystemExit(1)

if __name__=='__main__':main()
