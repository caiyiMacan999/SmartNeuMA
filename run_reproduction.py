"""Safe reviewer runner. Each historical entry runs on a fresh copy of verified inputs."""
import argparse, json, os, sys, shutil, subprocess, datetime, uuid
from pathlib import Path
from verify_package import digest, main as verify
ROOT=Path(__file__).resolve().parent
# (script list, output directory, result file, expected rows, unique keys, numerical columns)
TASKS={
 'R1':('benchmark.py diagnostics.py report.py','results','scores.csv.gz',67800,['layout','case','seed','model','test_index'],['hidden_pct','all_pct','max_pct']),
 'E01':('supplement_trf.py','supplement_trf_results','scores_latency.csv',10000,['seed','sigma','test_index','model'],['hidden_pct','all_pct','max_pct']),
 'E02':('supplement_gradients.py','supplement_gradients_results','gradient_summary.csv',15,['seed','model'],['median_encoder_grad','p95_encoder_grad','max_encoder_grad']),
 'E03':('supplement_simple.py','supplement_simple_results','scores.csv.gz',35000,['case','seed','model','test_index'],['hidden_pct','all_pct','negative','nonmonotone']),
 'E04':('supplement_ablation.py','supplement_ablation_results','scores.csv.gz',63000,['case','seed','model','test_index'],['hidden_pct','all_pct','negative','nonmonotone']),
 'E05':('supplement_statistics.py','supplement_statistics_results','paired_sensitivity.csv',40,['source','case','baseline'],['mean_delta_pp','crossed_ci_lo','crossed_ci_hi','curve_ci_lo','curve_ci_hi','seed_ci_lo','seed_ci_hi','seed_sd_pp','seeds_hard_better']),
 'E06':('supplement_layouts.py','supplement_layouts_results','scores.csv.gz',12000,['layout','sigma','seed','model','test_index'],['hidden_pct','all_pct','common_pct']),
 'E07':('supplement_structured.py','supplement_structured_results','scores.csv.gz',35000,['case','seed','model','test_index'],['hidden_pct','all_pct','negative','nonmonotone']),
 'E08-pilot':('e08_membrane_pilot.py','e08_membrane_pilot_results','diagnostics.csv',12,['specimen'],['mesh_nrmse_pct','v2_full_fit_nrmse_pct','v2_eight_hidden_nrmse_pct']),
 'E08-data':('e08_membrane_dataset.py','e08_membrane_dataset_results','specimens.csv',1000,['specimen'],[]),
 'E08':('e08_membrane_train.py','e08_membrane_train_results','scores.csv',7500,['model','seed','condition','specimen'],['hidden_nrmse_pct','full_nrmse_pct','negative','own_monotonic_violation','cross_monotonic_violation','origin_abs_max']),
 'E08-budget':('e08_membrane_budget.py','e08_membrane_budget_results','scores.csv',2500,['model','seed','specimen'],['hidden_nrmse_pct','full_nrmse_pct','negative','own_monotonic_violation','cross_monotonic_violation','origin_abs_max']),
 'E09-pilot':('e09_crimp_pilot.py','e09_crimp_pilot_results','diagnostics.csv',24,['specimen'],['full_fit_nrmse_pct','sparse_trf_hidden_nrmse_pct','pchip_hidden_nrmse_pct']),
 'E09':('e09_crimp_train.py','e09_crimp_train_results','scores.csv.gz',95000,['method','seed','case','test_index'],['hidden_pct','all_pct','negative','nonmonotone']),
 'R6':('r6_mismatch_noise_diagnostic.py','r6_mismatch_noise_results','scores.csv',2000,['seed','sigma','test_index'],['full_fit_nrmse_pct','observed_mismatch_rms_pct','input_noise_rms_pct','reference_observation_residual_rms_pct']),
}
QUICK={
 'R1':('core_smoke','scores.csv',27,['layout','model','test_index'],['hidden_pct']),
 'E06':('core_smoke','scores.csv',30,['layout','model','test_index'],['hidden_pct']),
 'E01':('supplement_trf_results','scores_latency.csv',30,None,None),
 'E02':('supplement_gradients_quick','gradient_steps.csv',15,['seed','model','step'],['encoder_grad_norm']),
 'E03':('supplement_simple_quick','scores.csv.gz',7000,None,None),
 'E04':('supplement_ablation_quick','scores.csv.gz',12600,None,None),
 'E07':('supplement_structured_quick','scores.csv.gz',7000,None,None),
 'E08-data':('e08_membrane_dataset_smoke','specimens.csv',12,None,None),
 'E08':('e08_membrane_train_smoke','scores.csv',45,None,None),
 'E08-budget':('e08_membrane_budget_smoke','scores.csv',15,None,None),
 'E09':('e09_crimp_train_quick','scores.csv.gz',285,None,None),
}
DEFAULT_QUICK=['R1','E01','E02','E03','E04','E05','E06','E07','E08','E08-budget','E09','R6','figures','tables']
DEFAULT_FULL=['R1','E01','E02','E03','E04','E05','E06','E07','E08-pilot','E08-data','E08','E08-budget','E09-pilot','E09','R6','figures','tables']

def verified_inputs():
    hashes=json.loads((ROOT/'SHA256.json').read_text())
    frozen={k[6:]:v for k,v in hashes.items() if k.startswith('repro/')}
    frozen.update({k:v['sha256'] for k,v in json.loads((ROOT/'materialize.json').read_text())['files'].items()})
    return frozen

def copy_inputs(dest,frozen):
    dest.mkdir(parents=True)
    for rel,h in frozen.items():
        src=ROOT/'repro'/rel; target=dest/rel
        if digest(src)!=h:raise RuntimeError('Input changed: '+rel)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
        if digest(target)!=h:raise RuntimeError('Copy mismatch: '+rel)

def compare_csv(actual,reference,n,keys,cols,compare):
    import numpy as np
    import pandas as pd
    a=pd.read_csv(actual)
    if len(a)!=n or a[keys].isna().any().any() or a.duplicated(keys).any():raise RuntimeError('Unexpected row count, missing or duplicate result key: '+str(actual))
    if not np.isfinite(a[cols].to_numpy(dtype=float)).all():raise RuntimeError('Nonfinite primary metric: '+str(actual))
    rec={'rows':len(a),'comparison':'not applicable (reduced test)' if not compare else 'not applicable (no metric configured)'}
    if compare:
        b=pd.read_csv(reference)
        if len(b)!=n or b.duplicated(keys).any():raise RuntimeError('Invalid frozen reference: '+str(reference))
        a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index()
        if not a.index.equals(b.index):raise RuntimeError('Frozen and rerun keys differ: '+str(actual))
        if cols:
            d=np.abs(a[cols].to_numpy(dtype=float)-b[cols].to_numpy(dtype=float))
            # Screening tolerance, not a journal requirement or a mathematical guarantee.
            # Gradient norms and percentages both use an absolute tolerance in their own units.
            tolerance=1e-4
            maximum=float(d.max()); rec.update(comparison='PASS' if np.isfinite(d).all() and maximum<=tolerance else 'REVIEW',max_abs_difference=maximum,absolute_tolerance=tolerance,metrics=cols)
    return rec

def call(cmd,cwd,log):
    env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[k]='1'
    env.pop('PYTHONOPTIMIZE',None)
    with log.open('a',encoding='utf-8') as f:
        f.write('\nCOMMAND: '+json.dumps([str(x) for x in cmd])+'\n');f.flush()
        subprocess.run([str(x) for x in cmd],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)

def execute(task,mode,dest,frozen,source):
    dest.mkdir(); log=dest/'run.log'; work=dest/'workspace'; r=work/'repro'
    if task=='figures':
        # Figure generator has its own package verifier and only writes to a fresh output path.
        call([sys.executable,ROOT/'reproduce_figures.py','--out',dest/'output'],ROOT,log)
        if len(list((dest/'output'/'figures').glob('*.pdf')))!=11:raise RuntimeError('Expected 11 figures')
        return {'figures':11,'comparison':'frozen-input drawing, not fresh prediction comparison'}
    if task=='tables':
        call([sys.executable,ROOT/'repro/draw_final_tables.py','--out',dest/'output'],ROOT/'repro',log)
        n=len([p for p in (dest/'output').glob('table*.tex') if p.name not in ('tables_main.tex','tables_supplement.tex')]);
        if n!=16:raise RuntimeError('Expected 16 historical table fragments')
        return {'tables':n,'comparison':'historical frozen table fragments, not all final 28 manuscript tables'}
    if task=='external':
        cmd=[sys.executable,ROOT/'reproduce_external.py','--out',dest/'output']
        if source:cmd+=['--source',source]
        call(cmd,ROOT,log)
        return compare_csv(dest/'output/results/external.csv',ROOT/'repro/results/external.csv',120,['profile','seed','model'],['hidden_pct'],True)
    copy_inputs(r,frozen)
    scripts,folder,file,n,keys,cols=TASKS[task]
    reduced=mode=='quick' and task in QUICK
    if reduced:
        folder,file,n,qkeys,qcols=QUICK[task];keys=qkeys or keys;cols=qcols or cols
    if (r/folder).exists():shutil.rmtree(r/folder)
    if reduced and task in ('R1','E06'):
        shutil.copy2(ROOT/'smoke_core.py',r/'smoke_core.py');call([sys.executable,r/'smoke_core.py',task],r,log)
    else:
        for script in scripts.split():
            flags=[]
            if reduced:
                if task=='E01':flags=['--limit','3','--seed-limit','1']
                elif task in ('E08','E08-data','E08-budget'):flags=['--smoke']
                else:flags=['--quick']
            call([sys.executable,r/script,*flags],r,log)
    result=compare_csv(r/folder/file,ROOT/'repro'/TASKS[task][1]/TASKS[task][2],n,keys,cols,not reduced)
    if task=='E08-data':
        import numpy as np
        with np.load(r/folder/'dataset.npz',allow_pickle=False) as a:
            assert a['forces'].shape==(n,25,2) and np.isfinite(a['forces']).all()
            if not reduced:
                with np.load(ROOT/'repro'/folder/'dataset.npz',allow_pickle=False) as b:
                    for k in ('train','val','test','loads','obs8','hidden'):assert np.array_equal(a[k],b[k]),k
                    delta=float(np.max(np.abs(a['forces']-b['forces'])))
                    result.update(comparison='PASS' if delta<=1e-8 else 'REVIEW',max_abs_force_difference=delta,absolute_tolerance=1e-8)
    if task in ('E08-pilot','E09-pilot','E08-data'):
        config=json.loads((r/folder/'config.json').read_text())
        gate={'E08-pilot':'v2_gate_pass','E09-pilot':'numerical_gate_pass','E08-data':'mesh_qc_gate_pass'}[task]
        if config.get(gate) is not True:raise RuntimeError('Failed scientific gate: '+gate)
        result['scientific_gate']=gate
    if task=='E02' and not reduced:
        result['gradient_steps']=compare_csv(r/folder/'gradient_steps.csv',ROOT/'repro'/folder/'gradient_steps.csv',6750,['seed','model','step'],['loss','data_loss','encoder_grad_norm','all_grad_norm'],True)
        result['reconstruction']=compare_csv(r/folder/'reconstruction_check.csv',ROOT/'repro'/folder/'reconstruction_check.csv',30,['seed','model','sigma'],['hidden_pct'],True)
    extra={
        'E07':(8,['case','comparison'],['mean_difference_pp','ci_low_pp','ci_high_pp']),
        'E08':(12,['condition','baseline'],['mean_difference_pp','ci_low_pp','ci_high_pp']),
        'E08-budget':(6,['lhs','rhs'],['mean_difference_pp','ci_low_pp','ci_high_pp']),
        'E09':(56,['case','left','right'],['mean_delta_pp','ci_low','ci_high'])}
    if task in extra and not reduced:
        count,k,c=extra[task]
        result['paired_bootstrap']=compare_csv(r/folder/'paired_bootstrap.csv',ROOT/'repro'/folder/'paired_bootstrap.csv',count,k,c,True)
    if any(isinstance(x,dict) and x.get('comparison')=='REVIEW' for x in result.values()):result['comparison']='REVIEW'
    # Keep only generated output, not duplicated immutable inputs. On failure workspace remains for diagnosis.
    shutil.move(str(r/folder),str(dest/'output'))
    if (work/'figures').is_dir():shutil.move(str(work/'figures'),str(dest/'historical_figures'))
    shutil.rmtree(work)
    return result

def main():
    if sys.flags.optimize: raise RuntimeError('Do not disable scientific assertions.')
    if len(sys.argv)>1 and sys.argv[1]=='--audit':
        ap=argparse.ArgumentParser(description='Detailed formal reproduction in the historical environment')
        ap.add_argument('--audit',choices=['gradients','core','extensions','tables'],required=True)
        ap.add_argument('--confirm-full',action='store_true')
        ap.add_argument('--resume',type=Path)
        a=ap.parse_args()
        if a.audit=='tables':
            if a.resume or a.confirm_full: ap.error('Table verification is a frozen-data audit; no full or resume flags.')
            script='audit_tables.py'; flags=[]
        else:
            if not a.confirm_full: ap.error('Formal audits require --confirm-full')
            script={'gradients':'audit_gradients.py','core':'audit_core.py','extensions':'audit_extensions.py'}[a.audit]
            flags=([('--audit-run' if a.audit=='gradients' else '--resume'),str(a.resume.resolve())] if a.resume else [])
        raise SystemExit(subprocess.call([sys.executable,str(ROOT/script),*flags],cwd=ROOT))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['quick','full'],default='quick');p.add_argument('--tasks',nargs='+',choices=list(TASKS)+['figures','tables','external']);p.add_argument('--source',type=Path,help='optional locally obtained exact external workbook');p.add_argument('--list',action='store_true');p.add_argument('--confirm-full',action='store_true');a=p.parse_args()
    if a.list:print('Quick default:',', '.join(DEFAULT_QUICK),'\nFull default:',', '.join(DEFAULT_FULL),'\nOptional: external (full five-seed rerun, network or --source).');return
    tasks=a.tasks or (DEFAULT_QUICK if a.mode=='quick' else DEFAULT_FULL)
    if len(set(tasks))!=len(tasks):p.error('Duplicate tasks')
    if a.mode=='full' and not a.confirm_full:p.error('Full experiments require --confirm-full')
    if a.mode=='quick' and any(t in ('E08-pilot','E09-pilot','external') for t in tasks):p.error('Pilot/external tasks require --mode full --confirm-full')
    if sys.flags.optimize:raise RuntimeError('Do not disable scientific assertions.')
    from check_environment import check
    versions=check(); verify();frozen=verified_inputs()
    out=ROOT/'runs'/ (datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+a.mode+'_'+uuid.uuid4().hex[:6]);out.mkdir(parents=True,exist_ok=False)
    summary={'mode':a.mode,'environment':versions,'tasks':{},'frozen_inputs_used_independently':True,'scope':'Quick runs are not full reproduction. Full tasks use frozen prerequisites independently; timing is not compared.'}
    def save():(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    save();print('Run folder:',out,flush=True)
    for task in tasks:
        try:
            rec=execute(task,a.mode,out/task,frozen,a.source.resolve() if a.source else None)
            rec['status']='REVIEW' if rec.get('comparison')=='REVIEW' else 'PASS';summary['tasks'][task]=rec
        except Exception as e:
            summary['tasks'][task]={'status':'FAIL','error':str(e)}
        save();print(task,summary['tasks'][task]['status'],json.dumps(summary['tasks'][task]),flush=True)
    verify(); summary['frozen_integrity_after_run']='PASS';save()
    counts={s:sum(t['status']==s for t in summary['tasks'].values()) for s in ('PASS','REVIEW','FAIL')}
    print('RESULT:',counts,'; frozen evidence intact. See',out/'summary.json',flush=True)
    if counts['REVIEW'] or counts['FAIL']:raise SystemExit(1)
if __name__=='__main__':main()
