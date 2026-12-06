"""STEP 06.4: Generate LaTeX tables from verified results; no training."""
from pathlib import Path
import argparse, hashlib, json
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
CASES=['clean','gauss10','gauss40','t10','gain10','intact','rupture']
HEAD=['Clean','Gauss. 10\\%','Gauss. 40\\%','Student-$t$ 10\\%','Gain 10\\%','Intact','Rupture']
NAMES={'hard':'SmartNeuMA','hard_huber':'Hard-Huber','shared3':'Shared-3','shared8':'Shared-8','soft3':'Soft-3 (0.5)','attention':'Attention','pchip':'PCHIP','trf':'TRF (multi)','trf_huber':'Huber-TRF (multi)','trf_single':'TRF (single)','trf_multi':'TRF (multi)','huber_single':'Huber-TRF (single)','huber_multi':'Huber-TRF (multi)','affine450':'Affine-450','affine2000':'Affine-2000','masked_ridge':'Masked-Ridge','dense_ridge':'Dense-Ridge$^*$','compact_shared3':'Compact Shared-3','compact_soft05':'Compact Soft-3 (0.5)','soft001':'Soft-3 (0.01)','soft01':'Soft-3 (0.1)','soft05':'Soft-3 (0.5)','soft1':'Soft-3 (1)','soft10':'Soft-3 (10)'}
LAY={'two':'2','four':'4 dispersed','eight':'8','early4':'Early-4','late4':'Late-4'}
FAM={'lattice':'Lattice','intact':'Intact fibers','rupture':'Rupture fibers'}
BASE=['hard','hard_huber','shared3','shared8','soft3','attention','trf','trf_huber','pchip']
SIMPLE=['hard','affine450','affine2000','masked_ridge','dense_ridge']
ABL=['hard','compact_shared3','compact_soft05','shared3','soft001','soft01','soft05','soft1','soft10']
SOL=['hard','trf_single','trf_multi','huber_single','huber_multi']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def num(x,n=2):return '--' if pd.isna(x) else f'{x:.{n}f}'
def pm(a,b):return f'${num(a)}\\pm {num(b)}$'
def ci(a,b):return f'$[{num(a,3)}, {num(b,3)}]$'
def name(k):return NAMES[k]
def tab(head,rows,align):
    return '\\begin{tabular}{'+align+'}\n\\toprule\n'+' & '.join(head)+r' \\'+'\n\\midrule\n'+'\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n'
def table(label,caption,body,note='',size='small'):
    return '\\begin{table}[!htbp]\n\\centering\n\\'+size+'\n\\caption{'+caption+'}\n\\label{'+label+'}\n'+body+ ('\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize '+note+'\\end{minipage}\n' if note else '')+'\\end{table}\n'
def scaled(body):return '\\resizebox{\\linewidth}{!}{%\n'+body+'}\n'
def write(p,s):p.write_text(s,encoding='utf-8')
def score_panels(d,models,mean,sd):
    panels=[]
    for cases,heads in [(CASES[:5],HEAD[:5]),(CASES[5:],HEAD[5:])]:
        rows=[]
        for model in models:
            a=d[d.model==model].set_index('case'); rows.append([name(model)]+[pm(a.loc[c,mean],a.loc[c,sd]) for c in cases])
        panels.append(tab(['Method']+heads,rows,'l'+'c'*len(cases)))
    return scaled(panels[0])+r'\par\medskip'+'\n'+panels[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path);a=p.parse_args();root=a.root.resolve();out=(a.out or root.parent/'manuscript'/'tables_final').resolve();out.mkdir(parents=True,exist_ok=True)
    expected=json.loads((Path(__file__).with_name('table_inputs_sha256.json')).read_text(encoding='utf-8')); actual={k:sha(root/k) for k in expected}; bad=[k for k in expected if actual[k]!=expected[k]]
    if bad:raise ValueError('Input SHA-256 mismatch: '+', '.join(bad))
    def read(k):return pd.read_csv(root/k)
    b=read('results/summary.csv').query('layout=="four"'); train=read('results/training.csv').query('layout=="four"'); wt=train.groupby('model').weights.first().to_dict()
    trf=read('supplement_trf_results/summary.csv'); simple=read('supplement_simple_results/summary.csv'); ab=read('supplement_ablation_results/summary.csv'); st=read('supplement_statistics_results/paired_sensitivity.csv'); layout=read('supplement_layouts_results/summary.csv'); grad=read('supplement_gradients_results/gradient_summary.csv'); family=read('results/family_fits.csv'); ext=read('results/external.csv'); at=read('supplement_ablation_results/training.csv'); si=read('supplement_simple_results/training.csv')
    assert (len(b),len(trf),len(simple),len(ab),len(st),len(layout),len(grad),len(family),len(ext))==(63,10,35,63,40,20,15,600,120)
    rows=[]
    specs={'hard':('3','Fixed law','Sparse MSE'),'hard_huber':('3','Fixed law','Sparse Huber'),'shared3':('3','Learned coordinate MLP','Sparse MSE'),'shared8':('8','Learned coordinate MLP','Sparse MSE'),'soft3':('3','Learned coordinate MLP','Sparse MSE + law penalty'),'attention':('--','Shared attention and query head','Sparse MSE'),'trf':('3','Fixed law','Sparse least squares'),'trf_huber':('3','Fixed law','Sparse Huber'),'pchip':('--','Isotonic + PCHIP','No training')}
    for k in BASE:
        z,dec,loss=specs[k]; rows.append([name(k),str(int(wt[k])) if k in wt else '0',z,dec,loss])
    note='Weights are shared trainable coefficients, not per-curve unknowns. TRF fits three parameters per curve with three starts (also single-start controls in Table~\\ref{tab:r2_latency}); PCHIP is preceded by equal-weight isotonic regression and nonnegative clipping. The fixed law has no independent trainable weights. Soft-3 uses a $0.5$ weight on the full-grid law-consistency penalty, without dense target labels. All trained primary models use sparse noisy observations; Attention is a compact attention baseline, not a full Transformer or GNN.'
    files={}
    files['table01_methods.tex']=table('tab:r2_methods','Primary task-matched methods for the four-observation reconstruction task.',scaled(tab(['Method','Weights','Latent dim.','Output model','Objective'],rows,'lrrll')),note)
    files['table02_accuracy.tex']=table('tab:r2_accuracy','Hidden peak-normalized RMSE (\\%) for the primary four-observation comparison.',score_panels(b,BASE,'hidden','sd'),'Top: same-generator tests. Bottom: clean observations of independent fiber generators. Entries are mean $\\pm$ sample SD of five seed-level means, each over 200 curves; repeated deterministic cases are not independent experiments. Noise amplitudes are relative perturbation parameters, not measured peak-normalized RMS noise. Lower is better.')
    rows=[]
    for sig in [.1,.4]:
        for k in SOL:
            x=trf[(trf.sigma==sig)&(trf.model==k)].iloc[0];rows.append([f'{100*sig:.0f}\\%',name(k),pm(x.mean_hidden_pct,x.sd_hidden_pct),num(x.median_ms,3),num(x.p95_ms,3),num(x.success_rate*100,1),num(x.median_total_nfev,0)])
    files['table03_latency.tex']=table('tab:r2_latency','E01 accuracy and single-sample CPU latency under matched observation conditions.',scaled(tab(['Noise','Method','Hidden RMSE (\\%)','Median (ms)','P95 (ms)','Success (\\%)','Median nfev'],rows,'llcrrrr')),'Five seeds and 200 test curves per noise level per method. Errors are mean $\\pm$ seed SD; latency quantiles pool the 1000 single-sample timings per method and noise level. Success refers to the selected optimizer result; nfev is the sum of function evaluations over starts, not an iteration count. Dashes denote inapplicable optimizer diagnostics. Timings are specific to the tested implementation and hardware.')
    # supplementary tables, numbered by the final manuscript wrapper rather than here
    rows=[]
    for k in SIMPLE:
        x=si[si.model==k].iloc[0]; desc={'hard':'Sparse MSE; 450 steps','affine450':'Affine encoder; 450 steps','affine2000':'Affine encoder; 2000 steps','masked_ridge':'Sparse regression; cubic basis','dense_ridge':'Dense clean labels; linear regression'}[k]; rows.append([name(k),str(int(x.weights)),desc])
    for k in ABL:
        if k=='hard':continue
        x=at[at.model==k].iloc[0]; rows.append([name(k),str(int(x.weights)),f'Learned decoder; $\\lambda={x.penalty_weight:g}$'])
    files['tableS01_controls.tex']=table('tab:r2_controls','Additional encoder and decoder controls (E03--E04).',tab(['Method','Weights','Configuration'],rows,'lrl'),'$^*$ Dense-Ridge uses privileged dense clean training and validation labels; it is not a sparse-only comparison. The affine models retain the fixed law. All E04 configurations use a maximum of 450 optimization steps; the compact decoder is capacity-matched approximately.')
    for id,d,models,title in [('S02',simple,SIMPLE,'Simple learning baselines (E03)'),('S03',ab,ABL,'Capacity and penalty controls (E04)')]:
        files[f'table{id}_accuracy.tex']=table('tab:r2_'+id.lower(),title+': hidden peak-normalized RMSE (\\%).',score_panels(d,models,'hidden_mean','hidden_sd'),'Five seed-level means and their sample SD. Cases and noise parameters as in Table~\\ref{tab:r2_accuracy}. '+('$^*$ Dense-Ridge uses additional dense clean labels.' if id=='S02' else 'Penalty weights are prespecified; no test-based choice is used.'))
        # all remaining summary metrics as compact per-case combined cells; all numbers from source
        for i,cs in enumerate([CASES[:4],CASES[4:]],1):
            rows=[]
            for k in models:
                x=d[d.model==k].set_index('case'); rows.append([name(k)]+[f'{num(x.loc[c,"all_mean"])} / {num(x.loc[c,"negative_fraction"]*100,1)} / {num(x.loc[c,"nonmonotone_fraction"]*100,1)}' for c in cs])
            files[f'table{id}_metrics_{i}.tex']=table(f'tab:r2_{id.lower()}_metrics{i}',title+': additional metrics ('+str(i)+'/2).',scaled(tab(['Method']+[HEAD[CASES.index(c)] for c in cs],rows,'l'+'c'*len(cs))),'Each cell: all-grid normalized RMSE (\\%) / curves with negative predictions (\\%) / curves with decreasing predictions (\\%). Shape violations are diagnostic for a nonnegative monotonic target, not physical errors in every possible material regime.')
    for sig,case in [(10,'gauss10'),(40,'gauss40')]:
        rows=[]
        for x in st[st.case==case].itertuples():rows.append([x.source,name(x.baseline),num(x.mean_delta_pp,3),ci(x.curve_ci_lo,x.curve_ci_hi),ci(x.seed_ci_lo,x.seed_ci_hi),ci(x.crossed_ci_lo,x.crossed_ci_hi),f'{x.seeds_hard_better}/5'])
        files[f'tableS04_paired_{sig}.tex']=table(f'tab:r2_paired{sig}',f'E05 paired bootstrap sensitivity at {sig}\\% Gaussian noise.',scaled(tab(['Source','Baseline','$\\Delta$ (pp)','Curve CI','Seed CI','Crossed CI','Wins'],rows,'llrcccc')),'$\\Delta$ = SmartNeuMA minus baseline hidden error; negative values favor SmartNeuMA. Percentile 95\\% intervals from 10,000 resamples, conditional on the fixed split and five observed seeds, without multiplicity correction. Wins count seeds with lower mean error. $^*$ Dense-Ridge has privileged supervision.')
    rows=[]
    for sig in [.1,.4]:
        for k in ['two','four','eight','early4','late4']:
            for model in ['hard','pchip']:
                x=layout[(layout.sigma==sig)&(layout.layout==k)&(layout.model==model)].iloc[0];rows.append([f'{sig*100:.0f}\\%',LAY[k],name(model),pm(x.common_pct_mean,x.common_pct_std),pm(x.all_pct_mean,x.all_pct_std),pm(x.hidden_pct_mean,x.hidden_pct_std)])
    files['tableS05_layout.tex']=table('tab:r2_layout','E06 layout sensitivity under common and layout-dependent evaluation domains.',scaled(tab(['Noise','Layout','Method','Common','All 15','Hidden'],rows,'lllccc')),'All errors in percent, mean $\\pm$ sample SD over three common seeds (13, 29, 43). Common loads are $d=0.06,0.08,0.10$; hidden sets differ by layout. PCHIP uses constant continuation beyond the last measured load.')
    rows=[]
    for x in grad.itertuples():rows.append([str(x.seed),name(x.model),num(x.median_encoder_grad,5),num(x.p95_encoder_grad,5),num(x.max_encoder_grad,5),num(x.median_data_grad,5),num(x.median_penalty_grad,5),num(x.negative_cosine_fraction*100,1)])
    files['tableS06_gradients.tex']=table('tab:r2_gradients','E02 gradient diagnostics by seed and model.',scaled(tab(['Seed','Method','Median','P95','Max','Data med.','Penalty med.','Conflict (\\%)'],rows,'llrrrrrr')),'450 steps per run; encoder gradient norms and component norms are parameterization-dependent. Penalty gradient includes the loss weight (0.5). Conflict denotes negative cosine similarity of data and penalty gradients. No separate penalty for Hard or Shared-3.')
    rows=[]
    for k in FAM:
        x=family[family.family==k]; rows.append([FAM[k],str(len(x)),pm(x.rmse_pct.mean(),x.rmse_pct.std()),num(x.max_pct.mean()),num(x.decreases.mean()*100,1)])
    files['tableS07_family.tex']=table('tab:r2_family','Full-information numerical fit diagnostics for the prescribed response family.',tab(['Family','$n$','RMSE (\\%)','Mean max. (\\%)','Decreasing (\\%)'],rows,'lrcrr'),'All 15 clean response values are used for the numerical fit; these are approximation diagnostics, not sparse reconstruction scores or certified global optima. SD is across curves.')
    rows=[]
    for k,x in ext.groupby('profile',sort=False):
        rows.append([k]+[num(x[x.model==m].hidden_pct.mean()) for m in ['hard','trf','pchip']])
    rows.append(['Mean']+[num(ext[ext.model==m].hidden_pct.mean()) for m in ['hard','trf','pchip']])
    files['tableS08_external.tex']=table('tab:r2_external','External normalized directional response reconstruction (hidden NRMSE, \\%).',tab(['Profile','SmartNeuMA','TRF','PCHIP'],rows,'lrrr'),'Eight directional profiles are derived from five related loading paths. Each entry averages the five recorded seed evaluations; deterministic baselines repeat the same result. This is a normalized curve-shape transfer test, not independent hardware deployment validation.')
    for f,s in files.items():write(out/f,s)
    write(out/'tables_main.tex',''.join('\\input{tables_final/'+f+'}\n' for f in files if f.startswith('table0')))
    write(out/'tables_supplement.tex',''.join('\\input{tables_final/'+f+'}\n' for f in files if f.startswith('tableS')))
    manifest={'inputs_sha256':actual,'output_sha256':{f:sha(out/f) for f in [*files,'tables_main.tex','tables_supplement.tex']},'pandas':pd.__version__,'numpy':np.__version__}
    write(out/'table_generation_manifest.json',json.dumps(manifest,indent=2))
    print(f'STEP 06.4 COMPLETE: {len(files)} tables; {len(actual)} verified inputs',flush=True)
if __name__=='__main__':main()
