"""E09-C: publication assets from the frozen E09-A/B archives; no training or refitting."""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT.parent/'manuscript'/'e09_publication');out=ap.parse_args().out.resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
expected={'pilot':'8d614703e3736b82823448501d768b16612e85e08943f7c0d9c66100790d0e20','train':'a4645570fa18cbb81786e6634fca3be4b469405d0ac421d97225f4205f306b5c'}
z={}
for k,v in expected.items():
 f=ROOT/f'e09_crimp_{k}_verified.zip'
 if sha(f)!=v:raise ValueError(f'Input archive mismatch: {f.name}')
 z[k]=zipfile.ZipFile(f)
 if z[k].testzip():raise ValueError('CRC failure')
def read(k,name):
 hits=[n for n in z[k].namelist() if n.replace('\\','/').split('/')[-1]==name];assert len(hits)==1;return z[k].read(hits[0])
def csv(name):return pd.read_csv(io.BytesIO(read('train',name)))
def arrays(name):
 with np.load(io.BytesIO(read('train',name)),allow_pickle=False) as a:return {k:a[k] for k in a.files}
cfg=json.loads(read('train','config.json'))
for n,h in cfg['output_sha256'].items():assert hashlib.sha256(read('train',n)).hexdigest()==h
p=arrays('predictions.npz');d=arrays('dataset.npz');s=csv('summary.csv').set_index(['method','case']);ci=csv('paired_bootstrap.csv');oracle=csv('oracle.csv');solver=csv('solver_records.csv')
assert np.array_equal(p['clean'],d['force'][d['test'],1:])
if out.exists() and any(out.iterdir()):raise RuntimeError(f'Output not empty: {out}')
fdir=out/'figures_final';tdir=out/'tables_final';fdir.mkdir(parents=True);tdir.mkdir()
models=['hard','hard_huber','shared3','shared8','soft3','attention','gnn','transformer','trf','trf_huber','pchip'];names=['SmartNeuMA','SmartNeuMA-Huber','Shared-3','Shared-8','Soft-3','Attention','GNN','Transformer','TRF','Huber-TRF','PCHIP'];cases=['clean','gauss10','gauss40','t10','gain10'];cl=['Clean','Gaussian 10%','Gaussian 40%','Student-t 10%','Gain 10%'];latex_cl=[v.replace('%',r'\%') for v in cl];reg=['lattice','crimp'];regname={'lattice':'Transfer','crimp':'Retrained','no_train':'No training'}
def key(r,m):return f'{r if m in models[:8] else "no_train"}/{m}'
def get(r,m,c):return s.loc[(key(r,m),c)]
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':11.0,'axes.labelsize':11.0,'axes.titlesize':12,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':11.0,'pdf.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white'})
fig,ax=plt.subplots(2,2,figsize=(10,7.6),layout='constrained');ax=ax.ravel();colors=['#145b84','#27806a'];coord=p['coords'];mask=p['mask'];seed=int(p['seeds'][0]);sid=int(p['test_rows'][0]);idx=0;case_i=list(p['cases']).index('gauss40')
for row in p['clean'][:20]:ax[0].plot(coord,row/row[-1],color=colors[0],alpha=.34,lw=.9)
for x in coord[mask]:ax[0].axvline(x,color='#777777',ls=':',lw=.8)
ax[0].set(xlabel='Displacement (sim. units)',ylabel='Force / terminal force',title='(a) Independent crimp responses');ax[0].text(.04,.96,'First 20 test specimens',transform=ax[0].transAxes,va='top',fontsize=11)
ax[1].plot(coord,p['clean'][idx],'-',color='black',label='Clean truth',lw=1.7)
for r,c in zip(reg,colors):
 mi=list(p['methods']).index(f'{r}/hard');ax[1].plot(coord,p['pred'][mi,0,case_i,idx],color=c,ls='--' if r=='lattice' else '-.',label=f'SmartNeuMA: {regname[r]}')
mi=list(p['methods']).index('no_train/trf');ax[1].plot(coord,p['pred'][mi,0,case_i,idx],color='#ac641f',ls=':',label='TRF')
ax[1].scatter(coord[mask],p['obs'][0,case_i,idx],marker='x',s=32,color='#8b5053',label='Noisy observations',zorder=5)
ax[1].set(xlabel='Displacement (sim. units)',ylabel='Force (simulation units)',title='(b) Fixed example: 40% noise');ax[1].legend(frameon=False,loc='upper left',fontsize=11)
y=np.arange(len(models));w=.33
for j,(r,c) in enumerate(zip(reg,colors)):
 vals=[get(r,m,'gauss40').hidden_mean for m in models[:8]];sd=[get(r,m,'gauss40').hidden_sd for m in models[:8]];ax[2].barh(y[:8]+(j-.5)*w,vals,w,xerr=sd,color=c,label=regname[r],error_kw={'lw':.7,'capsize':2})
vals=[get('no_train',m,'gauss40').hidden_mean for m in models[8:]];sd=[get('no_train',m,'gauss40').hidden_sd for m in models[8:]];ax[2].barh(y[8:],vals,.55,xerr=sd,color='#9ba5b1',label='No training',error_kw={'lw':.7,'capsize':2});ax[2].set(yticks=y,yticklabels=names,xlabel='Hidden NRMSE (%)',title='(c) Accuracy at 40% noise',xlim=(0,16));ax[2].invert_yaxis();ax[2].legend(frameon=False,fontsize=11,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2)
for r,c in zip(reg,colors):
 vals=[get(r,'hard',k).hidden_mean for k in cases];sd=[get(r,'hard',k).hidden_sd for k in cases];ax[3].errorbar(np.arange(5),vals,yerr=sd,marker='o',ls='none',capsize=3,color=c,label=f'SmartNeuMA: {regname[r]}')
for m,c in [('trf','#ac641f'),('pchip','#79588c')]:ax[3].plot(np.arange(5),[get('no_train',m,k).hidden_mean for k in cases],marker='s',ls='none',color=c,label=names[models.index(m)])
ax[3].set(xticks=np.arange(5),xticklabels=['Clean','G10','G40','t10','Gain10'],ylabel='Hidden NRMSE (%)',title='(d) Transfer versus retraining',ylim=(0,23));ax[3].legend(frameon=False,loc='upper left',fontsize=11)
for i,a in enumerate(ax):a.title.set_fontweight('bold');a.grid(axis='x' if i==2 else 'y',color='#e0e4e7',lw=.5);a.set_axisbelow(True)
for ext in ['pdf','png']:fig.savefig(fdir/f'Fig10_crimp_generator.{ext}',dpi=300)
plt.close(fig)
def table(file,caption,label,cols,head,rows,note):
 body='\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)
 txt=r'\begin{table}[!htbp]'+'\n'+r'\centering\small'+'\n'+r'\caption{'+caption+'}\n'+r'\label{'+label+'}\n'+r'\resizebox{\linewidth}{!}{%'+'\n'+r'\begin{tabular}{'+cols+'}\n'+r'\toprule'+'\n'+' & '.join(head)+r' \\'+'\n'+r'\midrule'+'\n'+body+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}}'+'\n'+r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize '+note+r'\end{minipage}'+'\n'+r'\end{table}'+'\n'
 (tdir/file).write_text(txt,encoding='utf-8')
def ms(v):return f'${v.hidden_mean:.3f}\\pm {v.hidden_sd:.3f}$'
rows=[]
for m,n in zip(models,names):
 vals=[ms(get(r,m,c)) for r in reg for c in ['gauss10','gauss40']];rows.append([n]+vals if m in models[:8] else [n]+vals[:2]+['Same','Same'])
table('table05_crimp_accuracy.tex','Independent crimped-fiber reconstruction under Gaussian test noise (E09).','tab:r2_crimp_accuracy','lcccc',['Method','Transfer 10\\%','Transfer 40\\%','Retrained 10\\%','Retrained 40\\%'],rows,'Hidden NRMSE (\\%) is mean $\\pm$ SD of five seed means (200 identical target test specimens, 11 hidden coordinates). Transfer uses lattice-trained networks without adaptation; retrained uses independent crimp training data. Direct methods are evaluated once with the same observations and do not require training. Three-start TRF uses 100 evaluations per start.')
rows=[]
for r in reg+['no_train']:
 for m in (models[:8] if r!='no_train' else models[8:]):rows.append([regname[r],names[models.index(m)]]+[ms(get(r,m,c)) for c in cases])
table('tableS12_crimp_all_accuracy.tex','Full independent-generator hidden-response accuracy.','tab:r2_crimp_all','llccccc',['Training','Method']+latex_cl,rows,'Mean $\\pm$ seed SD in percent. The two training modes and direct methods share the target test set. Clean direct predictions are repeated across seeds and are not independent replicates.')
rows=[]
for r in reg+['no_train']:
 for m in (models[:8] if r!='no_train' else models[8:]):
  rows.append([regname[r],names[models.index(m)]]+[f'{get(r,m,c).all_mean:.3f}' for c in ['gauss10','gauss40']]+[f'{100*get(r,m,c).negative_fraction:.1f}' for c in ['gauss10','gauss40']])
table('tableS13_crimp_shape.tex','Full-grid errors and negative-response diagnostics on the independent generator.','tab:r2_crimp_shape','llrrrr',['Training','Method','Full 10\\%','Full 40\\%','Neg. 10\\%','Neg. 40\\%'],rows,'Full peak-normalized RMSE (\\%) is averaged over seeds and specimens. Neg. (\\%) is the fraction of specimen predictions with any force below $-10^{-6}$ on the 15-point grid. No method has a discrete decrease below $-10^{-6}$ in any of the five tested conditions. This does not guarantee continuous monotonicity for learned decoders.')
for j,c in enumerate(['gauss10','gauss40'],14):
 rows=[]
 for v in ci[ci.case==c].itertuples():
  def label(x):r,m=x.split('/');return regname[r]+' '+names[models.index(m)]
  rows.append([label(v.left),label(v.right),f'{v.mean_delta_pp:.3f}',f'[{v.ci_low:.3f}, {v.ci_high:.3f}]'])
 table(f'tableS{j}_crimp_paired.tex',f'Paired hidden NRMSE differences at {10 if c=="gauss10" else 40}\\% Gaussian noise.','tab:r2_crimp_ci'+str(j),'llrl',['Left','Right','Difference (pp)','95\\% CI (pp)'],rows,'Left minus right; crossed bootstrap of paired seeds and specimens, 10,000 draws, fixed split, no multiplicity correction. Negative values favor the left method.')
rows=[['Formal specimens','2,000'],['Origin maximum absolute force',str(cfg['checks']['origin_max_abs'])],['Maximum torque residual',f'{cfg["checks"]["max_torque_residual"]:.3e}'],['Minimum adjacent force increment',f'{cfg["checks"]["min_force_increment"]:.6f}'],['32/60 bisection normalized difference',f'{cfg["checks"]["bisection_32_60_max_normalized_difference"]:.3e}'],['Full-information fit mean / max NRMSE (\\%)',f'{oracle.full_fit_nrmse_pct.mean():.6f} / {oracle.full_fit_nrmse_pct.max():.6f}']]
for m in ['trf','trf_huber']:
 q=solver[(solver.model==m)&(solver.case=='gauss40')];rows.append([names[models.index(m)]+' selected success at 40\\%',f'{q.selected_success.sum()}/{len(q)}'])
table('tableS16_crimp_diagnostics.tex','Independent generator numerical and response-family diagnostics.','tab:r2_crimp_diag','lr',['Diagnostic','Value'],rows,'Full-information fits use all 15 displacement coordinates for the 200 target test specimens and are not sparse prediction results. Solver-reported success is not a global optimality certificate. The four selected non-success records are retained in the frozen 100-evaluation protocol.')
caption=r'\begin{figure}[!htbp]'+'\n'+r'\centering'+'\n'+r'\includegraphics[width=\linewidth]{figures_final/Fig10_crimp_generator.pdf}'+'\n'+r'\caption{Independent crimped-fiber generator (E09). (a) First 20 fixed target test responses, normalized by their terminal force; dotted vertical lines mark observation coordinates. (b) First target test specimen ('+str(sid)+r'), seed '+str(seed)+r', with 40\% multiplicative Gaussian noise. (c) Hidden NRMSE at 40\% noise for lattice-trained transfer, crimp-trained networks and direct methods (mean $\pm$ SD of five seed means). (d) SmartNeuMA transfer and retraining across five noise conditions; TRF and PCHIP are shared direct references (G10/G40: Gaussian noise, t10: Student-t noise, Gain10: common multiplicative gain). Only the training distribution changes between the two neural modes. All comparisons use the same 200 target test curves.}'+'\n'+r'\label{fig:r2_crimp}'+'\n'+r'\end{figure}'+'\n'
(out/'figure10_caption.tex').write_text(caption,encoding='utf-8')
manifest={'input_archive_sha256':expected,'fixed_example':{'specimen':sid,'seed':seed,'condition':'gauss40'},'source_sha256':sha(Path(__file__)),'matplotlib':matplotlib.__version__,'files':{str(q.relative_to(out)).replace('\\','/'):sha(q) for q in sorted(out.rglob('*')) if q.is_file()}}
(out/'e09_publication_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(f'E09 C COMPLETE: 1 figure (PDF/PNG), 6 tables, caption and manifest; example {sid}, seed {seed}.')
