"""E08-C: generate publication assets from the four verified archives only.
No FEM solve, training or changes to previously accepted assets.
Run beside e08_membrane_*_verified.zip. Optional --out staging directory.
"""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.tri as mtri
ROOT=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out',type=Path,default=ROOT.parent/'manuscript'/'e08_publication')
args=ap.parse_args(); out=args.out.resolve()
expected={'pilot':'ce88ad34da320b26f436fc83bcf81c2ec97a920cd771c6ca64426fda3bb383e6','dataset':'c92df8ebf3309d0cacf0b9b7a302c53ace935b47dbe5a821b036d2fbbdc48c03','train':'58f97f9e37324afc2e76bb63effebe58df9ce9f003196a2b8b339f31108492c8','budget':'e488447dfe7c8e4a9dbe8534d9188d647f24fb4d0d2265acc17127274e7a4fbf'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
z={}
for k,h in expected.items():
    p=ROOT/f'e08_membrane_{k}_verified.zip'
    if sha(p)!=h:raise RuntimeError(f'Archive SHA-256 mismatch: {p.name}')
    z[k]=zipfile.ZipFile(p)
    if z[k].testzip():raise RuntimeError(f'CRC failure: {p.name}')
def read(k,n):
    names=[x for x in z[k].namelist() if x.replace('\\','/').split('/')[-1]==n]
    if len(names)!=1:raise RuntimeError(f'Unexpected archive member: {k}/{n}')
    return z[k].read(names[0])
def csv(k,n):return pd.read_csv(io.BytesIO(read(k,n)))
def cfg(k):return json.loads(read(k,'config.json'))
def arrays(k,n):
    with np.load(io.BytesIO(read(k,n)),allow_pickle=False) as a:return {x:a[x] for x in a.files}
if out.exists() and any(out.iterdir()):raise RuntimeError(f'Output not empty: {out}')
fdir=out/'figures_final'; tdir=out/'tables_final'; fdir.mkdir(parents=True);tdir.mkdir()
a=arrays('dataset','dataset.npz'); p=arrays('train','predictions.npz'); b=arrays('budget','predictions.npz')
s=csv('train','summary.csv').set_index(['condition','model']); bs=csv('budget','summary.csv').set_index('model'); ss=csv('budget','solver_summary.csv').set_index('model'); ci=csv('train','paired_bootstrap.csv').set_index(['condition','baseline']); bci=csv('budget','paired_bootstrap.csv'); mesh=csv('dataset','mesh_check.csv'); oracle=csv('train','oracle.csv'); pilot=csv('pilot','diagnostics.csv')
assert np.array_equal(p['truth'],b['truth']) and np.array_equal(p['noisy_observations'][:,2],b['noisy_observations'])
methods=['hard2d','learned2d','trf2d','huber_trf2d','poly_nnls']; names=['SmartNeuMA-2D','Learned decoder','TRF-2D','Huber-TRF-2D','Polynomial-NNLS']; cases=['clean','gauss10','gauss40']; noise=['Clean','10\\%','40\\%']
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':11.0,'axes.labelsize':11.0,'axes.titlesize':12,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':11.0,'pdf.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white'})
colors=['#145b84','#79588c','#ac641f','#8b5053','#27806a']; markers=['o','s','^','D','v']
fig,ax=plt.subplots(3,2,figsize=(7.3,7.5),layout='constrained'); ax=ax.ravel()
def panel(i,title):ax[i].set_title(f'({chr(97+i)}) {title}',loc='left',fontweight='bold')
sid=int(p['test'][0]); seed=int(p['seeds'][0]); n=16
xy=np.array([(x/n,y/n) for y in range(n+1) for x in range(n+1)]); tri=[]
for j in range(n):
    for i in range(n):
        u=j*(n+1)+i; v=u+1; w=u+n+1; q=w+1
        tri.extend([(u,v,q),(u,q,w)] if (i+j)%2==0 else [(u,v,w),(v,q,w)])
tri=np.array(tri); cent=xy[tri].mean(1); amp,ph1,ph2=a['material_parameters'][sid,5:]
h=1+amp*np.sin(2*np.pi*cent[:,0]+ph1)*np.cos(2*np.pi*cent[:,1]+ph2)
tr=mtri.Triangulation(xy[:,0],xy[:,1],tri); m=ax[0].tripcolor(tr,facecolors=h,cmap='viridis',edgecolors='#444444',linewidth=.18); fig.colorbar(m,ax=ax[0],shrink=.72,label='Material multiplier')
for y in [.2,.5,.8]:ax[0].annotate('',(1.17,y),(1,y),arrowprops={'arrowstyle':'->','color':'#145b84','lw':1})
for x in [.2,.5,.8]:ax[0].annotate('',(x,1.17),(x,1),arrowprops={'arrowstyle':'->','color':'#145b84','lw':1})
ax[0].plot([0,0],[0,1],color='black',lw=2);ax[0].plot([0,1],[0,0],color='black',lw=2)
ax[0].text(1.17,.5,'$d_x$',ha='left');ax[0].text(.5,1.19,'$d_y$',ha='center');ax[0].text(-.08,.5,'$u_x=0$',rotation=90,va='center',ha='center');ax[0].text(.5,-.08,'$u_y=0$',ha='center');ax[0].set(xlim=(-.15,1.27),ylim=(-.15,1.26),aspect='equal',xticks=[],yticks=[]);[sp.set_visible(False) for sp in ax[0].spines.values()];panel(0,'FE membrane')
L=p['loads']; X=L[:,0].reshape(5,5); Y=L[:,1].reshape(5,5); obs=p['obs8']; truth=p['truth'][0]; fit=p['predictions'][0,2,0,0]
for j in range(2):
    k=j+1; t=truth[:,j].reshape(5,5); f=fit[:,j].reshape(5,5); vmax=max(t.max(),f.max()); levels=np.linspace(0,vmax,13); im=ax[k].contourf(X,Y,t,levels=levels,cmap='Blues'); lev=np.linspace(0,vmax,6)[1:-1];ax[k].contour(X,Y,t,levels=lev,colors='#444444',linewidths=.8);ax[k].contour(X,Y,f,levels=lev,colors='#b65728',linestyles='--',linewidths=1.15);ax[k].scatter(L[obs,0],L[obs,1],marker='x',s=22,c='black',linewidths=.8,zorder=8,clip_on=False); fig.colorbar(im,ax=ax[k],shrink=.78,label='Reaction (sim. units)'); ax[k].set(xlabel='$d_x$',ylabel='$d_y$',aspect='equal',xticks=[0,.025,.05],yticks=[0,.025,.05]); panel(k,('X' if j==0 else 'Y')+' reaction')
ax[1].legend(handles=[Line2D([0],[0],color='#444444',lw=1,label='FEM'),Line2D([0],[0],color='#b65728',ls='--',label='Prediction'),Line2D([0],[0],marker='x',color='k',ls='',label='Observed states')],loc='upper center',bbox_to_anchor=(.5,-.28),fontsize=11,ncol=2,frameon=False)
for m,nm,c,mk in zip(methods,names,colors,markers):
    rows=s.loc[[(case,m) for case in cases]];ax[3].errorbar([0,1,2],rows.hidden_nrmse_pct_mean,yerr=rows.hidden_nrmse_pct_std,marker=mk,ms=4,capsize=2,lw=1.3,color=c,label=nm)
ax[3].set(xticks=[0,1,2],xticklabels=['Clean','10%','40%'],ylabel='Hidden NRMSE (%)',xlabel='Gaussian test noise',ylim=(0,45));ax[3].legend(frameon=False,fontsize=11,loc='upper left');panel(3,'Reconstruction accuracy')
x=np.arange(2);w=.32
for j,(k,lab,c) in enumerate([('old_selected_success','300','#a4b9ca'),('new_selected_success','3000','#145b84')]):
    vals=100*ss[k]/ss.records;bars=ax[4].bar(x+(j-.5)*w,vals,w,label=lab,color=c);ax[4].bar_label(bars,fmt='%.1f',fontsize=11,padding=2)
ax[4].set(xticks=x,xticklabels=['TRF','Huber-TRF'],ylim=(0,175),yticks=np.arange(0,101,20),ylabel='Selected success (%)');ax[4].legend(title='Max. nfev / start',frameon=False,loc='upper center',ncol=2);panel(4,'Solver budget: success')
for j,(m,lab) in enumerate([('trf2d','TRF'),('huber_trf2d','Huber-TRF')]):
    r=bci[(bci.lhs==m+'_3000')&(bci.rhs==m+'_300')].iloc[0];v=1000*r.mean_difference_pp;lo=1000*r.ci_low_pp;hi=1000*r.ci_high_pp;ax[5].errorbar(v,j,xerr=[[v-lo],[hi-v]],fmt='o',color=colors[2+j],capsize=3)
ax[5].axvline(0,color='#888888',ls='--',lw=.8);ax[5].set(yticks=[0,1],yticklabels=['TRF','Huber-TRF'],ylim=(-1.05,1.6),xlabel='Hidden NRMSE change ($10^{-3}$ pp)');panel(5,'Solver budget: error');ax[5].text(.97,.04,'3000 minus 300\n95% crossed bootstrap CI',transform=ax[5].transAxes,ha='right',va='bottom',fontsize=11)
for i in (3,4):ax[i].grid(axis='y',color='#e0e4e7',lw=.5);ax[i].set_axisbelow(True)
for ext in ('pdf','png'):fig.savefig(fdir/f'Fig09_biaxial_extension.{ext}',dpi=600)
plt.close(fig)
# LaTeX tables use the same booktabs/resizebox convention as STEP 06.4.
def table(file,caption,label,cols,head,rows,note):
    body='\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)
    text='\\begin{table}[!htbp]\n\\centering\n\\small\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{'+cols+'}\n\\toprule\n'+ ' & '.join(head)+r' \\'+'\n\\midrule\n'+body+'\n\\bottomrule\n\\end{tabular}\n}\n\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize '+note+'\\end{minipage}\n\\end{table}\n'
    (tdir/file).write_text(text,encoding='utf-8')
def ms(row,prefix,d=3):return f'${row[prefix+"_mean"]:.{d}f}\\pm {row[prefix+"_std"]:.{d}f}$'
rows=[]
for m,nm in zip(methods,names):
    rows.append([nm]+[ms(s.loc[(c,m)],'hidden_nrmse_pct') for c in cases]+[f'{100*s.loc[("gauss40",m),"negative_mean"]:.1f}'])
table('table04_biaxial_accuracy.tex','Biaxial membrane reaction reconstruction under three Gaussian test-noise conditions (E08).','tab:r2_biaxial','lcccc',['Method','Clean','10\\%','40\\%','Negative at 40\\% (\\%)'],rows,'Hidden NRMSE (\\%) is mean $\\pm$ SD of five seed means, each based on 100 test specimens and 17 hidden loading pairs. Negative denotes the percentage of predictions with at least one negative reaction component over the 25-state grid. Four-start TRF methods use 300 function evaluations per start; budget sensitivity is reported separately.')
pc=cfg('pilot');dc=cfg('dataset')
rows=[['Homogeneous patch test (pilot)','Max. abs. error',f'${pc["patch_max_abs"]*1e16:.2f}\\times10^{{-16}}$'],['Pilot mesh comparison (12)','Max. NRMSE (\\%)',f'{pc["mesh_max_pct"]:.6f}'],['Formal mesh comparison (24)','Mean / max. NRMSE (\\%)',f'{mesh.mesh_nrmse_pct.mean():.6f} / {mesh.mesh_nrmse_pct.max():.6f}'],['Formal FE states (25,000)','Max. free-DOF residual',f'${dc["max_residual"]*1e11:.2f}\\times10^{{-11}}$'],['V1 design pilot (6)','Max. full-fit NRMSE (\\%)',f'{pc["v1_design_oracle_max_pct"]:.6f}'],['V2 check pilot (6)','Max. full-fit NRMSE (\\%)',f'{pc["v2_check_oracle_max_pct"]:.6f}'],['V2 check pilot (6)','Max. sparse clean NRMSE (\\%)',f'{pc["v2_check_eight_pair_max_pct"]:.6f}']]
for col,lab in [('sigmoid_full_fit_nrmse_pct','V2 sigmoid (100 test specimens)'),('poly_full_fit_nrmse_pct','Polynomial (100 test specimens)')]:rows.append([lab,'Mean / max. full-fit NRMSE (\\%)',f'{oracle[col].mean():.6f} / {oracle[col].max():.6f}'])
table('tableS09_biaxial_diagnostics.tex','Finite-element checks and empirical response-family approximation diagnostics.','tab:r2_biaxial_diag','llr',['Diagnostic','Metric','Value'],rows,'Pilot specimens were excluded from the formal dataset. Full-information fits use all 25 loading pairs and are diagnostics, not sparse prediction baselines. Numerical verification is not experimental material validation.')
rows=[]
for c,cl in zip(cases,noise):
    for m,nm in zip(methods,names):
        r=s.loc[c,m];cc='--'
        if m!='hard2d':
            v=ci.loc[c,m];cc=f'[{v.ci_low_pp:.3f}, {v.ci_high_pp:.3f}]'
        rows.append([cl,nm,ms(r,'full_nrmse_pct'),f'{100*r.negative_mean:.1f}',f'{100*r.own_monotonic_violation_mean:.1f}',f'{100*r.cross_monotonic_violation_mean:.1f}',cc])
table('tableS10_biaxial_metrics.tex','Additional biaxial reconstruction metrics and paired uncertainty.','tab:r2_biaxial_metrics','llcrrrl',['Noise','Method','Full NRMSE (\\%)','Neg. (\\%)','Own (\\%)','Cross (\\%)','95\\% CI (pp)'],rows,'Full NRMSE uses 25 loading pairs; mean $\\pm$ seed SD. Neg., Own and Cross are percentages of specimens violating nonnegativity, own-direction or cross-direction monotonicity on the discrete grid. CI is the 95\\% crossed bootstrap interval for SmartNeuMA-2D minus the listed method in hidden NRMSE (percentage points), 10,000 draws, fixed split, no multiplicity correction.')
rows=[]
for m,nm in [('trf2d','TRF-2D'),('huber_trf2d','Huber-TRF-2D')]:
    r=ss.loc[m]
    for old,budget in [('old',300),('new',3000)]:
        v=bs.loc[f'{m}_{budget}'];q=bci[(bci.lhs=='hard2d')&(bci.rhs==f'{m}_{budget}')].iloc[0]
        rows.append([nm,str(budget),ms(v,'hidden_nrmse_pct',6),f'{int(r[old+"_selected_success"])}/500',str(int(r[old+'_all_starts_failed'])),f'{r[old+"_mean_total_nfev"]:.2f}',f'[{q.ci_low_pp:.3f}, {q.ci_high_pp:.3f}]'])
table('tableS11_biaxial_budget.tex','Four-start solver budget sensitivity at 40\\% Gaussian test noise (E08-B3).','tab:r2_biaxial_budget','lrccrrl',['Solver','Max. nfev','Hidden NRMSE (\\%)','Selected success','All failed','Mean total nfev','95\\% CI (pp)'],rows,'The same 500 seed--specimen pairs and noisy observations are used at both budgets. All failed means none of four starts reported success. Selected solutions minimize the observed objective regardless of status. Mean total nfev sums evaluations over four starts, not wall-clock latency. CI: SmartNeuMA-2D minus solver hidden NRMSE. For 3000 minus 300, TRF change is $+0.000212$ pp (CI $[-0.000055,0.000823]$), Huber-TRF $+0.000862$ pp (CI $[0.000068,0.002339]$); four selected Huber solutions still reached the budget limit. No multiplicity correction.')
caption=(r'\begin{figure}[!htbp]'+'\n'+r'\centering'+'\n'+r'\includegraphics[width=\linewidth]{figures_final/Fig09_biaxial_extension.pdf}'+'\n'+r'\caption{Biaxial membrane reaction reconstruction (E08). (a) The 16-by-16 cell triangular FE mesh and spatial material multiplier for the first fixed test specimen. Only the indicated displacement components are prescribed at the boundaries. (b,c) FEM reaction values on the 5-by-5 loading grid (filled contours and solid isolines) and SmartNeuMA-2D predictions (dashed isolines) for the first test specimen ('+str(sid)+r'), seed '+str(seed)+r', at 40\% multiplicative Gaussian noise; crosses mark observed loading coordinates, not force magnitudes. Contour interpolation is for visualization. (d) Hidden peak-normalized RMSE (component-wise peak scaling; mean $\pm$ seed SD, five seeds). (e) Fraction of selected solver results reporting success at the two function-evaluation budgets. (f) Paired change in hidden NRMSE (3000 minus 300), with 95\% crossed bootstrap intervals, in $10^{-3}$ percentage points (pp). The prediction target is the biaxial reaction response over loading coordinates, not a spatial field.}'+'\n'+r'\label{fig:r2_biaxial}'+'\n'+r'\end{figure}'+'\n')
(out/'figure09_caption.tex').write_text(caption,encoding='utf-8')
manifest={'input_archive_sha256':expected,'fixed_example':{'specimen':sid,'seed':seed,'condition':'gauss40'},'matplotlib':matplotlib.__version__,'source_sha256':sha(Path(__file__)),'files':{str(q.relative_to(out)).replace('\\','/'):sha(q) for q in sorted(out.rglob('*')) if q.is_file()}}
(out/'e08_publication_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(f'E08 C COMPLETE: 1 figure (PDF/PNG), 4 tables, caption and manifest; example {sid}, seed {seed}.')
