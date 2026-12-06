"""R2 STEP 06.3: plots from verified results only. No training, no data writes."""
from pathlib import Path
import hashlib, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=ROOT.parent/'manuscript'/'figures_final')
args=parser.parse_args(); OUT=args.out.resolve(); OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'], 'mathtext.fontset':'stix','font.size':11.0,'axes.labelsize':11.0,'axes.titlesize':12,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'legend.fontsize':11.0,'pdf.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white','axes.grid':False})
C={'hard':'#145b84','trf':'#ac641f','pchip':'#27806a','shared3':'#79588c','soft3':'#8b5053','attention':'#617181','gray':'#76818c'}
N={'hard':'SmartNeuMA','trf':'TRF (multi)','pchip':'PCHIP','shared3':'Shared-3','shared8':'Shared-8','soft3':'Soft-3 (0.5)','attention':'Attention','hard_huber':'Hard-Huber','trf_huber':'Huber-TRF (multi)','trf_single':'TRF (single)','trf_multi':'TRF (multi)','huber_single':'Huber-TRF (single)','huber_multi':'Huber-TRF (multi)','affine450':'Affine-450','affine2000':'Affine-2000','masked_ridge':'Masked-Ridge','dense_ridge':'Dense-Ridge*','compact_shared3':'Compact Shared-3','compact_soft05':'Compact Soft-3','soft001':'Soft-3 (0.01)','soft01':'Soft-3 (0.1)','soft05':'Soft-3 (0.5)','soft1':'Soft-3 (1)','soft10':'Soft-3 (10)'}
D=np.arange(1,16)/100; MASK=np.array([2,6,10,14]); inputs={}; outputs=[]
# Verify all supplied inputs before creating or overwriting any figures.
expected_path=ROOT/'figure_inputs_sha256.json'
if not expected_path.is_file():
    raise FileNotFoundError('Place figure_inputs_sha256.json next to this script.')
expected=json.loads(expected_path.read_text(encoding='utf-8'))
for rel,digest in expected.items():
    if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Input SHA-256 mismatch: '+rel)

def read(path):
    p=ROOT/path; h=hashlib.sha256(p.read_bytes()).hexdigest(); inputs[path]=h; return p

def csv(path):return pd.read_csv(read(path))
def npz(path):
    with np.load(read(path),allow_pickle=False) as z: return {k:z[k] for k in z.files}
def save(fig,name):
    for ext in ['pdf','png']:
        p=OUT/(name+'.'+ext); fig.savefig(p,dpi=300); outputs.append(p.name)
    plt.close(fig); print('Generated',name,flush=True)
def figaxes(r,c,size):return plt.subplots(r,c,figsize=size,layout='constrained',squeeze=False)
def panel(ax,letter,title):ax.set_title(f'({letter}) {title}',loc='left',fontweight='bold')
def grid(ax,axis='y'):ax.grid(axis=axis,color='#e0e4e7',lw=.55); ax.set_axisbelow(True)
def labels(ax,x,y):ax.set_xlabel(x);ax.set_ylabel(y)
def bar_groups(ax, data, names, cases, col='hidden_mean', sd='hidden_sd'):
    x=np.arange(len(names)); w=.34
    for j,(case,lab,color,hat) in enumerate(zip(cases,['10% Gaussian','40% Gaussian'],['#a4b9ca',C['hard']],['//',''])):
        g=data[data.case==case].set_index('model').loc[names]
        ax.bar(x+(j-.5)*w,g[col],w,yerr=g[sd],capsize=2,color=color,edgecolor='#4f6374',linewidth=.5,hatch=hat,label=lab,error_kw={'lw':.7})
    ax.set_xticks(x,[N[m].replace('Compact ','Compact\n').replace('SmartNeuMA','SmartNeuMA') for m in names],rotation=24,ha='right');ax.set_ylabel('Hidden NRMSE (%)');grid(ax);ax.legend(frameon=False)

# Fig 2: fixed row, not selected based on performance.
sp=npz('results/splits.npz'); assert int(sp['test'][0])==1923
styles={'hard':'-','trf':'--','pchip':'-.','shared3':':'}
def curve(ax,case):
    ref=npz(f'results/example_{case}_hard.npz'); assert np.array_equal(ref['mask'],MASK)
    ax.plot(D,ref['clean'][0],color='#232323',lw=1.8,label='Reference')
    for m in ['hard','trf','pchip','shared3']:
        z=npz(f'results/example_{case}_{m}.npz'); assert np.array_equal(z['clean'],ref['clean']) and np.array_equal(z['obs'],ref['obs'])
        ax.plot(D,z['pred'][0],styles[m],color=C[m],lw=1.45,label=N[m])
    ax.scatter(D[MASK],ref['obs'][0],marker='x',s=31,color='black',zorder=6,label='Observations');labels(ax,'Displacement (sim. units)','Reaction force (sim. units)');grid(ax)
f,aa=figaxes(1,2,(8.3,3.55))
for ax,case,letter,title in zip(aa[0],['gauss10','gauss40'],'ab',['10% Gaussian noise','40% Gaussian noise']):curve(ax,case);panel(ax,letter,title)
ylim=(min(ax.get_ylim()[0] for ax in aa[0]),max(ax.get_ylim()[1] for ax in aa[0]));
for ax in aa[0]:ax.set_ylim(ylim)
aa[0,0].legend(frameon=False,ncol=2,loc='upper left');save(f,'Fig02_reconstruction')

# Fig 3: categorical noise conditions and crossed bootstrap.
s=csv('results/summary.csv'); s=s[s.layout=='four']; st=csv('supplement_statistics_results/paired_sensitivity.csv')
f,aa=figaxes(1,2,(8.5,4.25)); ax,bx=aa[0]; cases=['clean','gauss10','gauss40','t10','gain10']; methods=['hard','trf','pchip','shared3','soft3']; x=np.arange(len(cases)); w=.15
for j,m in enumerate(methods):
    g=s[s.model==m].set_index('case').loc[cases];ax.errorbar(x+(j-2)*w,g.hidden,yerr=g.sd,fmt=['o','s','^','D','v'][j],color=C[m],capsize=2,ms=4,label=N[m],lw=.8)
ax.set_xticks(x,['Clean','Gauss.\n10%','Gauss.\n40%','Student-t\n10%','Gain\n10%']);ax.set_ylabel('Hidden NRMSE (%)');panel(ax,'a','Same-generator tests');grid(ax);ax.set_ylim(0, max(ax.get_ylim()[1], 18.5));ax.legend(frameon=False,ncol=2,loc='upper left')
g=st[(st.case=='gauss40') & (st.baseline.isin(['trf','trf_single','pchip','shared3','soft3','attention','affine2000','soft01','compact_shared3','compact_soft05']))].sort_values('mean_delta_pp'); y=np.arange(len(g))
for i,(_,r) in enumerate(g.iterrows()):
    c=C['hard'] if r.crossed_ci_hi<0 else '#9a6b3e';bx.plot([r.crossed_ci_lo,r.crossed_ci_hi],[i,i],color=c,lw=1.4);bx.plot(r.mean_delta_pp,i,'o',color=c,ms=4)
bx.axvline(0,color='#555555',ls='--',lw=.8);bx.set_yticks(y,[N[m] for m in g.baseline]);bx.invert_yaxis();bx.set_xlabel('SmartNeuMA minus baseline (pp)');panel(bx,'b','40% noise: crossed 95% intervals');grid(bx,'x');save(f,'Fig03_noise_statistics')

# Fig 4: matched E01 timing, mean and seed SD; P95 is not an error bar.
t=csv('supplement_trf_results/summary.csv'); f,aa=figaxes(1,2,(8.3,3.8)); ms=['hard','trf_single','trf_multi','huber_single','huber_multi']; colors=[C['hard'],C['trf'],C['trf'],'#79588c','#79588c']; markers=['o','s','D','^','v']
for ax,sigma,l in zip(aa[0],[.1,.4],'ab'):
    for m,col,mk in zip(ms,colors,markers):
        r=t[(t.sigma==sigma)&(t.model==m)].iloc[0];ax.errorbar(r.median_ms,r.mean_hidden_pct,yerr=r.sd_hidden_pct,fmt=mk,color=col,ms=6,capsize=3,lw=1,label=N[m]);ax.hlines(r.mean_hidden_pct,r.median_ms,r.p95_ms,color=col,lw=1,linestyle=':')
    ax.set_xscale('log');labels(ax,'Single-sample latency (ms)','Hidden NRMSE (%)');panel(ax,l,f'{sigma:.0%} Gaussian noise');grid(ax);ax.grid(axis='x',color='#e0e4e7',lw=.5)
aa[0,0].legend(frameon=False,loc='upper right');save(f,'Fig04_accuracy_latency')

# Fig 5: capacity and encoder controls, weight scan, output sign violations.
a=csv('supplement_ablation_results/summary.csv'); q=csv('supplement_simple_results/summary.csv'); at=csv('supplement_ablation_results/training.csv'); qt=csv('supplement_simple_results/training.csv')
f,aa=figaxes(2,2,(8.8,7.2)); ax,bx,cx,dx=aa.ravel();bar_groups(ax,a,['hard','compact_shared3','compact_soft05','shared3','soft05'],['gauss10','gauss40']);panel(ax,'a','Decoder capacity controls');bar_groups(bx,q,['hard','affine450','affine2000','masked_ridge','dense_ridge'],['gauss10','gauss40']);panel(bx,'b','Encoder and ridge controls')
for axis,tab,names in [(ax,at,['hard','compact_shared3','compact_soft05','shared3','soft05']),(bx,qt,['hard','affine450','affine2000','masked_ridge','dense_ridge'])]:
    counts=tab.groupby('model').weights.first()
    axis.set_xticks(range(len(names)),[N[m].replace('Compact ','Compact\n')+f'\n({int(counts[m]):,})' for m in names],rotation=28,ha='right',fontsize=11)
weights=['shared3','soft001','soft01','soft05','soft1','soft10'];x=np.arange(len(weights))
for case,col,mk,lab in [('gauss10','#6d879b','s','10% Gaussian'),('gauss40',C['hard'],'o','40% Gaussian')]:
    g=a[a.case==case].set_index('model');r=g.loc[weights];cx.errorbar(x,r.hidden_mean,yerr=r.hidden_sd,color=col,marker=mk,ms=4,capsize=2,label=lab,lw=1);cx.axhline(g.loc['hard','hidden_mean'],color=col,ls='--',lw=.8)
cx.set_xticks(x,['0','0.01','0.1','0.5','1','10']);labels(cx,'Penalty weight $\\lambda$ (categorical)','Hidden NRMSE (%)');panel(cx,'c','Soft penalty sensitivity');cx.legend(frameon=False);grid(cx)
models=['hard','compact_shared3','compact_soft05','shared3','soft01','soft05','soft1','soft10'];g=a[a.case=='gauss40'].set_index('model').loc[models];dx.barh(np.arange(len(g)),100*g.negative_fraction,color=[C['hard']]+['#9babb9']*(len(g)-1));dx.set_yticks(np.arange(len(g)),[N[m] for m in models]);dx.invert_yaxis();dx.set_xlabel('Curves with negative forces (%)');panel(dx,'d','40% noise: sign violations');grid(dx,'x');save(f,'Fig05_ablation')

# Fig 6: common hidden domain and scaled Jacobian; rank-deficient groups marked separately.
l=csv('supplement_layouts_results/summary.csv'); cc=csv('results/conditioning.csv'); order=['two','four','eight','early4','late4']; layoutlabels=['2','4','8','Early-4','Late-4']; f,aa=figaxes(1,3,(10.2,3.65)); ax,bx,cx=aa[0]
for j,(sig,model,col,mk) in enumerate([( .1,'hard',C['hard'],'o'),(.1,'pchip',C['pchip'],'s'),(.4,'hard',C['hard'],'^'),(.4,'pchip',C['pchip'],'D')]):
    g=l[(l.sigma==sig)&(l.model==model)].set_index('layout').loc[order];ax.errorbar(np.arange(5)+(j-1.5)*.13,g.common_pct_mean,yerr=g.common_pct_std,fmt=mk,ms=4,color=col,capsize=2,lw=.8,label=f'{N[model]} {sig:.0%}')
ax.set_xticks(range(5),layoutlabels,rotation=28,ha='right');ax.set_ylabel('Common NRMSE (%)');panel(ax,'a','Common hidden loads');grid(ax);ax.legend(frameon=False,fontsize=11)
for target,source,title,letter in [(bx,'oracle','Full-curve fits (n=200)','b'),(cx,'grid','Parameter grid (n=27)','c')]:
    g=cc[cc.source==source]; dat=[]; pos=[]
    for i,m in enumerate(order):
        d=g[g.layout==m]; finite=d.condition[np.isfinite(d.condition)];
        if len(finite):dat.append(finite.to_numpy());pos.append(i)
        if len(finite)!=len(d):target.text(i,.92,'Rank 2\n$\\infty$',transform=target.get_xaxis_transform(),ha='center',va='top',fontsize=11,color='#8b5053')
    target.boxplot(dat,positions=pos,widths=.55,showfliers=True,flierprops={'markersize':2,'alpha':.4},patch_artist=True,boxprops={'facecolor':'#c6d5df','edgecolor':C['hard']},medianprops={'color':C['hard']},whiskerprops={'color':'#586878'},capprops={'color':'#586878'});target.set_yscale('log');target.set_xticks(range(5),layoutlabels,rotation=28,ha='right');target.set_xlim(-.55,4.55);target.set_ylabel('Scaled Jacobian condition number');panel(target,letter,title);grid(target)
plt.close(f)  # superseded by dedicated final-layout script

# Fig 7: independent generator examples, full-information fit errors, mean prediction errors.
f,aa=figaxes(2,2,(8.5,6.65));ax,bx,cx,dx=aa.ravel();curve(ax,'intact');panel(ax,'a','Intact fibers (clean observations)');ax.legend(frameon=False,fontsize=11,ncol=2,loc='upper left');curve(bx,'rupture');panel(bx,'b','Rupture (clean observations)');fit=csv('results/family_fits.csv'); fam=['lattice','intact','rupture'];cx.boxplot([fit.loc[fit.family==m,'rmse_pct'] for m in fam],showfliers=True,flierprops={'markersize':2,'alpha':.45},patch_artist=True,boxprops={'facecolor':'#c6d5df'},medianprops={'color':C['hard']});cx.set_xticks([1,2,3],['Lattice','Intact','Rupture']);cx.set_ylabel('Full-curve fit NRMSE (%)');panel(cx,'c','Response-family approximation');grid(cx)
for j,m in enumerate(['hard','trf','pchip','shared3']):
    g=s[s.model==m].set_index('case').loc[['intact','rupture']];dx.errorbar(np.arange(2)+(j-1.5)*.15,g.hidden,yerr=g.sd,fmt=['o','s','^','D'][j],ms=5,color=C[m],capsize=2,label=N[m])
dx.set_xticks([0,1],['Intact','Rupture']);dx.set_ylabel('Hidden NRMSE (%)');panel(dx,'d','Cross-generator error');grid(dx);dx.legend(frameon=False,loc='upper left',fontsize=11);save(f,'Fig07_model_mismatch')

# Fig S1: raw step trajectories summarized across seeds, and the competing soft terms.
g=csv('supplement_gradients_results/gradient_steps.csv');f,aa=figaxes(1,3,(10,4.2));ax,bx,cx=aa[0]
for m in ['hard','shared3','soft3']:
    p=g[g.model==m].pivot(index='step',columns='seed',values='encoder_grad_norm');a0=p.to_numpy();med=np.median(a0,axis=1);lo,hi=np.quantile(a0,[.25,.75],axis=1);ax.plot(p.index,med,color=C[m],lw=.85,label=N[m]);ax.fill_between(p.index,lo,hi,color=C[m],alpha=.13)
ax.set_yscale('log');labels(ax,'Training step','Encoder gradient norm');panel(ax,'a','Training trajectories');ax.legend(frameon=False,fontsize=11);grid(ax)
for m in ['hard','shared3','soft3']:
    x0=np.sort(g[g.model==m].encoder_grad_norm.to_numpy());bx.step(x0,np.arange(1,len(x0)+1)/len(x0),where='post',color=C[m],lw=1.3,label=N[m])
bx.set_xscale('log');labels(bx,'Encoder gradient norm','Cumulative fraction');panel(bx,'b','Gradient distribution');grid(bx)
soft=g[g.model=='soft3'];bins=np.linspace(-1,1,31);cx.hist(soft.cosine,bins=bins,color='#9dabb8',edgecolor='white',linewidth=.4);cx.axvline(0,color='#8b5053',ls='--',lw=1);labels(cx,'Gradient cosine','Training steps');panel(cx,'c','Soft-3 alignment');grid(cx);save(f,'FigS01_gradients')

# Fig S2: predicted parameters are not independently measured material constants.
p=npz('results/example_gauss10_hard.npz')['params'];err=csv('results/point_errors.csv'); f,aa=figaxes(2,3,(9.4,6.3));
for ax,i,letter,lab in zip(aa[0],range(3),'abc',['$A$ (force / displacement)','$k$ (inverse displacement)','$b$ (displacement)']):
    ax.hist(p[:,i],bins=20,color=C['hard'],alpha=.8,edgecolor='white',linewidth=.4);labels(ax,lab,'Test curves');panel(ax,letter,'Predicted parameter');grid(ax)
for ax,case,letter,title in zip(aa[1],['gauss10','gauss40','rupture'],'def',['10% Gaussian','40% Gaussian','Rupture, clean']):
    for m in ['hard','trf','pchip','shared3']:
        z=err[(err.case==case)&(err.model==m)].groupby('d').mean_point_error_pct.agg(['mean','std']);xx=z.index.to_numpy(); yy=z['mean'].to_numpy(); sd=z['std'].to_numpy();ax.plot(xx,yy,styles[m],color=C[m],lw=1.2,label=N[m]);ax.fill_between(xx,np.maximum(0,yy-sd),yy+sd,color=C[m],alpha=.09)
    for d in D[MASK]:ax.axvline(d,color='#a9adb0',ls=':',lw=.65)
    labels(ax,'Displacement (sim. units)','Point error / peak (%)');panel(ax,letter,title);grid(ax)
aa[1,0].legend(frameon=False,fontsize=11);save(f,'FigS02_latents_point_errors')

# Check exact consumed input hashes, if supplied alongside the script.
expected_path=ROOT/'figure_inputs_sha256.json'
if expected_path.exists():
    expected=json.loads(expected_path.read_text(encoding='utf-8'))
    if expected!=inputs:raise RuntimeError('Input hash mismatch; do not use the new figures. Check figure_inputs_sha256.json.')
manifest={'inputs_sha256':inputs,'output_sha256':{n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in outputs},'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__}
(OUT/'figure_generation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(f'STEP 06.3 COMPLETE: {len(outputs)//2} figures, {len(outputs)} image files',flush=True)
