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
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8.5,'xtick.labelsize':9,'ytick.labelsize':9})
expected=json.loads((ROOT/'figure_inputs_sha256.json').read_text(encoding='utf-8'))
for rel in ['supplement_layouts_results/summary.csv','results/conditioning.csv']:
    if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=expected[rel]:raise RuntimeError('Input SHA-256 mismatch: '+rel)
# Fig 6: common hidden domain and scaled Jacobian; rank-deficient groups marked separately.
l=csv('supplement_layouts_results/summary.csv'); cc=csv('results/conditioning.csv'); order=['two','four','eight','early4','late4']; layoutlabels=['2','4','8','Early-4','Late-4']; f=plt.figure(figsize=(5.9,6.25),layout='constrained'); gs=f.add_gridspec(2,2,height_ratios=[.87,1]); ax=f.add_subplot(gs[0,:]); bx=f.add_subplot(gs[1,0]); cx=f.add_subplot(gs[1,1])
for j,(sig,model,col,mk) in enumerate([( .1,'hard',C['hard'],'o'),(.1,'pchip',C['pchip'],'s'),(.4,'hard',C['hard'],'^'),(.4,'pchip',C['pchip'],'D')]):
    g=l[(l.sigma==sig)&(l.model==model)].set_index('layout').loc[order];ax.errorbar(np.arange(5)+(j-1.5)*.13,g.common_pct_mean,yerr=g.common_pct_std,fmt=mk,ms=4,color=col,capsize=2,lw=.8,label=f'{N[model]} {sig:.0%}')
ax.set_xticks(range(5),layoutlabels,rotation=20,ha='right');ax.set_ylabel('Common NRMSE (%)');panel(ax,'a','Common hidden loads');grid(ax);ax.legend(frameon=False,fontsize=8.5,loc='upper left')
for target,source,title,letter in [(bx,'oracle','Full-curve fits (n=200)','b'),(cx,'grid','Parameter grid (n=27)','c')]:
    g=cc[cc.source==source]; dat=[]; pos=[]
    for i,m in enumerate(order):
        d=g[g.layout==m]; finite=d.condition[np.isfinite(d.condition)];
        if len(finite):dat.append(finite.to_numpy());pos.append(i)
        if len(finite)!=len(d):target.text(i,.92,'Rank 2\n$\\infty$',transform=target.get_xaxis_transform(),ha='center',va='top',fontsize=9,color='#8b5053')
    target.boxplot(dat,positions=pos,widths=.55,showfliers=True,flierprops={'markersize':2,'alpha':.4},patch_artist=True,boxprops={'facecolor':'#c6d5df','edgecolor':C['hard']},medianprops={'color':C['hard']},whiskerprops={'color':'#586878'},capprops={'color':'#586878'});target.set_yscale('log');target.set_xticks(range(5),layoutlabels,rotation=20,ha='right');target.set_xlim(-.55,4.55);target.set_ylabel('Scaled Jacobian condition number');panel(target,letter,title);grid(target)
f.savefig(OUT/'Fig06_layout_identifiability.pdf'); plt.close(f)

