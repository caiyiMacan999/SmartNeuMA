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
styles={'hard':'-','trf':'--','pchip':'-.'}
# Fig 8: fixed first and last profiles, all eight scored. External saved stresses are not normalized until plotting.
e=npz('results/external_profiles.npz'); ev=csv('results/external.csv'); f,aa=figaxes(2,2,(8.4,6.1));ax,bx,cx,dx=aa.ravel()
for target,i,letter in [(ax,0,'a'),(bx,len(e['id'])-1,'b')]:
    norm=e['original'][i,-1];assert norm>0
    target.plot(D/.15,e['original'][i]/norm,color='black',lw=1.7,label='Reference')
    for m in ['hard','trf','pchip']:target.plot(D/.15,e[m][i]/norm,styles[m],color=C[m],lw=1.45,label=N[m])
    target.scatter(D[MASK]/.15,e['original'][i,MASK]/norm,marker='x',s=26,color='black',zorder=6,label='Observations');labels(target,'Normalized extension','Stress / endpoint stress');panel(target,letter,f'Profile {e["id"][i]} (seed 13)');grid(target)
ax.legend(frameon=False,fontsize=11,ncol=2,loc='upper left');ids=list(e['id']); x=np.arange(len(ids)); w=.24
for j,m in enumerate(['hard','trf','pchip']):
    g=ev[ev.model==m].groupby('profile').hidden_pct.mean().loc[ids];cx.bar(x+(j-1)*w,g,w,color=C[m],label=N[m],hatch=['','//','..'][j],linewidth=.45,edgecolor='#424b51')
cx.set_xticks(x,ids,rotation=30,ha='right');cx.set_ylabel('Hidden NRMSE (%)');panel(cx,'c','Eight directional profiles');grid(cx);cx.set_ylim(0,25);cx.legend(frameon=False,fontsize=11)
means=ev.groupby('model').hidden_pct.mean().loc[['hard','trf','pchip']];dx.bar(range(3),means,color=[C[m] for m in means.index],edgecolor='#424b51',linewidth=.5);dx.set_xticks(range(3),[N[m] for m in means.index],rotation=20,ha='right');dx.set_ylabel('Hidden NRMSE (%)');panel(dx,'d','Mean across profiles/seeds');grid(dx)
for i,v in enumerate(means):dx.text(i,v+.35,f'{v:.2f}',ha='center',fontsize=11)
dx.set_ylim(0,means.max()*1.2);save(f,'Fig08_external')

print('External figure from locally generated predictions; not an exact archived PDF.')
