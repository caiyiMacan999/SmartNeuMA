"""Reconstructed final-layout architecture schematic from manuscript Figure 1.
Editable text/geometry, not a raster trace. No experimental inputs or training.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def draw(out):
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','pdf.fonttype':42})
    fig=plt.figure(figsize=(388/72,390/72)); ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,388),ylim=(390,0));ax.axis('off')
    blue=('#edf4f8','#255a84');green=('#eaf5f0','#286d64');gold=('#f8f3e5','#8b641f');grey=('#f1f2f4','#536577');ink='#243342'
    def text(x,y,s,bold=False,head=False):
        ax.text(x,y,s,ha='left' if head else 'center',va='baseline',fontsize=10 if head else 8.6,fontweight='bold' if bold or head else 'normal',color=blue[1] if head else ink)
    def box(x,y,w,h,colors,lines):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=3.5',linewidth=.85,facecolor=colors[0],edgecolor=colors[1]))
        for i,(yy,s) in enumerate(lines):text(x+w/2,yy,s,bold=i==0)
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=6,linewidth=1,color=grey[1],shrinkA=0,shrinkB=0))
    text(7,11.5,'(a) Data generation and sparse observations',head=True)
    box(7,18.14,174,48.98,blue,[(33.9,'32 × 32 mass–spring lattice'),(44.7,'2,000 curves × 15 loads'),(55.6,'Train / val / test: 1500 / 300 / 200')])
    box(206,18.14,175,48.98,blue,[(33.9,'Four prescribed load states'),(44.3,r'$d=0.03,\ 0.07,\ 0.11,\ 0.15$'),(55.1,r'$y_i=F_i(1+\eta_i)$')]);arrow((183,42.63),(202,42.63))
    text(7,84,'(b) SmartNeuMA: learned encoder + fixed decoder',head=True)
    box(7,92.51,103,39.91,blue,[(103.7,'Input'),(114,r'$\mathbf{y}/1000$'),(125.4,'4 force ordinates')])
    box(132,92.51,249,39.91,blue,[(103.3,r'Trainable encoder $g_\theta$'),(114.6,'4 → 64 → 64 → 3 (SiLU)'),(125.5,'4,675 trainable parameters')]);arrow((112,112.47),(128,112.47));arrow((257,134.42),(257,138.37))
    box(7,142.40,374,53.51,gold,[(160.5,'Effective response coefficients'),(170.8,r'$A=100+5000\,\mathrm{softplus}(z_1)$'),(181.7,r'$k=5+40\,\mathrm{softplus}(z_2),\quad b=0.1\,\sigma(z_3)$')]);arrow((194,197.90),(194,201.86))
    box(7,205.88,374,50.79,green,[(222.1,r'Fixed analytical decoder $\Psi$'),(234.2,r'$\hat F(d)=Ad\,\sigma(\mathrm{clip}(k(d-b),-20,20))$'),(244.3,'No independent weights; evaluate at 15 known loads')])
    text(7,273.6,'(c) Training and held-out evaluation',head=True)
    box(7,280.26,181,46.25,blue,[(294.7,'Training / validation'),(305.5,'Fixed 10% Gaussian noise'),(316.4,'Masked MSE on observed loads')])
    box(200,280.26,181,46.25,green,[(294.6,'Test: frozen encoder'),(305.5,'One pass: all 15 predictions'),(316.4,'Primary: 11 hidden loads')])
    text(7,343.5,'(d) Separate learned-decoder control (Shared-3)',head=True)
    box(7,351,151,32.65,grey,[(364.1,'Same encoder topology'),(374.7,r'$\mathbf{z}\in\mathbb{R}^3$')])
    box(181,351,200,32.65,grey,[(364,'Learned coordinate decoder'),(375.7,r'$(\mathbf{z},d/0.15)\longmapsto\hat F(d)$')]);arrow((160,367.33),(177,367.33))
    out.mkdir(parents=True,exist_ok=True);fig.savefig(out/'Fig01_architecture.pdf');plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);draw(p.parse_args().out)
