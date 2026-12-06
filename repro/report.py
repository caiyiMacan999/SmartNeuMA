"""Summarize paired predictions, fit sensitivity and draw the four manuscript figures."""
import json
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from benchmark import ROOT, OUT, D, LAYOUTS, jac

FIG=ROOT.parent/"figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"Arial","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"pdf.fonttype":42,"savefig.facecolor":"white"})
BLUE="#145b84"; GREEN="#25745b"; GOLD="#af5a14"; GRAY="#475663"; RED="#a04355"
def save(fig,name):
    fig.savefig(FIG/(name+".pdf"),bbox_inches="tight",pad_inches=.1)
    fig.savefig(FIG/(name+".png"),dpi=210,bbox_inches="tight",pad_inches=.1)
    plt.close(fig)
def main():
    scores=pd.read_csv(OUT/"scores.csv.gz")
    means=scores.groupby(["layout","case","model","seed"])[["hidden_pct","all_pct","mse","max_pct"]].mean().reset_index()
    means.to_csv(OUT/"seed_means.csv",index=False)
    groups=means.groupby(["layout","case","model"])
    stats=groups.agg(hidden=("hidden_pct","mean"),sd=("hidden_pct","std"),all_pct=("all_pct","mean"),mse=("mse","mean"),mse_sd=("mse","std")).reset_index()
    stats.to_csv(OUT/"summary.csv",index=False)
    curves=scores.query("layout=='four'").groupby(["case","model","test_index"]).hidden_pct.mean().unstack("model")
    rng=np.random.default_rng(526)
    indices=rng.integers(0,200,(5000,200))
    intervals=[]
    for case,m in curves.groupby(level="case"):
        for model in m.columns:
            delta=(m["hard"]-m[model]).to_numpy()
            lo,hi=np.quantile(delta[indices].mean(1),[.025,.975])
            intervals.append([case,model,delta.mean(),lo,hi])
    pd.DataFrame(intervals,columns=["case","comparator","hard_minus_other_pp","ci_low","ci_high"]).to_csv(OUT/"paired.csv",index=False)
    oracle=pd.read_csv(OUT/"oracle.csv")
    conds=[]
    for layout,mask in LAYOUTS.items():
        for origin,par in [("oracle",oracle[["A","k","b"]].to_numpy()),("grid",list(itertools.product([2000,8000,20000],[8,30,120],[.01,.05,.09])))]:
            for i,p in enumerate(par):
                # Derivatives with respect to A/10000, k/40, b/.05 in common units.
                J=jac(D[mask],p)*[10000.,40.,.05]
                sv=np.linalg.svd(J,compute_uv=False)
                rank=np.linalg.matrix_rank(J)
                cond=sv[0]/sv[-1] if rank==3 else np.inf
                conds.append([origin,layout,i,*p,rank,cond])
    cc=pd.DataFrame(conds,columns=["source","layout","row","A","k","b","rank","condition"])
    cc.to_csv(OUT/"conditioning.csv",index=False)
    # Each panel uses the same typeface and labels as the manuscript.
    fig,ax=plt.subplots(figsize=(7.3,3.2))
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    def rect(x,y,w,h,s,c):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.009,rounding_size=.025",linewidth=1.05,edgecolor=c,facecolor="white"))
        ax.text(x+w/2,y+h/2,s,ha="center",va="center",fontsize=10,color=c)
    def arrow(x,y,x2,y2):
        ax.annotate("",xy=(x2,y2),xytext=(x,y),arrowprops={"arrowstyle":"->","color":GRAY})
    rect(.01,.40,.18,.31,"Four forces\nat known loads",GRAY)
    rect(.27,.65,.20,.22,"Encoder\n3 coefficients",BLUE)
    rect(.54,.65,.23,.22,"Fixed sigmoid\nforce law",BLUE)
    rect(.27,.16,.20,.22,"Matched encoder\n3 or 8 latents",GREEN)
    rect(.54,.16,.23,.22,"Shared learned\ncoordinate decoder",GREEN)
    rect(.83,.40,.16,.31,"15 load\npredictions",GRAY)
    for yy in [.76,.27]:
        arrow(.19,.55,.267,yy);arrow(.47,yy,.538,yy);arrow(.77,yy,.828,.55)
    ax.text(.5,.025,"Training loss uses observed loads. Hidden loads enter evaluation only.",ha="center",fontsize=9,color=GRAY)
    save(fig,"Fig01_design")
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.15),layout="constrained")
    for ax,case,title in zip(axes,["gauss10","rupture"],["A   Lattice, 10% Gaussian","B   Fiber rupture, clean input"]):
        for name,color,ls in [("hard",BLUE,"-"),("trf",GOLD,"--"),("shared3",GREEN,":" )]:
            z=np.load(OUT/f"example_{case}_{name}.npz")
            i=0
            if name=="hard":
                ax.plot(D,z["clean"][i],color="black",lw=1.8,label="Reference")
                ax.scatter(D[z["mask"]],z["obs"][i],color="black",s=20,marker="x",zorder=5,label="Four observations")
            ax.plot(D,z["pred"][i],color=color,ls=ls,lw=1.6,label={"hard":"Hard","trf":"Direct fit","shared3":"Learned (3)"}[name])
        ax.set_title(title,loc="left",fontsize=10);ax.set_xlabel("Displacement (simulation length)");ax.set_ylabel("Reaction (simulation force)")
    axes[0].legend(frameon=False,fontsize=7,loc="upper left")
    save(fig,"Fig02_curves")
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.25),layout="constrained")
    err=pd.read_csv(OUT/"point_errors.csv")
    for name,color in [("hard",BLUE),("trf",GOLD),("shared3",GREEN)]:
        g=err.query("case=='gauss10' and model==@name").groupby("d").mean_point_error_pct.agg(["mean","std"])
        axes[0].plot(g.index,g["mean"],c=color,label={"hard":"Hard","trf":"Direct fit","shared3":"Learned (3)"}[name])
        axes[0].fill_between(g.index,g["mean"]-g["std"],g["mean"]+g["std"],color=color,alpha=.12)
    for dd in D[LAYOUTS["four"]]:
        axes[0].axvline(dd,lw=.6,color="gray",ls=":")
    axes[0].set(xlabel="Displacement",ylabel="Absolute error / peak (%)",title="A   Error by load, 10% Gaussian")
    axes[0].legend(frameon=False,fontsize=7)
    z=np.load(OUT/"example_gauss10_hard.npz"); params=z["params"]
    scat=axes[1].scatter(params[:,1],params[:,2],c=params[:,0],cmap="viridis",s=11)
    axes[1].set(xlabel="k (inverse simulation length)",ylabel="b (simulation length)",title="B   Encoder coefficients, seed 13")
    fig.colorbar(scat,ax=axes[1],label="A (force / length)")
    save(fig,"Fig03_errors_latents")
    if (OUT/"external_profiles.npz").is_file():
        z=np.load(OUT/"external_profiles.npz")
        fig,axes=plt.subplots(1,2,figsize=(7.4,3.15),layout="constrained")
        ext=pd.read_csv(OUT/"external.csv").groupby(["profile","model"]).hidden_pct.mean().unstack()
        for ax,ident,heading in zip(axes,["1-x","3-y"],["A   x loading, transverse stretch fixed","B   y response, equibiaxial loading"]):
            idx=list(z["id"]).index(ident)
            for n,col,ls in [("original","black","-"),("hard",BLUE,"--"),("pchip",GREEN,":")]:
                ax.plot(D/.15,z[n][idx]/z["original"][idx,-1],c=col,ls=ls,label={"original":"Published profile","hard":"Hard","pchip":"Monotone cubic"}[n])
            ax.scatter(D[LAYOUTS["four"]]/.15,z["original"][idx,LAYOUTS["four"]]/z["original"][idx,-1],s=15,marker="x",c="black")
            ax.set(title=heading,xlabel="Fraction of prescribed extension",ylabel="Stress / terminal stress")
            ax.title.set_fontsize(9)
        axes[0].legend(frameon=False,fontsize=7)
        save(fig,"Fig04_external")

    print(stats.query("layout=='four'").pivot(index="model",columns="case",values="hidden").round(2))
    print("Layout",stats.query("case=='gauss10' and model=='hard'")[["layout","hidden","sd"]])
    print("Oracle",oracle[["peak_nrmse","peak_maxerr","A","k","b"]].quantile([.25,.5,.75]))
    print("Intervals",[i for i in intervals if i[0]=="gauss10" and i[1]=="trf"])
    print("Timing",pd.read_csv(OUT/"timing.csv").groupby("model").ms.quantile([.5,.95]))
    if (OUT/"external_profiles.npz").is_file():
        print("External",ext.round(2))
    else:
        print("External: skipped (optional upstream data not bundled)")
    print("Soft",pd.read_csv(OUT/"training.csv").query("model=='soft3'")[["grad_data","grad_penalty","cosine"]].round(4))
    print("Condition",cc.query("source=='oracle'").groupby("layout").condition.median())
if __name__=="__main__":
    main()

