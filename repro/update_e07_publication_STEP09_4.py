"""STEP 07.5A: integrate accepted E07 into main figures/tables. No training.
Run alongside the four verified ZIP archives. Outputs are separate from earlier files.
"""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
EXPECTED={
 'report_verified.zip':'cd37841aecf09e7fb61fa386bc3f88f98ce43be53f6ce3c8532ed98b5c2b8b49',
 'supplement_statistics_verified.zip':'0329db4aeb6359688c99e0302204444744c8bde0a6d4b92dae8f227f00e0270f',
 'supplement_structured_verified.zip':'77fc0a0fa8128429a4f666b346c82bb3a95d6345a876c4f92e3314568a54ab77',
 'final_tables_verified.zip':'34f10b2218f0ab9cb651cec1fd7f85b5fcbea027189195f5bf47a08a41904f23',
}
N={'hard':'SmartNeuMA','trf':'TRF (multi)','pchip':'PCHIP','shared3':'Shared-3','soft3':'Soft-3 (0.5)','attention':'Attention','gnn':'GNN','transformer':'Transformer','trf_single':'TRF (single)','affine2000':'Affine-2000','soft01':'Soft-3 (0.1)','compact_shared3':'Compact Shared-3','compact_soft05':'Compact Soft-3 (0.5)'}
CASES=['clean','gauss10','gauss40','t10','gain10','intact','rupture']
HEAD=['Clean','Gauss. 10\\%','Gauss. 40\\%','Student-$t$ 10\\%','Gain 10\\%','Intact','Rupture']
MODELS=['hard','shared3','attention','gnn','transformer']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(zname, member):
    with zipfile.ZipFile(ROOT/zname) as z:
        matches=[n for n in z.namelist() if n.replace('\\','/').split('/')[-1]==member]
        if len(matches)!=1:raise ValueError((zname,member,matches))
        return z.read(matches[0])
def csv(zname, member):return pd.read_csv(io.BytesIO(read(zname,member)),compression='gzip' if member.endswith('.gz') else None)
def tex(zname,member):return read(zname,member).decode('utf-8').replace('\r\n','\n')
def once(s,a,b):
    if s.count(a)!=1:raise ValueError('Expected exactly one match: '+a)
    return s.replace(a,b,1)
def write(p,s):p.write_text(s,encoding='utf-8',newline='\n') if __import__('sys').version_info >= (3,10) else p.write_bytes(s.encode('utf-8'))
def row(x):return ' & '.join(map(str,x))+r' \\'+'\n'
def pm(v,s):return f'${v:.2f}\\pm {s:.2f}$'
def table(label,caption,body,note):
    return '\\begin{table}[!htbp]\n\\centering\n\\small\n\\caption{'+caption+'}\n\\label{'+label+'}\n'+body+'\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize '+note+'\\end{minipage}\n\\end{table}\n'
def tab(headers,rows):return '\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{l'+'c'*(len(headers)-1)+'}\n\\toprule\n'+row(headers)+'\\midrule\n'+''.join(row(r) for r in rows)+'\\bottomrule\n\\end{tabular}\n}\n'
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT.parent/'manuscript'/'e07_integration');a=p.parse_args();out=a.out.resolve()
    for name,digest in EXPECTED.items():
        if sha(ROOT/name)!=digest:raise RuntimeError('Input archive SHA-256 mismatch: '+name)
        with zipfile.ZipFile(ROOT/name) as z:
            if z.testzip() is not None:raise RuntimeError('Bad archive: '+name)
    e='supplement_structured_verified.zip'; old='final_tables_verified.zip'; raw=csv(e,'scores.csv.gz'); s=csv(e,'summary.csv'); tr=csv(e,'training.csv'); ci=csv(e,'paired_bootstrap.csv'); base=csv('report_verified.zip','summary.csv').query("layout=='four'"); st=csv('supplement_statistics_verified.zip','paired_sensitivity.csv')
    assert len(raw)==35000 and not raw.duplicated(['seed','case','model','test_index']).any()
    assert len(s)==35 and len(tr)==25 and len(ci)==8
    seed=raw.groupby(['case','model','seed']).agg(hidden_mean=('hidden_pct','mean'),all_mean=('all_pct','mean'),nonmonotone_fraction=('nonmonotone','mean'),negative_fraction=('negative','mean')).reset_index(); agg=seed.groupby(['case','model']).agg(hidden_mean=('hidden_mean','mean'),hidden_sd=('hidden_mean','std'),all_mean=('all_mean','mean'),nonmonotone_fraction=('nonmonotone_fraction','mean'),negative_fraction=('negative_fraction','mean')).sort_index(); saved=s.set_index(['case','model']).sort_index();np.testing.assert_allclose(agg[saved.columns],saved,rtol=0,atol=1e-10)
    for m in ['hard','shared3','attention']:
        for c in CASES:
            r=saved.loc[c,m];b=base[(base.model==m)&(base.case==c)].iloc[0];np.testing.assert_allclose([r.hidden_mean,r.hidden_sd],[b.hidden,b.sd],rtol=0,atol=1e-10)
    weights=tr.groupby('model').weights.first();assert weights['gnn']==5753 and weights['transformer']==6953
    figs=out/'figures_final';tabs=out/'tables_final';figs.mkdir(parents=True,exist_ok=True);tabs.mkdir(parents=True,exist_ok=True)
    # Retain the exact accepted rows of older tables; insert only new E07 rows.
    s1=tex(old,'table01_methods.tex'); marker=row(['Attention','5473','--','Shared attention and query head','Sparse MSE']); s1=once(s1,marker,marker+row(['GNN',weights['gnn'],'16','Graph encoder + coordinate MLP','Sparse MSE'])+row(['Transformer',weights['transformer'],'16','Transformer + coordinate MLP','Sparse MSE']));s1=s1.replace('Attention is a compact attention baseline, not a full Transformer or GNN.','Attention is the compact attention baseline. GNN and Transformer use the same four load-coordinate tokens and learned coordinate readout; neither receives spatial mesh information.')
    s2=tex(old,'table02_accuracy.tex'); parts=s2.split('\\bottomrule'); assert len(parts)==3
    for i,cs in enumerate([CASES[:5],CASES[5:]]):
        lines=parts[i].splitlines(keepends=True);j=next(j for j,l in enumerate(lines) if l.startswith('Attention & '));lines.insert(j+1,''.join(row([N[m]]+[pm(saved.loc[c,m].hidden_mean,saved.loc[c,m].hidden_sd) for c in cs]) for m in ['gnn','transformer']));parts[i]=''.join(lines)
    s2='\\bottomrule'.join(parts);s2=s2.replace('Lower is better.','Lower is better. GNN and Transformer are from E07 under the same protocol.')
    s3=tex(old,'table03_latency.tex').replace('Hidden RMSE (\\%)','Hidden NRMSE (\\%)');assert 'Hidden NRMSE' in s3
    # Two additional tables; provisional S17 and S18; final numbering is automatic.
    bodies=[]
    for cs,hs in [(CASES[:4],HEAD[:4]),(CASES[4:],HEAD[4:])]:
        rows=[]
        for m in MODELS:
            rows.append([N[m]]+[f'{saved.loc[c,m].all_mean:.2f} / {100*saved.loc[c,m].negative_fraction:.1f} / {100*saved.loc[c,m].nonmonotone_fraction:.1f}' for c in cs])
        bodies.append(tab(['Method']+hs,rows))
    s17=table('tab:r2_structured_metrics','Structured neural baselines (E07): full-grid error and response-shape diagnostics.', '\\par\\medskip\n'.join(bodies),'Each cell: full-grid peak-normalized RMSE (\\%) / curves with at least one negative prediction (\\%) / curves with at least one decreasing adjacent prediction (\\%). Shape diagnostics use the 15 positive loading coordinates and a tolerance of $10^{-6}$; they do not test the origin. Five seeds, 200 curves per seed and condition. The rupture response itself may decrease.')
    rows=[]
    for c in ['gauss10','gauss40']:
        for m in MODELS[1:]:
            r=ci[(ci.case==c)&(ci.comparison=='hard_minus_'+m)].iloc[0];rows.append([HEAD[CASES.index(c)],N[m],f'{r.mean_difference_pp:+.3f}',f'[{r.ci_low_pp:.3f}, {r.ci_high_pp:.3f}]'])
    s18=table('tab:r2_structured_paired','Paired crossed-bootstrap comparisons for E07.',tab(['Noise','Baseline','$\\Delta$ (pp)','95\\% CI'],rows),'$\\Delta$ denotes SmartNeuMA minus baseline Hidden NRMSE in percentage points. Negative differences favor SmartNeuMA. Percentile intervals use 10,000 paired crossed seed and curve resamples, conditional on the fixed split and five observed seeds, without multiplicity correction. E07 re-evaluates Shared-3 and Attention as reproducibility anchors; E05 uses a separate bootstrap stream.')
    files={'table01_methods.tex':s1,'table02_accuracy.tex':s2,'table03_latency.tex':s3,'tableS17_structured_metrics.tex':s17,'tableS18_structured_paired.tex':s18}
    for name,body in files.items():write(tabs/name,body)
    # Figure 3: preserve previous E05 comparisons, add E07 GNN/Transformer.
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':11.0,'axes.labelsize':11.0,'axes.titlesize':12.0,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'legend.fontsize':11.0,'pdf.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white'})
    f,(ax,bx)=plt.subplots(2,1,figsize=(8.5,7.7),layout='constrained',gridspec_kw={'height_ratios':[1,1.27]})
    colors=['#145b84','#ac641f','#27806a','#79588c','#8b5053','#617181','#b04d82','#4a8c97']; markers=['o','s','^','D','v','P','X','h'];methods=['hard','trf','pchip','shared3','soft3','attention','gnn','transformer'];x=np.arange(5)
    for j,m in enumerate(methods):
        if m in ['gnn','transformer']:g=s[s.model==m].set_index('case').loc[CASES[:5]];means=g.hidden_mean;sd=g.hidden_sd
        else:g=base[base.model==m].set_index('case').loc[CASES[:5]];means=g.hidden;sd=g.sd
        ax.errorbar(x+(j-3.5)*.091,means,yerr=sd,fmt=markers[j],color=colors[j],capsize=2,ms=5,lw=.8,label=N[m])
    ax.set_xticks(x,['Clean','Gaussian\n10%','Gaussian\n40%','Student-t\n10%','Gain\n10%']);ax.set_ylabel('Hidden NRMSE (%)');ax.set_ylim(0,23);ax.set_title('(a) Same-generator tests',loc='left',fontweight='bold');ax.legend(frameon=False,ncol=3,loc='upper left');ax.grid(axis='y',color='#e0e4e7',lw=.55);ax.set_axisbelow(True)
    selected=['trf','trf_single','pchip','shared3','soft3','attention','affine2000','soft01','compact_shared3','compact_soft05'];g=st[(st.case=='gauss40')&st.baseline.isin(selected)];forest=[(r.baseline,r.mean_delta_pp,r.crossed_ci_lo,r.crossed_ci_hi,False) for r in g.itertuples()];
    for m in ['gnn','transformer']:
        r=ci[(ci.case=='gauss40')&(ci.comparison=='hard_minus_'+m)].iloc[0];forest.append((m,r.mean_difference_pp,r.ci_low_pp,r.ci_high_pp,True))
    forest.sort(key=lambda r:r[1]);
    for i,(m,mean,lo,hi,new) in enumerate(forest):
        color='#145b84' if hi<0 else ('#a34939' if lo>0 else '#787878');bx.plot([lo,hi],[i,i],color=color,lw=1.5);bx.plot(mean,i,'D' if new else 'o',color=color,ms=5)
    bx.axvline(0,color='#555',ls='--',lw=.9);bx.set_yticks(range(len(forest)),[N[m]+(' (E07)' if new else '') for m,_,_,_,new in forest]);bx.invert_yaxis();bx.set_xlabel('SmartNeuMA minus baseline (percentage points)');bx.set_title('(b) 40% Gaussian noise: crossed 95% intervals',loc='left',fontweight='bold');bx.grid(axis='x',color='#e0e4e7',lw=.55);bx.set_axisbelow(True)
    for ext in ['pdf','png']:f.savefig(figs/('Fig03_noise_statistics.'+ext),dpi=300)
    plt.close(f)
    caption=r'''\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures_final/Fig03_noise_statistics.pdf}
\caption{Noise robustness under matched four-observation conditions. (a) Selected numerical and neural methods, with means and sample standard deviations across five seed-level averages. All encoders are trained with fixed 10\% Gaussian noise; the categories are test conditions, not a continuous noise sweep. GNN and Transformer use the same sparse loading-coordinate information as the other models. (b) Selected paired differences in Hidden NRMSE at 40\% Gaussian test noise. The original E05 intervals (circles) are retained; the new E07 comparisons (diamonds) use the separately recorded crossed bootstrap. Negative differences favor SmartNeuMA. Intervals are conditional on the fixed split and observed seeds, without multiplicity adjustment.}
\label{fig:r2_noise_statistics}
\end{figure}
'''
    write(out/'figure03_caption.tex',caption)
    outputs=[*sorted(figs.glob('Fig03_noise_statistics.*')),*[tabs/k for k in files],out/'figure03_caption.tex'];manifest={'input_sha256':EXPECTED,'output_sha256':{str(p.relative_to(out)).replace('\\','/'):sha(p) for p in outputs},'notes':'E07 additions; E05 intervals retained for existing comparisons; no new training.','numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__};write(out/'e07_integration_manifest.json',json.dumps(manifest,indent=2)+'\n');print('STEP 07.5A COMPLETE: Figure 3 (PDF/PNG), 5 tables, caption and manifest.')
if __name__=='__main__':main()
