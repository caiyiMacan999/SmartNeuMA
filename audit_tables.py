"""Audit all 28 manuscript tables against numerical evidence, without training.
The expected printed values were extracted from the accepted TeX sources.
Outputs are numeric checks, not regenerated typeset tables.
"""
from pathlib import Path
import json, re, datetime, uuid, sys
import numpy as np
import pandas as pd
import audit_core as core
import audit_extensions as ext
from verify_package import main as verify
ROOT=Path(__file__).resolve().parent
REF=ROOT/'repro'

def remaining(ref, gradient=None):
    specs=json.loads((ROOT/'remaining_table_specs.json').read_text())['rows']
    out=[]
    def add(label,row,column,values,cell,source):
        tokens=re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?',cell)
        if len(tokens)!=len(values):raise ValueError((label,row,column,cell,values))
        for j,(v,t) in enumerate(zip(values,tokens)):
            digits=len(t.partition('.')[2]);v=float(v)
            out.append(dict(table=label,row=row,column=column,component=j,printed=t,recomputed=v,source=source,status='PASS' if np.isfinite(v) and float(f'{v:.{digits}f}')==float(t) else 'REVIEW'))
    s=pd.read_csv(ref/'supplement_layouts_results/scores.csv.gz')
    assert len(s)==12000 and not s.duplicated(['layout','sigma','seed','model','test_index']).any()
    m=s.groupby(['layout','sigma','model','seed'])[['common_pct','all_pct','hidden_pct']].mean().groupby(level=[0,1,2]).agg(['mean','std'])
    layouts={'2':'two','4 dispersed':'four','8':'eight','Early-4':'early4','Late-4':'late4'}
    for i,row in enumerate(specs['r2_layout'],1):
        noise,layout,model=row[:3]; r=m.loc[(layouts[layout],float(noise.replace('\\%',''))/100,{'SmartNeuMA':'hard','PCHIP':'pchip'}[model])]
        for j,metric in enumerate(['common_pct','all_pct','hidden_pct'],3): add('r2_layout',i,j,r[metric].tolist(),row[j],'supplement_layouts_results/scores.csv.gz; per-seed means then sample SD')
    g=pd.read_csv((gradient or ref/'supplement_gradients_results')/'gradient_steps.csv')
    assert len(g)==6750 and not g.duplicated(['seed','model','step']).any()
    for i,row in enumerate(specs['r2_gradients'],1):
        seed,model=int(row[0]),{'SmartNeuMA':'hard','Shared-3':'shared3','Soft-3 (0.5)':'soft3'}[row[1]];x=g[(g.seed==seed)&(g.model==model)];assert len(x)==450
        vals=[x.encoder_grad_norm.median(),x.encoder_grad_norm.quantile(.95),x.encoder_grad_norm.max(),x.data_grad_norm.median(),x.penalty_grad_norm.median() if model=='soft3' else np.nan,100*(x.cosine.dropna()<0).mean() if model=='soft3' else np.nan]
        for j,v in enumerate(vals,2):
            if row[j]=='--': assert model!='soft3' and np.isnan(v);continue
            add('r2_gradients',i,j,[v],row[j],'supplement_gradients_results/gradient_steps.csv; per-model and seed')
    f=pd.read_csv(ref/'results/family_fits.csv')
    for i,row in enumerate(specs['r2_family'],1):
        x=f[f.family=={'Lattice':'lattice','Intact fibers':'intact','Rupture fibers':'rupture'}[row[0]]]
        for j,vals in enumerate([[len(x)],[x.rmse_pct.mean(),x.rmse_pct.std()],[x.max_pct.mean()],[100*x.decreases.mean()]],1):add('r2_family',i,j,vals,row[j],'results/family_fits.csv; historical full-information diagnostic')
    e=pd.read_csv(ref/'results/external.csv');assert len(e)==120 and not e.duplicated(['profile','seed','model']).any()
    for i,row in enumerate(specs['r2_external'],1):
        x=e if row[0]=='Mean' else e[e.profile==row[0]]
        for j,model in enumerate(['hard','trf','pchip'],1):add('r2_external',i,j,[x[x.model==model].hidden_pct.mean()],row[j],'results/external.csv; author-computed frozen scalar errors')
    return out

def references():
    import run_reproduction as rr
    a={t:REF/rr.TASKS[t][1] for t in core.TASKS};a['E05']=REF/'supplement_statistics_results'
    return a,{t:REF/v[1] for t,v in ext.TASKS.items()}

def all_tables(dest,core_dirs=None,ext_dirs=None,gradient=None):
    a,b=references(); dest.mkdir(parents=True,exist_ok=True)
    # Check all printed values against the frozen evidence, or supplied fresh output dirs.
    br=core.table_audit(core_dirs or a,a,dest)
    bc=pd.read_csv(dest/'manuscript_table_audit.csv'); bc.insert(0,'audit_group','core');bc.to_csv(dest/'core_table_checks.csv',index=False);(dest/'manuscript_table_audit.csv').unlink()
    crows,cr=ext.table_audit(ext_dirs or b,REF);pd.DataFrame(crows).to_csv(dest/'extension_table_checks.csv',index=False)
    r=remaining(REF,gradient);pd.DataFrame(r).to_csv(dest/'remaining_table_checks.csv',index=False)
    labels=set(bc.table)|{x['table'] for x in crows}|{x['table'] for x in r}
    assert len(labels)==28,labels
    report={'status':'PASS' if br['status']==cr['status']=='PASS' and all(x['status']=='PASS' for x in r) else 'REVIEW','tables':len(labels),'numerical_entries':len(bc)+len(crows)+len(r),'core':br,'extensions':cr,'remaining':{'entries':len(r),'mismatches':sum(x['status']!='PASS' for x in r),'table_labels':sorted({x['table'] for x in r})},'scope':'Printed numerical values; timing in fresh core runs is not equality-gated. Historical layout, family and external scalar evidence used for remaining tables. Not typesetting or fresh training.'}
    (dest/'table_audit.json').write_text(json.dumps(report,indent=2)+'\n');return report

def main():
    if sys.flags.optimize: raise RuntimeError("Do not disable scientific assertions.")
    verify();dest=ROOT/'runs'/('table_audit_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);r=all_tables(dest);verify();print('TABLE AUDIT:',r['status'],r['tables'],'tables;',r['numerical_entries'],'numerical entries; see',dest)
    if r['status']!='PASS':raise SystemExit(1)
if __name__=='__main__':main()
