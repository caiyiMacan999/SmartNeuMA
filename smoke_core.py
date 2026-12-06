"""Reduced core/layout test. Run only in an isolated workspace, not a formal rerun."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import benchmark as b

def main():
    p=argparse.ArgumentParser();p.add_argument('task',choices=['R1','E06']);a=p.parse_args()
    y=pd.read_csv(b.ROOT/'fem_fabric_dataset.csv').values[:,2:]
    with np.load(b.OUT/'splits.npz') as z: tr,va,te=[z[k] for k in ('train','valid','test')]
    clean=y[te[:3]]; rows=[]
    layouts=['four'] if a.task=='R1' else list(b.LAYOUTS)
    for layout in layouts:
        mask=np.array(b.LAYOUTS[layout]); obs=clean[:,mask]*(1+.1*np.random.default_rng(10013).standard_normal(clean.shape)[:,mask])
        names=b.NAMES if a.task=='R1' else ['hard']
        preds={}
        for name in names:
            torch.manual_seed(13);m=b.Estimator(name,mask); opt=torch.optim.Adam(m.parameters(),lr=.002)
            train=y[tr[:24]][:,mask]; x=b.t(train*(1+.1*np.random.default_rng(1013).standard_normal(train.shape)))
            for _ in range(5):
                pred,aux=m(x); loss=b.error_loss(pred,x,mask,aux,name)[0];opt.zero_grad();loss.backward();opt.step()
            m.eval()
            with torch.no_grad():preds[name]=m(b.t(obs))[0].numpy()
        preds['pchip']=np.stack([b.monotone(x,mask) for x in obs])
        if a.task=='R1':
            for name,robust in [('trf',False),('trf_huber',True)]:preds[name]=np.stack([b.direct(x,mask,robust)[0] for x in obs])
        for name,pred in preds.items():
            assert pred.shape==clean.shape and np.isfinite(pred).all()
            if name=='hard':assert (pred>=0).all() and (np.diff(pred,axis=1)>=-1e-6).all()
            for i,h in enumerate(b.summarize(pred,clean,mask)[0]):rows.append(dict(layout=layout,model=name,test_index=i,hidden_pct=h))
    out=b.ROOT/'core_smoke';out.mkdir();pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
    print('PASS: reduced core/layout functions, not original full protocol:',len(rows),'records')
if __name__=='__main__':main()
