"""External shape-only check. Pass the workbook path or download it from SOURCE."""
import hashlib
import sys
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmark import D, ROOT, OUT, LAYOUTS, SEEDS, t, train, direct, monotone, summarize

SOURCE="https://raw.githubusercontent.com/LivingMatterLab/CANN/main/MESH/input/aligned_fiber.xlsx"
SHA="408bf3d5c50a3062c9371c0a238deba65d13fc260a42bb67c824d33bb817cc28"

def read_numeric(path):
    with zipfile.ZipFile(path) as archive:
        ns={"x":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rows=ET.fromstring(archive.read("xl/worksheets/sheet1.xml")).findall(".//x:row",ns)[1:]
        return np.array([[float(c.find("x:v",ns).text) for c in row.findall("x:c",ns)] for row in rows])

def main():
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"aligned_fiber.xlsx"
    if not path.exists():
        urllib.request.urlretrieve(SOURCE,path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError("Public workbook hash differs from the analyzed version.")
    sheet=read_numeric(path)
    if sheet.shape!=(500,4):
        raise ValueError("Expected five blocks of 100 published profile values.")
    profiles=[]; ids=[]
    for j,block in enumerate(np.split(sheet,5),1):
        for axis in range(2):
            extension=block[:,axis]-1
            if extension[-1]<1e-8:
                continue
            if not np.all(np.diff(extension)>0):
                raise ValueError("Loading coordinate must increase.")
            stress=np.interp(D/.15,extension/extension[-1],block[:,2+axis])
            profiles.append(stress)
            ids.append(f"{j}-{'xy'[axis]}")
    clean=np.array(profiles)
    mask=np.array(LAYOUTS["four"])
    splits=np.load(OUT/"splits.npz")
    y=pd.read_csv(ROOT/"fem_fabric_dataset.csv").values[:,2:]
    # The calibrated amplitude is one of the four supplied ordinates.
    anchor=np.median(y[splits["train"],-1])
    scale=anchor/clean[:,-1,None]
    obs=clean[:,mask]*scale
    saved=[]; curves={"original":clean,"id":ids}
    for seed in SEEDS:
        model,_,_=train("hard",mask,y[splits["train"]],y[splits["valid"]],seed)
        with torch.no_grad():
            hard=model(t(obs))[0].numpy()
        estimates={"hard":hard, "trf":np.stack([direct(r,mask)[0] for r in obs]),
                   "pchip":np.stack([monotone(r,mask) for r in obs])}
        for name,pred in estimates.items():
            pred=pred/scale
            err=summarize(pred,clean,mask)[0]
            saved.extend([ident,seed,name,float(value)] for ident,value in zip(ids,err))
            if seed==SEEDS[0]:
                curves[name]=pred
    np.savez_compressed(OUT/"external_profiles.npz",**curves)
    pd.DataFrame(saved,columns=["profile","seed","model","hidden_pct"]).to_csv(OUT/"external.csv",index=False)

if __name__=="__main__":
    main()

