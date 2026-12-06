"""Acquire the exact upstream workbook for local research; no data are bundled.
Uses standard library only. Optional --source points to a locally obtained workbook.
"""
import argparse, hashlib, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
URL='https://raw.githubusercontent.com/LivingMatterLab/CANN/main/MESH/input/aligned_fiber.xlsx'
SHA='408bf3d5c50a3062c9371c0a238deba65d13fc260a42bb67c824d33bb817cc28'
def check(data):
    if hashlib.sha256(data).hexdigest()!=SHA:raise ValueError('Workbook SHA-256 differs from the analyzed version. Do not bypass this check.')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path);p.add_argument('--out',type=Path,default=ROOT/'repro'/'aligned_fiber.xlsx');a=p.parse_args();dest=a.out.resolve()
    if dest.exists():check(dest.read_bytes());print('PASS: existing upstream workbook verified');return
    if a.source:data=a.source.read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=60) as response:data=response.read(10*1024*1024+1)
    check(data);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('xb') as f:f.write(data)
    print('PASS: exact upstream workbook verified:',dest)
if __name__=='__main__':main()
