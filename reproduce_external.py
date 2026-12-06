"""Optional external-data rerun in a separate folder. Never overwrites frozen evidence.
Requires research-use access to the upstream workbook; do not redistribute downloaded inputs.
"""
import argparse, subprocess, sys, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path);p.add_argument('--out',type=Path,default=ROOT/'external_check');a=p.parse_args();out=a.out.resolve()
    if out.exists():raise RuntimeError('Choose a fresh output folder.')
    subprocess.run([sys.executable,str(ROOT/'verify_package.py')],check=True)
    out.mkdir(parents=True); (out/'results').mkdir()
    for n in ['benchmark.py','external_profiles.py','r7_external_family_diagnostic.py','draw_external_figure.py','fem_fabric_dataset.csv','benchmark_verified.zip']:
        shutil.copy2(ROOT/'repro'/n,out/n)
    shutil.copy2(ROOT/'repro/results/splits.npz',out/'results/splits.npz')
    cmd=[sys.executable,str(ROOT/'fetch_external.py'),'--out',str(out/'aligned_fiber.xlsx')]
    if a.source:cmd+=['--source',str(a.source.resolve())]
    subprocess.run(cmd,check=True)
    for n in ['external_profiles.py','r7_external_family_diagnostic.py']:
        subprocess.run([sys.executable,str(out/n)],cwd=out,check=True)
    subprocess.run([sys.executable,str(out/'draw_external_figure.py'),'--out',str(out/'figures')],cwd=out,check=True)
    print('Local external rerun complete. Compare regenerated scores to repro/results/external.csv; do not assume exact numerical equality across environments.')
if __name__=='__main__':main()
