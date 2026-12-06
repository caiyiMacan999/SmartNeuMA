"""Regenerate eleven figures from sources and frozen results into a fresh folder."""
import argparse, subprocess, sys, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent; R=ROOT/'repro'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'figure_check');args=ap.parse_args();out=args.out.resolve()
    if out.exists(): raise RuntimeError('Choose a new output directory; no existing files will be overwritten.')
    subprocess.run([sys.executable,str(ROOT/'verify_package.py')],check=True)
    out.mkdir(parents=True);final=out/'figures';final.mkdir()
    def run(script,flag,folder,files,sub=''):
        dest=out/folder
        subprocess.run([sys.executable,str(R/script),flag,str(dest)],cwd=R,check=True)
        for f in files:shutil.copy2(dest/sub/f,final/f)
    run('draw_figure01_final.py','--out','architecture',['Fig01_architecture.pdf'])
    run('draw_figure04_final.py','--out','layout',['Fig06_layout_identifiability.pdf'])
    run('draw_final_figures_STEP09_4.py','--out','base',['Fig02_reconstruction.pdf','Fig04_accuracy_latency.pdf','Fig05_ablation.pdf','Fig07_model_mismatch.pdf','FigS01_gradients.pdf','FigS02_latents_point_errors.pdf'])
    run('update_e07_publication_STEP09_4.py','--out','e07',['Fig03_noise_statistics.pdf'],'figures_final')
    run('draw_e08_publication_STEP09_4.py','--out','e08',['Fig09_biaxial_extension.pdf'],'figures_final')
    run('draw_e09_publication_STEP09_4.py','--out','e09',['Fig10_crimp_generator.pdf'],'figures_final')
    print(f'PASS: 11 regenerated PDFs (external figure is optional) in {final}')
    print('Rendering and PDF metadata can vary across environments. Do not replace manuscript figures automatically.')
if __name__=='__main__':main()
