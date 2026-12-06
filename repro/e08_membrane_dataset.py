"""E08-B1: frozen independent biaxial membrane FEM dataset; no neural training.
Run beside the verified e08_membrane_pilot.py. Python 3.9+, numpy, scipy.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse, csv, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import scipy
import e08_membrane_pilot as pilot

ROOT = Path(__file__).resolve().parent
PILOT_SHA = '6067ad339602a7a20f0738397e354a03a1fc9c39fa5443afd2a00f5e6b6d585a'
MATERIAL_SEED, SPLIT_SEED, QC_SEED = 82028, 82029, 82030
FIELDS = ['lambda','mu','alpha_x','alpha_y','beta','heterogeneity_amplitude','phase1','phase2']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def verify_pilot():
    folder=ROOT/'e08_membrane_pilot_results'
    config=json.loads((folder/'config.json').read_text(encoding='utf-8-sig'))
    src=Path(pilot.__file__).resolve()
    if sha(src)!=PILOT_SHA or config.get('source_sha256')!=PILOT_SHA:
        raise RuntimeError('Pilot source SHA-256 mismatch; do not alter expected hash')
    if not (config.get('v2_gate_pass') is True and config.get('v1_gate_pass') is False and config.get('specimens')==12):
        raise RuntimeError('Verified pilot gate missing')
    for name, expected in {'config.json':'0421dc42debc9a4f3a8373ea672e795f36dc36796ddee23c5f578ffb09591e7c', 'pilot_arrays.npz':'73188b0813f327f28829ae9c06434d4eb93ae2b155035c594c3d4d4dac4c9856'}.items():
        if sha(folder/name)!=expected: raise RuntimeError(f'Pilot input SHA-256 mismatch: {name}')
    with np.load(folder/'pilot_arrays.npz',allow_pickle=False) as a:
        assert np.array_equal(a['loads'],pilot.LOADS) and np.array_equal(a['obs8'],pilot.OBS8)
        previous=a['material_parameters'].copy()
    assert previous.shape==(12,8)
    return previous, {str(f.relative_to(ROOT)):sha(f) for f in (src,folder/'config.json',folder/'pilot_arrays.npz')}

def run(smoke):
    previous, inputs=verify_pilot()
    out=ROOT/('e08_membrane_dataset_smoke' if smoke else 'e08_membrane_dataset_results')
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f'Output already exists: {out}. Preserve it before rerunning.')
    out.mkdir(exist_ok=True)
    start=time.perf_counter()
    sizes=(8,2,2) if smoke else (750,150,100)
    n=sum(sizes); rng=np.random.default_rng(MATERIAL_SEED)
    params=np.stack([pilot.sample_material(rng) for _ in range(n)])
    assert np.unique(params,axis=0).shape[0]==n
    assert not np.any(np.all(params[:,None,:]==previous[None,:,:],axis=2))
    perm=np.random.default_rng(SPLIT_SEED).permutation(n)
    train,val,test=np.split(perm,np.cumsum(sizes)[:-1]); split=np.empty(n,dtype='U5')
    for name,ids in [('train',train),('val',val),('test',test)]: split[ids]=name
    qcrng=np.random.default_rng(QC_SEED)
    qc=np.sort(np.concatenate([qcrng.choice(ids,k,replace=False) for ids,k in zip((train,val,test),(1,1,1) if smoke else (12,6,6))]))
    qcset=set(qc.tolist())
    fine=pilot.Membrane(16); coarse=pilot.Membrane(8)
    loads=pilot.LOADS.copy(); obs=pilot.OBS8.copy(); hidden=np.setdiff1d(np.arange(len(loads)),obs)
    F=np.empty((n,25,2)); E=np.empty((n,25)); R=np.empty((n,25)); steps=np.empty((n,25),dtype=np.int64)
    reactions=[]; specimens=[]; checks=[]; coarse_forces=[]
    # The 16-cell mesh is the primary label source for every specimen.
    # Mesh checks are predetermined numerical diagnostics; no filtering of specimens.
    for i,p in enumerate(params):
        for j,d in enumerate(loads):
            e,f,r,it,_=fine.solve(d,p); E[i,j]=e; F[i,j]=f; R[i,j]=r; steps[i,j]=it
            reactions.append(dict(specimen=i,split=split[i],load_index=j,dx=d[0],dy=d[1],Fx=f[0],Fy=f[1],energy=e,residual=r,newton_steps=it))
        if not (np.isfinite(F[i]).all() and np.isfinite(E[i]).all() and np.isfinite(R[i]).all() and R[i].max()<1e-10 and np.max(abs(F[i,0]))<1e-12 and np.all(np.max(abs(F[i]),axis=0)>0)):
            raise RuntimeError(f'Invalid FEM result for specimen {i}; no specimen removed')
        specimens.append(dict(specimen=i,split=split[i],**dict(zip(FIELDS,p)),max_residual=R[i].max(),max_newton_steps=steps[i].max(),min_force=F[i].min()))
        if i in qcset:
            f8=[]; r8=[]
            for d in loads:
                _,f,r,_,_=coarse.solve(d,p); f8.append(f); r8.append(r)
            f8=np.array(f8); coarse_forces.append(f8)
            checks.append(dict(specimen=i,split=split[i],mesh_nrmse_pct=pilot.nrmse(f8,F[i],np.arange(25)),coarse_max_residual=max(r8),refined_max_residual=R[i].max()))
        if (i+1)%25==0 or i+1==n: print(f'FEM specimens {i+1}/{n}',flush=True)
    meshmax=max(x['mesh_nrmse_pct'] for x in checks)
    gate=bool(meshmax<=2 and max(x['coarse_max_residual'] for x in checks)<1e-10)
    np.savez_compressed(out/'dataset.npz',loads=loads,forces=F,energies=E,residuals=R,newton_steps=steps,material_parameters=params,train=train,val=val,test=test,obs8=obs,hidden=hidden,qc_specimens=qc,qc_coarse_forces=np.stack(coarse_forces))
    for name,rows in [('specimens.csv',specimens),('reactions.csv',reactions),('mesh_check.csv',checks)]:write_csv(out/name,rows)
    config=dict(stage='E08-B1 dataset only; no neural training',smoke=smoke,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,specimens=n,split_sizes=dict(zip(('train','val','test'),sizes)),material_seed=MATERIAL_SEED,split_seed=SPLIT_SEED,qc_seed=QC_SEED,mesh_cells=16,mesh_qc_cells=8,load_states=25,observation_indices=obs.tolist(),hidden_indices=hidden.tolist(),mesh_qc_specimens=qc.tolist(),mesh_qc_max_pct=meshmax,mesh_qc_threshold_pct=2,mesh_qc_gate_pass=gate,max_residual=float(R.max()),max_newton_steps=int(steps.max()),min_force=float(F.min()),pilot_inputs_sha256=inputs,source_sha256=sha(Path(__file__)),output_sha256={f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()},seconds=time.perf_counter()-start)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(json.dumps(config,indent=2),flush=True)
    if not gate: raise RuntimeError('Mesh gate failed: preserve all outputs and log; do not filter or train')
    print(f'E08 B1 {"SMOKE" if smoke else "COMPLETE"}: {n} specimens; {25*n} load states; {len(qc)} mesh checks; mesh_gate=True',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); run(parser.parse_args().smoke)
