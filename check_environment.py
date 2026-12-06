"""Check imports and numerical primitives; never installs or changes packages."""
import os, sys, platform, json, tempfile
from pathlib import Path

def check():
    if sys.version_info < (3,9): raise RuntimeError('Python >=3.9 required; see README.')
    if not __debug__: raise RuntimeError('Do not run with -O: historical scientific assertions must remain enabled.')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
    import numpy as np
    import pandas as pd
    import scipy
    from scipy.optimize import least_squares, nnls
    from scipy.interpolate import PchipInterpolator
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x=torch.tensor([2.],device='cpu',requires_grad=True); (x*x).sum().backward()
    assert float(x.grad.item())==4 and torch.get_num_threads()==1
    assert np.allclose(least_squares(lambda z:z-2,[1.]).x,[2.])
    assert np.allclose(nnls(np.eye(2),[1.,2.])[0],[1.,2.])
    assert np.allclose(spsolve(csr_matrix(np.eye(2)),[1.,2.]),[1.,2.])
    assert float(PchipInterpolator([0,1,2],[0,1,2])(0.5))==.5
    assert pd.DataFrame({'k':[1,1],'x':[1.,3.]}).groupby('k').x.mean().iloc[0]==2
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'test.pdf'; f,ax=plt.subplots(); ax.plot([0,1]);f.savefig(p);plt.close(f)
        assert p.read_bytes().startswith(b'%PDF-')
    versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,torch=torch.__version__,matplotlib=matplotlib.__version__,platform=platform.system(),architecture=platform.machine(),cpu_threads=torch.get_num_threads(),torch_cuda_build=torch.version.cuda)
    modern=('2.3.5','2.2.3','1.17.0','2.10.0+cpu','3.10.8')
    historical=('2.0.2','2.3.3','1.13.1','2.8.0+cpu','3.9.4')
    got=tuple(versions[k] for k in ('numpy','pandas','scipy','torch','matplotlib'))
    versions['profile']='matches-tested-version-stack' if got==modern and sys.version_info[:2]==(3,13) else 'historical-training-stack' if got==historical and sys.version_info[:2]==(3,9) else 'other-stack-unvalidated'
    print(json.dumps(versions,indent=2),flush=True)
    print('PASS: environment imports and CPU numerical primitives; not full numerical reproduction.',flush=True)
    if versions['profile']=='other-stack-unvalidated': print('NOTE: version differs from recorded stacks; inspect numerical comparisons before relying on results.',flush=True)
    return versions
if __name__=='__main__': check()
