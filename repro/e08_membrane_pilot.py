"""E08 feasibility pilot: independent heterogeneous 2D membrane, not main benchmark.
Python 3.9+, NumPy, SciPy. No training. Outputs are diagnostic only.
"""
import argparse, csv, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import least_squares
from scipy.special import expit

D_MAX = 0.05
GRID = np.linspace(0., D_MAX, 5)
LOADS = np.array([(x,y) for x in GRID for y in GRID])
OBS4 = np.array([1*5+4, 2*5+1, 3*5+3, 4*5+2])
OBS8 = np.r_[OBS4, 4, 20, 6, 24]
SEED = 82026
CHECK_SEED = 82027

class Membrane:
    def __init__(self,n):
        self.n=n
        self.xy=np.array([(x/n,y/n) for y in range(n+1) for x in range(n+1)])
        tri=[]
        for j in range(n):
            for i in range(n):
                a=j*(n+1)+i; b=a+1; c=a+n+1; d=c+1
                tri.extend([(a,b,d),(a,d,c)] if (i+j)%2==0 else [(a,b,c),(b,d,c)])
        self.tri=np.array(tri); self.cent=self.xy[self.tri].mean(1)
        self.area=1/(2*n*n); self.nd=2*len(self.xy); self.ne=len(tri)
        rows=[]; cols=[]; vals=[]
        for e,t in enumerate(self.tri):
            grad=np.linalg.inv(np.c_[np.ones(3),self.xy[t]])[1:,:]
            B=np.zeros((3,6)); B[0,0::2]=grad[0]; B[1,1::2]=grad[1]; B[2,0::2]=grad[1]; B[2,1::2]=grad[0]
            dof=np.ravel(np.c_[2*t,2*t+1]); r,c=np.indices(B.shape)
            rows.extend((3*e+r).ravel()); cols.extend(dof[c].ravel()); vals.extend(B.ravel())
        self.B=coo_matrix((vals,(rows,cols)),shape=(3*self.ne,self.nd)).tocsr()
        x,y=self.xy.T; self.right=2*np.flatnonzero(x==1); self.top=2*np.flatnonzero(y==1)+1
        fixed=np.r_[2*np.flatnonzero((x==0)|(x==1)),2*np.flatnonzero((y==0)|(y==1))+1]
        self.free=np.setdiff1d(np.arange(self.nd),fixed); self.Bf=self.B[:,self.free]
        ij=np.arange(3*self.ne).reshape(-1,3); self.hr=np.broadcast_to(ij[:,:,None],(self.ne,3,3)).ravel(); self.hc=np.broadcast_to(ij[:,None,:],(self.ne,3,3)).ravel()
    def material(self,p):
        lam,mu,ax,ay,beta,amp,phase1,phase2=p; x,y=self.cent.T
        # Smooth spatial heterogeneity, same continuous field on both meshes.
        h=1+amp*np.sin(2*np.pi*x+phase1)*np.cos(2*np.pi*y+phase2)
        return np.array([lam*h,mu*h,ax*h,ay*h,beta*h]).T
    def eval(self,u,mat,tangent=False):
        ex,ey,g=(self.B@u).reshape(-1,3).T; lam,mu,ax,ay,beta=mat.T; t=ex+ey
        w=.5*lam*t*t+mu*(ex*ex+ey*ey+.5*g*g)+.25*(ax*ex**4+ay*ey**4+beta*t**4)
        stress=np.c_[lam*t+2*mu*ex+ax*ex**3+beta*t**3,lam*t+2*mu*ey+ay*ey**3+beta*t**3,mu*g]
        force=self.area*(self.B.T@stress.ravel()); energy=self.area*w.sum()
        if not tangent:return energy,force
        H=np.zeros((self.ne,3,3)); c=lam+3*beta*t*t
        H[:,0,0]=c+2*mu+3*ax*ex*ex; H[:,1,1]=c+2*mu+3*ay*ey*ey
        H[:,0,1]=H[:,1,0]=c; H[:,2,2]=mu
        C=coo_matrix((H.ravel(),(self.hr,self.hc)),shape=(3*self.ne,3*self.ne)).tocsr()
        return energy,force,(self.area*(self.Bf.T@C@self.Bf)).tocsc()
    def solve(self,d,p):
        mat=self.material(p); u=(self.xy*np.asarray(d)).ravel()
        for it in range(30):
            E,g,H=self.eval(u,mat,True); r=g[self.free]; res=float(np.max(np.abs(r)))
            if res<1e-10:
                return E,np.array([g[self.right].sum(),g[self.top].sum()]),res,it,u
            step=spsolve(H,-r); slope=r@step; alpha=1.
            if not np.isfinite(step).all() or slope>=0: raise RuntimeError('Invalid Newton direction')
            # Close to solution, energy reduction may round to zero; accept a residual decrease.
            for _ in range(25):
                v=u.copy(); v[self.free]+=alpha*step; Ev,gv=self.eval(v,mat)
                if Ev<=E+1e-4*alpha*slope or np.max(np.abs(gv[self.free])) < 0.5*res:
                    u=v; break
                alpha*=.5
            else: raise RuntimeError('Line search failed')
        raise RuntimeError('Newton did not converge')

def sample_material(rng):
    return np.r_[rng.uniform(.6,2.0),rng.uniform(.7,2.0),rng.uniform(200,1800,2),rng.uniform(50,500),rng.uniform(.2,.55),rng.uniform(0,2*np.pi,2)]

def decoder(loads,p):
    x,y=(np.asarray(loads)/D_MAX).T; Ax,kx,bx,Ay,ky,by,c=p[:7]
    coupled=c*(x+y)
    if len(p)==8: coupled += p[7]*(x+y)**3
    return np.c_[Ax*x*expit(np.clip(kx*(x-bx),-20,20))+coupled,Ay*y*expit(np.clip(ky*(y-by),-20,20))+coupled]

LOW=np.array([1e-6,.05,0,1e-6,.05,0,0]); HIGH=np.array([3,30,1,3,30,1,1.5])
def fit(loads,forces,extended=False):
    starts=[np.array([a,k,b,a,k,b,c]) for a,k,b,c in [(0.3,2,.3,.05),(.6,5,.5,.1),(.2,.5,.1,.04),(.8,12,.8,.02)]]
    lo=np.r_[LOW,0] if extended else LOW
    hi=np.r_[HIGH,1.5] if extended else HIGH
    best=None; successes=0
    for start in starts:
        if extended: start=np.r_[start,.02]
        r=least_squares(lambda p:(decoder(loads,p)-forces).ravel(),start,bounds=(lo,hi),method='trf',max_nfev=3000,x_scale='jac',ftol=1e-8,xtol=1e-8,gtol=1e-8)
        successes += int(r.success)
        if r.success and (best is None or r.cost<best.cost): best=r
    if best is None: raise RuntimeError('No converged fit')
    sv=np.linalg.svd(best.jac*(hi-lo),compute_uv=False); rank=int(np.sum(sv>sv[0]*1e-8))
    return best.x,rank,float(sv[0]/sv[-1]) if sv[-1]>0 else float('inf'),successes

def nrmse(pred,true,idx):
    scale=np.max(np.abs(true),axis=0)
    if np.any(scale<=0):raise RuntimeError('Zero force scale')
    return float(100*np.sqrt(np.mean(((pred[idx]-true[idx])/scale)**2)))

def run(out):
    out.mkdir(parents=True,exist_ok=True); start=time.perf_counter(); rng=np.random.default_rng(SEED)
    coarse=Membrane(8); fine=Membrane(16)
    homogeneous=np.array([1.2,1.4,650.,1100.,180.,0.,0.,0.]); d=np.array([.032,.021]); e,g,res,_,u=coarse.solve(d,homogeneous)
    x,y=d; l,m,a,b,q=homogeneous[:5]; t=x+y
    exact=np.array([l*t+2*m*x+a*x**3+q*t**3,l*t+2*m*y+b*y**3+q*t**3])
    patch=float(np.max(np.abs(g-exact)))
    assert patch<1e-10, patch
    rows=[]; Fs=[]; Ffine=[]; params=[]; diag=[]
    for sid in range(12):
        if sid==6: rng=np.random.default_rng(CHECK_SEED)
        p=sample_material(rng); params.append(p); f=[]; ff=[]
        for i,d in enumerate(LOADS):
            E,F,r,it,_=coarse.solve(d,p); Ef,Ff,rf,itf,_=fine.solve(d,p)
            f.append(F); ff.append(Ff); rows.append(dict(specimen=sid,load_index=i,dx=d[0],dy=d[1],Fx=F[0],Fy=F[1],energy=E,residual=r,newton_steps=it,Fx_refined=Ff[0],Fy_refined=Ff[1],refined_residual=rf,refined_steps=itf))
        f=np.array(f); ff=np.array(ff); Fs.append(f); Ffine.append(ff)
        assert np.max(np.abs(f[0]))<1e-12
        d=np.array([.027,.019]); E,F,r,it,_=coarse.solve(d,p); h=1e-5; fd=[]
        for j in range(2):
            delta=np.eye(2)[j]*h
            fd.append((coarse.solve(d+delta,p)[0]-coarse.solve(d-delta,p)[0])/(2*h))
        workerr=float(np.max(np.abs(np.array(fd)-F)))
        assert workerr<1e-6, workerr
        mesh=nrmse(f,ff,np.arange(25)); all_idx=np.arange(25)
        item=dict(specimen=sid,cohort='design' if sid<6 else 'check',mesh_nrmse_pct=mesh,work_gradient_max_abs=workerr)
        for label,extended in [('v1',False),('v2',True)]:
            po,rank,cond,ns=fit(LOADS,ff,extended); oracle=nrmse(decoder(LOADS,po),ff,all_idx)
            item.update({label+'_full_fit_nrmse_pct':oracle,label+'_full_fit_rank':rank,label+'_full_fit_condition':cond,label+'_full_fit_converged_starts':ns})
            for layout,obs in [('four',OBS4),('eight',OBS8)]:
                # Four pairs for v2 would have 8 observations for 8 coefficients;
                # keep the original v1 four-pair diagnostic, use eight for v2.
                if extended and layout=='four':continue
                pp,rk,cn,ns=fit(LOADS[obs],ff[obs],extended); hidden=np.setdiff1d(all_idx,obs)
                item.update({label+'_'+layout+'_hidden_nrmse_pct':nrmse(decoder(LOADS,pp),ff,hidden),label+'_'+layout+'_rank':rk,label+'_'+layout+'_condition':cn,label+'_'+layout+'_converged_starts':ns})
        diag.append(item); print(f'Specimen {sid} ({item["cohort"]}): mesh={mesh:.3f}%, v1 full={item["v1_full_fit_nrmse_pct"]:.3f}%, v2 full={item["v2_full_fit_nrmse_pct"]:.3f}%, v2 8-pair hidden={item["v2_eight_hidden_nrmse_pct"]:.3f}%',flush=True)
    for name,data in [('reactions.csv',rows),('diagnostics.csv',diag)]:
        with (out/name).open('w',newline='',encoding='utf-8') as h:
            w=csv.DictWriter(h,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    np.savez_compressed(out/'pilot_arrays.npz',loads=LOADS,forces_coarse=np.array(Fs),forces_refined=np.array(Ffine),material_parameters=np.array(params),obs4=OBS4,obs8=OBS8)
    meshmax=max(x['mesh_nrmse_pct'] for x in diag); design=diag[:6]; check=diag[6:]
    v1max=max(x['v1_full_fit_nrmse_pct'] for x in design)
    oraclemax=max(x['v2_full_fit_nrmse_pct'] for x in check); sparsemax=max(x['v2_eight_hidden_nrmse_pct'] for x in check)
    config=dict(stage='E08 feasibility pilot only; no neural training',design_seed=SEED,check_seed=CHECK_SEED,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,mesh_cells=[8,16],specimens=12,grid=GRID.tolist(),observation4=OBS4.tolist(),observation8=OBS8.tolist(),patch_max_abs=patch,mesh_max_pct=meshmax,v1_design_oracle_max_pct=v1max,v1_gate_pass=bool(meshmax<=2 and v1max<=5 and max(x['v1_eight_hidden_nrmse_pct'] for x in design)<=10),v2_check_oracle_max_pct=oraclemax,v2_check_eight_pair_max_pct=sparsemax,thresholds=dict(mesh_max_pct=2,oracle_max_pct=5,eight_pair_max_pct=10),v2_gate_pass=bool(meshmax<=2 and oraclemax<=5 and sparsemax<=10),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seconds=time.perf_counter()-start)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8'); print(json.dumps(config,indent=2)); print('E08 PILOT COMPLETE: 12 specimens; 300 load states; 600 grid mesh solves; v2_gate='+str(config['v2_gate_pass']))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'e08_membrane_pilot_results'); run(parser.parse_args().out)
