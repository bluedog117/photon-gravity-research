"""Reproduce the n_G=3, L=2 Gu--Wen step-3 K-sector calculation.

python run.py --out data [--reuse-build]
Requires Python 3.10+, NumPy, SciPy and a C++17 compiler. No network at run time.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import time
import numpy as np
import scipy
from scipy.sparse import coo_matrix, save_npz
from scipy.sparse.linalg import eigsh
from model import write_model

ROOT=Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_matrix(prefix):
    raw=np.fromfile(str(prefix)+'.coo',dtype=[('i','<i4'),('j','<i4'),('v','<f8')])
    n=Path(str(prefix)+'.basis').stat().st_size//16
    A=coo_matrix((raw['v'],(raw['i'],raw['j'])),shape=(n,n)).tocsr()
    A.sum_duplicates();A.eliminate_zeros();A.sort_indices()
    return A


def solve(prefix,k,seed):
    start=time.monotonic();A=load_matrix(prefix)
    diff=A-A.T
    asym=float(np.max(np.abs(diff.data))) if diff.nnz else 0.
    assert asym<1e-12,asym
    x=np.random.default_rng(seed).normal(size=A.shape[0])
    val,vec=eigsh(A,k=k,which='SA',tol=1e-12,ncv=max(40,4*k+1),v0=x,maxiter=10000)
    order=np.argsort(val);val=val[order];vec=vec[:,order]
    residuals=np.linalg.norm(A@vec-vec*val,axis=0)
    v=vec[:,0]
    if v[np.argmax(np.abs(v))]<0: v=-v;vec[:,0]=v
    rayleigh=float(v@(A@v))
    np.asarray(v,dtype='<f8').tofile(str(prefix)+'.vec')
    Path(str(prefix)+'.energy').write_text(format(rayleigh,'.17g')+'\n')
    np.savez_compressed(str(prefix)+'.eigenpairs.npz',energies=val,vectors=vec)
    save_npz(str(prefix)+'.matrix.npz',A)
    info=dict(dimension=A.shape[0],nnz=A.nnz,hermiticity_max_error=asym,
              energies=val.tolist(),solver_residuals=residuals.tolist(),energy_rayleigh=rayleigh,
              normalization_error=abs(float(v@v)-1),seed=seed,tol=1e-12,
              solver='scipy.sparse.linalg.eigsh(which=SA)',elapsed_seconds=time.monotonic()-start,
              basis_sha256=sha(str(prefix)+'.basis'),vector_sha256=sha(str(prefix)+'.vec'))
    Path(str(prefix)+'.solve.json').write_text(json.dumps(info,indent=2)+'\n')
    print(prefix.name,json.dumps(info),flush=True)
    return info


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='data');ap.add_argument('--reuse-build',action='store_true')
    args=ap.parse_args();out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    result=dict(parameters=dict(n_G=3,L=[2,2,2],U1=1,U2=1,J=1,g=1,K=['pi','pi','pi']),
                parameter_convention='All coupling symbols denote the tilde couplings in the compact lattice Hamiltonian.',
                numerical_note='Full-space squared norms use compensated summation. Double precision; no rigorous interval certificate.',
                environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()),
                model_checks=write_model(out),runs={})
    engine=out/'engine'
    subprocess.run(['clang++','-O3','-std=c++17',str(ROOT/'engine.cpp'),'-o',str(engine)],check=True)
    if not args.reuse_build:
        subprocess.run([str(engine),str(out/'model.dat'),'build',str(out)],check=True)
    for label,k in [('A2',1),('A2K',1),('A3K',1)]:
        prefix=out/label
        info=solve(prefix,k,52001)
        subprocess.run([str(engine),str(out/'model.dat'),'residual',str(prefix),'full' if label=='A2' else 'K'],check=True)
        info['full_action']=json.loads(Path(str(prefix)+'.residual.json').read_text())
        if label.endswith('K'):
            info['projection']=json.loads(Path(str(prefix)+'.json').read_text())
        result['runs'][label]=info
        (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    # Independent restart of the largest variational eigenproblem.
    A=load_matrix(out/'A3K')
    val,vec=eigsh(A,k=1,which='SA',tol=2e-13,ncv=64,
                  v0=np.random.default_rng(52002).normal(size=A.shape[0]),maxiter=10000)
    result['restart_check']=dict(seed=52002,tol=2e-13,ncv=64,energies=val.tolist(),
                                residuals=np.linalg.norm(A@vec-vec*val,axis=0).tolist(),
                                lowest_energy_difference=abs(float(val[0])-result['runs']['A3K']['energy_rayleigh']))
    original=np.fromfile(out/'A3K.vec',dtype='<f8')
    result['restart_check']['vector_overlap_abs']=float(abs(original@vec[:,0]))
    # A different vector at the same energy requires checking the degenerate space.
    low,states=eigsh(A,k=6,which='SA',tol=1e-11,ncv=96,maxiter=1500,
                     v0=np.random.default_rng(52004).normal(size=A.shape[0]))
    np.savez_compressed(out/'A3K.low_spectrum.npz',energies=low,vectors=states)
    result['low_spectrum_check']=dict(energies=low.tolist(),residuals=np.linalg.norm(A@states-states*low,axis=0).tolist(),
                                      seed=52004,ncv=96,tol=1e-11,
                                      lowest_three_energy_spread=float(np.ptp(low[:3])))
    assert np.ptp(low[:3])<1e-9 and low[3]-low[0]>1e-3
    np.asarray(states[:,:3],dtype='<f8',order='C').tofile(out/'A3K.multi')
    subprocess.run([str(engine),str(out/'model.dat'),'gram',str(out/'A3K')],check=True)
    gr=json.loads((out/'A3K.residual_gram.json').read_text())
    gr['residual_range_in_returned_triplet']=np.sqrt(np.linalg.eigvalsh(np.array(gr['gram']))).tolist()
    result['lowest_triplet_residual_check']=gr
    result['source_sha256']={p.name:sha(p) for p in [ROOT/'model.py',ROOT/'engine.cpp',ROOT/'run.py',ROOT/'verify.py']}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('restart',json.dumps(result['restart_check']),flush=True)


if __name__=='__main__': main()
