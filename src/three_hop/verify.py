"""Independent digit-array checks of the bit-plane implementation and projection.

Run after run.py. No new model approximation or numerical amplitude cutoff.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from model import make_model
from run import load_matrix


def decode(b):
    shift=np.arange(48,dtype=np.uint64)
    return (((b[:,0,None]>>shift)&1)+2*((b[:,1,None]>>shift)&1)).astype(np.int8)


def encode(x):
    pw=np.left_shift(np.uint64(1),np.arange(48,dtype=np.uint64))
    return np.column_stack([np.sum((x==i)*pw,axis=1,dtype=np.uint64) for i in (1,2)])


def keys(b):
    return np.ascontiguousarray(b).view([('a','<u8'),('b','<u8')]).ravel()


def direct_diagonal(d,Q):
    x=d.astype(np.int64)
    c=lambda y: 1-np.cos(2*np.pi*y/3)
    return 42+3*c(x@Q.T).sum(axis=1)+3*c(x[:,:24]).sum(axis=1)+6*c(x[:,24:]).sum(axis=1)-1.5*c(x[:,:24].reshape(-1,3,8).sum(axis=1)).sum(axis=1)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='data');args=ap.parse_args();out=Path(args.out)
    S,Q,rho,cells,terms,const=make_model()
    a2=np.fromfile(out/'A2.basis',dtype='<u8').reshape(-1,2);d2=decode(a2)
    a3=np.fromfile(out/'A3.basis',dtype='<u8').reshape(-1,2);d3=decode(a3)
    H2=load_matrix(out/'A2');H2K=load_matrix(out/'A2K');H3K=load_matrix(out/'A3K')
    result={}
    result['A2_direct_cos_diagonal_error']=float(np.max(np.abs(direct_diagonal(d2,Q)-H2.diagonal())))
    assert result['A2_direct_cos_diagonal_error']<1e-10
    fixed=[]
    for a in range(8):
        perm=[8*c+(s^a) for c in range(6) for s in range(8)]
        fixed.append(int(np.count_nonzero(np.all(d3==d3[:,perm],axis=1))))
    result['A3_fixed_digit_array']=fixed
    expected=json.loads((out/'A3K.json').read_text())['fixed']
    assert fixed==expected
    # Full, explicit P_K basis in A2: no bit permutation or canonicalization routine.
    b2=np.fromfile(out/'A2K.basis',dtype='<u8').reshape(-1,2);db=decode(b2)
    rows=[];cols=[];vals=[]
    index2={tuple(x):i for i,x in enumerate(a2)}
    for j,x in enumerate(db):
        amplitudes={}
        for a in range(8):
            perm=[8*c+(s^a) for c in range(6) for s in range(8)]
            y=tuple(encode(x[None,perm])[0]);i=index2[y]
            amplitudes[i]=amplitudes.get(i,0)+(-1)**a.bit_count()
        norm=np.sqrt(sum(v*v for v in amplitudes.values()))
        for i,v in amplitudes.items():
            rows.append(i);cols.append(j);vals.append(v/norm)
    U=coo_matrix((vals,(rows,cols)),shape=(len(a2),len(b2))).tocsr()
    e=U.T@H2@U-H2K
    result['A2_projected_matrix_error']=float(np.max(np.abs(e.data))) if e.nnz else 0.
    gram=(U.T@U).toarray()
    result['A2_projection_orthonormal_error']=float(np.max(np.abs(gram-np.eye(len(b2)))))
    result['A2_translation_eigenvalue_errors']=[]
    for a in range(8):
        perm=[8*c+(s^a) for c in range(6) for s in range(8)]
        idx=np.array([index2[tuple(v)] for v in encode(d2[:,perm])])
        e=U[idx]-((-1)**a.bit_count())*U
        result['A2_translation_eigenvalue_errors'].append(float(np.max(np.abs(e.data))) if e.nnz else 0.)
    assert result['A2_projected_matrix_error']<1e-10
    assert result['A2_projection_orthonormal_error']<1e-12
    # Coordinate-space action on two different states, including all A3 targets.
    vec=np.fromfile(out/'A2.vec',dtype='<f8')
    veck=np.fromfile(out/'A2K.vec',dtype='<f8')
    V=np.column_stack([vec,U@veck])
    energies=np.array([float((out/'A2.energy').read_text()),float((out/'A2K.energy').read_text())])
    R=np.zeros((len(a3),2));k3=keys(a3)
    own=np.searchsorted(k3,keys(a2))
    R[own]=(direct_diagonal(d2,Q)[:,None]-energies)*V
    for delta,c in terms.items():
        y=encode((d2+np.array(delta,dtype=np.int8))%3)
        where=np.searchsorted(k3,keys(y))
        assert np.all(a3[where]==y)
        R[where] += (c/16)*V
    eta=np.linalg.norm(R,axis=0)
    result['independent_full_coordinate_residuals']={name:float(v) for name,v in zip(['A2','A2K'],eta)}
    result['residual_differences']={}
    for name,v in zip(['A2','A2K'],eta):
        prior=json.loads((out/(name+'.residual.json')).read_text())['residual']
        result['residual_differences'][name]=abs(prior-float(v))
        assert abs(prior-v)<1e-10
    # Check random A3K columns using explicit trit addition and coordinate permutations.
    b3=np.fromfile(out/'A3K.basis',dtype='<u8').reshape(-1,2);digit3=decode(b3)
    index3={tuple(x):i for i,x in enumerate(b3)}
    maxerr=0.
    for j in np.random.default_rng(52003).choice(len(b3),size=64,replace=False):
        x=digit3[j];column={int(j):float(direct_diagonal(x[None,:],Q)[0])}
        orbit_x={tuple(x[[8*c+(s^a) for c in range(6) for s in range(8)]]) for a in range(8)}
        m=len(orbit_x)
        for delta,c in terms.items():
            y=(x+np.array(delta,dtype=np.int8))%3
            translated=np.array([y[[8*cc+(s^a) for cc in range(6) for s in range(8)]] for a in range(8)])
            if any(a.bit_count()%2 and np.array_equal(translated[a],y) for a in range(8)): continue
            codes=encode(translated);ordered=sorted((tuple(codes[a]),a) for a in range(8));rep,a=ordered[0]
            i=index3.get(rep)
            if i is None: continue
            n=len({tuple(w) for w in codes})
            column[i]=column.get(i,0)+(c/16)*(-1)**a.bit_count()*np.sqrt(m/n)
        expect=np.zeros(len(b3))
        for i,v in column.items():expect[i]=v
        actual=H3K[:,j].toarray().ravel()
        maxerr=max(maxerr,float(np.max(np.abs(actual-expect))))
    result['A3K_64_independent_columns_max_error']=maxerr
    assert maxerr<1e-10
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
