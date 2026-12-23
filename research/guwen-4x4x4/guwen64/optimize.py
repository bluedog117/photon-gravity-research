"""Reoptimize both the inner two shells and the selected third shell."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import json
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix, bmat, diags
from scipy.sparse.linalg import eigsh

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"guwen62"))
from solve import invariant_matrix, load_hops


def track(h, initial):
    # Small restarted Davidson iteration. Retain the branch continuously
    # connected to the supplied two-step state, even if darker states enter.
    diag=h.diagonal()
    v=initial.copy()
    e=float(v@(h@v))
    v/=np.linalg.norm(v)
    basis=[]
    actions=[]
    small=np.zeros((7,7))
    for step in range(180):
        z=h@v
        j=len(basis)
        for i,b in enumerate(basis):
            small[i,j]=small[j,i]=b@z
        small[j,j]=v@z
        basis.append(v)
        actions.append(z)
        energies, coeff=np.linalg.eigh(small[:j+1,:j+1])
        target=int(np.argmax(np.abs(coeff[0])))
        weights=coeff[:,target]*np.sign(coeff[0,target])
        e=float(energies[target])
        x=sum(a*b for a,b in zip(weights,basis))
        r=sum(a*b for a,b in zip(weights,actions))-e*x
        if np.linalg.norm(r)<2e-10:
            break
        if j==6:
            basis.clear()
            actions.clear()
            v=x/np.linalg.norm(x)
            continue
        scale=diag-e
        scale[np.abs(scale)<0.5]=0.5
        v=r/scale
        for _ in range(2):
            for b in basis:
                v-=(v@b)*b
        v/=np.linalg.norm(v)
    else:
        raise ArithmeticError(f"Davidson failed near {e}, residual={np.linalg.norm(r)}")
    x/=np.linalg.norm(x)
    if x[0]<0:x=-x
    e=float(x@(h@x))
    rr=float(np.linalg.norm(h@x-e*x))
    assert rr<1e-9 and abs(initial@x)>0.95
    return x,e,rr,step+1


def optimize(root,out,tag,check=False,witness=None):
    d=root/"s4"
    index=("ground","plus","cross").index(tag)
    old=np.fromfile(d/(tag+".labels"),"<i4")
    diag=np.fromfile(d/"diag.bin","<i4").reshape(-1,3)[:,index]
    t=load_hops(d,len(old))
    h0,m0=invariant_matrix(t,diag,old)
    del t
    m1=np.fromfile(out/(tag+".counts"),"<i4")
    m=np.concatenate((m0,m1))
    diag3=np.fromfile(out/(tag+".diag"),"<i4")
    rows=np.fromfile(out/(tag+".coo"),"<i4").reshape(-1,3)
    s=coo_matrix((rows[:,2],(rows[:,0],rows[:,1])),shape=(len(m1),len(m))).tocsr()
    del rows
    s.sum_duplicates()
    s.eliminate_zeros()
    ss=s[:,len(m0):].multiply(m1[:,None]).tocsr()
    assert (ss-ss.T).nnz==0
    del ss
    c=s.tocoo()
    values=c.data*np.sqrt(m1[c.row]/m[c.col])/16
    block=coo_matrix((values,(c.row,c.col)),shape=s.shape).tocsr()
    del c,values,s
    a=block[:,:len(m0)]
    b=block[:,len(m0):]+diags(diag3/16)
    del block
    h=bmat([[h0,a.T],[a,b]],format="csr")
    del a,b
    anti=h-h.T
    error=float(np.max(np.abs(anti.data),initial=0))
    assert error<1e-12
    del anti
    v=np.fromfile(d/(tag+"2.selected.vec"),"<f8")
    v0=np.bincount(old,weights=v)/np.sqrt(m0)
    v0/=np.linalg.norm(v0)
    initial=np.zeros(len(m))
    initial[:len(v0)]=v0
    energy0=float(v0@(h0@v0))
    new_mass=float(np.linalg.norm((h@initial)[len(m0):])**2)
    x,e,rr,steps=track(h,initial)
    extra={}
    if check:
        w,y=eigsh(h,k=1,which="SA",v0=initial,tol=5e-13,ncv=16)
        extra=dict(lowest_restart_energy=float(w[0]),absolute_overlap=float(abs(y[:,0]@x)),
                   restart_residual=float(np.linalg.norm(h@y[:,0]-w[0]*y[:,0])))
    if witness is None:
        iw=np.rint(x/np.sqrt(m)/x[0]*(1<<45)).astype("<i8")
    else:
        iw=np.load(witness,allow_pickle=False)[tag]
    assert iw[0]==1<<45 and np.max(abs(iw))==iw[0]
    iw.tofile(out/(tag+".iw"))
    x.tofile(out/(tag+".vec"))
    rounded=iw.astype(float)*np.sqrt(m)
    rounded/=np.linalg.norm(rounded)
    assert np.linalg.norm(x-rounded)<1e-8
    rec=dict(old_dimension=len(m0),new_dimension=len(m1),dimension=len(m),nnz=h.nnz,
             included_raw=int(m.sum()),removed_raw=int(64*(out/"chosen.bin").stat().st_size//4-m1.sum()),
             energy0=energy0,energy=e,change=e-energy0,solver_residual=rr,iterations=steps,
             initial_residual_squared_captured=new_mass,hermiticity_error=error,
             parent_overlap_squared=float((x@initial)**2),third_weight=float(x[len(m0):]@x[len(m0):]),
             integer_vector_error=float(np.linalg.norm(x-rounded)),
             integer_projected_residual=float(np.linalg.norm(h@rounded-(rounded@(h@rounded))*rounded)),
             restart=extra)
    (out/(tag+".solve.json")).write_text(json.dumps(rec,indent=2)+"\n")
    print(tag,rec,flush=True)


if __name__=="__main__":
    root,out=map(Path,sys.argv[1:3])
    for tag in ("ground","plus","cross"):
        optimize(root,out,tag,"--check" in sys.argv)
