"""Galerkin variance minimization with full fifth-shell action and a short inner PCG solve."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
import ctypes as ct
from fractions import Fraction as F
import json
from math import sqrt
import numpy as np
from scipy.linalg import eigh

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'guwen66'))
from record import OLD, N0, A0


def optimize(w,threads,maxsteps):
    lib=ct.CDLL(str((w.parent/'engine.so').resolve()))
    v=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
    lib.setup.argtypes=[ct.c_char_p,ct.c_int]
    lib.setup.restype=ct.c_void_p
    lib.action.argtypes=[ct.c_void_p,v,v,v,ct.c_void_p]
    lib.action.restype=None
    lib.invert.argtypes=[ct.c_void_p,v,v,ct.c_double]
    lib.invert.restype=ct.c_int
    lib.release.argtypes=[ct.c_void_p]
    lib.release.restype=None
    b=np.memmap(w/'basis.bin',mode='r',dtype='<i8').reshape(-1,19)
    n=len(b)
    scale=np.sqrt(b[:,12])
    c,a,d=[np.array(b[:,j]*scale/sqrt(N0)) for j in (17,14,15)]
    k0=float(F(A0,N0)-7054)
    d0=float(F(OLD['full_residual_squared_exact'])*256)+k0**2
    op=lib.setup(bytes(w),threads)
    X=[];K=[];M=[]
    N=np.array([[1.]])
    H=np.array([[k0]])
    B=np.array([[d0]])
    history=[]
    def append(mat,col):
        m=len(mat)
        t=np.empty((m+1,m+1))
        t[:m,:m]=mat;t[m,:]=col;t[:,m]=col
        return t
    def linear(vec,base,columns):
        out=base*vec[0]
        for coeff,col in zip(vec[1:],columns):out+=coeff*col
        return out
    center=k0
    for index in range(3+maxsteps):
        off=None; it=0
        if index<3:
            tag=('old','initial','step1')[index]
            x=np.fromfile(w/(tag+'.iw'),'<i8').astype(float)
            off=np.fromfile(w/(tag+'.off'),'<i8')
        else:
            x=np.empty(n)
            it=lib.invert(op,np.ascontiguousarray(-grad*scale),x,center)
            assert it>0
        h=np.empty(n);q=np.empty(n)
        lib.action(op,x,h,q,None if off is None else off.ctypes.data)
        x*=scale;h/=scale;q/=scale
        if index<3:
            x/=sqrt(N0);h/=sqrt(N0);q/=sqrt(N0)
        for _ in range(2):
            for z,hz,qz in zip(X,K,M):
                fac=z@x;x-=fac*z;h-=fac*hz;q-=fac*qz
        length=np.linalg.norm(x)
        assert length>0
        x/=length;h/=length;q/=length
        check=max([0.]+[abs(z@h-x@hz)/max(1.,np.linalg.norm(h),np.linalg.norm(hz)) for z,hz in zip(X,K)]
                         +[abs(z@q-x@qz)/max(1.,np.linalg.norm(q),np.linalg.norm(qz)) for z,qz in zip(X,M)])
        assert check<1.e-9
        X.append(x);K.append(h);M.append(q)
        N=append(N,[c@x]+[t@x for t in X])
        H=append(H,[a@x]+[t@h for t in X])
        B=append(B,[d@x]+[t@q for t in X])
        for _ in range(50):
            vals,vec=eigh(B-2.*center*H,N)
            y=vec[:,0]
            if y[0]<0:y=-y
            new=float(y@H@y)
            if abs(new-center)<1e-13:break
            center=new
        assert abs(center-new)<1e-10 and y[0]>.9
        center=new
        var=float(y@B@y-center**2)
        grad=linear(y,d,M)-2*center*linear(y,a,K)+(center**2-var)*linear(y,c,X)
        eta=sqrt(var)/16
        if history:assert eta<=history[-1]['eta']+1e-12
        step=dict(dimension=len(y),pcg_steps=it,energy=(7054+center)/16,eta=eta,
                  gradient_norm_16=float(np.linalg.norm(grad)),hermitian_error=check)
        print(step,flush=True)
        history.append(step)
        z=linear(y,np.zeros(n),X)/scale*sqrt(N0)/y[0]
        assert np.max(abs(z))<2**42
        np.rint(z).astype('<i8').tofile(w/'joint.iw')
        (w/'iterations.json').write_text(json.dumps(history,indent=2)+'\n')
        if index>=5 and (step['gradient_norm_16']<1e-5 or history[-2]['eta']-eta<2e-13):
            break
    lib.release(op)

if __name__=='__main__':
    optimize(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
