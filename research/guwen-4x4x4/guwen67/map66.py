"""Embed the round 66 integer increment, preserving its point-group representatives."""
from pathlib import Path
import sys
import numpy as np

def embed(w):
    with np.load(Path(__file__).resolve().parent.parent/'guwen66/records/increments.npz') as z:
        old,u=z['basis'],z['joint']
    new=np.memmap(w/'basis.bin',mode='r',dtype='<i8').reshape(-1,19)
    ref=np.zeros(len(new),dtype='<i8')
    nf=np.count_nonzero(old[:,16]>0)
    assert np.array_equal(old[:nf],new[:nf])
    ref[:nf]=u[:nf]
    lookup={a[:12].tobytes():i for i,a in enumerate(new) if a[16]<0}
    for a,v in zip(old[nf:],u[nf:]):
        j=lookup[a[:12].tobytes()]
        assert np.array_equal(a,new[j])
        ref[j]=v
    assert np.count_nonzero(ref)==np.count_nonzero(u)
    ref.tofile(w/'old.iw')

if __name__=='__main__':
    embed(Path(sys.argv[1]))
