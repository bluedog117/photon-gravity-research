"""Rank previously omitted relative third-shell configurations by absolute 16H amplitude."""
from pathlib import Path
import sys
from fractions import Fraction as F
from math import sqrt
import hashlib
from certify import read, write
import numpy as np

def summarize(result,check,meta,pad,mag):
    allowed,blocked,ma,mb,floor=meta
    assert len(pad)==len(mag) and len(pad)<=1_000_000 and len(np.unique(pad))==len(pad)
    assert pad.min()>=12861*64 and pad.max()<5435873*64
    assert np.all(mag[1:]<=mag[:-1]) and mag[-1]>floor
    assert np.all(np.diff(pad.astype(np.int64))[mag[:-1]==mag[1:]]<0)
    n=int(result['moments']['norm'])
    _,_,_,miss,c=map(int,check['raw_through_third_moments'])
    assert ma+mb==miss-c and ma>=0 and mb>=0
    def part(m):return dict(second256=str(m),eta=sqrt(F(m,256*n)),fraction_of_omitted_third=float(F(m,ma+mb)))
    data=dict(meta=list(map(str,meta)),eligible_count=allowed,excluded_count=blocked,
              eligible=part(ma),excluded_after_interference=part(mb),next_magnitude=floor,
              sha256_pads=hashlib.sha256(pad).hexdigest(),sha256_magnitudes=hashlib.sha256(mag).hexdigest())
    ranked=[]
    for budget in (1000,10000,100000,500000,1000000):
        k=min(budget,len(mag))
        while 0<k<len(mag) and mag[k-1]==mag[k]:k-=1
        t=sum(x*x for x in mag[:k].tolist())
        assert 0<=t<=ma
        ranked.append(dict(budget=budget,retained=k,minimum_magnitude=int(mag[k-1]) if k else None,
                           **part(t),fraction_of_eligible=float(F(t,ma))))
    return dict(**data,ranked=ranked)

def run(w):
    with (w/'joint/ranking.txt').open() as f:
        meta=list(map(int,f.readline().split()))
        ids,values=np.loadtxt(f,dtype='<i8',unpack=True)
    pad=np.ascontiguousarray(ids,dtype='<i4')
    mag=np.ascontiguousarray(values,dtype='<i8')
    data=summarize(read(w/'joint/joint.json'),read(w/'checks.json'),meta,pad,mag)
    write(w/'ranking.json',data)
    np.savez_compressed(w/'ranking.npz',pad=pad,mag=mag)
    return data

if __name__=='__main__':
    print(run(Path(sys.argv[1])))
