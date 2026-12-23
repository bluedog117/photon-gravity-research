"""A diagnostic on eligible third-shell rows outside the new wavefunction."""
from basis68 import *
from fractions import Fraction as F
from math import sqrt

def summary68(info,checks,meta,pads,mags):
    eligible,blocked,a,b,floor=meta
    n=int(info['moments']['norm'])
    prev=read(PREV/'ranking.json')
    assert eligible==prev['eligible_count']-1000000 and blocked==prev['excluded_count']
    miss,inter=map(int,checks['raw_through_third_moments'][-2:])
    assert a+b==miss-inter
    assert 0<len(pads)==len(mags)<=4000000 and len(np.unique(pads))==len(pads)
    with np.load(PREV/'ranking.npz',allow_pickle=False) as z:
        assert not np.intersect1d(z['pad'],pads,assume_unique=True).size
    assert np.all(mags[1:]<=mags[:-1]) and mags[-1]>floor>0
    assert np.all(np.diff(pads)[mags[:-1]==mags[1:]]<0)
    ranked=[]
    for k in (100000,500000,1000000,2000000,4000000):
        j=min(len(mags),k)
        while 0<j<len(mags) and mags[j-1]==mags[j]:j-=1
        m=sum(x*x for x in mags[:j].tolist())
        assert m<=a
        ranked.append(dict(budget=k,kept=j,eta=sqrt(F(m,256*n)),second256=str(m),
                      fraction_omitted=m/(a+b),fraction_full=float(F(m,256*n)/F(info['full_residual_squared_exact']))))
    return dict(meta=list(map(str,meta)),eligible=eligible,blocked=blocked,excluded_fraction=b/(a+b),ranked=ranked,
        pads_sha256=hashlib.sha256(pads).hexdigest(),mags_sha256=hashlib.sha256(mags).hexdigest())

def summarize_run(w):
    j=w/'joint'
    pads=np.fromfile(j/'nextpad.bin','<i4');mag=np.fromfile(j/'nextmag.bin','<i8')
    d=summary68(read(j/'joint.json'),read(w/'checks.json'),list(map(int,(j/'rank.txt').read_text().split())),pads,mag)
    np.savez_compressed(w/'ranking.npz',pad=pads,mag=mag)
    write(w/'ranking.json',d)
    return d
if __name__=='__main__':print(summarize_run(Path(sys.argv[1])))
