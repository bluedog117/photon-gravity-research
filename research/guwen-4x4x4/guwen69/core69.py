"""Independent integer residual profile on the first three shells (0,1,2)."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import json
import math
from pathlib import Path
from fractions import Fraction as F
import numpy as np

def grid_sum():
    a=np.arange(64,dtype=np.int32)
    return sum(((((a[:,None]>>k)+(a[None,:]>>k))&3)<<k) for k in (0,2,4))

def chunks(n,m=800000):
    for k in range(0,n,m):yield slice(k,min(k+m,n))

def profile(root,stage,j,tag='joint'):
    core=root/'s4'
    shells=json.loads((core/'shells.json').read_text())
    record=j/(tag+'.json')
    if not record.is_file():record=j.parent/(tag+'.json')
    obj=json.loads(record.read_text())
    w=np.fromfile(j/'updated.iw','<i8')
    label=np.fromfile(core/'cross.labels','<i4')
    count=np.fromfile(stage/'cross.counts','<i4')
    mult=np.bincount(label)
    nc=len(mult)
    assert nc==61932 and len(w)==nc+len(count) and mult.min()>=1 and mult.max()<=16
    diag=np.fromfile(core/'diag.bin','<i4').reshape(-1,3)[:,2]
    first=np.unique(label,return_index=True)[1]
    assert np.array_equal(diag[first][label],diag)
    depth=np.zeros(len(label),dtype=np.int32)
    depth[1:shells['A1']]=1
    depth[shells['A1']:]=2
    assert np.array_equal(depth[first][label],depth)
    levels=depth[first]
    pointer=np.fromfile(core/'ptr.bin','<i4')
    edge=np.memmap(core/'parents.bin','<i4','r').reshape(-1,2)
    image=np.fromfile(core/'images.bin','<i4')
    tsum=grid_sum()
    joint=np.fromfile(j/(tag+'.iw'),'<i8')
    basis=np.memmap(j/'basis.bin','<i8','r').reshape(-1,19)
    assert len(joint)==len(basis)
    amap=np.fromfile(j/'add3map.bin','<i4')
    pad=np.fromfile(j/'pads.bin','<i4')
    nadd=int(amap.max())+1
    added=np.memmap(j/'add3.bin','<i8','r').reshape(-1,19)
    assert len(added)==nadd and nadd<=len(basis)
    assert amap.min()==0 and len(pad)==len(amap)
    assert np.array_equal(np.bincount(amap),added[:,12])
    assert np.array_equal(added[:,:13],basis[-nadd:,:13])
    # The combined tail includes ordinary and contacting classes. Round 69
    # stores the previous amplitudes in parent, and only increments in .iw.
    extra=basis[-nadd:,17]+joint[-nadd:]
    # 1,280 physical incoming edges per raw row. The one largest value
    # (seed) can occur at most once in each row. Diagonal handled separately.
    second_max=max(abs(w[1:]).max(),abs(extra).max())
    assert 16*24*(int(abs(w[0]))+1279*int(second_max)) < 2**63
    current=np.zeros((5,nc),dtype='<i8')
    t=np.memmap(core/'T.bin','<i4','r').reshape(-1,3)
    np.add.at(current,(depth[t[:,1]],label[t[:,0]]),t[:,2]*w[label[t[:,1]]])
    # For the existing third shell the original compressed graph stores
    # outgoing coefficients from core rows to the outer class representatives.
    # Hermiticity gives the reverse coefficient with the multiplicity factor.
    coo=np.memmap(stage/'cross.coo','<i4','r').reshape(-1,3)
    for s in chunks(len(coo)):
        i,z,v=coo[s].T
        ok=z<nc
        np.add.at(current[3],z[ok],w[nc+i[ok]]*v[ok]*count[i[ok]])
    # Every additional physical third-shell pad contributes via the old
    # one-hop parent table, translated back to its own position.
    num_edges=0
    for s in chunks(len(pad),200000):
        y=pad[s]
        start=pointer[y//64]
        n=pointer[y//64+1]-start
        for k in range(int(n.max())):
            ok=n>k
            e,c=edge[start[ok]+k].T
            r=image[e//64*64+tsum[y[ok]%64,e%64]]
            np.add.at(current[4],label[r],extra[amap[s][ok]]*c)
            num_edges+=len(r)
    assert not np.any(current%mult)
    current//=mult
    h=current.sum(axis=0)+diag[first]*w[:nc]
    # Global checks and integer residual numerators use unbounded integers.
    observed=[0,0,0]
    norm,a,b=(int(obj['moments'][key]) for key in ('norm','first16','second256'))
    total=norm*b-a*a
    assert F(total,256*norm**2)==F(obj['full_residual_squared_exact'])
    mass=[]
    for m,v,z in zip(mult.tolist(),w[:nc].tolist(),h.tolist()):
        observed[0]+=m*v*v
        observed[1]+=m*v*z
        observed[2]+=m*z*z
        mass.append(m*(norm*z-a*v)**2)
    assert observed==list(map(int,(j/'core.txt').read_text().split()))
    assert sum(mass)==norm**2*observed[2]-2*norm*a*observed[1]+a*a*observed[0]
    # Recover labels of varied rows from exact twelve-word state keys.
    raw=np.memmap(core/'raw.bin','<i8','r').reshape(-1,12)
    row_ids=np.flatnonzero(basis[:,16]==-2)
    indexed={basis[i,:12].tobytes():i for i in row_ids}
    active={}
    for k,row in enumerate(raw):
        i=indexed.get(row.tobytes())
        if i is not None:
            idx=int(label[k])
            assert idx not in active and w[idx]==basis[i,17]+joint[i]
            active[idx]=int(i)
    assert len(active)==len(row_ids)
    energy=F(a,16*norm)
    def part(v):
        return dict(eta=math.sqrt(F(v,256*norm**3)),
                    fraction_full=float(F(v,norm*total)),fraction_core=float(F(v,sum_all)))
    sum_all=sum(mass)
    def one(i):
        m,am,hh,d=map(int,(mult[i],w[i],h[i],diag[first[i]]))
        residual=F(hh*norm-a*am,16*norm)
        return dict(label=i,level=int(levels[i]),multiplicity=m,
                    diagonal=d/16,detuning=float(d/16-float(energy)),amplitude_integer=am,
                    amplitude=am/math.sqrt(norm),residual_per_configuration=float(residual)/math.sqrt(norm),
                    H16_integer=hh,incoming16=current[:,i].tolist(),**part(mass[i]))
    order=sorted(range(nc),key=mass.__getitem__,reverse=True)
    grp={}
    for name,test in [('active',lambda i:i in active),('fixed',lambda i:i not in active),
                      ('seed',lambda i:levels[i]==0),('one_step',lambda i:levels[i]==1),
                      ('two_step',lambda i:levels[i]==2)]:
        ids=[i for i in order if test(i)]
        grp[name]=dict(count=len(ids),**part(sum(mass[i] for i in ids)),
                       top=[one(i) for i in ids[:max(32,len(active))]])
    bydiag={}
    for i in range(nc):
        d=int(diag[first[i]])
        bydiag[d]=bydiag.get(d,0)+mass[i]
    line=[dict(diagonal=d/16,detuning=float(d/16-float(energy)),**part(bydiag[d]))
          for d in sorted(bydiag,key=bydiag.get,reverse=True)[:20]]
    return dict(energy=float(energy),core=part(sum_all),core_moments=list(map(str,observed)),
                added_classes=nadd,added_to_core_physical_edges=num_edges,
                incoming16_order=['seed','one_step','two_step','old_third','added_third'],
                groups=grp,by_diagonal=line)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['root62','stage65','joint','out']:p.add_argument(key,type=Path)
    p.add_argument('--tag',default='joint',help='increment vector and JSON stem')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions')
    data=profile(a.root62,a.stage65,a.joint,a.tag)
    a.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print('core N,A,B checked',data['core_moments'])
    for key,g in data['groups'].items():
        print(key,g['count'],g['fraction_full'],g['eta'],[(r['label'],r['level'],r['diagonal'],r['eta']) for r in g['top'][:4]])
if __name__=='__main__':main()
