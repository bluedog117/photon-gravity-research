"""Recover exact full-space residuals from original and increment integer moments."""
import hashlib
import json
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=json.loads((HERE.parent/'guwen65/records/final.json').read_text())['states']['cross']
M={key:int(v) for key,v in OLD['moments'].items()}
N0,A0=M['norm'],M['first16']
B0=M['included_second256']+M['missed_third256']-M['signed_center_subtraction256']
F0=M['fourth256']


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def record(work,name):
    b=np.fromfile(work/'basis.bin','<i8').reshape(-1,19)
    u=np.fromfile(work/(name+'.iw'),'<i8')
    assert len(b)==len(u)
    m,d,h,q,score,w,b3=b[:,12:].T
    shift=7054 if min(score)<0 else 0
    if not shift:
        w=np.zeros_like(w)
    values=list(map(int,(work/(name+'.moments')).read_text().split()))
    ne,n,a,selfa,c3,c4,z3,z4,z5=values
    v=[int(i)*int(j) for i,j in zip(m,u)]
    def dot(x):
        return sum(j*int(k) for j,k in zip(v,x))
    ov=dot(w)
    assert (dot(u),dot(h),dot(q),dot(b3))==(n,a,c3+c4,c3)
    norm=N0+2*ov+n
    # In the shifted convention, <delta|L|old> includes -shift*overlap.
    first=A0-shift*N0+2*a+selfa
    e=F(first,norm)
    n3=dot(np.where(score<0,u,0))
    n4=n-n3
    # Use <P_low delta, L delta> explicitly for mixed second-to-fourth directions.
    if shift:
        self3=int((work/(name+'.low')).read_text())
        a3=dot(np.where(score<0,h,0))
    else:
        self3=a3=0
    a4=a-a3
    # <old, L delta> lies entirely in shells 0..3. The rest is <delta,L old>.
    lo2=B0-2*shift*A0+shift**2*N0+2*c3+z3
    hi2=F0+2*c4+z4
    lo1=A0-shift*N0+a+a3+self3
    hi1=a4+selfa-self3
    assert lo1+hi1==first
    terms=[lo2-2*e*lo1+e*e*(N0+2*ov+n3),hi2-2*e*hi1+e*e*n4,F(z5)]
    energy=(e+shift)/16
    second=lo2+hi2+z5+2*shift*first+shift*shift*norm
    variance=F(second,256*norm)-energy*energy
    assert sum(terms)==variance*256*norm and min(terms)>=0
    components={s:sqrt(t/(256*norm)) for s,t in zip(('through_third','fourth','fifth'),terms)}
    graph=list(map(int,(work/'graph.txt').read_text().split()))
    assert graph[9]==sum(m)
    obj0=F(OLD['full_residual_squared_exact'])
    obj1=(variance+(energy-F(OLD['energy_exact']))**2)*norm/N0
    log=[line.split() for line in (work/(name+'.log')).read_text().splitlines()]
    diff=abs(float((obj0-obj1)*256*N0)/float(log[-1][2])-1)
    assert diff<1e-8
    delta=dict(zip(['norm','mixed_first','own_first','mixed_low_second','mixed_fourth_second','own_low_second','own_fourth_second','own_fifth_second'],map(str,values[1:])))
    delta.update(shift=shift,overlap=str(ov),norm_low=str(n3),mixed_first_low=str(a3),own_first_low=str(self3))
    item=dict(stage=name,energy=float(energy),energy_exact=str(energy),full_residual=sqrt(variance),
        full_residual_squared_exact=str(variance),decrease_vs_round65=1-sqrt(variance/obj0),
        components=components,energy_above_round65_reference=float(energy-F(json.loads((HERE.parent/'guwen65/records/final.json').read_text())['states']['ground']['energy_exact'])),
        moments=dict(norm=str(norm),first16=str(first+shift*norm),second256=str(second)),delta=delta,
        count_classes=len(u),count_core=int(sum(score==-2)),count_third=int(sum(score==-3)),count_fourth=int(sum(score>0)),
        count_new_configs_per_center=int(m[score>0].sum()),count_varied_per_center=int(m.sum()),
        nonzero_increment=int(np.count_nonzero(u)),max_integer_increment=int(np.max(abs(u))),
        fourth_mass_selected=float(F(sum(int(t)*int(k)**2 for t,k in zip(m[score>0],h[score>0])),F0)),
        graph=dict(reduced_targets=graph[1:9:3],raw_targets=graph[2:9:3],direct_checks=graph[13],
            weighted_hermitian_entries=ne,nonfree_targets=graph[11],hash_split_count=graph[12]),
        coefficient_hash=digest(work/(name+'.iw')),basis_hash=digest(work/'basis.bin'),
        solver=dict(iterations=len(log),final_preconditioned_relative_error=float(log[-1][1]),
                    relative_integer_vs_float_gain_discrepancy=diff))
    (work/(name+'.json')).write_text(json.dumps(item,indent=2)+'\n')
    print(name,'energy',float(energy),'eta',sqrt(variance),'parts',components,'gain disagreement',diff)
    return item


if __name__=='__main__':
    record(Path(sys.argv[1]),sys.argv[2])
