"""Assemble the physical, exact residual from the coherent fifth moment and inner action."""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import sys
from math import sqrt
import json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'guwen66'))
from record import OLD,N0,A0,B0,F0,M,digest

def read(file):
    return json.loads(file.read_text())

def write(file,x):
    file.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def ints(file):
    return list(map(int,file.read_text().split()))

LAST=read(HERE.parent/'guwen66/records/joint.json')

def assemble(delta):
    d={k:int(v) for k,v in delta.items()}
    n3=N0+2*d['overlap']+d['norm_low']
    n4=d['norm']-d['norm_low']
    s=7054
    a3=A0-s*N0+d['mixed_first']+d['mixed_first_low']+d['own_first_low']
    a4=d['mixed_first']-d['mixed_first_low']+d['own_first']-d['own_first_low']
    b3=B0-2*s*A0+s*s*N0+2*d['mixed_low_second']+d['own_low_second']
    b4=F0+2*d['mixed_fourth_second']+d['own_fourth_second']
    b5=d['own_fifth_second']
    n=n3+n4
    a=a3+a4+s*n
    b=b3+b4+b5+2*s*(a3+a4)+s*s*n
    e=F(a,16*n)
    var=F(n*b-a*a,256*n*n)
    x=16*e-s
    norms=[b3-2*x*a3+x*x*n3,b4-2*x*a4+x*x*n4,F(b5)]
    assert min(norms)>=0 and sum(norms)==256*n*var
    components={k:sqrt(val/(256*n)) for k,val in zip(['through_third','fourth','fifth'],norms)}
    frac={k:float(val/(256*n*var)) for k,val in zip(components,norms)}
    ground=F(read(HERE.parent/'guwen65/records/final.json')['states']['ground']['energy_exact'])
    return dict(energy=float(e),energy_exact=str(e),full_residual=sqrt(var),full_residual_squared_exact=str(var),
        moments=dict(norm=str(n),first16=str(a),second256=str(b)),components=components,squared_fractions=frac,
        energy_above_reference=float(e-ground),decrease_vs_round66=1-sqrt(var/F(LAST['full_residual_squared_exact'])))

def graph_record(w):
    g=ints(w/'graph.txt');f=ints(w/'fifth.txt');ids=ints(w/'ids.txt')
    assert ids[:2]==[f[0],f[7]] and g[7]==g[8]==0
    return dict(reduced_targets=[g[1],g[4],f[1]],raw_targets=[g[2],g[5],f[2]],physical_configurations=g[9],
                weighted_hermitian_entries=ints(w/'joint.moments')[0],fifth_edges=f[0],fifth_high_bit_edges=f[7],
                packed_entries=f[3],near_row_checks=g[13],fifth_row_checks=f[4],fingerprint_checks=ids[2],
                high_bit_checks=ids[3],nonfree_fifth=f[5],fingerprint_splits_fifth=f[6])

def report(w,name):
    b=np.memmap(w/'basis.bin',mode='r',dtype='<i8').reshape(-1,19)
    v=np.fromfile(w/(name+'.iw'),'<i8')
    assert len(v)==len(b)
    ne,n,a,t,c3,c4,z3,z4,diag=ints(w/(name+'.moments'))
    own3,=ints(w/(name+'.low'))
    z5,same=ints(w/(name+'.far'))
    assert diag==same
    m=b[:,12]
    low=(b[:,16]<0)
    r=b[low]
    u=v[low]
    def dot(x):return sum(int(i)*int(j)*int(k) for i,j,k in zip(u,r[:,12],x))
    delta=dict(zip(['norm','mixed_first','own_first','mixed_low_second','mixed_fourth_second',
               'own_low_second','own_fourth_second','own_fifth_second'],map(str,(n,a,t,c3,c4,z3,z4,z5))))
    delta.update(shift=7054,overlap=str(dot(r[:,17])),norm_low=str(dot(u)),mixed_first_low=str(dot(r[:,14])),
                own_first_low=str(own3))
    obj=assemble(delta)
    obj.update(stage=name,delta=delta,diagonal_only_fifth_moment=str(diag),
               integer_sha256=digest(w/(name+'.iw')),changed_coefficients=int(np.count_nonzero(v)),
               largest_amplitude=int(np.max(abs(v))),largest_fourth=int(np.max(abs(v[~low]))))
    assert obj['largest_fourth']<2**32 and obj['largest_amplitude']<2**42
    if name=='old':
        assert delta==LAST['delta'] and obj['moments']==LAST['moments']
    if name=='joint':
        count4=int((~low).sum())
        assert np.all(~low[:count4])
        mass=sum(int(i)*int(j)**2 for i,j in zip(m[:count4],b[:count4,14]))
        g=graph_record(w)
        assert g['physical_configurations']==int(m.sum()) and g['weighted_hermitian_entries']==ne
        obj.update(basis_sha256=digest(w/'basis.bin'),graph=g,core=int((b[:,16]==-2).sum()),
             third=int((b[:,16]==-3).sum()),count_fourth=count4,dimension=len(b),
             extra_raw_per_center=int(m[:count4].sum()),fourth_mass_vs_round65=float(F(mass,F0)),
             projected_momenta_in_pi=[[1,1,1],[1,1,0.5]])
        last=read(w/'iterations.json')[-1]
        obj.update(absolute_eta_error=abs(obj['full_residual']-last['eta']),absolute_energy_error=abs(obj['energy']-last['energy']))
        assert obj['absolute_eta_error']<1e-10 and obj['absolute_energy_error']<1e-10
    print(name,obj['energy'],obj['full_residual'],obj['components'],flush=True)
    write(w/(name+'.json'),obj)
    return obj

if __name__=='__main__':
    for tag in ('old','initial','step1','joint'):report(Path(sys.argv[1]),tag)
