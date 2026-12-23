"""Integer moments around the fixed round-68 wavefunction."""
from setup69 import *
from fractions import Fraction as F
from math import sqrt
PREV=P/'guwen68/records'
OLD=read(PREV/'joint.json')
C0=read(PREV/'checks.json')
s=7054
N,A,B=[int(OLD['moments'][key]) for key in ('norm','first16','second256')]
n0,a0,b0,miss,inter=map(int,C0['raw_through_third_moments'])
b0+=miss-inter
z5=int(OLD['delta']['own_fifth_second'])
keys='norm overlap mixed_first own_first coupling_fixed_fourth mixed_second_low mixed_second_fourth own_second_low own_second_fourth contact'.split()
def assemble(d):
    norm,overlap,mixed,own,tf,c3,c4,z3,z4,contact=[int(d[k]) for k in keys]
    n=N+2*overlap+norm
    a=A-s*N+2*mixed+own
    low1=a0-s*n0+2*mixed+own-tf
    high1=A-a0-s*(N-n0)+tf
    assert low1+high1==a
    low2=b0-2*s*a0+s*s*n0+2*c3+z3
    high2=B-b0-z5-2*s*(A-a0)+s*s*(N-n0)+2*c4+z4+contact
    z=low2+high2+z5
    var=F(n*z-a*a,256*n*n)
    e=F(a+s*n,16*n);u=16*e-s
    n3=n-(N-n0)
    parts={'through_third':low2-2*u*low1+u*u*n3,'fourth':high2-2*u*high1+u*u*(n-n3),'fifth':F(z5)}
    assert sum(parts.values())==256*n*var and min(parts.values())>=0
    moments=dict(norm=str(n),first16=str(a+s*n),second256=str(z+2*s*a+s*s*n))
    assert F(int(moments['second256']),256*n)-e**2==var
    return dict(energy=float(e),energy_exact=str(e),full_residual=sqrt(var),full_residual_squared_exact=str(var),moments=moments,
        delta=d,components={k:sqrt(v/(256*n)) for k,v in parts.items()},
        fractions={k:float(v/(256*n*var)) for k,v in parts.items()},
        reduction_vs_round68=1-sqrt(var/F(OLD['full_residual_squared_exact'])),
        low_moments=list(map(str,(n3,low1+s*n3,low2+2*s*low1+s*s*n3))),
        contact_eta2_signed=float(F(contact,256*n)),fifth256=str(z5))
def report(w,name):
    j=w/'joint'
    terms=(j/(name+'.moments')).read_text().split()
    d=dict(zip(keys,terms[:10],strict=True))
    obj=assemble(d)
    v=np.fromfile(j/(name+'.iw'),'<i8')
    obj.update(increment_sha256=sha(j/(name+'.iw')),active=int(np.count_nonzero(v)),peak=int(np.max(abs(v))),
               hermitian_entries=list(map(int,terms[10:])))
    write(w/(name+'.json'),obj)
    print(name,obj['energy'],obj['full_residual'],obj['components'],'contact',obj['contact_eta2_signed'],flush=True)
    return obj
if __name__=='__main__':
    for tag in sys.argv[2:]:report(Path(sys.argv[1]),tag)
