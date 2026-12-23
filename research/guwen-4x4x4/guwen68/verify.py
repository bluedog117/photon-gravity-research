"""Portable integer checks using the saved orbit data. Does not enumerate H again."""
import sys,hashlib
from fractions import Fraction as F
from math import sqrt
from basis68 import HERE,PREV,read,digest,np
from components import summary
from next68 import summary68
sys.path.insert(0,str(HERE.parent/'guwen66'))
from record import N0,A0,B0,F0,M
R=HERE/'records'

def obj(name):return read(R/(name+'.json'))
def sha(v):return hashlib.sha256(np.ascontiguousarray(v)).hexdigest()

def basis():
    data=obj('selection')
    with np.load(PREV/'basis.npz',allow_pickle=False) as z:b=z['columns'].T
    assert sha(b)==read(PREV/'joint.json')['basis_sha256']
    with np.load(PREV/'increments.npz',allow_pickle=False) as z:old=z['joint']
    with np.load(R/'added.npz',allow_pickle=False) as z:
        four=z['fourth'].T;three=z['third'].T;row=z['map']
    assert sha(four)==data['added4_sha256'] and sha(three)==data['add3_sha256'] and sha(row)==data['add3map_sha256']
    assert len(four)==data['selected']==1900000 and len(three)==data['extra_third']
    assert four[:,12].sum()==data['extra_fourth_physical'] and np.all(four[:,16]>0)
    assert np.all(three[:,16]==-3) and np.all(three[:,17]==0)
    assert np.array_equal(three[:,12],np.bincount(row)) and three[:,12].sum()==data['extra_third_physical']
    total=0;last=None
    for m,v in zip(four[:,12].tolist(),four[:,16].tolist()):
        value=m*v*v
        assert last is None or last>=value
        total+=value;last=value
    assert str(total)==data['selected_weight']
    with np.load(PREV/'ranking.npz',allow_pickle=False) as z:
        pad=z['pad'];mag=z['mag']
    lo=np.full(len(three),2**55,dtype='<i8');hi=np.zeros_like(lo)
    np.minimum.at(lo,row,mag);np.maximum.at(hi,row,mag)
    assert np.array_equal(lo,hi)
    lines=(R/'add3check.txt').read_text().splitlines()
    assert list(map(int,lines[0].split()))==[len(pad),len(three),len(lines)-1]
    first=np.full(len(three),len(row));np.minimum.at(first,row,np.arange(len(row)))
    for line in lines[1:]:
        i,p,m,d,h,q,l=map(int,line.split())
        assert pad[first[i]]==p and three[i,12:].tolist()==[m,d,h,q,-3,0,l]
    k=2216496
    b=np.vstack([b[:k],four,b[k:],three])
    v=np.concatenate([old[:k],np.zeros(len(four),'<i8'),old[k:],np.zeros(len(three),'<i8')])
    assert len(v)==data['dimension']==len(b)
    assert sha(b)==data['basis_sha256'] and sha(v)==data['old_sha256']
    return b,v

def check(tag,v,b):
    x=obj(tag);d={k:int(t) for k,t in x['delta'].items()}
    assert len(v)==len(b) and sha(v)==x['integer_sha256']
    nf=4116496
    assert abs(v[:nf]).max()==x['largest_fourth']<2**32 and abs(v).max()==x['largest_amplitude']<2**42
    assert np.count_nonzero(v)==x['changed_coefficients']
    if tag in ('base','third','old'):assert not v[2216496:nf].any()
    if tag in ('base','initial','old'):assert not v[4128186:].any()
    # Products and sums in Python integers, after the exact small-multiplicity scaling.
    weights=v*b[:,12]
    def dot(t,k=0):
        return sum(sum(a*y for a,y in zip(weights[i:i+200000].tolist(),t[i:i+200000].tolist(),strict=True)) for i in range(k,len(v),200000))
    assert dot(v)==d['norm'] and dot(v,nf)==d['norm_low']
    assert dot(b[:,17],nf)==d['overlap'] and dot(b[:,14],nf)==d['mixed_first_low']
    assert dot(b[:,14])==d['mixed_first'] and dot(b[:,18])==d['mixed_low_second']
    second=dot(b[:,15])
    assert second==d['mixed_low_second']+d['mixed_fourth_second']
    s=7054
    n=N0+2*d['overlap']+d['norm']
    a=A0-s*N0+2*d['mixed_first']+d['own_first']
    z=B0+F0-2*s*A0+s*s*N0+2*second+sum(d['own_'+k+'_second'] for k in ('low','fourth','fifth'))
    var=F(n*z-a*a,256*n*n);e=F(a,16*n)+F(s,16)
    assert x['moments']==dict(norm=str(n),first16=str(a+s*n),second256=str(z+2*s*a+s*s*n))
    assert var==F(x['full_residual_squared_exact']) and e==F(x['energy_exact'])
    assert sqrt(var)==x['full_residual'] and float(e)==x['energy']
    n3=N0+2*d['overlap']+d['norm_low']
    a3=A0-s*N0+d['mixed_first']+d['mixed_first_low']+d['own_first_low']
    b3=B0-2*s*A0+s*s*N0+2*d['mixed_low_second']+d['own_low_second']
    mu=F(a,n)
    sizes=[b3-2*mu*a3+mu**2*n3, z-b3-d['own_fifth_second']-2*mu*(a-a3)+mu**2*(n-n3),F(d['own_fifth_second'])]
    assert min(sizes)>0 and sum(sizes)==var*256*n
    assert all(sqrt(t/(256*n))==x['components'][k] for k,t in zip(('through_third','fourth','fifth'),sizes))
    if tag=='old':assert x['delta']==read(PREV/'joint.json')['delta']
    if tag=='joint':
        checks=obj('checks')
        nn,aa,bb,miss,c=map(int,checks['raw_through_third_moments'])
        assert c==M['signed_center_subtraction256']
        assert [nn,aa,bb+miss-c]==[n3,a3+s*n3,b3+2*s*a3+s*s*n3]
        probe=checks['two_step_probe'];p=F(probe['overlap_squared_exact'])
        left,right=map(lambda a:F(str(a)),probe['eigenvalue_interval_outward'])
        assert left<e<right and p*min(e-left,right-e)**2>=var
        lower=max(0,sqrt(p*(1-var/4))-sqrt((1-p)*var/4))**2
        assert -1.e-14<=lower-probe['window_weight_lower']<1.1e-8
        assert digest(R/'pull.txt')==checks['direct_samples_sha256']
        for i,line in zip(checks['direct_two_step_samples'],(R/'pull.txt').read_text().splitlines(),strict=True):
            diag,h,q=map(int,line.split());row=b[i].tolist()
            assert [diag-s,h-s*row[17],q-2*s*h+s*s*row[17]]==row[13:16]
    print('%-9s E=%.12f eta=%.12f'%(tag,e,sqrt(var)),flush=True)
    return var

def main():
    if not __debug__ or sys.byteorder!='little':raise RuntimeError('enable assertions on a little-endian machine')
    for idx in (62,64,65,66,67,68):
        folder=HERE.parent/('guwen'+str(idx))
        for line in (folder/'SHA256SUMS.txt').read_text().splitlines():
            code,name=line.split('  ',1)
            assert digest(folder/name)==code,name
    b,old=basis()
    j=obj('joint');g=j['graph']
    assert np.all(np.isin(b[:,12],[1,2,4,8,16]))
    assert b[:,12].sum()==g['physical_configurations']
    assert j['basis_sha256']==obj('selection')['basis_sha256']
    assert g['ids_above_uint32']>0 and g['fifth_edges']>2**32 and g['high_bit_checks']>0
    assert np.count_nonzero(b[:,16]>0)==j['count_fourth']
    assert np.count_nonzero(b[:,16]==-3)==j['third']
    oldvar=check('old',old,b)
    with np.load(R/'increments.npz',allow_pickle=False) as z:
        a,t,f,h,v=[check(tag,z[tag],b) for tag in ('base','third','initial','step1','joint')]
    ctrl=obj('controls')
    assert float(a-t)==ctrl['third_only_variance_reduction'] and float(a-f)==ctrl['fourth_only_variance_reduction']
    assert float(a-h)==ctrl['both_variance_reduction'] and float(f+t-a-h)==ctrl['extra_reduction_beyond_sum']
    assert v<min(h,f,t,oldvar)
    x=obj('components')
    assert summary(j,obj('checks'),x['oldrows'],x['rows'])==x
    rank=obj('ranking')
    with np.load(R/'ranking.npz',allow_pickle=False) as z:
        assert summary68(j,obj('checks'),list(map(int,rank['meta'])),z['pad'],z['mag'])==rank
    history=obj('iterations')
    assert max(row['hermitian_error'] for row in history)<1.e-9
    assert abs(history[-1]['eta']-sqrt(v))<1.e-10
    print('Verified 6 integer states, exact variances, mixed moments, direct samples, component sums and spectral bounds.')
if __name__=='__main__':main()
