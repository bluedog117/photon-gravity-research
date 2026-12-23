"""Portable witness checks. Rebuilding the H action is handled by replay.py."""
import sys
import hashlib
from math import sqrt
from fractions import Fraction as F
import numpy as np
from certify import HERE, LAST, read, digest, N0, A0, B0, F0, M
from breakdown import split
from rank import summarize
R=HERE/'records'

def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()

def load(tag):
    return read(R/(tag+'.json'))

def main():
    if not __debug__ or sys.byteorder!='little':
        raise RuntimeError('Use enabled assertions and little-endian integers')
    for i in (62,64,65,66,67):
        base=HERE.parent/('guwen'+str(i))
        for line in (base/'SHA256SUMS.txt').read_text().splitlines():
            code,path=line.split('  ',1)
            assert digest(base/path)==code,path
    j=load('joint')
    with np.load(R/'basis.npz',allow_pickle=False) as z:
        b=z['columns'].T.copy(order='C')
    assert b.shape==(j['dimension'],19) and sha(b)==j['basis_sha256']
    m,d,h,q,s,w,low=b[:,12:].T
    nf=j['count_fourth']
    assert (s[:nf]>0).all() and (s[nf:]<0).all() and not w[:nf].any()
    assert (s==-2).sum()==j['core'] and (s==-3).sum()==j['third']
    assert m.sum()==j['graph']['physical_configurations'] and (16%m==0).all()
    assert m[:nf].sum()==j['extra_raw_per_center']
    assert float(F(sum(mi*hi**2 for mi,hi in zip(m[:nf].tolist(),h[:nf].tolist())),F0))==j['fourth_mass_vs_round65']
    with np.load(HERE.parent/'guwen66/records/increments.npz',allow_pickle=False) as z:
        prev,inc=z['basis'],z['joint']
    first=(prev[:,16]>0).sum()
    assert np.array_equal(prev[:first],b[:first])
    ix={row[:12].tobytes():a for a,row in enumerate(b[nf:],nf)}
    old=np.zeros(len(b),dtype='<i8')
    old[:first]=inc[:first]
    for row,value in zip(prev[first:],inc[first:]):
        a=ix[row[:12].tobytes()]
        assert np.array_equal(row,b[a])
        old[a]=value
    check=load('checks')
    comparison=load('comparison')
    assert comparison['direct_checks_equal'] and comparison['archived_integer_results_equal']==['old','initial','step1','joint']
    for k,value in j['graph'].items():
        if k not in ('fingerprint_splits_fifth','fingerprint_checks','high_bit_checks'):
            assert value==comparison['rebuilt_graph'][k]
    assert load('old')['delta']==LAST['delta']
    last=float('inf')
    with np.load(R/'increments.npz',allow_pickle=False) as z:
        for tag in ('old','initial','step1','joint'):
            obj=load(tag)
            v=old if tag=='old' else z[tag]
            assert sha(v)==obj['integer_sha256'] and len(v)==len(b)
            assert np.count_nonzero(v)==obj['changed_coefficients']
            assert abs(v).max()==obj['largest_amplitude']<2**42
            assert abs(v[:nf]).max()==obj['largest_fourth']<2**32
            delta={k:int(x) for k,x in obj['delta'].items()}
            weight=(v*m).tolist()
            def dot(t,i=0):
                return sum(x*y for x,y in zip(weight[i:],t[i:].tolist(),strict=True))
            assert dot(v)==delta['norm'] and dot(w,nf)==delta['overlap']
            assert dot(v,nf)==delta['norm_low'] and dot(h,nf)==delta['mixed_first_low']
            assert dot(h)==delta['mixed_first'] and dot(low)==delta['mixed_low_second']
            assert dot(q)==delta['mixed_low_second']+delta['mixed_fourth_second']
            n=N0+2*delta['overlap']+delta['norm']
            shift=delta['shift']
            a=A0-shift*N0+2*delta['mixed_first']+delta['own_first']
            zz=B0+F0-2*shift*A0+shift**2*N0+2*dot(q)+sum(delta['own_'+name+'_second'] for name in ('low','fourth','fifth'))
            var=F(n*zz-a*a,256*n*n)
            e=F(a+n*shift,16*n)
            assert obj['moments']==dict(norm=str(n),first16=str(a+n*shift),second256=str(zz+2*shift*a+n*shift**2))
            assert var==F(obj['full_residual_squared_exact']) and e==F(obj['energy_exact'])
            assert sqrt(var)==obj['full_residual']<last and float(e)==obj['energy']
            last=sqrt(var)
            assert abs(sum(x*x for x in obj['components'].values())-float(var))<1e-16
            if tag!='old':
                second=comparison['independent_solves'][tag]
                alt=v.copy()
                for i,difference in second['nonzero_differences']:
                    alt[i]+=difference
                assert np.count_nonzero(alt-v)==second['different_coefficients']
                assert np.max(abs(alt-v))==second['maximum_difference']
                altobj=second['independent']
                assert sha(alt)==altobj['integer_sha256']
                nn,aa,bb=[int(altobj['moments'][k]) for k in ('norm','first16','second256')]
                var2=F(nn*bb-aa*aa,256*nn*nn)
                assert F(altobj['energy_exact'])==F(aa,16*nn)
                assert var2==F(altobj['full_residual_squared_exact'])
                assert abs(sqrt(var2)-last)==second['eta_absolute_difference']<1e-10
                assert abs(float(F(aa,16*nn))-float(e))==second['energy_absolute_difference']<1e-10
            print(tag,'E=%.12f eta=%.12f'%(e,last),flush=True)
    assert digest(R/'pull.txt')==check['direct_samples_sha256']
    for i,line in zip(check['direct_two_step_samples'],(R/'pull.txt').read_text().splitlines(),strict=True):
        dd,hh,bb=map(int,line.split())
        row=b[i].tolist()
        assert (dd-7054,hh-7054*row[17],bb-14108*hh+7054**2*row[17])==tuple(row[13:16])
    assert int(check['raw_through_third_moments'][4])==M['signed_center_subtraction256']
    by_shell=load('breakdown')
    assert split(j,check,[list(map(int,r)) for r in by_shell['raw_rows']])==by_shell
    ranking=load('ranking')
    with np.load(R/'ranking.npz',allow_pickle=False) as z:
        assert summarize(j,check,list(map(int,ranking['meta'])),z['pad'],z['mag'])==ranking
    src=check['two_step_probe']
    p=F(src['overlap_squared_exact'])
    left,right=map(lambda x:F(str(x)),src['eigenvalue_interval_outward'])
    assert left<e<right and p*min(e-left,right-e)**2>=var
    lower=max(0,sqrt(p*(1-var/4))-sqrt((1-p)*var/4))**2
    assert -1.e-14<=lower-src['window_weight_lower']<1.1e-8
    hist=load('iterations')
    assert max(r['hermitian_error'] for r in hist)<1e-9
    assert abs(hist[-1]['eta']-last)<1e-10
    print('Manifest, basis, integer increments, mixed actions, variance, row samples, component totals and spectral bounds passed.')

if __name__=='__main__':
    main()
