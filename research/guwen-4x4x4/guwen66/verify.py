"""Verify the packaged basis, coefficient sets and full residuals without rebuilding the graph."""
from pathlib import Path
from math import sqrt,isclose
import json
import sys
import numpy as np
from record import F, A0, B0, F0, N0, M, digest, HERE, OLD

R=HERE/'records'

def read(name):
    return json.loads((R/(name+'.json')).read_text())


def main():
    if not __debug__ or sys.byteorder!='little':
        raise RuntimeError('Use enabled assertions and little-endian integers')
    for directory in ['guwen62','guwen64','guwen65','guwen66']:
        folder=HERE.parent/directory
        for line in (folder/'SHA256SUMS.txt').read_text().splitlines():
            sha,path=line.split('  ',1)
            assert digest(folder/path)==sha,path
    import hashlib
    def sha(x):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    checks=read('checks')
    with np.load(R/'increments.npz',allow_pickle=False) as z:
        joint=z['basis']
        fourth=joint[joint[:,16]>0]
        fourth[:,13]+=7054
        fourth[:,15]+=14108*fourth[:,14]
        fourth[:,18]+=7054*fourth[:,14]
        fourth[:,17]=z['source_ids']
        for stage in ('trial','full','joint','repeat'):
            r=read(stage)
            v=z[stage]
            b=joint if stage in ('joint','repeat') else fourth[:len(v)]
            assert sha(v)==r['coefficient_hash'] and sha(b)==r['basis_hash']
            assert len(v)==len(b)==r['count_classes']
            m,d,h,q,score,w,b3=b[:,12:].T
            delta={k:int(a) for k,a in r['delta'].items()}
            s=delta['shift']
            if not s:w=np.zeros_like(w)
            weight=[int(i)*int(j) for i,j in zip(v,m)]
            def dot(ary):
                return sum(k*int(t) for k,t in zip(weight,ary))
            assert dot(v)==delta['norm'] and dot(w)==delta['overlap']
            assert dot(h)==delta['mixed_first'] and dot(b3)==delta['mixed_low_second']
            assert dot(q)==delta['mixed_low_second']+delta['mixed_fourth_second']
            assert dot(np.where(score<0,v,0))==delta['norm_low']
            assert dot(np.where(score<0,h,0))==delta['mixed_first_low']
            n3=N0+2*dot(w)+delta['norm_low']
            n4=dot(v)-delta['norm_low']
            a3=A0-s*N0+dot(h)+delta['mixed_first_low']+delta['own_first_low']
            a4=dot(h)+delta['own_first']-delta['mixed_first_low']-delta['own_first_low']
            t3=B0-2*s*A0+s*s*N0+2*dot(b3)+delta['own_low_second']
            t4=F0+2*(dot(q)-dot(b3))+delta['own_fourth_second']
            t5=delta['own_fifth_second']
            N=n3+n4
            A=a3+a4+s*N
            B=t3+t4+t5+2*s*(a3+a4)+s*s*N
            E=F(A,16*N)
            var=F(N*B-A*A,256*N*N)
            assert r['moments']=={'norm':str(N),'first16':str(A),'second256':str(B)}
            assert F(r['full_residual_squared_exact'])==var and F(r['energy_exact'])==E
            assert sqrt(var)==r['full_residual'] and float(E)==r['energy']
            e=16*E-s
            for key,value in zip(('through_third','fourth','fifth'),
                                 (t3-2*e*a3+e*e*n3,t4-2*e*a4+e*e*n4,F(t5))):
                assert sqrt(value/(256*N))==r['components'][key]
            if stage=='joint':
                n,a,inside,miss,cross=map(int,checks['raw_through_third_moments'])
                assert (n,a,inside+miss-cross)==(n3,a3+s*n3,t3+2*s*a3+s*s*n3)
                assert cross==M['signed_center_subtraction256']
                assert sqrt((inside-32*E*a+256*E**2*n)/(256*N))==checks['components']['included_through_third']
                src=checks['two_step_probe']
                p=F(src['overlap_squared_exact'])
                low,high=map(lambda x:F(str(x)),src['eigenvalue_interval_outward'])
                assert low<E<high and p*min(E-low,high-E)**2>=var
                lower=max(0,sqrt(p*(1-var/4))-sqrt((1-p)*var/4))**2
                assert -1e-14<=lower-src['window_weight_lower']<1.1e-8
            print(stage, 'E=%.12f eta=%.12f'%(E,sqrt(var)))
        comparison=read('comparison')
        change=z['joint']-z['repeat']
        assert np.count_nonzero(change)==comparison['independent_solutions_differing_entries']
        assert abs(change).max()==comparison['max_integer_difference']
    assert OLD['full_residual']>read('trial')['full_residual']>read('full')['full_residual']>read('joint')['full_residual']
    assert abs(read('repeat')['full_residual']-read('joint')['full_residual'])<1.e-13
    assert digest(R/'pull.txt')==checks['direct_samples_sha256']
    for i,line in zip(checks['direct_two_step_samples'],(R/'pull.txt').read_text().splitlines(),strict=True):
        d,h,q=map(int,line.split())
        row=joint[i].tolist()
        assert (d-7054,h-7054*row[17],q-14108*h+7054**2*row[17])==tuple(row[13:16])
    print('Checksums, coefficients, mixed actions, exact moments, row samples and spectral bounds passed.')


if __name__=='__main__':
    main()
