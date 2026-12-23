"""Repeat the three solves against a rebuilt graph, keeping all archived witnesses intact."""
from pathlib import Path
from decimal import Decimal, localcontext
from fractions import Fraction
from replay import run, optimize, report, read, write, R
import sys
import numpy as np

def difference(x,y):
    with localcontext() as ctx:
        ctx.prec=60
        def val(a):
            f=Fraction(a['full_residual_squared_exact'])
            return (Decimal(f.numerator)/Decimal(f.denominator)).sqrt()
        return dict(eta_absolute_difference_high_precision=str(abs(val(x)-val(y))),
                    energy_absolute_difference_exact=str(abs(Fraction(x['energy_exact'])-Fraction(y['energy_exact']))))

def repeat(w,nt):
    j=w/'joint'
    dest=w/'additional'
    dest.mkdir()
    for name in ['basis.bin','rows.bin','single.bin','single5.bin','degree.bin','graph.txt','ids.txt','fifth.txt','old.iw','old.off']+['row5_%d.bin'%i for i in range(128)]:
        (dest/name).symlink_to((j/name).resolve(strict=True))
    compare={}
    for tag in ('old','initial','step1','joint'):
        pub=read(R/(tag+'.json'))
        archived=read(j/(tag+'.json'))
        assert all(pub[k]==archived[k] for k in ('integer_sha256','delta','moments','full_residual_squared_exact','diagonal_only_fifth_moment'))
    assert read(w/'checks.json')==read(R/'checks.json')
    for tag,mode in [('initial','solve'),('step1','initial.off'),('joint','check')]:
        if tag=='joint':optimize(dest,nt,12)
        run(w/'solve',dest,tag,nt,0,'-0.179890678947',mode)
        run(w/'action',dest,nt,tag)
        obj=report(dest,tag)
        dv=np.fromfile(dest/(tag+'.iw'),'<i8')-np.fromfile(j/(tag+'.iw'),'<i8')
        changed=np.flatnonzero(dv)
        ref=read(R/(tag+'.json'))
        err=abs(obj['full_residual']-ref['full_residual'])
        assert err<1.e-9
        compare[tag]=dict(different_coefficients=int(len(changed)),maximum_difference=int(abs(dv).max()),
                nonzero_differences=[[int(i),int(dv[i])] for i in changed],
                eta_absolute_difference=err,energy_absolute_difference=abs(obj['energy']-ref['energy']),
                independent=obj,**difference(obj,ref))
    data=dict(threads=nt,archived_integer_results_equal=['old','initial','step1','joint'],
              direct_checks_equal=True,rebuilt_graph=archived['graph'],independent_solves=compare,
              independent_iterations=read(dest/'iterations.json'))
    write(w/'comparison.json',data)
    print('Maximum eta discrepancy:',max(s['eta_absolute_difference'] for s in compare.values()))

if __name__=='__main__':
    repeat(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
