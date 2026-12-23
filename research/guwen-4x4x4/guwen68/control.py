"""Matched controls on the same graph, with or without the two new groups of columns."""
from pathlib import Path
import sys
import subprocess
from measure import report,read,write,HERE
def controls_without_new_fourth(w,nt=3,check=False):
    j=w/'joint'
    s=(w/'solve.cpp').read_text()
    old='pre[i]=1./(mult[i]*(a*a+94464.));'
    assert s.count(old)==1
    # A zero preconditioner on these coordinates leaves all PCG directions
    # there zero, including the initial direction. Check this explicitly.
    s=s.replace(old,old+'\n      if(2216496<=i && i<4116496) pre[i]=0.;')
    s=s.replace('g.measure(u,dir/(name+".moments"));','for(int i=2216496;i<4116496;i++)require(u[i]==0,"masked");\n  g.measure(u,dir/(name+".moments"));')
    (w/'masked.cpp').write_text(s)
    subprocess.run(['clang++','-std=c++17','-O3','-I',w,'-I',HERE.parent/'guwen66',w/'masked.cpp','-o',w/'masked'],check=True)
    for tag,cut in [('base',4128186),('third',0)]:
        subprocess.run([w/'masked',j,tag,str(nt),str(cut),'-0.14003993928276514','check' if check else 'solve'],check=True)
    subprocess.run([w/'action',j,str(nt),'base','third'],check=True)
    for tag in ('base','third'):report(w,tag)

def effect(w):
    j=w/'joint'
    from fractions import Fraction as F
    a,b,c,d=[F(read(j/(tag+'.json'))['full_residual_squared_exact']) for tag in ('base','initial','third','step1')]
    data={'fourth_only_variance_reduction':float(a-b),'third_only_variance_reduction':float(a-c),
          'both_variance_reduction':float(a-d),'extra_reduction_beyond_sum':float(b+c-a-d),
          'fourth_after_third':float(c-d),'third_after_fourth':float(b-d)}
    write(w/'controls.json',data)
    return data

if __name__=='__main__':
    w=Path(sys.argv[1]).resolve()
    controls_without_new_fourth(w)
    print(effect(w))
