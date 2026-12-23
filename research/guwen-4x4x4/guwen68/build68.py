"""Compile round 68, adapting round 67's graph encoder to 33-bit source IDs."""
import sys
import subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path.insert(0,str(P/'guwen64'))
from build import compile_in

def change(txt,a,b):
    assert a in txt,a
    return txt.replace(a,b)

def generate(w):
    src=P/'guwen67'
    for file in ('pack.hpp','partition.cpp','check_ids.cpp','far.cpp','action.cpp','engine.cpp','solve.cpp'):
        s=(src/file).read_text().replace('../guwen66/','')
        if file=='pack.hpp':
            s=change(s,'bins=128','bins=256')
            s=change(s,'header=38','header=39')
            s=change(s,'0xffffffffULL','0x1ffffffffULL')
        if file in ('pack.hpp','partition.cpp','check_ids.cpp','far.cpp'):
            for op in ('>>','<<'):
                for i in range(37,31,-1):
                    s=s.replace(op+str(i),op+str(i+1))
            s=s.replace('uint32_t code=uint32_t(v);','U code=v&mask;')
            s=s.replace('uint32_t code=uint32_t(z[p]);','U code=z[p]&mask;')
            s=s.replace('uint32_t(z[a])>>31','(z[a]&mask)>>32')
            s=s.replace('code>>31','code>>32')
        if file=='partition.cpp':
            s=change(s,'basis.size()*30/bins','basis.size()*42/bins')
        if file=='far.cpp':
            s=change(s,'require(basis.size()<(1u<<22),"packed index");','for(size_t i=1u<<22;i<basis.size();i++)require(basis[i].score<0,"packed index");')
            s=change(s,'if(e.m!=m||e.h>=1280)','if(e.m!=m||e.h>=1280||e.i>=(1<<22))')
        (w/file).write_text(s)

def build(w,names):
    compile_in(w,[])
    generate(w)
    for tag in names:
        path=w/(tag+'.cpp')
        if tag in ('pull','test_centers'):path=P/'guwen66'/(tag+'.cpp')
        if tag in ('expand','audit68','add3','profile68','restore','bin68'):path=HERE/(tag+'.cpp')
        args=['-shared','-fPIC'] if tag=='engine' else []
        out=tag+'.so' if tag=='engine' else tag
        subprocess.run(['clang++','-std=c++17','-O3','-I',w,'-I',P/'guwen66',*args,path,'-o',w/out],check=True)

if __name__=='__main__':
    build(Path(sys.argv[1]).resolve(),sys.argv[2:])
