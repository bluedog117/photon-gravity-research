"""Re-evaluate the old retained third-shell rows using the direct one-hop audit."""
import sys,subprocess,os
from pathlib import Path
import numpy as np,json
HERE=Path(__file__).resolve().parent
def rank(w,root,shared,prev,base,nt):
    d=w/'probe';d.mkdir()
    for f in ['basis.bin','joint.iw','add3.bin','add3map.bin','pads.bin']:
        (d/f).symlink_to((base/f).resolve())
    src=(HERE.parent/'guwen68/audit68.cpp').read_text()
    src=src.replace('  Moments measured;', '  std::vector<I> hw(diag.size(),INT64_MIN);\n  Moments measured;')
    src=src.replace('measured.add_row(tail[j],block[t]+tail[j]*diag[labels[j]]);','''I h=block[t]+tail[j]*diag[labels[j]];
        I& y=hw[labels[j]];
        require(y==INT64_MIN||y==h,"old symmetry");y=h;
        measured.add_row(tail[j],h);''')
    src=src.replace('constexpr size_t cap=4000000;', 'constexpr size_t cap=1024;')
    src=src.replace('  std::ofstream c(out/', '  save(out/"hw.bin",hw);\n  std::ofstream c(out/')
    (d/'retained.cpp').write_text(src)
    subprocess.run(['clang++','-std=c++17','-O3','-I',w,'-I',HERE,d/'retained.cpp','-o',d/'retained'],check=True)
    stage=prev/'b3000000'
    subprocess.run([d/'retained',root,shared,stage,prev/'final',d,str(nt)],check=True)
    assert (d/'through3.txt').read_bytes()==(base/'through3.txt').read_bytes()
    assert (d/'core.txt').read_bytes()==(base/'core.txt').read_bytes()
    h=np.fromfile(d/'hw.bin','<i8')
    assert np.all(h>-(1<<63))
    v=np.fromfile(d/'updated.iw','<i8')[61932:]
    ref=np.fromfile(prev/'final/cross.iw','<i8')[61932:]
    counts=np.fromfile(stage/'cross.counts','<i4')
    r=json.loads((base/'joint.json').read_text())
    sq=counts*((h-16*r['energy']*v)**2)/(256*int(r['moments']['norm']))
    assert np.count_nonzero(v!=ref)==11669
    sq[v!=ref]=0.
    truth=json.loads((HERE.parent/'guwen68/records/components.json').read_text())['joint']['fixed_third']['eta']
    assert abs(sq.sum()**0.5-truth)<1.e-12
    ids=np.argsort(-sq,kind='stable')[:100000].astype('<i4')
    ids.tofile(w/'labels.bin')
    info={k:float(sq[ids[:k]].sum()) for k in (100,1000,10000,30000,50000,100000)}
    print('fixed 3 sum of squares',sq.sum(),info)
    (w/'existing.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':rank(*[Path(s).resolve() for s in sys.argv[1:6]],int(sys.argv[6]))
