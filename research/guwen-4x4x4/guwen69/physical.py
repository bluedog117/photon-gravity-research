"""Independent verification in the uncompressed translation basis."""
from measure69 import *
import re
def build_audit(w):
    src=(P/'guwen68/audit68.cpp').read_text()
    def change(a,b):
        nonlocal src
        assert a in src,a
        src=src.replace(a,b)
    change('pos[pads[i]/64]<0 && map[i]>=0','(pos[pads[i]/64]<0 || labels[64*pos[pads[i]/64]+pads[i]%64]<0) && map[i]>=0')
    change('p<64*inner || pos[p/64]>=0 || omitted.count(p) ||',
           'p<64*inner || (pos[p/64]>=0 && labels[64*pos[p/64]+p%64]>=0) || bool(omitted.count(p))!=(i>=data.size()-3514) ||')
    change('excluded==38688&&eligible==154057792','excluded==240&&eligible==150057796')
    (w/'raw.cpp').write_text(src)
    run('clang++','-std=c++17','-O3','-I',w,'-I',HERE,w/'raw.cpp','-o',w/'raw')
def raw(w,root,shared,prev,base,nt):
    j=w/'joint';d=w/'physical';d.mkdir()
    report(w,'final')
    for f in ['add3.bin','add3map.bin','pads.bin']:(d/f).symlink_to((j/f).resolve())
    with (d/'basis.bin').open('wb') as f:
        with (base/'basis.bin').open('rb') as src:f.write(src.read(4116496*152))
        f.write((j/'local.bin').read_bytes())
    x=np.fromfile(j/'final.iw','<i8')+np.fromfile(j/'offset.bin','<i8')
    a=np.fromfile(base/'joint.iw','<i8',count=4116496)
    np.concatenate([a,x]).tofile(d/'joint.iw')
    shutil.copyfile(w/'final.json',d/'joint.json')
    run(w/'raw',root,shared,prev/'b3000000',prev/'final',d,nt)
    obj=read(w/'final.json')
    n,a,b,miss,inter,edges=map(int,(d/'through3.txt').read_text().split())
    assert list(map(int,obj['low_moments']))==[n,a,b+miss-inter]
    assert inter==int(C0['raw_through_third_moments'][4]) and edges==C0['fourth_to_third_physical_edges']
    run(sys.executable,'-B',HERE/'core69.py',root,prev/'b3000000',d,w/'core69.json')
    sys.path.insert(0,str(P/'guwen64'))
    from results import source_weight
    probe=source_weight(root,d,'cross','updated',int(obj['moments']['norm']),F(obj['full_residual_squared_exact']),F(obj['energy_exact']))
    checks=dict(physical_through_third=(d/'through3.txt').read_text().split(),core=(d/'core.txt').read_text().split(),
                probe=probe,updated_sha256=sha(d/'updated.iw'),full_increment_sha256=sha(d/'joint.iw'),full_basis_sha256=sha(d/'basis.bin'))
    write(w/'checks.json',checks)
    print('Physical uncompressed action passed',checks,flush=True)
if __name__=='__main__':
    w,root,shared,prev,base=map(lambda x:Path(x).resolve(),sys.argv[1:6])
    build_audit(w)
    raw(w,root,shared,prev,base,int(sys.argv[6]))
