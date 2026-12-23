"""Rebuild the round-69 calculation starting with the round-68 integer state."""
import os, argparse
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
from setup69 import *
from measure69 import report, OLD, C0
import physical, rank_kept, refine
sys.path.insert(0,str(P/'guwen68'))
from build68 import build as headers

TAGS=('retained','separate','joint','iteration','final')

def compile_all(w):
    headers(w,[])
    src=(P/'guwen68/restore.cpp').read_text()
    assert src.count('if(a.score>=0)continue;')==1
    (w/'restore68.cpp').write_text(src.replace('if(a.score>=0)continue;','if(a.score>=0||i>=4128186)continue;'))
    for tag,source in [('restore68',w/'restore68.cpp'),('add3',P/'guwen68/add3.cpp'),
        ('kept',HERE/'kept.cpp'),('neighbors',HERE/'neighbors.cpp'),('contact69',HERE/'contact.cpp'),
        ('contact_check',HERE/'contact_check.cpp'),('emit2',HERE/'emit.cpp'),('merge',HERE/'merge.cpp'),
        ('solve',HERE/'solve69.cpp')]:
        run('clang++','-O3','-std=c++17','-I',w,'-I',HERE,'-I',P/'guwen66',source,'-o',w/tag)
    build_contact(w)
    physical.build_audit(w)

def check_base(base):
    assert sha(base/'basis.bin')==OLD['basis_sha256']
    assert sha(base/'joint.iw')==OLD['integer_sha256']
    assert sha(base/'updated.iw')==C0['updated_inner_sha256']
    assert read(base/'joint.json')['moments']==OLD['moments']
    assert (base/'core.txt').read_text().split()==C0['low_core_moments']
    assert (base/'through3.txt').read_text().split()==C0['raw_through_third_moments']+[str(C0['fourth_to_third_physical_edges'])]

def restore(w,root,shared,prev):
    base=w/'base68';base.mkdir()
    r67=P/'guwen67/records';r68=P/'guwen68/records'
    with np.load(r67/'basis.npz') as z:b=z['columns'].T
    with np.load(r68/'added.npz') as z:
        new=z['third'].T
        new.tofile(base/'add3.bin');z['map'].tofile(base/'add3map.bin')
        with (base/'basis.bin').open('wb') as f:
            for a in (b[:2216496],z['fourth'].T,b[2216496:],new):np.ascontiguousarray(a).tofile(f)
    del b
    with np.load(r67/'ranking.npz') as z:z['pad'].tofile(base/'pads.bin')
    with np.load(r68/'increments.npz') as z:z['joint'].tofile(base/'joint.iw')
    for name,rows in [('through3',C0['raw_through_third_moments']+[str(C0['fourth_to_third_physical_edges'])]),('core',C0['low_core_moments'])]:
        (base/(name+'.txt')).write_text('\n'.join(rows)+'\n')
    shutil.copyfile(r68/'joint.json',base/'joint.json')
    run(w/'restore68',root,shared,prev/'b3000000',prev/'final',base)
    check_base(base)
    return base

def construct(w,root,shared,prev,base,nt,check):
    j=w/'joint';c=w/'contact';disk=w/'bins'
    for folder in (j,c,disk):folder.mkdir()
    run(sys.executable,'-B',HERE/'core69.py',root,prev/'b3000000',base,w/'core68.json')
    run(w/'neighbors',root,shared,base,w/'neighbors68.json')
    for key,dtype in [('pad','<i4'),('mag','<i8')]:
        with (j/(key+'s.bin')).open('wb') as f:
            for k in (67,68):
                with np.load(P/f'guwen{k}/records/ranking.npz') as z:z[key].astype(dtype).tofile(f)
    args=(root,shared,prev/'b3000000',prev/'final',j,nt)
    run(w/'add3',*args,j/'pads.bin')
    if check:shutil.copyfile(R/'labels.bin',w/'labels.bin')
    else:rank_kept.rank(w,root,shared,prev,base,nt)
    assert sha(w/'labels.bin')==sha(R/'labels.bin')
    run(w/'kept',*args,w/'labels.bin')
    b=np.memmap(base/'basis.bin','<i8','r',shape=(4194112,19))
    added=np.fromfile(j/'add3.bin','<i8').reshape(-1,19)
    assert np.array_equal(added[:65926],b[4128186:])
    kept=np.fromfile(j/'kept.bin','<i8').reshape(-1,19)
    np.vstack([b[4116496:4128186],kept,added]).tofile(j/'local.bin')
    run(w/'emit2',root,shared,disk,base/'basis.bin',nt,6927,1)
    run(w/'emit2',root,shared,disk,j/'local.bin',nt,6927,0)
    run(w/'contact69',root,shared,c)
    run(w/'contact_check',root,shared,c)
    prepare_contact(w,root,shared,prev,base,nt)
    for name in ('graph.txt','correction.txt'):
        assert sha(j/name)==sha(R/name),name
    for name in ('basis.bin','t4.bin','offset.bin','local.bin','add3map.bin','pads.bin','single.bin','rows.bin'):
        assert sha(j/name)==read(R/'layout.json')['files'][name],name

def calculate(w,nt,check):
    j=w/'joint'
    if not check:
        refine.initial(w,nt)
        refine.refine(w,nt)
        for tag in TAGS:
            obj=read(w/(tag+'.json'));ref=read(R/(tag+'.json'))
            assert abs(obj['full_residual']-ref['full_residual'])<1.e-9
            assert abs(obj['energy']-ref['energy'])<1.e-8
            for ext in ('.iw','.log','.moments'):
                (j/(tag+ext)).rename(j/('optimized_'+tag+ext))
            (w/(tag+'.json')).rename(w/('optimized_'+tag+'.json'))
    with np.load(R/'increments.npz') as z:
        for tag in TAGS:z[tag].tofile(j/(tag+'.iw'))
    plan=w/'witness.txt'
    plan.write_text(''.join(f'{name} 447768 0 0 0\n' for name in TAGS))
    run(w/'solve',j,nt,plan)
    for tag in TAGS:
        got=report(w,tag);expected=read(R/(tag+'.json'))
        for key in ('moments','delta','low_moments','increment_sha256','full_residual_squared_exact','energy_exact'):
            assert got[key]==expected[key],(tag,key)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--threads',type=int,default=6)
    for k in (62,64,65,68):ap.add_argument('--run'+str(k),type=Path)
    ap.add_argument('--check-witness',action='store_true',help='Use archived labels and increments, rebuilding the graph and physical check')
    a=ap.parse_args();w=a.out.resolve();nt=a.threads
    if not __debug__ or sys.byteorder!='little' or not 1<=nt<=8:ap.error('Use assertions, little endian and 1 to 8 threads')
    if w.exists() and any(w.iterdir()):ap.error('Choose an empty output folder')
    if (a.run62 or a.run64) and not (a.run62 and a.run64 and a.run65):ap.error('Specify all three earlier runs')
    w.mkdir(exist_ok=True,parents=True)
    prev=a.run65.resolve() if a.run65 else w/'round65'
    if not a.run65:run(sys.executable,'-Bu',P/'guwen65/replay.py','--out',prev,'--threads',nt)
    root=a.run62.resolve() if a.run62 else prev/'round64/round62'
    shared=a.run64.resolve() if a.run64 else prev/'round64'
    compile_all(w)
    base=a.run68.resolve()/'joint' if a.run68 else restore(w,root,shared,prev)
    check_base(base)
    construct(w,root,shared,prev,base,nt,a.check_witness)
    calculate(w,nt,a.check_witness)
    physical.raw(w,root,shared,prev,base,nt)
    for key in ('physical_through_third','core','updated_sha256','full_increment_sha256','full_basis_sha256'):
        assert read(w/'checks.json')[key]==read(R/'checks.json')[key],key
    for name,key in [('nextpad','pads_sha256'),('nextmag','mags_sha256')]:
        assert sha(w/'physical'/(name+'.bin'))==read(R/'ranking.json')[key]
    print('Verified all five round-69 states and the uncompressed final low-shell action.')
if __name__=='__main__':main()
