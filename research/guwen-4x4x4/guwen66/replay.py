"""Rebuild the fourth-shell corrections and integer certificates for round 66."""
import argparse
from pathlib import Path
import sys
import json
import subprocess
import numpy as np
from record import HERE, OLD, digest, record
from combine import combine
from checks import validate
sys.path.insert(0,str(HERE.parent/'guwen64'))
from build import compile_in

R=HERE/'records'

def read(p):
    return json.loads(p.read_text())


def run(*args):
    print('+',*args,flush=True)
    subprocess.run(list(map(str,args)),check=True)


def build(w):
    compile_in(w,[])
    for name in ['select','filter','dress','graph','solve','pull','test_centers','audit']:
        run('clang++','-O3','-std=c++17','-I',w,HERE/(name+'.cpp'),'-o',w/name)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    for r in [62,64,65]:
        ap.add_argument('--run'+str(r),type=Path)
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--joint-only',action='store_true',help='Rebuild the final basis only and skip the two control solves')
    opt=ap.parse_args()
    if not __debug__ or sys.byteorder!='little' or not 1<=opt.threads<=12:
        ap.error('Use a little-endian system, assertions enabled, 1 to 12 threads')
    w=opt.out.resolve()
    if w.exists() and any(w.iterdir()):ap.error('Use a new empty directory')
    if (opt.run64 or opt.run62) and not (opt.run62 and opt.run64 and opt.run65):
        ap.error('Supply all three parent directories together or only the self-contained round 65')
    w.mkdir(parents=True,exist_ok=True)
    nt=opt.threads
    prev=opt.run65.resolve() if opt.run65 else w/'round65'
    if not opt.run65:run(sys.executable,'-Bu',HERE.parent/'guwen65/replay.py','--out',prev,'--threads',nt)
    shared=opt.run64.resolve() if opt.run64 else prev/'round64'
    root=opt.run62.resolve() if opt.run62 else shared/'round62'
    stage,final=prev/'b3000000',prev/'final'
    assert digest(final/'cross.iw')==OLD['integer_vector_sha256']
    assert read(final/'results.json')['states']['cross']['moments']==OLD['moments']
    build(w)
    j=w/'joint';j.mkdir()
    run(w/'select',root,shared,stage,final,w,4000000000,nt)
    run(w/'filter',root,w,nt)
    run(w/'dress',root,shared,stage,final,j,nt,1000)
    combine(w)
    def solve(dir,name,seed,center):
        published=read(R/(name+'.json'))
        assert digest(dir/'basis.bin')==published['basis_hash']
        run(w/'graph',root,dir,0,nt,seed,shared)
        run(w/'solve',dir,name,nt,0,center,'solve')
        measured=record(dir,name)
        assert abs(measured['full_residual']-published['full_residual'])<1.e-10
        assert abs(measured['energy']-published['energy'])<1.e-9
        actual=np.fromfile(dir/(name+'.iw'),'<i8')
        with np.load(R/'increments.npz',allow_pickle=False) as z:
            archived=z[name]
        err=int(abs(actual-archived).max())
        print('maximum integer delta from archived solve',err,flush=True)
        assert err<1000
        # Preserve the independent result. Recheck the archived witness exactly.
        (dir/(name+'.iw')).rename(dir/(name+'.independent.iw'))
        (dir/(name+'.json')).rename(dir/(name+'.independent.json'))
        archived.tofile(dir/(name+'.iw'))
        run(w/'solve',dir,name,nt,0,center,'check')
        data=record(dir,name)
        for key in ['coefficient_hash','moments','delta','full_residual_squared_exact','graph']:
            assert published[key]==data[key],(name,key)
    if not opt.joint_only:
        t=w/'test';t.mkdir()
        b=np.fromfile(w/'basis.bin','<i8').reshape(-1,19)
        b[b[:,16]>=30000000000].tofile(t/'basis.bin')
        solve(t,'trial',6601,'7053.820109321053')
        solve(w,'full',6601,'7053.820109321053')
    solve(j,'joint',6602,'-0.179890678947')
    run(w/'audit',root,shared,stage,final,j,nt)
    assert validate(root,stage,final,w)==read(R/'checks.json')
    print('All requested round-66 actions and integer witnesses matched',flush=True)


if __name__=='__main__':
    main()
