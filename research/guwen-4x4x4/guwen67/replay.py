"""Rebuild the round 67 basis, fifth-shell graph and full-space residual."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from optimize import optimize
import numpy as np
from certify import HERE,OLD,digest,read,report,write
from map66 import embed
from rank import run as rank_third
from checks import validate
from combine import combine
P=HERE.parent
R=HERE/'records'
sys.path.insert(0,str(P/'guwen64'))
from build import compile_in

def run(*argv):
    print('+',*argv,flush=True)
    subprocess.run([str(a) for a in argv],check=True)


def build(w):
    compile_in(w,[])
    for tag in ['select','filter','test_centers','pull','inner','partition','far','check_ids','action','solve','audit','engine','profile']:
        src=P/'guwen66' if tag in ('select','filter','test_centers','pull') else HERE
        options=['-fPIC','-shared'] if tag=='engine' else []
        name='engine.so' if tag=='engine' else tag
        run('clang++','-std=c++17','-O3','-I',w,*options,src/(tag+'.cpp'),'-o',w/name)


def reconstruct(w,j,root,shared,stage,final,nt,seed):
    run(w/'select',root,shared,stage,final,w,1500000000,nt)
    run(w/'filter',root,w,nt)
    with np.load(P/'guwen66/records/increments.npz',allow_pickle=False) as z:
        old=z['basis']
        old[old[:,16]<0].tofile(j/'inner66.bin')
    run(w/'inner',root,shared,stage,final,j,nt,R/'third_ids.txt')
    combine(w)
    assert digest(j/'basis.bin')==read(R/'joint.json')['basis_sha256']
    embed(j)
    run(w/'partition',root,j,0,nt,seed,shared)
    run(w/'check_ids',root,j,seed)
    run(w/'far',root,j,nt)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--seed',type=int,default=6701)
    ap.add_argument('--check-witness',action='store_true',help='Rebuild and test published vectors without solving again')
    for r in [62,64,65]:ap.add_argument('--run'+str(r),type=Path)
    opt=ap.parse_args()
    nt=opt.threads
    if not __debug__ or sys.byteorder!='little' or not 1<=nt<=10:ap.error('Enable assertions on a little endian machine, use 1 to 10 threads')
    w=opt.out.resolve()
    if w.exists() and any(w.iterdir()):ap.error('Choose an empty folder')
    if (opt.run62 or opt.run64) and not(opt.run62 and opt.run64 and opt.run65):ap.error('All three existing parent directories are needed')
    w.mkdir(parents=True,exist_ok=True)
    j=w/'joint';j.mkdir()
    prev=opt.run65.resolve() if opt.run65 else w/'round65'
    if not opt.run65:run(sys.executable,'-Bu',P/'guwen65/replay.py','--out',prev,'--threads',nt)
    root=opt.run62.resolve() if opt.run62 else prev/'round64/round62'
    shared=opt.run64.resolve() if opt.run64 else prev/'round64'
    stage=prev/'b3000000';final=prev/'final'
    assert digest(final/'cross.iw')==OLD['integer_vector_sha256']
    assert read(final/'results.json')['states']['cross']['moments']==OLD['moments']
    build(w)
    reconstruct(w,j,root,shared,stage,final,nt,opt.seed)
    if not opt.check_witness:
        for name,mode in [('initial','solve'),('step1','initial.off')]:
            run(w/'solve',j,name,nt,0,'-0.179890678947',mode)
            run(w/'action',j,nt,name)
            report(j,name)
        run(w/'solve',j,'old',nt,0,0,'check')
        run(w/'action',j,nt,'old')
        optimize(j,nt,12)
        run(w/'solve',j,'joint',nt,0,0,'check')
        run(w/'action',j,nt,'joint')
        data=report(j,'joint')
        assert abs(data['full_residual']-read(R/'joint.json')['full_residual'])<1e-9
        for name in ('initial','step1','joint'):
            for ext in ('iw','json'):
                (j/(name+'.'+ext)).rename(j/(name+'.independent.'+ext))
        (j/'iterations.json').rename(j/'iterations.independent.json')
    # Use the same integer vectors to separate floating roundoff from graph verification.
    names=['old','initial','step1','joint']
    with np.load(R/'increments.npz',allow_pickle=False) as z:
        for tag in names[1:]:z[tag].tofile(j/(tag+'.iw'))
    shutil.copyfile(R/'iterations.json',j/'iterations.json')
    for name in names:
        run(w/'solve',j,name,nt,0,0,'check')
    for a,b in [('old','initial'),('step1','joint')]:
        run(w/'action',j,nt,a,b)
    for name in names:
        trial=report(j,name)
        archived=read(R/(name+'.json'))
        for key in ('integer_sha256','delta','moments','full_residual_squared_exact','diagonal_only_fifth_moment'):
            assert trial[key]==archived[key],(name,key)
    for key in ('reduced_targets','raw_targets','weighted_hermitian_entries','fifth_edges','nonfree_fifth','packed_entries'):
        assert trial['graph'][key]==archived['graph'][key]
    run(w/'audit',root,shared,stage,final,j,nt)
    assert validate(root,stage,final,w)==read(R/'checks.json')
    assert rank_third(w)==read(R/'ranking.json')
    with (w/'profile.txt').open('w') as f:
        subprocess.run([w/'profile',root,prev,w],stdout=f,check=True)
    run(sys.executable,'-B',HERE/'breakdown.py',w)
    assert read(w/'breakdown.json')==read(R/'breakdown.json')
    print('Rebuilt and matched all four integer witnesses, support counts and independent action checks',flush=True)

if __name__=='__main__':
    main()
