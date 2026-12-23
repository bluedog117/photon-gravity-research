"""Reconstruct and verify round 68 with the 67 witnesses and 62,64,65 input data."""
import os,sys
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import argparse,subprocess,shutil
from basis68 import *
from build68 import build
from measure import report,verify_physical,PREV,R,OLD,tags
from components import analyze
from next68 import summarize_run
from control import controls_without_new_fourth,effect
ALL=tags+["base","third"]
# Explicitly choose the full fifth-shell optimizer, not the one in round 64.
sys.path.insert(0,str(PREV.parent))
from optimize import optimize

SEED=6811
SHIFT='-0.14003993928276514'
def run(*args):
    print('+',*args,flush=True)
    subprocess.run([str(t) for t in args],check=True)

def restore(w,root,shared,stage,final):
    base=w/'base67';base.mkdir()
    with np.load(PREV/'basis.npz',allow_pickle=False) as z:
        np.ascontiguousarray(z['columns'].T).tofile(base/'basis.bin')
    with np.load(PREV/'increments.npz',allow_pickle=False) as z:
        z['joint'].tofile(base/'joint.iw')
    run(w/'restore',root,shared,stage,final,base)
    setup(w,base)
    return base

def graph(w,root,shared,nt,seed):
    j=w/'joint'
    run(w/'partition',root,j,0,nt,seed,shared)
    run(w/'check_ids',root,j,seed)
    run(w/'far',root,j,nt)
    run(w/'bin68',root,j,nt)
    if seed==SEED:assert (j/'sample.txt').read_bytes()==(R/'sample.txt').read_bytes()

def controls(w,nt,check):
    j=w/'joint'
    run(w/'solve',j,'old',nt,0,0,'check')
    run(w/'profile68',j,'old')
    for tag,cut in [('initial',4128186),('step1',0)]:
        run(w/'solve',j,tag,nt,cut,SHIFT,'check' if check else 'solve')

def finish(w,nt,check=False):
    j=w/'joint'
    run(w/'action',j,nt,'old','initial','step1')
    for tag in tags[:3]:report(w,tag)
    if not check:optimize(j,nt,10)
    run(w/'solve',j,'joint',nt,0,0,'check')
    run(w/'action',j,nt,'joint')
    data=report(w,'joint')
    run(w/'profile68',j,'joint')
    return data

def physical(w,root,shared,stage,final,nt):
    run(w/'audit68',root,shared,stage,final,w/'joint',nt)
    verify_physical(root,stage,final,w)
    analyze(w)
    assert summarize_run(w)==read(R/"ranking.json")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    for idx in [62,64,65]:ap.add_argument('--run'+str(idx),type=Path)
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--seed',type=int,default=SEED)
    ap.add_argument('--check-witness',action='store_true',help='Test the archived vectors without solving')
    args=ap.parse_args()
    w=args.out.resolve()
    if not __debug__ or sys.byteorder!='little' or not 1<=args.threads<=8:ap.error('Use assertions, little endian and 1 to 8 threads')
    if w.exists() and any(w.iterdir()):ap.error('Choose an empty folder')
    if (args.run62 or args.run64) and not (args.run62 and args.run64 and args.run65):ap.error('Specify all three existing runs')
    w.mkdir(parents=True,exist_ok=True)
    j=w/'joint'
    nt=args.threads
    prev=args.run65.resolve() if args.run65 else w/'round65'
    if not args.run65:run(sys.executable,'-Bu',HERE.parent/'guwen65/replay.py','--out',prev,'--threads',nt)
    root=args.run62.resolve() if args.run62 else prev/'round64/round62'
    shared=args.run64.resolve() if args.run64 else prev/'round64'
    stage=prev/'b3000000';final=prev/'final'
    assert digest(final/'cross.iw')==OLD['integer_vector_sha256']
    build(w,['expand','add3','restore','partition','check_ids','far','solve','action','engine','audit68','profile68','bin68','pull','test_centers'])
    base=restore(w,root,shared,stage,final)
    run(w/'expand',root,shared,stage,final,base,w,nt,800000000)
    run(w/'add3',root,shared,stage,final,j,nt,j/'pads.bin')
    combine(w,base)
    assert read(w/'selection.json')==read(R/'selection.json')
    assert digest(j/'add3check.txt')==digest(R/'add3check.txt')
    graph(w,root,shared,nt,args.seed)
    if not args.check_witness:
        controls(w,nt,False)
        result=finish(w,nt)
        assert abs(result['full_residual']-read(R/'joint.json')['full_residual'])<1.e-9
        controls_without_new_fourth(w,min(nt,3))
        for tag in ALL[1:]:
            for ext in ('iw','json'):
                (j/(tag+'.'+ext)).rename(j/(tag+'.independent.'+ext))
        (j/'iterations.json').rename(j/'iterations.independent.json')
    with np.load(R/'increments.npz',allow_pickle=False) as z:
        for tag in ALL[1:]:z[tag].tofile(j/(tag+'.iw'))
    shutil.copyfile(R/'iterations.json',j/'iterations.json')
    controls(w,nt,True)
    finish(w,nt,True)
    controls_without_new_fourth(w,min(nt,3),True)
    assert effect(w)==read(R/'controls.json')
    for tag in ALL:
        x=read(j/(tag+'.json'));y=read(R/(tag+'.json'))
        for k in ('moments','delta','integer_sha256','full_residual_squared_exact','diagonal_only_fifth_moment'):
            assert x[k]==y[k],(tag,k)
    x=read(j/'joint.json');y=read(R/'joint.json')
    for k in ('raw_targets','reduced_targets','weighted_hermitian_entries','fifth_edges','packed_entries','ids_above_uint32'):
        assert x['graph'][k]==y['graph'][k],k
    physical(w,root,shared,stage,final,nt)
    for f in ('checks.json','components.json'):assert read(w/f)==read(R/f),f
    print('All six full-space witnesses and physical checks passed.')

if __name__=='__main__':
    main()
