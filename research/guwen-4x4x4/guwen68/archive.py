"""Export a fresh round-68 records directory from a completed working directory."""
from pathlib import Path
import shutil
import numpy as np
import sys

def added(w,d):
    j=w/'joint'
    f=np.memmap(w/'added.bin',mode='r',dtype='<i8').reshape(-1,19)
    a=np.memmap(j/'add3.bin',mode='r',dtype='<i8').reshape(-1,19)
    m=np.fromfile(j/'add3map.bin','<i4')
    np.savez_compressed(d/'added.npz',fourth=np.ascontiguousarray(f.T),third=np.ascontiguousarray(a.T),map=m)
    for source in [w/'selection.json',j/'add3check.txt',j/'sample.txt',j/'fifth.txt',j/'ids.txt',j/'graph.txt']:
        shutil.copyfile(source,d/source.name)

def solutions(w,d):
    j=w/'joint'
    names=['base','initial','third','step1','joint']
    np.savez_compressed(d/'increments.npz',**{k:np.memmap(j/(k+'.iw'),mode='r',dtype='<i8') for k in names})
    for k in ['old']+names:
        shutil.copyfile(j/(k+'.json'),d/(k+'.json'))
        if k not in ('old','joint'):shutil.copyfile(j/(k+'.log'),d/(k+'.log'))
    for source in [w/'ranking.json',w/'ranking.npz',w/'components.json',w/'checks.json',w/'controls.json',w/'pull.txt',j/'iterations.json']:
        shutil.copyfile(source,d/source.name)

if __name__=='__main__':
    w,d=map(Path,sys.argv[1:3])
    d.mkdir(parents=True,exist_ok=False)
    added(w,d)
    solutions(w,d)
