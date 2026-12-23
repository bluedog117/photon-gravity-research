"""Join sorted orbit groups. All increments are against the round-65 vector."""
from pathlib import Path
import numpy as np
import hashlib, json, sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'guwen67/records'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return json.loads(p.read_text())
def write(p,o):
    p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')

def setup(w,base):
    j=w/'joint'
    j.mkdir(exist_ok=True,parents=True)
    w0=read(PREV/'joint.json')
    assert digest(base/'basis.bin')==w0['basis_sha256']
    assert digest(base/'updated.iw')==read(PREV/'checks.json')['updated_inner_sha256']
    assert digest(base/'joint.iw')==w0['integer_sha256']
    with np.load(PREV/'ranking.npz',allow_pickle=False) as r:
        r['pad'].tofile(j/'pads.bin')
        r['mag'].tofile(j/'mags.bin')

def combine(w,base):
    j=w/'joint'
    def rows(f):return np.memmap(f,dtype='<i8',mode='r').reshape(-1,19)
    prev=rows(base/'basis.bin')
    extra=rows(w/'added.bin')
    tail=rows(j/'add3.bin')
    nf=2216496;small=prev[nf:]
    assert len(extra)==1900000 and len(tail)==65926 and len(small)==11690
    assert np.all(extra[:,16]>0) and np.all(tail[:,16]==-3) and not tail[:,17].any()
    assert np.all(prev[:nf,16]>0) and np.all(small[:,16]<0)
    with np.load(PREV/'ranking.npz',allow_pickle=False) as r:
        a=np.fromfile(j/'add3map.bin','<i4')
        assert np.array_equal(np.bincount(a),tail[:,12])
        assert np.array_equal(np.fromfile(j/'pads.bin','<i4'),r['pad'])
        lo=np.full(len(tail),2**55,dtype='<i8');hi=np.zeros_like(lo)
        np.minimum.at(lo,a,r['mag']);np.maximum.at(hi,a,r['mag'])
        assert np.all(lo==hi)
    with (j/'basis.bin').open('wb') as f:
        for arr in (prev[:nf],extra,small,tail):arr.tofile(f)
    u=np.fromfile(base/'joint.iw','<i8')
    old=np.concatenate([u[:nf],np.zeros(len(extra),'<i8'),u[nf:],np.zeros(len(tail),'<i8')])
    old.tofile(j/'old.iw')
    keys=['cutoff','parents','proposals','outside_old','distinct','tested','selected','pool_weight','selected_weight','excluded_weight']
    selection=dict(zip(keys,map(int,(w/'selection.txt').read_text().split()),strict=True))
    assert sum(m*a*a for m,a in zip(extra[:,12].tolist(),extra[:,16].tolist()))==selection['selected_weight']
    for k in keys[-3:]:selection[k]=str(selection[k])
    selection.update(extra_fourth_physical=int(extra[:,12].sum()),extra_third=len(tail),extra_third_physical=int(tail[:,12].sum()),
      dimension=len(old),cut=len(old)-len(tail),basis_sha256=digest(j/'basis.bin'),old_sha256=digest(j/'old.iw'),add3_sha256=digest(j/'add3.bin'),
      add3map_sha256=digest(j/'add3map.bin'),added4_sha256=digest(w/'added.bin'))
    write(w/'selection.json',selection)
    print(selection,flush=True)

if __name__=='__main__':
    w,base=map(Path,sys.argv[1:3])
    setup(w,base)
    combine(w,base)
