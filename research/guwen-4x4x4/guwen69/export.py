"""Export completed round-69 work into compact, portable records."""
from pathlib import Path
import sys,shutil,hashlib
import numpy as np
from setup69 import *
w=Path(sys.argv[1]).resolve();d=R;j=w/'joint'
assert d.exists()
def copy(src,name=None):shutil.copyfile(src,d/(name or src.name))
b=np.memmap(j/'basis.bin',dtype='<i8',mode='r').reshape(-1,19)
np.savez_compressed(d/'basis.npz',columns=np.ascontiguousarray(b.T),t4=np.fromfile(j/'t4.bin','<i8'),
    offset=np.fromfile(j/'offset.bin','<i8'),mapping=np.fromfile(j/'add3map.bin','<i4'))
tags=('retained','separate','joint','iteration','final')
np.savez_compressed(d/'increments.npz',**{k:np.fromfile(j/(k+'.iw'),'<i8') for k in tags})
for k in tags:
    copy(w/(k+'.json'));copy(j/(k+'.log'))
for name in ('checks.json','core69.json','existing.json','repeat.json'):copy(w/name)
for name in ('graph.txt','correction.txt','keptcheck.txt','add3check.txt'):copy(j/name)
for name in ('contact.txt','add3check.txt'):copy(w/'contact'/name,'contact-'+name)
copy(w.parent/'guwen69-core/contact_check.txt','contact_check.txt')
for name in ('core68.json','neighbors68.json'):copy(w.parent/'guwen69-core'/name)
copy(w/'labels.bin')
for name in ('final.moments','repeat.moments'):copy(j/name)
files=['basis.bin','t4.bin','offset.bin','local.bin','add3map.bin','pads.bin','single.bin','rows.bin']
write(d/'layout.json',dict(files={k:sha(j/k) for k in files},basis_rows=len(b),columns=19))
p=w/'physical'
pad=np.fromfile(p/'nextpad.bin','<i4');mag=np.fromfile(p/'nextmag.bin','<i8')
np.savez_compressed(d/'ranking.npz',pad=pad,mag=mag)
write(d/'ranking.json',dict(meta=(p/'rank.txt').read_text().split(),pads_sha256=sha(p/'nextpad.bin'),
    mags_sha256=sha(p/'nextmag.bin'),count=len(pad)))
