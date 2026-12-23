from pathlib import Path
import sys,subprocess,shutil,hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
P=HERE.parent
R=HERE/'records'
def read(p):return json.loads(p.read_text())
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(*args):
    print('+',*args,flush=True);subprocess.run([str(a) for a in args],check=True)

def build_contact(w):
    src=(P/'guwen68/add3.cpp').read_text()
    src=src.replace('prev.pos.at(i)<0','(prev.pos.at(i)<0||prev.labels.at(64*prev.pos.at(i)+pad%64)<0)')
    src=src.replace('!omit.count(x)','omit.count(x)')
    (w/'allowed.cpp').write_text(src)
    run('clang++','-std=c++17','-O3','-I',w,'-I',HERE,w/'allowed.cpp','-o',w/'allowed')

def prepare_contact(w,root,shared,prev,base,nt):
    j=w/'joint';c=w/'contact'
    run(w/'allowed',root,shared,prev/'b3000000',prev/'final',c,nt,c/'contactpads.bin')
    def load(d):return np.fromfile(d/'add3.bin','<i8').reshape(-1,19)
    extra=load(c)
    assert np.array_equal(extra[:,:12],np.fromfile(c/'contact.bin','<i8').reshape(-1,12))
    assert len(extra)==3514
    reg=load(j)
    assert len(reg)==332564
    with (j/'local.bin').open('ab') as f:extra.tofile(f)
    np.vstack([reg,extra]).tofile(j/'add3.bin')
    np.concatenate([np.fromfile(j/'add3map.bin','<i4'),len(reg)+np.fromfile(c/'add3map.bin','<i4')]).astype('<i4').tofile(j/'add3map.bin')
    with (j/'pads.bin').open('ab') as f:f.write((c/'contactpads.bin').read_bytes())
    assert (c/'correction0.txt').read_bytes()==(c/'correction1.txt').read_bytes()
    shutil.copyfile(c/'correction0.txt',j/'correction.txt')
    run(w/'emit2',root,shared,w/'bins',c/'add3.bin',nt,6927,444254)
    run(w/'merge',root,base,j,w/'bins',nt)

if __name__=='__main__':
    w,root,shared,prev,base=map(lambda x:Path(x).resolve(),sys.argv[1:6])
    build_contact(w)
    prepare_contact(w,root,shared,prev,base,int(sys.argv[6]))
