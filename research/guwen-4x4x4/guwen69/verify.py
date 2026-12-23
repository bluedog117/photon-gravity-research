"""Check the archived integer states and their exact variance identities."""
from measure69 import *
import math
TAGS=('retained','separate','joint','iteration','final')
def dot(w,t):
    return sum(sum(a*b for a,b in zip(w[i:i+50000].tolist(),t[i:i+50000].tolist(),strict=True))
               for i in range(0,len(w),50000))
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def main():
    if not __debug__ or sys.byteorder!='little':raise RuntimeError('Use assertions and little endian')
    for k in (62,64,65,66,67,68,69):
        p=P/f'guwen{k}'
        for line in (p/'SHA256SUMS.txt').read_text().splitlines():
            h,name=line.split('  ',1)
            assert sha(p/name)==h,name
    layout=read(R/'layout.json')
    with np.load(R/'basis.npz') as z:
        b=np.ascontiguousarray(z['columns'].T);t4=z['t4'];offset=z['offset'];mapping=z['mapping']
    assert digest(b)==layout['files']['basis.bin']
    assert digest(t4)==layout['files']['t4.bin'] and digest(offset)==layout['files']['offset.bin']
    assert digest(mapping)==layout['files']['add3map.bin']
    assert b.shape==(447768,19) and len(t4)==len(offset)==len(b)
    assert len(mapping)==5038444 and len(np.unique(mapping))==336078
    assert np.array_equal(np.bincount(mapping,minlength=336078),b[111690:,12])
    assert np.isin(b[:,12],[1,2,4,8,16]).all()
    # The first 21 directions are in the two-step space. The old
    # third-shell directions and the added orbits follow them.
    assert np.all(b[21:,16]==-3)
    for tag,cut in zip(TAGS,(177616,444254,447768,447768,447768),strict=True):
        d=read(R/(tag+'.json'))
        with np.load(R/'increments.npz') as z:x=z[tag]
        assert digest(x)==d['increment_sha256'] and not x[cut:].any()
        m=x*b[:,12]
        v={k:int(t) for k,t in d['delta'].items()}
        assert dot(m,x)==v['norm'] and dot(m,b[:,17])==v['overlap']
        assert dot(m,b[:,14])==v['mixed_first']
        assert dot(m,t4)==v['coupling_fixed_fourth']
        assert dot(m,b[:,18])==v['mixed_second_low']
        assert dot(m,b[:,15])==v['mixed_second_low']+v['mixed_second_fourth']
        tail=list(map(int,x[444254:]))
        total=0;entries=0;entries2={}
        for line in (R/'correction.txt').read_text().splitlines():
            i,j,c=map(int,line.split());entries2[i,j]=c
            total+=tail[i]*tail[j]*c;entries+=1
        assert entries==18854 and all(entries2.get((j,i))==c for (i,j),c in entries2.items())
        assert total==v['contact']
        got=assemble(d['delta'])
        for key in ('moments','energy_exact','full_residual_squared_exact','low_moments','components'):
            assert got[key]==d[key],(tag,key)
        print(f"{tag:10s} E={d['energy']:.12f} eta={d['full_residual']:.12f}",flush=True)
    checks=read(R/'checks.json');f=read(R/'final.json')
    n,a,b,missing,inter,edges=map(int,checks['physical_through_third'])
    assert [n,a,b+missing-inter]==list(map(int,f['low_moments']))
    assert inter==int(C0['raw_through_third_moments'][4]) and edges==C0['fourth_to_third_physical_edges']
    assert read(R/'repeat.json')['moments']==f['moments']
    assert read(R/'repeat.json')['increment_sha256']==f['increment_sha256']
    ranking=read(R/'ranking.json')
    with np.load(R/'ranking.npz') as z:
        pad,mag=z['pad'],z['mag']
    assert len(pad)==len(mag)==ranking['count'] and len(np.unique(pad))==len(pad)
    assert digest(pad)==ranking['pads_sha256'] and digest(mag)==ranking['mags_sha256']
    assert np.all(mag[:-1]>=mag[1:])
    eligible,blocked,allowed,denied,floor=map(int,ranking['meta'])
    assert eligible==150057796 and blocked==240 and int(mag[-1])>floor
    assert allowed+denied==int(checks['physical_through_third'][3])-inter
    p=F(checks['probe']['overlap_squared_exact']);lo,hi=map(lambda x:F(str(x)),checks['probe']['eigenvalue_interval_outward'])
    e=F(f['energy_exact']);var=F(f['full_residual_squared_exact'])
    assert lo<e<hi and p*min(e-lo,hi-e)**2>=var
    print('Verified five integer states, weighted mixed moments, contact symmetry, physical checks and ranking.')
if __name__=='__main__':main()
