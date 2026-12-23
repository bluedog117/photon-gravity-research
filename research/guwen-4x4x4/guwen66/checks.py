"""Cross-check the projected formula with direct lattice-space actions."""
from pathlib import Path
import subprocess
import sys
import json
import numpy as np
from record import F, A0, B0, N0, M, digest, sqrt


def validate(root,stage,final,w):
    root,stage,final,w=map(Path,(root,stage,final,w))
    p=w/'joint'
    result=json.loads((p/'joint.json').read_text())
    d={k:int(v) for k,v in result['delta'].items()}
    n,a,b,miss,c,edges=map(int,(p/'through3.txt').read_text().split())
    assert n==N0+2*d['overlap']+d['norm_low']
    assert a-7054*n==A0-7054*N0+d['mixed_first']+d['mixed_first_low']+d['own_first_low']
    assert b+miss-c-2*7054*a+7054**2*n==B0-2*7054*A0+7054**2*N0+2*d['mixed_low_second']+d['own_low_second']
    assert c==M['signed_center_subtraction256']
    e=F(result['energy_exact'])*16
    total=int(result['moments']['norm'])
    variance=F(result['full_residual_squared_exact'])
    inc,omitted=sqrt((b-2*e*a+e*e*n)/(256*total)),sqrt(F(miss-c,256*total))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'guwen64'))
    from results import source_weight
    probe=source_weight(root,p,'cross','updated',total,variance,e/16)
    basis=np.fromfile(p/'basis.bin','<i8').reshape(-1,19)
    indices=[]
    for tag,count in [(1,28),(-2,12),(-3,16)]:
        ids=np.flatnonzero((basis[:,16]>0) if tag==1 else (basis[:,16]==tag))
        indices.extend(ids[np.linspace(0,len(ids)-1,count,dtype=int)].tolist())
    sample=basis[indices]
    sample[:,:12].tofile(w/'samples.bin')
    subprocess.run([w/'pull',root,stage,final,w/'samples.bin',w/'pull.txt'],check=True)
    rows=[list(map(int,s.split())) for s in (w/'pull.txt').read_text().splitlines()]
    assert len(rows)==len(indices)
    for (diag,h,q),row in zip(rows,sample.tolist()):
        assert diag-7054==row[13] and h-7054*row[17]==row[14]
        assert q-2*7054*h+7054**2*row[17]==row[15]
    log=subprocess.check_output([w/'test_centers',root],text=True)
    assert '20000 random near rejected' in log and 'decoder matched all' in log
    cutoff,parents,proposals,candidates=map(int,(w/'selection.txt').read_text().split())
    checks=dict(selection=dict(cutoff=cutoff,parent_count=parents,proposals=proposals,
                 candidate_classes=candidates,rejected_classes=candidates-result['count_fourth']),
              raw_through_third_moments=list(map(str,(n,a,b,miss,c))),fourth_to_third_physical_edges=edges,
              components=dict(included_through_third=inc,omitted_third=omitted),
              direct_two_step_samples=indices,direct_samples_sha256=digest(w/'pull.txt'),
              center_tests=log.splitlines(),updated_inner_sha256=digest(p/'updated.iw'),
              two_step_probe=probe)
    (w/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print("Exact through-third moments, direct row checks, center tests passed",flush=True)
    return checks

if __name__=='__main__':
    validate(*sys.argv[1:])
