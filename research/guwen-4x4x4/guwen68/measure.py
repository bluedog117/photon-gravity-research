"""Compute exact integer moments for the old state, two controls and the joint state."""
from basis68 import *
from math import sqrt
from fractions import Fraction as F
sys.path.insert(0,str(PREV.parent))
from certify import assemble,graph_record,ints,N0,A0,B0,M,OLD,F0
sys.path.insert(0,str(HERE.parent/'guwen64'))
R=HERE/'records'
last=read(PREV/'joint.json')
tags=['old','initial','step1','joint']

def report(w,name):
    j=w/'joint'
    b=np.memmap(j/'basis.bin',mode='r',dtype='<i8').reshape(-1,19)
    v=np.fromfile(j/(name+'.iw'),'<i8')
    ne,n,a,t,c3,c4,z3,z4,diag=ints(j/(name+'.moments'))
    own3,=ints(j/(name+'.low'))
    z5,same=ints(j/(name+'.far'))
    assert diag==same and len(v)==len(b)
    m=b[:,12]
    ix=(b[:,16]<0)
    r=b[ix]
    u=v[ix]
    def dot(x):return sum(int(i)*int(y)*int(k) for i,y,k in zip(u,r[:,12],x))
    d=dict(zip(['norm','mixed_first','own_first','mixed_low_second','mixed_fourth_second',
               'own_low_second','own_fourth_second','own_fifth_second'],map(str,(n,a,t,c3,c4,z3,z4,z5))))
    d.update(shift=7054,overlap=str(dot(r[:,17])),norm_low=str(dot(u)),mixed_first_low=str(dot(r[:,14])),
                own_first_low=str(own3))
    obj=assemble(d)
    obj.pop('decrease_vs_round66')
    obj.update(stage=name,delta=d,diagonal_only_fifth_moment=str(diag),integer_sha256=digest(j/(name+'.iw')),
          changed_coefficients=int(np.count_nonzero(v)),largest_amplitude=int(np.max(abs(v))),largest_fourth=int(np.max(abs(v[~ix]))),
          decrease_vs_round67=1-sqrt(F(obj['full_residual_squared_exact'])/F(last['full_residual_squared_exact'])))
    assert obj['largest_fourth']<2**32 and obj['largest_amplitude']<2**42
    if name=='old':
        assert d==last['delta'] and obj['moments']==last['moments']
    if name=='joint':
        count4=int((~ix).sum())
        assert np.all(~ix[:count4])
        mass=sum(i*y*y for i,y in zip(m[:count4].tolist(),b[:count4,14].tolist()))
        g=graph_record(j)
        assert g['physical_configurations']==int(m.sum()) and g['weighted_hermitian_entries']==ne
        g['ids_above_uint32']=g.pop('fifth_high_bit_edges')
        assert g['ids_above_uint32']>0 and g['high_bit_checks']>0
        obj.update(basis_sha256=digest(j/'basis.bin'),graph=g,core=int((b[:,16]==-2).sum()),
              third=int((b[:,16]==-3).sum()),count_fourth=count4,dimension=len(b),
              fourth_raw_per_center=int(m[:count4].sum()),fourth_mass_vs_round65=float(F(mass,F0)),
              projected_momenta_in_pi=[[1,1,1],[1,1,0.5]])
        opt=read(j/'iterations.json')[-1]
        obj.update(absolute_eta_error=abs(obj['full_residual']-opt['eta']),absolute_energy_error=abs(obj['energy']-opt['energy']))
        assert obj['absolute_eta_error']<1e-10 and obj['absolute_energy_error']<1e-10
    print(name,obj['energy'],obj['full_residual'],obj['components'],flush=True)
    write(j/(name+'.json'),obj)
    return obj

def verify_physical(root,stage,final,w):
    """Compare raw 16H moments to the shifted increment calculation."""
    from results import source_weight
    import subprocess
    j=w/'joint'
    obj=read(j/'joint.json')
    d={k:int(v) for k,v in obj['delta'].items()}
    n,a,b,miss,c,edges=ints(j/'through3.txt')
    assert n==N0+2*d['overlap']+d['norm_low']
    assert a-7054*n==A0-7054*N0+d['mixed_first']+d['mixed_first_low']+d['own_first_low']
    assert b+miss-c-2*7054*a+7054**2*n==B0-2*7054*A0+7054**2*N0+2*d['mixed_low_second']+d['own_low_second']
    assert c==M['signed_center_subtraction256']
    e=F(obj['energy_exact'])
    total=int(obj['moments']['norm'])
    variance=F(obj['full_residual_squared_exact'])
    probe=source_weight(root,j,'cross','updated',total,variance,e)
    basis=np.memmap(j/'basis.bin',mode='r',dtype='<i8').reshape(-1,19)
    indices=[]
    for begin,end,count in [(0,2216496,12),(2216496,4116496,32),(4116496,4116517,21),
                            (4116517,4128186,12),(4128186,len(basis),20)]:
        indices.extend(np.linspace(begin,end-1,count,dtype=int).tolist())
    sample=basis[indices];sample[:,:12].tofile(w/'samples.bin')
    subprocess.run([w/'pull',root,stage,final,w/'samples.bin',w/'pull.txt'],check=True)
    rows=[list(map(int,s.split())) for s in (w/'pull.txt').read_text().splitlines()]
    for (diag,h,q),row in zip(rows,sample.tolist(),strict=True):
        assert diag-7054==row[13] and h-7054*row[17]==row[14]
        assert q-14108*h+7054**2*row[17]==row[15]
    log=subprocess.check_output([w/'test_centers',root],text=True)
    assert '20000 random near rejected' in log and 'decoder matched all' in log
    data=dict(raw_through_third_moments=list(map(str,(n,a,b,miss,c))),fourth_to_third_physical_edges=edges,
              low_core_moments=(j/'core.txt').read_text().split(),direct_two_step_samples=indices,
              direct_samples_sha256=digest(w/'pull.txt'),center_tests=log.splitlines(),
              updated_inner_sha256=digest(j/'updated.iw'),two_step_probe=probe,new_third_checks=ints(j/'add3check.txt')[:3])
    write(w/'checks.json',data)
    print('Physical moment, probe, center and direct reverse-hop checks passed',flush=True)
    return data

if __name__=='__main__':
    for tag in tags:report(Path(sys.argv[1]),tag)
