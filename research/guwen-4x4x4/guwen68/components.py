"""Exact disjoint support and complement moments for rounds 67 and 68."""
from basis68 import *
from fractions import Fraction as F
from math import sqrt

def add(*parts):
    return [sum(column) for column in zip(*parts,strict=True)]
def sub(v,*parts):
    return [x-y for x,y in zip(v,add(*parts),strict=True)]
def profile(obj,reported,fragment,core):
    n,a,b=[int(obj['moments'][key]) for key in ('norm','first16','second256')]
    c,d,g,miss,interference=map(int,reported)
    old4,new4,changed2,changed3,new3=[list(map(int,p)) for p in fragment]
    core=list(map(int,core))
    z5=int(obj['delta']['own_fifth_second'])
    cutoff=b-g-miss+interference-z5
    assert add(old4,new4)[:2]==[n-c,a-d]
    blocks=dict(changed_core=changed2,fixed_core=sub(core,changed2),changed_third=changed3,
                fixed_third=sub([c,d,g],core,changed3,new3),new_third=new3,
                omitted_third=[0,0,miss-interference],old_fourth=old4,new_fourth=new4,
                omitted_fourth=[0,0,cutoff-old4[2]-new4[2]],fifth=[0,0,z5])
    assert add(*blocks.values())==[n,a,b]
    e=F(a,n)
    eta2=F(obj['full_residual_squared_exact'])
    sq={k:(s-2*e*t+e*e*r)/(256*n) for k,(r,t,s) in blocks.items()}
    assert min(sq.values())>=0 and sum(sq.values())==eta2
    assert sqrt(sum(list(sq.values())[:6]))==obj['components']['through_third']
    assert sqrt(sum(list(sq.values())[6:9]))==obj['components']['fourth']
    return {k:dict(moments=list(map(str,blocks[k])),eta=sqrt(x),fraction=float(x/eta2)) for k,x in sq.items()}

def summary(obj,checks,oldrows,rows):
    prev=read(PREV/'breakdown.json')
    oldlow=read(PREV/'checks.json')['raw_through_third_moments']
    c,d,g,miss,interference=map(int,oldlow)
    bonus=int(oldrows[4][2])
    assert bonus==int(read(PREV/'ranking.json')['ranked'][-1]['second256'])
    oldparts=profile(read(PREV/'joint.json'),[c,d,g+bonus,miss-bonus,interference],oldrows,prev['raw_rows'][0])
    for k in ('changed_core','fixed_core','changed_third','fixed_third','fifth'):
        assert oldparts[k]['moments']==prev['parts'][k]['moments']
    assert oldparts['old_fourth']['moments']==prev['parts']['selected_fourth']['moments']
    newparts=profile(obj,checks['raw_through_third_moments'],rows,checks['low_core_moments'])
    fraction=int(oldrows[1][2])/int(prev['parts']['omitted_fourth']['moments'][2])
    return dict(rows=rows,oldrows=oldrows,old=oldparts,joint=newparts,new_coverage_previous_omitted_fourth=fraction)

def analyze(w):
    j=w/'joint'
    def rows(tag):return [s.split() for s in (j/(tag+'.parts')).read_text().splitlines()]
    data=summary(read(j/'joint.json'),read(w/'checks.json'),rows('old'),rows('joint'))
    write(w/'components.json',data)
    for k,part in data['joint'].items():
        print(k,'%.10f -> %.10f, %.4f%%'%(data['old'][k]['eta'],part['eta'],100*part['fraction']))
    return data
if __name__=='__main__':
    analyze(Path(sys.argv[1]))
