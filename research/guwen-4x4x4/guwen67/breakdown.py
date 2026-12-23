"""Exact orthogonal decomposition using original and near-row actions."""
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
import json
import sys

def split(result,checks,rows):
    n,a,b=map(int,(result['moments'][k] for k in ('norm','first16','second256')))
    e=F(a,n)
    eta2=F(n*b-a*a,256*n*n)
    low_n,low_a,low_b,miss,inter=map(int,checks['raw_through_third_moments'])
    z5=int(result['delta']['own_fifth_second'])
    core,changed2,changed3,changed4=rows
    assert changed4[:2]==[n-low_n,a-low_a]
    def diff(x,y):return [i-j for i,j in zip(x,y)]
    parts=dict(changed_core=changed2,fixed_core=diff(core,changed2),
               changed_third=changed3,fixed_third=diff(diff([low_n,low_a,low_b],core),changed3),
               omitted_third=[0,0,miss-inter],selected_fourth=changed4,
               omitted_fourth=[0,0,b-low_b-miss+inter-z5-changed4[2]],fifth=[0,0,z5])
    assert [sum(i) for i in zip(*parts.values())]==[n,a,b]
    sq={k:(z-2*e*y+e*e*x)/(256*n) for k,(x,y,z) in parts.items()}
    assert min(sq.values())>=0 and sum(sq.values())==eta2
    assert sqrt(sq['selected_fourth']+sq['omitted_fourth'])==result['components']['fourth']
    assert sqrt(sum(list(sq.values())[:5]))==result['components']['through_third']
    out={k:dict(eta=sqrt(v),fraction=float(v/eta2),moments=list(map(str,parts[k]))) for k,v in sq.items()}
    return dict(raw_rows=[list(map(str,row)) for row in rows],parts=out,
                unchanged_if_omitted_fourth_removed=sqrt(eta2-sq['omitted_fourth']),
                unchanged_if_both_omitted_removed=sqrt(eta2-sq['omitted_fourth']-sq['omitted_third']),
                fraction_of_omitted_fourth_squared_needed_if_rest_fixed=float((eta2-F(1,100))/sq['omitted_fourth']))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    def read(name):return json.loads((folder/name).read_text())
    rows=[list(map(int,l.split())) for l in (folder/'profile.txt').read_text().splitlines()]
    data=split(read('joint/joint.json'),read('checks.json'),rows)
    (folder/'breakdown.json').write_text(json.dumps(data,indent=2)+'\n')
    for label,p in data['parts'].items():print(label,p['eta'],p['fraction'])
    for k in list(data)[2:]:print(k,data[k])
