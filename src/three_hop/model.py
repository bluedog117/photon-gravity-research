"""Gu--Wen N-type compact lattice model, arXiv:0907.1203v3, V and VII.

L-basis, n_G=3; tilde U1=U2=J=g=1. Components xx,yy,zz,xy,yz,zx.
Face (a,b) at integer cell r means r+(e_a+e_b)/2. Site index x+2y+4z.
No continuum expansion and no H_U=0 projection.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
import json
import numpy as np

PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]


def geometry(L=(2, 2, 2)):
    nsites = int(np.prod(L))
    nvar = 6 * nsites
    cells = list(product(*[range(x) for x in L]))
    pair_index = {tuple(sorted(p)): i for i, p in enumerate(PAIRS)}

    def index(r, a, b):
        x, y, z = [int(r[i]) % L[i] for i in range(3)]
        return pair_index[tuple(sorted((a, b)))] * nsites + x + L[0] * (y + L[1] * z)

    def row(terms):
        v = np.zeros(nvar, dtype=np.int64)
        for r, a, b, coeff in terms:
            v[index(r, a, b)] += coeff
        return v

    e = np.eye(3, dtype=int)
    scalar, vector, rho = [], [], {}
    for rt in cells:
        r = np.array(rt)
        eta = []
        for a in range(3):
            for b in range(3):
                if a != b:
                    eta.extend([(r+e[a], b, b, 1), (r-e[a], b, b, 1), (r, b, b, 2)])
        for a, b in PAIRS[3:]:
            for da, db in product((0, -1), repeat=2):
                eta.append((r+da*e[a]+db*e[b], a, b, -1))
        scalar.append(row(eta))
        for a in range(3):
            q = [(r, a, a, 1), (r+e[a], a, a, 1)]
            for b in range(3):
                if b != a:
                    q.extend([(r, a, b, 1), (r-e[b], a, b, 1)])
            vector.append(row(q))
        for a, b, c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
            rho[rt,a,a] = row([(r+e[b],c,a,1),(r,c,a,1),
                               (r+e[c],a,b,-1),(r,a,b,-1)])
            rho[rt,a,b] = row([(r,c,b,-1),(r-e[b],c,b,-1),
                               (r+e[c],b,b,2),(r,b,b,2)])
            rho[rt,a,c] = row([(r+e[b],c,c,-2),(r,c,c,-2),
                               (r,b,c,1),(r-e[c],b,c,1)])
    return np.array(scalar), np.array(vector), rho, cells


def bits(v):
    v = np.asarray(v) % 3
    return tuple(sum(1 << int(i) for i in np.flatnonzero(v == k)) for k in (1, 2))


def make_model(L=(2, 2, 2)):
    S, Q, rho, cells = geometry(L)
    t = defaultdict(int)  # exact coefficients in units of 1/16
    const16 = 16 * 3 * len(cells) + 12 * 3 * len(cells)

    def add(v, c):
        t[tuple(int(x) for x in (v % 3))] += c

    for v in S:
        add(v, -24)
        add(-v, -24)
    for r in cells:
        for a in range(3):
            add(rho[r,a,a], -6)
            add(-rho[r,a,a], -6)
        for a, b in PAIRS[3:]:
            u, v = rho[r,a,b], rho[r,b,a]
            # sin u sin v = (cos(u-v)-cos(u+v))/2
            for sign in (-1, 1):
                add(sign*(u-v), 3)
                add(sign*(u+v), -3)
    zero = (0,) * S.shape[1]
    const16 += t.pop(zero, 0)
    t = {k:v for k,v in sorted(t.items()) if v}
    return S, Q, rho, cells, t, const16


def rank_mod3(A):
    A = np.array(A, dtype=np.int64) % 3
    k = 0
    for c in range(A.shape[1]):
        nz = np.flatnonzero(A[k:, c])
        if len(nz) == 0:
            continue
        p = k + int(nz[0])
        A[[k,p]] = A[[p,k]]
        A[k] = A[k] * int(A[k,c]) % 3
        for r in range(A.shape[0]):
            if r != k:
                A[r] = (A[r] - A[r,c]*A[k]) % 3
        k += 1
        if k == len(A):
            break
    return k


def check_model():
    S,Q,rho,cells,t,const = make_model()
    rng = np.random.default_rng(52001)
    # Independent trig evaluation versus collected Weyl polynomial on exact clock angles.
    theta = 2*np.pi/3*rng.integers(0,3,(256,48))
    exact = 3*np.sum(1-np.cos(theta@S.T),axis=1)
    for r in cells:
        for a in range(3):
            exact += .75*(1-np.cos(theta@rho[r,a,a]))
        for a,b in PAIRS[3:]:
            exact += .75*np.sin(theta@rho[r,a,b])*np.sin(theta@rho[r,b,a])
    fourier = np.full(len(theta), const/16, dtype=complex)
    for v,c in t.items():
        fourier += c/16*np.exp(1j*(theta@np.array(v)))
    inverse_errors = sum(t.get(tuple((-np.array(v))%3)) != c for v,c in t.items())
    # Translation check implemented as explicit permutation of all 48 digits.
    translation_errors = 0
    site_xyz = [(s&1,(s>>1)&1,(s>>2)&1) for s in range(8)]
    for shift in range(8):
        perm = [8*c+(s^shift) for c in range(6) for s in range(8)]
        for v,c in t.items():
            w = tuple(np.array(v)[perm])
            translation_errors += t.get(w) != c
        qs={tuple(v%3) for v in Q}
        for q in Q:
            translation_errors += tuple((q%3)[perm]) not in qs
    omega=np.exp(2j*np.pi/3)
    Z=np.diag(omega**np.arange(3)); X=np.roll(np.eye(3),1,axis=0)
    result=dict(nvar=48,ntransitions=len(t),constant=const/16,
                transition_rank_mod3=rank_mod3(list(t)),
                scalar_vector_commutator_mod3_max=int(np.max((S@Q.T)%3)),
                inverse_pair_errors=inverse_errors,translation_term_errors=translation_errors,
                clock_weyl_error=float(np.max(np.abs(Z@X-omega*X@Z))),
                trig_fourier_error_max=float(np.max(np.abs(exact-fourier))))
    assert inverse_errors==translation_errors==0
    assert result['scalar_vector_commutator_mod3_max']==0
    assert result['trig_fourier_error_max'] < 1e-10
    return result


def write_model(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    S,Q,rho,cells,t,const=make_model()
    lines=[f'{len(t)} {len(Q)} {const}']
    records=[]
    for v,c in t.items():
        a,b=bits(v)
        lines.append(f'{a} {b} {c}')
        records.append(dict(digits=list(v),ones=a,twos=b,coefficient16=c))
    for q in Q:
        a,b=bits(q);lines.append(f'{a} {b}')
    (folder/'model.dat').write_text('\n'.join(lines)+'\n')
    data=dict(parameters=dict(n_G=3,L=[2,2,2],tilde_U1=1,tilde_U2=1,tilde_J=1,tilde_g=1),
              source='https://arxiv.org/html/0907.1203v3#S5',components=['xx','yy','zz','xy','yz','zx'],
              index='8*component+x+2*y+4*z; face anchored at r+(e_a+e_b)/2',
              constant16=const,transitions=records,Q=Q.tolist(),S=S.tolist(),checks=check_model())
    (folder/'model.json').write_text(json.dumps(data,indent=2)+'\n')
    return data['checks']


if __name__=='__main__':
    import sys
    print(json.dumps(write_model(sys.argv[1] if len(sys.argv)>1 else 'data'),indent=2))
