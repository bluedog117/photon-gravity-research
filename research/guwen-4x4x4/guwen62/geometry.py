"""Original compact Hamiltonian and curvature stencils for cubic lattices."""

import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
from model import PAIRS, make_model


def curvature(L):
    """Six origin stencils from Sec. V.3, Eq. (47) and the following display."""
    fields = np.zeros((6, 6, L, L, L), dtype=np.int64)
    idx = {tuple(sorted(p)): j for j, p in enumerate(PAIRS)}
    eye = np.eye(3, dtype=int)
    zero = np.zeros(3, dtype=int)

    def put(target, comp, cell, value):
        x, y, z = (cell % L).tolist()
        fields[target, idx[tuple(sorted(comp))], z, y, x] += value

    for a, b, c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        A, B, C = eye[[a, b, c]]
        for first, second in ((a, b), (b, a)):
            for delta, coeff in ((-1, 1), (0, 2), (1, 1)):
                put(c, (first, first), delta * eye[second], coeff)
        for u, v in product((0, -1), repeat=2):
            put(c, (a, b), u * A + v * B, -1)
        target = idx[tuple(sorted((b, c)))]
        for u, v in product((0, 1), repeat=2):
            put(target, (a, a), u * B + v * C, 2)
        for u, v in product((0, -1), (0, 1)):
            put(target, (a, b), u * A + v * C, -1)
            put(target, (a, c), u * A + v * B, -1)
        for cell, coeff in ((A, 1), (-A, 1), (zero, 2)):
            put(target, (b, c), cell, coeff)
    return fields.reshape(6, -1) % 3


def translated(v, L, t):
    x, y, z = t
    return np.roll(v.reshape(6, L, L, L), (z, y, x), axis=(1, 2, 3)).ravel()


def reduced(rows):
    mat = np.asarray(rows, dtype=np.int16).copy() % 3
    rank = 0
    pivots = []
    for j in range(mat.shape[1]):
        nz = np.flatnonzero(mat[rank:, j])
        if not len(nz):
            continue
        i = rank + int(nz[0])
        mat[[rank, i]] = mat[[i, rank]]
        mat[rank] = mat[rank] * mat[rank, j] % 3
        factors = mat[:, j].copy()
        factors[rank] = 0
        mat = (mat - factors[:, None] * mat[rank]) % 3
        pivots.append(j)
        rank += 1
    return mat[:rank], pivots


def encoded(v):
    return [
        (sum(1 << int(i) for i in np.flatnonzero(row == b))) for row in v.reshape(6, -1) for b in (1, 2)
    ]


def prepare(L, dir):
    S, Q, rho, cells, terms, const = make_model((L,) * 3)
    shifts = curvature(L)
    assert not np.any(Q @ shifts.T % 3)
    dirs = np.array(list(terms))
    rankbase, piv = reduced(dirs)
    syndrome = (shifts - shifts[:, piv] @ rankbase) % 3
    tr = lambda v, t: translated(v, L, t)
    unique_curv_labels = []
    for s in shifts:
        lab = set()
        for t in cells:
            y = tr(s, t)
            r = (y - y[piv] @ rankbase) % 3
            lab.add(bytes(r.astype("u1")))
        unique_curv_labels.append(len(lab))
    with (dir / f"model{L}.dat").open("w") as f:
        print(L, len(terms), len(Q), const, file=f)
        for t, c in terms.items():
            print(c, *encoded(np.array(t)), file=f)
        for q in Q:
            print(*encoded(q % 3), file=f)
        for sh in shifts:
            print(*encoded(sh), file=f)
    return dict(
        sites=L**3,
        trits=6 * L**3,
        directed_hops=len(terms),
        rank=len(piv),
        curvature_labels=[int(np.count_nonzero(x)) for x in syndrome],
        distinct_translated_curvature_labels=unique_curv_labels,
        vector_constraint_curvature_error=0,
        constant16=const,
    )


if __name__ == "__main__":
    import json

    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True, parents=True)
    for L in (2, 4):
        print(L, json.dumps(prepare(L, root)), flush=True)
