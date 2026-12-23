"""A global energy lower bound using translated local terms and a Fourier-space comparison."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
from collections import defaultdict
from fractions import Fraction as F
from math import lcm

import numpy as np
from geometry import PAIRS, make_model, reduced, translated
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh


def origin_hops(S, rho):
    origin = (0, 0, 0)
    out = [(S[0], -24)]
    for a in range(3):
        out.append((rho[origin, a, a], -6))
    for a, b in PAIRS[3:]:
        u, v = rho[origin, a, b], rho[origin, b, a]
        out.extend([(u - v, 3), (u + v, -3)])
    return out


def run(L, witness_file=None):
    S, Q, rho, cells, hops, constant = make_model((L,) * 3)
    site_count = L**3
    terms = origin_hops(S, rho)
    raw = np.array([a for a, c in terms]) % 3
    basis, pivots = reduced(raw)
    coordinates = raw[:, pivots]
    assert np.array_equal(coordinates @ basis % 3, raw)
    full = {}
    for a, c in terms:
        for t in cells:
            b = translated(a, L, t)
            for sign in (1, -1):
                k = tuple(sign * b % 3)
                assert k not in full
                full[k] = c
    assert full == hops
    forms = np.vstack((np.eye(6 * site_count, dtype=int), Q))
    weights = [36] * (3 * site_count) + [144] * (3 * site_count) + [72] * len(Q)
    multiplicities = np.zeros(len(forms), int)
    for t in cells:
        translated_h = np.array([translated(a, L, t) for a in raw])
        multiplicities += np.any(forms @ translated_h.T % 3, axis=1)
    projected = forms @ basis.T % 3
    allocated = defaultdict(F)
    for row, m, a in zip(projected, multiplicities, weights):
        if np.any(row):
            assert m
            k = min(tuple(row), tuple(-row % 3))
            allocated[k] += F(a, int(m))
    # In Fourier coordinates of the span of the ten directions, the
    # zero-offset comparison has nonpositive real off-diagonal elements.
    den = lcm(*(3 * v.denominator for v in allocated.values()))
    n = 3 ** len(basis)
    index = np.arange(n, dtype=np.int32)
    powers = 3 ** np.arange(len(basis), dtype=np.int32)
    digits = (index[:, None] // powers) % 3
    dg = np.array(
        sum(int(2 * a * den / 3) for a in allocated.values())
        + sum(
            c * den * np.where(digits @ coordinates[j] % 3 == 0, 2, -1)
            for j, (_, c) in enumerate(terms)
        ),
        dtype="<i8",
    )
    rows = []
    cols = []
    values = []
    for form, a in allocated.items():
        for sign in (1, -1):
            col = ((digits + sign * np.array(form, dtype=np.int32)) % 3) @ powers
            rows.append(index)
            cols.append(col)
            values.append(np.full(n, -int(a * den / 3), dtype=np.int64))
    h = (
        coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
        ).tocsr()
        + diags(dg, dtype=np.int64).tocsr()
    )
    assert (h - h.T).nnz == 0 and np.all(h.diagonal() == dg)
    if witness_file is None:
        _, v = eigsh(h.astype(float) / (16 * den), k=1, which="SA", v0=np.ones(n), tol=5e-13, ncv=30)
        v = abs(v[:, 0])
        assert v.min() > 0
        w = np.rint(v / v.max() * (1 << 32)).astype(np.int64)
    else:
        w = np.load(witness_file, allow_pickle=False).astype(np.int64)
    assert len(w) == n and np.all(w > 0)
    # int64 matrix-vector products are provably free of overflow.
    row_norm = np.asarray(abs(h).sum(axis=1)).ravel()
    assert int(row_norm.max()) * int(w.max()) < 2**63
    hw = h @ w
    lower = min(F(int(v), 16 * den * int(a)) for v, a in zip(hw, w))
    bound = F(constant, 16) + site_count * lower
    return dict(
        local_rank=len(basis),
        local_dimension=n,
        terms_per_cell=len(terms),
        dropped_nonnegative_conserved_forms=int((multiplicities == 0).sum()),
        projected_unsigned_forms=len(allocated),
        local_lower=str(lower),
        global_lower_exact=str(bound),
        global_lower_display=float(bound),
        maximum_integer_row_sum=int(row_norm.max()),
        positive_witness_min=int(w.min()),
        integer_matrix_scale_16H=den,
    ), w


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    work = Path(sys.argv[1])
    answer, w = run(4)
    print(answer, flush=True)
    np.save(work / "lower-witness.npy", w, allow_pickle=False)
    (work / "lower.json").write_text(json.dumps(answer, indent=2) + "\n")
