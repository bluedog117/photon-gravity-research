"""Rayleigh--Ritz solves in two complete hop balls about the optical seeds."""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import eigsh


def load_hops(d, n):
    triples = np.fromfile(d / "T.bin", "<i4").reshape(-1, 3)
    t = coo_matrix((triples[:, 2], (triples[:, 0], triples[:, 1])), shape=(n, n)).tocsr()
    t.eliminate_zeros()
    assert (t - t.T).nnz == 0
    return t


def invariant_matrix(t, diag16, labels):
    m = np.bincount(labels)
    assert m.min() > 0
    representatives = np.unique(labels, return_index=True)[1]
    assert np.array_equal(diag16, diag16[representatives][labels])
    n = len(labels)
    p = csr_matrix((np.ones(n, dtype=np.int32), (np.arange(n), labels)), shape=(n, len(m)))
    allrows = t @ p
    sub = allrows[representatives]
    assert (allrows - sub[labels]).nnz == 0
    s = sub.multiply(m[:, None]).tocsr()
    assert (s - s.T).nnz == 0
    c = sub.tocoo()
    h = coo_matrix((c.data * np.sqrt(m[c.row] / m[c.col]) / 16, (c.row, c.col)), shape=s.shape).tocsr()
    h = h + diags(diag16[representatives] / 16)
    anti = h - h.T
    assert not anti.nnz or abs(anti.data).max() < 1e-12
    return h, m


def run(d):
    info = json.loads((d / "shells.json").read_text())
    n = info["A2"]
    t = load_hops(d, n)
    diag = np.fromfile(d / "diag.bin", "<i4").reshape(n, 3)
    result = {}
    for level, ncut in [(1, info["A1"]), (2, n)]:
        record = {}
        tsmall = t[:ncut, :ncut]
        for j, tag in enumerate(("ground", "plus", "cross")):
            labels = np.fromfile(d / (tag + ".labels"), "<i4", count=ncut)
            h, m = invariant_matrix(tsmall, diag[:ncut, j], labels)
            num = min(8, len(m) - 1)
            solver = eigsh if len(m) > 150 else None
            if solver:
                val, vec = solver(
                    h,
                    k=num,
                    which="SA",
                    tol=3e-13,
                    v0=np.random.default_rng(6200 + j).normal(size=len(m)),
                    ncv=max(40, 4 * num + 1),
                )
                order = np.argsort(val)
                val, vec = val[order], vec[:, order]
            else:
                val, vec = np.linalg.eigh(h.toarray())
                val, vec = val[:num], vec[:, :num]
            rr = np.linalg.norm(h @ vec - vec * val, axis=0)
            assert rr.max() < 1e-8
            raw = vec[labels] / np.sqrt(m[labels, None])
            raw *= np.where(raw[0] >= 0, 1, -1)
            assert np.max(abs(raw.T @ raw - np.eye(num))) < 5e-11
            if tag == "ground":
                g = raw[:, 0].copy()
            dots = g @ raw
            choice = int(np.argmax(dots**2)) if tag != "ground" else 0
            record[tag] = dict(
                raw_dimension=ncut,
                point_dimension=len(m),
                lowest_ritz=float(val[0]),
                energies=val.tolist(),
                projected_solver_residuals=rr.tolist(),
                probe_trial_fractions=(dots**2).tolist(),
                selected_index=choice,
                lowest_has_largest_computed_weight=bool(choice == 0),
                selected_energy=float(val[choice]),
                selected_trial_fraction=float(dots[choice] ** 2),
            )
            np.ascontiguousarray(raw[:, choice], dtype="<f8").tofile(d / f"{tag}{level}.selected.vec")
            print(
                level,
                tag,
                len(m),
                "low",
                val[0],
                "main",
                choice,
                val[choice],
                dots[choice] ** 2,
                flush=True,
            )
        result[str(level)] = record
    (d / "ritz.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    run(Path(sys.argv[1]))
