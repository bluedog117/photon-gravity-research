"""Independent checks of momentum, curved probes, physical operators and bounds."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
from fractions import Fraction

import numpy as np
from geometry import PAIRS, curvature, make_model, translated
from lower import run as lower_bound
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import eigsh
from solve import load_hops


def absmax(a):
    return float(np.max(np.abs(a), initial=0))


def chars(L, k):
    t = np.arange(L**3)
    cells = np.array([t % L, t // L % L, t // (L * L)]).T
    roots = np.array([1, -1j, -1, 1j])
    return roots[(cells @ np.array(k) * (4 // L)) % 4]


def projection(images, phases):
    """Each orbit contributes one column if its stabilizer has trivial character."""
    rows = []
    cols = []
    amps = []
    dim = 0
    for row in images:
        unique, first, inv = np.unique(row, return_index=True, return_inverse=True)
        if not np.array_equal(phases[first][inv], phases):
            continue
        rows.append(unique)
        cols.append(np.full(len(unique), dim))
        amps.append(phases[first] / np.sqrt(len(unique)))
        dim += 1
    return coo_matrix(
        (np.concatenate(amps), (np.concatenate(rows), np.concatenate(cols))),
        shape=(int(images.max()) + 1, dim),
    ).tocsr()


def test_projection(d, L):
    V = L**3
    images = np.fromfile(d / "images.bin", "<i4").reshape(-1, V)
    dg = np.fromfile(d / "diag.bin", "<i4").reshape(-1, 3)
    h = (load_hops(d, len(dg)) + diags(dg[:, 0], dtype=np.int32)).tocsr() / 16
    qs = {"Gamma": (0, 0, 0), "R": (L // 2,) * 3}
    if L == 4:
        qs.update(Kstar=(2, 2, 1), minusKstar=(2, 2, -1))
    stats = {}
    refproj = None
    for name, k in qs.items():
        ph = chars(L, k)
        u = projection(images, ph)
        g = u.getH() @ u - eye(u.shape[1], format="csr")
        hu = h @ u
        hk = u.getH() @ hu
        err = absmax((hu - u @ hk).data)
        herm = absmax((hk - hk.getH()).data)
        assert err < 4e-12 and herm < 4e-12 and absmax(g.data) < 1e-13
        characters = []
        for a in (1, L, L * L):
            t = np.arange(V)
            sh = t - ((t // a % L) == L - 1) * a * L + a
            tr = np.empty(len(dg), int)
            tr[images.ravel()] = images[:, sh].ravel()
            # (T_a U)[tr[i]] = U[i] and T_a U = exp(+i K.a) U.
            characters.append(absmax((u[tr] - ph[a] * u).data))
        assert max(characters) < 1e-14
        rec = dict(
            dimension=u.shape[1],
            orthonormal_error=absmax(g.data),
            intertwining_error=err,
            hermiticity_error=herm,
            translation_errors=characters,
        )
        if name == "Kstar":
            refproj = u
        if name == "minusKstar":
            rec["conjugate_error"] = absmax((u - refproj.conj()).data)
            assert rec["conjugate_error"] == 0
        if L == 2:
            ev, y = eigsh(
                hk.real,
                k=1,
                which="SA",
                v0=np.random.default_rng(602).normal(size=hk.shape[0]),
                tol=3e-13,
            )
            vec = u.real @ y[:, 0]
            rec["energy"] = float(ev[0])
            if name == "R":
                target = d / "R.selected.vec"
                vec.astype("<f8").tofile(target)
                (d / "jobs.txt").write_text(f"R.selected 0 {ev[0]:.17g}\n")
        stats[name] = rec
    return stats


def folded_stencils():
    """On a two-site axis both neighbors have the same digit; use their collected stencil."""
    out = np.zeros((6, 6, 8), int)
    ci = {tuple(sorted(p)): i for i, p in enumerate(PAIRS)}
    for a, b, c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        A, B, C = 1 << a, 1 << b, 1 << c
        ab = ci[tuple(sorted((a, b)))]
        bc = ci[tuple(sorted((b, c)))]
        ac = ci[tuple(sorted((a, c)))]
        out[c, a, [0, B]] = 2
        out[c, b, [0, A]] = 2
        out[c, ab, [0, A, B, A ^ B]] = -1
        out[bc, a, [0, B, C, B ^ C]] = 2
        out[bc, ab, [0, A, C, A ^ C]] = -1
        out[bc, ac, [0, A, B, A ^ B]] = -1
        out[bc, bc, [0, A]] = 2
    return out.reshape(6, 48) % 3


def test_model(d, L):
    S, Q, rho, cells, hops, constant = make_model((L,) * 3)
    n = L**3
    rng = np.random.default_rng(6262)
    digits = rng.integers(0, 3, (32, 6 * n))
    unit = 2 * np.pi / 3
    cos = lambda f: np.cos(unit * (digits @ f.T % 3))
    sin = lambda f: np.sin(unit * (digits @ f.T % 3))
    direct = 3 * np.sum(1 - cos(S), axis=1)
    for cell in cells:
        for a in range(3):
            direct += 0.75 * (1 - cos(rho[cell, a, a]))
        for a, b in PAIRS[3:]:
            direct += 0.75 * sin(rho[cell, a, b]) * sin(rho[cell, b, a])
    phases = (digits @ np.array(list(hops)).T) % 3
    fourier = (constant + np.exp(1j * unit * phases) @ np.array(list(hops.values()))) / 16
    error = absmax(direct - fourier)
    assert error < 1e-10
    for v, c in hops.items():
        assert hops[tuple(-np.array(v) % 3)] == c
    raw = np.memmap(d / "raw.bin", mode="r", dtype="<u8").reshape(-1, 6, 2)
    ii = rng.choice(len(raw), 192, replace=False)
    p = raw[ii]
    codes = ((p[:, :, 0, None] >> np.arange(n, dtype=np.uint64)) & 1) + 2 * (
        (p[:, :, 1, None] >> np.arange(n, dtype=np.uint64)) & 1
    )
    dg = np.memmap(d / "diag.bin", mode="r", dtype="<i4").reshape(-1, 3)[ii]
    curves = curvature(L)
    worst = 0.0
    if L == 2:
        assert np.array_equal(curves, folded_stencils())
    for i, seed in enumerate([np.zeros(6 * n, int), curves[0], curves[3]]):
        x = (codes.astype(np.int64).reshape(len(ii), -1) + seed) % 3
        penalties = 1 - np.cos(unit * x.reshape(-1, 6, n))
        trace = 1 - np.cos(unit * (x.reshape(-1, 6, n)[:, :3].sum(axis=1) % 3))
        charge = 1 - np.cos(unit * (x @ Q.T % 3))
        real = (
            constant / 16
            + 3 * (charge.sum(axis=1) + penalties[:, :3].sum(axis=(1, 2)))
            + 6 * penalties[:, 3:].sum(axis=(1, 2))
            - 1.5 * trace.sum(axis=1)
        )
        worst = max(worst, absmax(real - dg[:, i] / 16))
    assert worst < 1e-10
    return dict(
        clock_grid_fourier_samples=len(digits),
        fourier_error=error,
        cos_diagonal_samples_per_center=len(ii),
        cosine_diagonal_error=worst,
        reverse_hop_mismatches=0,
        curvature_charge_error=int((Q @ curves.T % 3).max()),
        two_site_folded_stencils_match=bool(np.array_equal(curves, folded_stencils()))
        if L == 2
        else None,
    )


def test_probe(L=4):
    """Apply the actual complex Fourier probe to a small nontrivial Gamma state."""
    _, _, _, _, hops, _ = make_model((L,) * 3)
    V = L**3
    cells = [(r % L, r // L % L, r // L**2) for r in range(V)]
    c = curvature(L).astype("u1")
    first = np.array(next(iter(hops)), dtype="u1")
    orbit = {translated(first, L, t).tobytes() for t in cells}
    basis = [(np.zeros(6 * V, dtype="u1"), 0.8)] + [
        (np.frombuffer(a, "u1"), 0.6 / np.sqrt(len(orbit))) for a in sorted(orbit)
    ]

    def probe(k, tag):
        phase = chars(L, k)
        operator = {}
        ans = {}
        for j, t in enumerate(cells):
            for comp, sign in [(0, 1), (1, -1)] if tag == "plus" else [(3, 1)]:
                vec = translated(c[comp], L, t)
                for orientation in [1, -1]:
                    s = vec if orientation == 1 else (3 - vec) % 3
                    w = phase[j] * sign * orientation / (2j * np.sqrt(V * (2 if tag == "plus" else 1)))
                    operator[s.tobytes()] = w
                    for x, v in basis:
                        destination = ((s + x) % 3).tobytes()
                        ans[destination] = ans.get(destination, 0j) + v * w
        return operator, ans

    stats = {}
    for name, k in [("R", (2, 2, 2)), ("Kstar", (2, 2, 1))]:
        for tag in ["plus", "cross"]:
            o, y = probe(k, tag)
            om, _ = probe(tuple(-a for a in k), tag)
            adj = max(
                abs(om[((3 - np.frombuffer(s, "u1")) % 3).tobytes()] - v.conjugate())
                for s, v in o.items()
            )
            norm = sum(abs(v) ** 2 for v in y.values())
            terr = 0.0
            for i, t in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
                ph = chars(L, k)[L**i]
                terr = max(
                    terr,
                    max(
                        abs(y[translated(np.frombuffer(s, "u1"), L, t).tobytes()] - ph * v)
                        for s, v in y.items()
                    ),
                )
            assert adj == 0 and terr < 1e-14 and abs(norm - 0.5) < 1e-11
            stats[name + "_" + tag] = dict(
                adjoint_error=adj,
                translation_error=terr,
                norm_squared=float(norm),
                signed_centers=len(o),
                source_sample_states=len(basis),
            )
    return stats


def bounds(d, certificate=None):
    # Use the same positive witness on all replays. Its integer certificate
    # remains valid independent of eigensolver tolerances or BLAS versions.
    lo, w = lower_bound(4, certificate)
    label = np.fromfile(d / "ground.labels", "<i4")
    _, reps, m = np.unique(label, return_index=True, return_counts=True)
    iw = np.fromfile(d / "ground2.selected.iw", "<i8")
    assert np.array_equal(iw, iw[reps][label])
    t = load_hops(d, len(label))
    dg = np.fromfile(d / "diag.bin", "<i4").reshape(-1, 3)[:, 0]
    rowbound = int(np.max(np.asarray(abs(t).sum(axis=1)).ravel() + abs(dg)))
    assert rowbound * int(np.max(abs(iw))) < 2**63
    hvec = t.astype(np.int64) @ iw + dg.astype(np.int64) * iw
    assert np.array_equal(hvec, hvec[reps][label])
    norm = sum(int(n) * int(x) ** 2 for n, x in zip(m, iw[reps]))
    num = sum(int(n) * int(x) * int(y) for n, x, y in zip(m, iw[reps], hvec[reps]))
    upper = Fraction(num, 16 * norm)
    lo.update(
        global_upper_exact=str(upper),
        global_upper_display=float(upper),
        upper_trial_integer_max=int(np.max(abs(iw))),
        upper_trial_orbits=len(reps),
    )
    assert float(upper) > lo["global_lower_display"]
    return lo, w
