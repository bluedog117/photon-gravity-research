"""Restricted Bloch test with actual intercell paths, using exact integer matrix elements."""

import json
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction

import numpy as np
from geometry import curvature, encoded, make_model, translated


def prepare(root, paths):
    """Choose a minimal sum of bare diagonal energies among orderings of each given word."""
    _, q, _, cells, terms, constant = make_model((4,) * 3)
    permutations = np.loadtxt(root / "cubic.perms", skiprows=1, dtype=int)
    subgroup = [np.argsort(p) for p in permutations if p[2 * 64] // 64 == 2]
    assert len(subgroup) == 16
    reports = {}
    for tag, example in paths["constructive_examples"].items():
        seed = curvature(4)[example["component_a"]]
        ids = example["hop_indices"]
        hops = np.array(list(terms))[ids]
        length = len(hops)
        mask = (np.arange(1 << length)[:, None] >> np.arange(length)) & 1
        raw = (seed - mask @ hops) % 3
        assert np.array_equal(raw[-1], translated(seed, 4, (0, 0, 1)))
        charge = np.count_nonzero(raw @ q.T % 3, axis=1)
        x = raw.reshape(-1, 6, 64)
        site = np.count_nonzero(x[:, :3], axis=(1, 2))
        face = np.count_nonzero(x[:, 3:], axis=(1, 2))
        trace = np.count_nonzero(x[:, :3].sum(axis=1) % 3, axis=1)
        diag = constant + 72 * (charge + site) + 144 * face - 36 * trace
        best = [(0, [])]
        for bits in range(1, 1 << length):
            best.append(
                min(
                    (best[bits ^ (1 << j)][0] + int(diag[bits]), best[bits ^ (1 << j)][1] + [j])
                    for j in range(length)
                    if (bits >> j) & 1
                )
            )
        order = best[-1][1]
        chain = np.cumsum([1 << j for j in order])
        # Each end is already represented by its full two-hop trial. Complete
        # the new middle vertices under charge reversal and the z-axis group.
        reps = {}
        for k in chain[2:-3]:
            for p in subgroup:
                for sign in (1, -1):
                    v = (sign * raw[k, p] % 3).astype("u1")
                    orbit = {translated(v, 4, t).tobytes() for t in cells}
                    assert len(orbit) == 64
                    key = min(orbit)
                    if key not in reps:
                        reps[key] = encoded(np.frombuffer(key, "u1"))
        np.asarray([reps[s] for s in sorted(reps)], dtype="<u8").tofile(root / "s4" / (tag + ".bridge"))
        reports[tag] = dict(
            ordered_subtracted_hops=[ids[j] for j in order],
            bare_diagonal=(diag[chain] / 16).tolist(),
            added_orbits=len(reps),
            dimension=1 + len(reps),
        )
    return reports


def real_form(matrix):
    """Map a Gaussian integer matrix to its doubled, real symmetric representation."""
    n = len(matrix)
    result = [[0] * (2 * n) for _ in range(2 * n)]
    for i, row in enumerate(matrix):
        for j, (a, b) in enumerate(row):
            assert row[j] == (matrix[j][i][0], -matrix[j][i][1])
            result[i][j] = result[n + i][n + j] = a
            result[i][n + j] = -b
            result[n + i][j] = b
    return result


def solve_one(h, b, norm, precision):
    # The parent amplitude is fixed to one, with real phase. The omitted
    # imaginary parent equation is checked directly after solving.
    with localcontext() as ctx:
        ctx.prec = precision
        m = len(h) // 2
        free = [i for i in range(2 * m) if i not in (0, m)]
        hh = [[(j, D(a)) for j, a in enumerate(row) if a] for row in h]
        bb = [[(j, D(a)) for j, a in enumerate(row) if a] for row in b]

        def dot(row, vector):
            return sum((a * vector[j] for j, a in row), D(0))

        x = [D(0)] * (2 * m)
        x[0] = D(1)
        lam0 = D(h[0][0]) / norm
        lam = lam0
        threshold = D(10) ** (12 - precision)
        for step in range(200):
            for i in free:
                cut = sum((a * x[j] for j, a in hh[i] if j != i), D(0))
                x[i] = -cut / (D(h[i][i]) - lam)
            lam = dot(hh[0], x) / norm
            residual = [dot(hh[i], x) - lam * x[i] * (norm if i in (0, m) else 1) for i in range(2 * m)]
            size = D(norm) + sum(x[i] ** 2 for i in free)
            err2 = sum(r * r / (norm if i in (0, m) else 1) for i, r in enumerate(residual)) / size
            if err2 < threshold**2:
                break
        else:
            raise RuntimeError("projected iteration failed")
        moment = sum(x[i] * dot(bb[i], x) for i in range(2 * m)) / size
        eta = (moment - lam * lam).sqrt() / 16
        # Integer reevaluation in the non-normalized parent basis gives
        # independent residual bounds even for splittings below double precision.
        trial = [int((z * 10**precision).to_integral_value()) for z in x]
        gram = [norm if i in (0, m) else 1 for i in range(2 * m)]
        hn = [sum(a * y for a, y in zip(row, trial)) for row in h]
        bn = [sum(a * y for a, y in zip(row, trial)) for row in b]
        nn = sum(a * y * y for a, y in zip(gram, trial))
        first = sum(a * y for a, y in zip(hn, trial))
        second = sum(a * y for a, y in zip(bn, trial))
        projected = sum((norm // z) * a * a for z, a in zip(gram, hn))
        eta2 = Fraction(nn * second - first**2, 256 * nn**2)
        rr2 = Fraction(nn * projected - norm * first**2, 256 * norm * nn**2)
        assert 0 <= rr2 < Fraction(1, 10 ** (2 * (precision - 13)))
        assert abs(Fraction(lam / 16) - Fraction(first, 16 * nn)) < Fraction(1, 10 ** (precision - 12))
        assert abs(Fraction(eta) ** 2 - eta2) < Fraction(1, 10 ** (precision - 12))
        return dict(
            energy=str(lam / 16),
            shift_from_frozen_parent=str((lam - lam0) / 16),
            projected_residual=str(err2.sqrt() / 16),
            full_residual=str(eta),
            parent_fraction=str(D(norm) / size),
            iterations=step + 1,
            integer_checked_projected_residual_upper=f"1e-{precision - 13}",
        )


def run(root, reports):
    d = root / "s4"
    moments = json.loads((d / "moments.json").read_text())["states"]
    for tag, report in reports.items():
        base = {k: int(v) for k, v in moments[tag + "2.selected"].items()}
        copies = 4 if tag == "plus" else 2
        norm = copies * base["norm"]
        first = base["first16"] * copies
        second = (
            base["inside_second256"] + base["outside_second256"] - base["cross_second256"]
        ) * copies
        n = report["dimension"]
        entries = [
            list(map(int, line.split())) for line in (d / (tag + ".entries")).read_text().splitlines()
        ]
        diffs = []
        for k, name in enumerate(["R", "Kstar"]):
            h = [[(0, 0)] * n for _ in range(n)]
            b = [[(0, 0)] * n for _ in range(n)]
            h[0][0] = (first, 0)
            b[0][0] = (second, 0)
            for q, i, j, a1, a2, b1, b2 in entries:
                if q != k:
                    continue
                h[i][j] = (a1, a2)
                b[i][j] = (b1, b2)
                if j == 0:
                    h[0][i] = (a1, -a2)
                    b[0][i] = (b1, -b2)
            hh = real_form(h)
            bb = real_form(b)
            scale = np.ones(2 * n)
            scale[0] = scale[n] = 1 / np.sqrt(float(norm))
            unit_h = np.array(hh, dtype=float) * scale[:, None] * scale[None, :] / 16
            unit_b = np.array(bb, dtype=float) * scale[:, None] * scale[None, :] / 256
            slack = np.linalg.eigvalsh(unit_b - unit_h @ unit_h)
            assert slack.min() > -1e-8
            low = solve_one(hh, bb, norm, 55)
            high = solve_one(hh, bb, norm, 80)
            high["minimum_exterior_gram_eigenvalue"] = float(slack.min())
            delta = abs(D(low["energy"]) - D(high["energy"]))
            assert delta < D("1e-39") and D(high["parent_fraction"]) > D("0.99")
            high["precision_repeat_difference"] = str(delta)
            report[name] = high
            diffs.append(D(high["energy"]))
        with localcontext() as ctx:
            ctx.prec = 75
            report["Kstar_minus_R"] = str(diffs[1] - diffs[0])
    return reports
