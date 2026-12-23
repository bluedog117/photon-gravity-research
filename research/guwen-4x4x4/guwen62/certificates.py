"""Exact Rayleigh quotients, full residuals and finite-window response bounds."""

import json
from fractions import Fraction as F
from math import isqrt, sqrt

import numpy as np

TAGS = ("ground", "plus", "cross")


def prepare(d, output=None, published=None):
    """Store one integer per invariant orbit. The C++ action expands every orbit."""
    info = json.loads((d / "shells.json").read_text())
    frozen = np.load(published, allow_pickle=False) if published else {}
    result = {}
    for level in (1, 2):
        n = info["A" + str(level)]
        for tag in TAGS:
            k = f"{tag}{level}.selected"
            lab = np.fromfile(d / (tag + ".labels"), "<i4", count=n)
            reps = np.unique(lab, return_index=True)[1]
            v = np.fromfile(d / (k + ".vec"), "<f8")
            if k in frozen:
                w = frozen[k]
            else:
                w = np.rint(v[reps] / v[0] * (1 << 36)).astype("<i8")
            assert (
                w.shape == (len(reps),)
                and np.max(abs(w)) <= (1 << 36)
                and np.max(abs(w[lab] / (1 << 36) - v / v[0])) < 3e-9
            )
            w[lab].astype("<i8").tofile(d / (k + ".iw"))
            result[k] = w
    if output:
        np.savez_compressed(output, **result)
    if published:
        frozen.close()


def sqrt_bounds(x):
    scale = 10**15
    floor = isqrt(x.numerator * scale**2 // x.denominator)
    return F(floor, scale), F(floor + 1, scale)


def support_intervals(cert, bounds):
    """Enclose at least one full-H eigenvalue carrying trial-source weight."""
    result = {}
    for name in ("plus", "cross"):
        row = cert[name + "2.selected"]
        energy = F(row["energy_exact"])
        radius = sqrt_bounds(F(row["residual_squared_exact"]) / F(row["fraction_exact"]))[1]
        # In finite dimension a source orthogonal to this closed window would
        # imply a strict inequality ||(H-E)v|| > radius*|<source,v>|.
        low = energy - radius
        high = energy + radius
        ge = low - F(bounds["global_upper_exact"])
        gh = high - F(bounds["global_lower_exact"])
        assert ge > 0

        def rounded(a, b):
            return [float((a * 10**6 // 1) / 10**6), float(-((-b * 10**6) // 1) / 10**6)]

        result[name] = dict(
            radius_upper_exact=str(radius),
            total_energy_outward=rounded(low, high),
            relative_to_true_global_ground_outward=rounded(ge, gh),
        )
    return result


def certify(d):
    data = json.loads((d / "moments.json").read_text())["states"]
    records = {}
    for level in (1, 2):
        ground = np.fromfile(d / f"ground{level}.selected.iw", "<i8")
        for tag in TAGS:
            k = f"{tag}{level}.selected"
            raw = {j: int(a) for j, a in data[k].items()}
            n = raw["norm"]
            a = raw["first16"]
            b = raw["inside_second256"] + raw["outside_second256"] - raw["cross_second256"]
            E = F(a, 16 * n)
            eta2 = F(b * n - a * a, 256 * n * n)
            assert eta2 >= 0
            w = np.fromfile(d / (k + ".iw"), "<i8")
            lab = np.fromfile(d / (tag + ".labels"), "<i4", count=len(w))
            reps = np.unique(lab, return_index=True)[1]
            m = np.bincount(lab)
            # Every anchored stabilizer permutes translates of the Gamma state.
            assert np.array_equal(ground[reps][lab], ground)
            overlap = sum(int(size) * int(x) * int(y) for size, x, y in zip(m, ground[reps], w[reps]))
            p = F(overlap**2, n * int(data[f"ground{level}.selected"]["norm"]))
            assert 0 <= p <= 1
            # The spectral projector on [E-2,E+2] obeys ||(I-P)v||² <= eta²/4.
            # Resolve the normalized trial probe u parallel and orthogonal to v.
            # Integer square-root roundings make the printed weight lower bound exact.
            outside = min(F(1), eta2 / 4)
            x = sqrt_bounds(p * (1 - outside))[0] - sqrt_bounds((1 - p) * outside)[1]
            lower = max(F(0), x) ** 2
            lower_display = (lower.numerator * 10**8 // lower.denominator) / 10**8
            records[k] = dict(
                energy_exact=str(E),
                energy=float(E),
                residual_squared_exact=str(eta2),
                residual=sqrt(float(eta2)),
                fraction_exact=str(p),
                fraction=float(p),
                window_halfwidth=2,
                full_trial_source_window_weight_lower=lower_display,
            )
    return records
