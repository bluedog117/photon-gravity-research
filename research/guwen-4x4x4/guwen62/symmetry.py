"""Verify lattice generators and find the stabilizers of the anchored probes."""

from itertools import permutations, product
from pathlib import Path

import numpy as np
from geometry import PAIRS, curvature, make_model, translated


def key(item):
    return item[0], item[1].astype("<i4").tobytes()


def generate(group):
    n = len(group[0][1])
    identity = (1, np.arange(n))
    seen = {key(identity): identity}
    generators = []
    for s in group:
        if key(s) in seen:
            continue
        generators.append(s)
        frontier = list(seen.values())
        while frontier:
            a, p = frontier.pop()
            for b, q in generators:
                h = (a * b, p[q])
                k = key(h)
                if k not in seen:
                    seen[k] = h
                    frontier.append(h)
    assert set(seen) == {key(s) for s in group}
    return generators


def prepare(L, folder):
    _, Q, _, _, terms, _ = make_model((L,) * 3)
    shifts = curvature(L)
    ns = L**3
    lookup = {tuple(sorted(p)): j for j, p in enumerate(PAIRS)}
    grid = np.indices((L, L, L))[::-1].reshape(3, -1)
    tt = np.array(list(terms), dtype=np.uint8)
    coeff = np.array(list(terms.values()))

    def colored(t, c):
        return {(x.tobytes(), int(a)) for x, a in zip(np.ascontiguousarray(t), c)}

    original = colored(tt, coeff)
    qraw = (Q % 3).astype("u1")
    qset = set(map(bytes, qraw))
    all_permutations = []
    groups = [[], [], []]
    seeds = [np.zeros(6 * ns, int), shifts[0], shifts[3]]
    for axisperm in permutations(range(3)):
        for mirror in product((1, -1), repeat=3):
            inverse = []
            for a, b in PAIRS:
                comp = lookup[tuple(sorted((axisperm[a], axisperm[b])))]
                x = 2 * grid.copy()
                if a != b:
                    x[[a, b], :] += 1
                y = np.zeros_like(x)
                for i, j in enumerate(axisperm):
                    y[j] = mirror[i] * x[i]
                y = (y % (2 * L)) // 2
                inverse.extend((comp * ns + y[0] + L * y[1] + L * L * y[2]).tolist())
            p = np.argsort(inverse)
            all_permutations.append(inverse)
            assert (
                colored(tt[:, p], coeff) == original
                and set(map(bytes, np.ascontiguousarray(qraw[:, p]))) == qset
            )
            for ia, s in enumerate(seeds):
                for sign in (1, -1):
                    y = sign * s[p] % 3
                    if ia == 0:
                        groups[ia].append((sign, p))
                        continue
                    for move in product(range(L), repeat=3):
                        if np.array_equal(translated(y, L, move), s):
                            groups[ia].append((sign, translated(p, L, move)))
    # Include translations via their separate label map in the Gamma sector.
    for k in range(3):
        t = tuple(int(j == k) for j in range(3))
        lin = translated(np.arange(6 * ns), L, t)
        assert (
            colored(tt[:, lin], coeff) == original
            and set(map(bytes, np.ascontiguousarray(qraw[:, lin]))) == qset
        )
    with (folder / "cubic.perms").open("w") as f:
        print(len(all_permutations), file=f)
        for p in all_permutations:
            print(*p, file=f)
    results = {}
    for tag, all_symmetries in zip(("ground", "plus", "cross"), groups):
        gens = generate(all_symmetries)
        with (folder / f"{tag}.perms").open("w") as f:
            print(len(gens), file=f)
            for sign, p in gens:
                print(sign, *np.argsort(p).tolist(), file=f)
        results[tag] = dict(anchored_point_group=len(all_symmetries), verified_generators=len(gens))
    return results


if __name__ == "__main__":
    import sys

    print(prepare(int(sys.argv[1]), Path(sys.argv[2])))
