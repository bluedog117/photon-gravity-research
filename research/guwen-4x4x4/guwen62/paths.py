"""Certify how far apart the Fourier probe centers are in the physical hopping graph."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from geometry import curvature, make_model, translated


def run(path, cap):
    path = Path(path)
    table = np.loadtxt(path, dtype=int)
    assert table.shape == (640, 5)
    _, _, _, _, terms, _ = make_model((4,) * 3)
    hops = np.array(list(terms), dtype=np.int16)
    indices = {v.tobytes(): i for i, v in enumerate(hops)}
    inv = [indices[(-v % 3).tobytes()] for v in hops]
    curves = curvature(4)
    seeds = defaultdict(list)

    def cells(t):
        return (t % 4, t // 4 % 4, t // 16)

    for line in Path(str(path) + ".seeds").read_text().splitlines():
        a, *word = map(int, line.split())
        assert np.array_equal(hops[word].sum(axis=0) % 3, curves[a])
        seeds[a].append(word)

    def canonical_word(first, second):
        count = Counter()
        for i in first + second:
            j = min(i, inv[i])
            count[j] += 1 if i == j else -1
        return sorted(i if count[i] % 3 == 1 else inv[i] for i in count if count[i] % 3)

    examples = {}
    bounds = {}
    for tag, comp in [("plus", [0, 1]), ("cross", [3])]:
        inter = [list(map(int, row)) for row in table if row[0] in comp and row[3] != 0]
        lower = min(row[4] for row in inter)
        assert lower >= 8
        short = None
        for a, b, sign, t, verified in inter:
            if cells(t)[2] == 0:
                continue
            target = (curves[a] - sign * translated(curves[b], 4, cells(t))) % 3
            for w1 in seeds[a]:
                for w2 in seeds[b]:
                    word = canonical_word(
                        w1,
                        [
                            indices[((-sign * translated(hops[i], 4, cells(t))) % 3).tobytes()]
                            for i in w2
                        ],
                    )
                    assert np.array_equal(hops[word].sum(axis=0) % 3, target)
                    assert len(word) >= verified
                    if short is None or len(word) < len(short["hop_indices"]):
                        short = dict(
                            component_a=a,
                            component_b=b,
                            relative_sign=sign,
                            cell_displacement=cells(t),
                            hop_indices=word,
                            lower=verified,
                        )
        closest_z = min(row[4] for row in inter if cells(row[3])[2])
        bounds[tag] = dict(
            all_intercell_lower=lower,
            nonzero_z_lower=closest_z,
            nonzero_z_upper=len(short["hop_indices"]),
            intercell_ordered_comparisons=len(inter),
        )
        examples[tag] = short
    same = [row.tolist() for row in table if row[3] == 0 and 0 < row[4] <= cap]
    other = [row.tolist() for row in table if row[3] != 0 and row[4] <= cap]
    assert all(row[4] >= 6 for row in same)
    assert [row for row in same if row[4] == 6] == [[3, 3, -1, 0, 6]]
    return dict(
        exhaustive_depth=cap,
        ordered_comparisons=len(table),
        same_cell_nondiagonal_reached=same,
        intercell_reached=other,
        bounds=bounds,
        constructive_examples=examples,
        origin_shortest_word_counts={str(k): len(v) for k, v in seeds.items()},
    )
