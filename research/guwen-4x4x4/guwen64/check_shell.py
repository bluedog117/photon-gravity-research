"""Compare third-shell diagonal elements with trigonometric matrix elements."""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "guwen62"))
from geometry import curvature, make_model, translated
from audit import chars


def verify(stage):
    _, q, _, _, hops, constant = make_model((4, 4, 4))
    for step, c in hops.items():
        assert hops[tuple(-np.asarray(step) % 3)] == c
    assert len(hops) == 1280 and max(map(abs, hops.values())) <= 24
    trits = np.memmap(stage/"third.bin", mode="r", dtype="<u8").reshape(-1, 6, 2)
    rng = np.random.default_rng(6404)
    indices = rng.choice(len(trits)*64, 512, replace=False)
    bits = trits[indices//64]
    pos = np.arange(64, dtype=np.uint64)
    data = ((bits[:, :, 0, None] >> pos) & 1) + 2 * ((bits[:, :, 1, None] >> pos) & 1)
    xyz = [(j%4, j//4%4, j//16%4) for j in indices]
    x = np.stack([translated(v, 4, t) for v,t in zip(data.astype(np.int64), xyz)])
    curves = curvature(4)
    seeds = [np.zeros(384, dtype=int), curves[0], curves[3]]
    tests = {}
    for tag, seed in zip(("ground", "plus", "cross"), seeds):
        labels = np.memmap(stage/(tag+".labels"), mode="r", dtype="<i4")[indices]
        inside = labels >= 0
        diag = np.memmap(stage/(tag+".diag"), mode="r", dtype="<i4")[labels[inside]]
        v = (x[inside] + seed) % 3
        angle = 2*np.pi/3
        penalties = 1 - np.cos(angle*v.reshape(-1,6,64))
        charges = 1 - np.cos(angle*((v @ q.T) % 3))
        trace = 1 - np.cos(angle*(v.reshape(-1,6,64)[:,:3].sum(axis=1) % 3))
        direct = (constant/16 + 3*charges.sum(axis=1) + 3*penalties[:,:3].sum(axis=(1,2))
                  + 6*penalties[:,3:].sum(axis=(1,2)) - 1.5*trace.sum(axis=1))
        error = float(np.max(abs(direct - diag/16)))
        assert error < 1e-10 and len(v) > 490
        tests[tag] = dict(sample_count=len(v), cosine_error=error)
    # Polarized states are sums of translated, disjoint copies. Their
    # translation eigenvalue is fixed by the coefficients of these 64 copies.
    phases = {}
    for label, k in (("Gamma", (0,0,0)), ("R", (2,2,2)), ("Kstar", (2,2,1))):
        p = chars(4, k).reshape(4,4,4)
        errs = [float(np.max(abs(np.roll(p,1,axis=2-j) - p * (1j**k[j])))) for j in range(3)]
        assert max(errs) == 0
        phases[label] = errs
    result = dict(diagonal=tests, translation_character_error=phases, reverse_hop_mismatches=0)
    (stage/"shell-checks.json").write_text(json.dumps(result, indent=2)+"\n")
    print(stage.name, result)


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        verify(Path(directory))
