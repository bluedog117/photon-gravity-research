"""One integer, diagonally damped correction to a published two-step state."""
import json
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np


def correct(root, stage, tag="cross", name="cross_damped"):
    labels = np.fromfile(root / "s4" / (tag + ".labels"), "<i4")
    first = np.unique(labels, return_index=True)[1]
    parent = np.fromfile(root / "s4" / (tag + "2.selected.iw"), "<i8")
    core = parent[first] * 512
    assert np.array_equal(core[labels], parent * 512) and core[0] == 1 << 45
    old = len(core)
    diag = np.fromfile(stage / (tag + ".diag"), "<i4").astype("int64")
    entries = np.memmap(stage / (tag + ".coo"), mode="r", dtype="<i4").reshape(-1, 3)
    residual16 = np.zeros(len(diag), dtype="int64")
    # Each row has at most 1280 distinct neighbors of magnitude at most 24.
    assert 1280 * 24 * int(max(abs(core))) < 1 << 63
    for start in range(0, len(entries), 2_000_000):
        chunk = entries[start:start + 2_000_000]
        rows, cols, data = chunk[chunk[:, 1] < old].T
        np.add.at(residual16, rows, data * core[cols])
    with (root / "model4.dat").open() as model:
        L, nhop, _, _ = map(int, next(model).split())
        assert L == 4 and nhop == 1280
        damping16_sq = sum(int(next(model).split()[0])**2 for _ in range(nhop))
    certificate = json.loads((root / "records/certificates.json").read_text())
    old_energy = Fraction(certificate[tag + "2.selected"]["energy_exact"])
    center16 = round(16 * old_energy)
    detuning = diag - center16
    denominator = detuning**2 + damping16_sq
    assert int(np.max(abs(residual16))) * int(np.max(abs(detuning))) + int(np.max(denominator)) < 1 << 63
    numerator = -residual16 * detuning
    magnitude = (abs(numerator) + denominator // 2) // denominator
    shell = np.sign(numerator) * magnitude
    np.concatenate((core, shell)).astype("<i8").tofile(stage / (name + ".iw"))
    record = dict(parent=tag+"2.selected.iw", core_scale=512, energy_center_times_16=center16,
                  damping_squared_times_256=damping16_sq, new_dimension=len(shell),
                  nonzero_new_coefficients=int(np.count_nonzero(shell)), dimension=old+len(shell))
    (stage / (name + ".method.json")).write_text(json.dumps(record, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    correct(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
