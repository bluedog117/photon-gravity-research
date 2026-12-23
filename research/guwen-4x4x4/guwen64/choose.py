"""Select entire translation, cubic and inversion orbits by joint outer mass."""
import json
import sys
from pathlib import Path
import numpy as np


def select(shared, out, budget):
    entries = np.loadtxt(shared / "scores.txt")
    mass = entries[:,2:]
    fractions = mass / mass.sum(axis=0)
    density = fractions.sum(axis=1) / entries[:,1]
    order = np.lexsort((entries[:,0], -density))
    end = int(np.searchsorted(np.cumsum(entries[order,1]), budget)) + 1
    chosen = order[:end]
    classes = np.fromfile(shared / "groups.bin", "<i4")
    keep = np.zeros(len(classes), dtype=bool)
    keep[entries[chosen,0].astype(int)] = True
    ids = np.flatnonzero(keep[classes]).astype("<i4")
    assert len(ids) == entries[chosen,1].sum() and len(ids) < (1<<31)//1280
    out.mkdir(parents=True, exist_ok=True)
    ids.tofile(out / "chosen.bin")
    classes[ids].tofile(out / "classes.bin")
    info = dict(target_orbits=budget, selected_orbits=len(ids), selected_classes=len(chosen),
                extra_raw_before_exclusions=len(ids)*64, outer_mass_before_exclusions=fractions[chosen].sum(axis=0).tolist())
    (out / "selection.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


if __name__ == "__main__":
    select(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
