"""Build an enlarged third-shell profile, then optimize its weight jointly with the core."""
from pathlib import Path
import sys
import json

import numpy as np

from variance import TAGS, UNIT


def profile(work, stage, tag):
    info = json.loads((work/(tag+".iteration.json")).read_text())
    n = info["old_core_dimension"]
    core = np.fromfile(work/(tag+".iw"),"<i8",count=n)
    # Only the relative inner amplitudes are inherited. Round the rescaling
    # with Python integers to avoid a dependence on platform rounding modes.
    seed = int(core[0])
    old = np.array([int(np.sign(a))*((abs(int(a))*UNIT+seed//2)//seed)
                    for a in core], dtype="<i8")
    diag = np.fromfile(stage/(tag+".diag"),"<i4").astype(np.int64)
    center = round(16*info["expected_energy"])
    delta = diag - center
    damping = 94464
    denom = delta*delta + damping
    coo = np.memmap(stage/(tag+".coo"),mode="r",dtype="<i4").reshape(-1,3)
    wave = np.zeros(n+len(diag),dtype="<i8")
    wave[:n] = old
    change = []
    # Regularized Jacobi iteration includes all same-shell links. Recheck
    # the resulting vector against the original Hamiltonian after this step.
    for _ in range(4):
        r = np.zeros(len(diag),dtype="<i8")
        assert int(np.max(np.abs(wave)))*1280*24 < 2**63
        for begin in range(0,len(coo),2_000_000):
            i,j,c = coo[begin:begin+2_000_000].T
            np.add.at(r,i,wave[j]*c)
        assert int(np.max(abs(r)))*int(np.max(abs(delta)))+int(denom.max()) < 2**63
        num = -r*delta
        update = np.sign(num)*((np.abs(num)+denom//2)//denom)
        change.append(int(np.max(abs(update-wave[n:]))))
        wave[n:] = update
    assert np.max(np.abs(wave))==UNIT
    wave.tofile(stage/(tag+".iw"))
    info = dict(dimension=len(wave),new_dimension=len(diag),center16=center,
                damping16_squared=damping,iterations=len(change),max_integer_changes=change)
    (stage/(tag+".method.json")).write_text(json.dumps(info,indent=2)+"\n")
    print(tag,info,flush=True)


if __name__=="__main__":
    for key in TAGS:
        profile(Path(sys.argv[1]),Path(sys.argv[2]),key)
