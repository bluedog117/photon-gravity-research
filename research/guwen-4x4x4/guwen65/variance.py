"""Optimize the full variance in the two-step core plus one outer profile."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import ctypes as ct
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import eye
from scipy.sparse.linalg import LinearOperator, cg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "guwen62"))
from solve import invariant_matrix, load_hops

TAGS = ("ground", "plus", "cross")
UNIT = 1 << 45


def library(file):
    lib = ct.CDLL(str(file.resolve()))
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    lib.setup.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_int, ct.c_double,
                          vector, vector, vector]
    lib.setup.restype = ct.c_void_p
    lib.apply.argtypes = [ct.c_void_p, vector, vector]
    lib.apply.restype = None
    lib.release.argtypes = [ct.c_void_p]
    lib.release.restype = None
    return lib


def optimize(root, stage, out, tag, threads, replay=False):
    start = time.monotonic()
    channel = TAGS.index(tag)
    old = json.loads((stage / "results.json").read_text())["states"][tag]
    data = root / "s4"
    labels = np.fromfile(data / (tag + ".labels"), "<i4")
    diag = np.fromfile(data / "diag.bin", "<i4").reshape(-1,3)[:,channel]
    h, multiplicity = invariant_matrix(load_hops(data,len(labels)),diag,labels)
    n = len(multiplicity)
    iw = np.fromfile(stage / (tag + ".iw"), "<i8")
    assert hashlib.sha256(iw.tobytes()).hexdigest() == old["integer_vector_sha256"]
    dimension = old.get("support_dimension", old.get("dimension"))
    assert iw[0] == UNIT and multiplicity[0] == 1 and len(iw) == dimension
    center = old["energy"]
    a = h - center * eye(n, format="csr")
    lib = library(out / "normal.so")
    b, mixed, stats = np.zeros(n), np.zeros(n), np.zeros(7)
    op = lib.setup(bytes(root), bytes(stage), channel, threads, center, b, mixed, stats)
    if not op:
        raise RuntimeError("Failed to reduce the third shell")
    scale, d1, d2, mass, row_sum, triples, sevens = stats
    fourth = int(old["moments"]["fourth256"]) / (256 * scale**2)
    d2 += fourth
    print(tag, "Gram rows", int(triples+sevens), "setup seconds", time.monotonic()-start, flush=True)

    def moments(x):
        # Returns the two distinct compressed operators P(H-E*)P and
        # P(H-E*)²P. Only the second one contains the full exterior norm.
        v, t = x[:-1], x[-1]
        q = np.empty(n)
        lib.apply(op, np.ascontiguousarray(v), q)
        y = a @ v + b*t
        hx = np.append(y, b@v + d1*t)
        h2x = np.append(a@y + q + mixed*t, b@y + mixed@v + d2*t)
        return hx, h2x

    def evaluate(x):
        hx, h2x = moments(x)
        size = x@x
        shift = float(x@hx / size)
        variance = float(x@h2x / size - shift**2)
        gradient = h2x - 2*shift*hx + (shift**2-variance)*x
        return shift, variance, gradient

    raw_scale = np.sqrt(multiplicity)
    x = np.append(iw[:n] * raw_scale, scale) / UNIT
    original = x.copy()
    rng = np.random.default_rng(6500+channel)
    left, right = rng.standard_normal((2,n+1))
    hx, h2x = moments(left)
    hy, h2y = moments(right)
    herm = [float(abs(u@right - v@left) / (np.linalg.norm(u)*np.linalg.norm(right)))
            for u,v in ((hx,hy), (h2x,h2y))]
    assert max(herm) < 1e-12
    shift, variance, gradient = evaluate(x)
    initial_error = float(abs(variance - float(Fraction(old["full_residual_squared_exact"]))))
    print(tag, "initial variance error",initial_error,"center error",shift,flush=True)
    assert initial_error < 1e-9 and abs(shift) < 1e-9
    # The entire two-step core is another available, independent check.
    base = np.fromfile(data/(tag+"2.selected.iw"),"<i8")
    reps = np.unique(labels,return_index=True)[1]
    probe = np.append(base[reps]*raw_scale, 0.) / (1<<36)
    _, base_var, _ = evaluate(probe)
    cert = json.loads((root/"records/certificates.json").read_text())[tag+"2.selected"]
    base_error = abs(base_var - float(Fraction(cert["residual_squared_exact"])))
    assert base_error < 1e-9
    history = []
    pre = np.append(a.diagonal()[1:]**2 + 369, b@b+d2)
    preconditioner = LinearOperator((n,n), matvec=lambda v:v/pre, dtype=float)
    for step in range(10):
        gnorm = float(np.linalg.norm(gradient) / np.linalg.norm(x))
        history.append(dict(energy=center+shift, variance=variance, projected_gradient_half=gnorm))
        print(tag, step, "E",center+shift,"eta",np.sqrt(variance),"gradient/2",gnorm, flush=True)
        if gnorm < 2e-9:
            break
        # Fix the seed coordinate during each linear solve. Update the
        # Rayleigh center and the variance after every accepted step.
        def restricted(v):
            h1, h2 = moments(np.insert(v,0,0.))
            return h2[1:]-2*shift*h1[1:]+(shift**2-variance)*v

        matrix = LinearOperator((n,n), matvec=restricted, dtype=float)
        iters = []
        dx, status = cg(matrix,-gradient[1:],M=preconditioner,rtol=2e-9,atol=1e-11,
                        maxiter=160,callback=lambda _:iters.append(1))
        assert status == 0
        history[-1]["cg_steps"] = len(iters)
        candidate = x + np.insert(dx,0,0.)
        new_shift, new_var, new_gradient = evaluate(candidate)
        if new_var > variance + 1e-12:
            raise ArithmeticError("Variance increased")
        x, shift, variance, gradient = candidate, new_shift, new_var, new_gradient
    else:
        raise ArithmeticError("Restricted variance iteration did not converge")
    lib.release(op)
    assert x[-1]>0 and variance < old["full_residual"]**2
    ratio = x[-1] / original[-1]
    # Keep the third shell literally equal to its archived integer values.
    # All relative rescaling goes into the first n coefficients.
    core = np.rint(x[:-1]*UNIT/(ratio*raw_scale)).astype("<i8")
    if replay:
        with np.load(replay,allow_pickle=False) as f:
            published = f[tag]
        assert np.linalg.norm((core-published)*raw_scale) / UNIT < 1e-8
        core = published
    assert max(abs(core)) < (1<<46)
    iw[:n] = core
    iw.tofile(out/(tag+".iw"))
    overlap = (original@x)**2/((original@original)*(x@x))
    report = dict(old_core_dimension=n, restricted_dimension=n+1,
                  original_full_dimension=dimension, third_nonzero_norm=scale,
                  third_norm_check=mass, represented_rows=row_sum, reduced_rows=int(triples+sevens),
                  hermiticity_relative=herm, old_variance_error=initial_error,
                  two_step_variance_error=base_error, iterations=history,
                  third_to_seed_scale_change=float(ratio), overlap_previous=float(overlap),
                  expected_energy=center+shift, expected_variance=variance)
    (out/(tag+".iteration.json")).write_text(json.dumps(report,indent=2)+"\n")
    print(tag,"elapsed seconds",time.monotonic()-start,flush=True)


if __name__ == "__main__":
    for tag in sys.argv[4:] or TAGS:
        optimize(*map(Path,sys.argv[1:4]),tag,5)
