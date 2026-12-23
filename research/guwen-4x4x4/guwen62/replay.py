"""Rebuild the two sizes, solve, check integer certificates, and compare the records."""

import os

for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import platform
import resource
import shutil
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

import audit
import bridge
import certificates
import geometry
import numpy as np
import paths
import scipy
import solve
import symmetry

ROOT = Path(__file__).resolve().parent
PUBLISHED = ROOT / "records"
HASHES = {
    "model.py": "926c2493316298bf988af6075257a903d2f71b1f680ca57c6b1718abb610f6e9",
    "engine.cpp": "0c8d5fff0191bd975209f2c52a566c3a2776e0a40739b12f6d7a8d7ef3dd675c",
    "run.py": "3540f8511b4b7aa647577fb6a3833b825d485aa57b43d3c0a0933eadf86ecbe6",
    "verify.py": "b3fd3dd033f43421ff89317e66c140c809dd969adf57e355bdc5af4f632fb7db",
}


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b, tol):
    if not abs(a - b) <= tol:
        raise ValueError(f"Mismatch: {a} versus {b}, tolerance {tol}")


def anchor(work, run):
    source = ROOT / "reference"
    for name, expected in HASHES.items():
        if sha(source / name) != expected:
            raise ValueError(f"Reference checksum mismatch: {name}")
    base = work / "baseline"
    for name in ("run.py", "verify.py"):
        run("anchor_" + name, sys.executable, "-B", source / name, "--out", base)
    result = read(base / "results.json")
    rows = result["runs"]
    assert result["source_sha256"] == HASHES
    assert rows["A3K"]["projection"]["raw_configurations"] == 651201
    assert rows["A3K"]["dimension"] == 81360
    assert rows["A2"]["dimension"] == 12685
    close(rows["A2"]["energy_rayleigh"], 41.61365083802485, 1e-9)
    close(rows["A2"]["full_action"]["residual"], 0.03457387158883, 1e-9)
    close(rows["A3K"]["energy_rayleigh"], 90.65219544788553, 1e-9)
    close(rows["A3K"]["full_action"]["residual"], 0.6868064323497743, 1e-8)
    assert rows["A3K"]["hermiticity_max_error"] < 1e-12
    assert result["restart_check"]["lowest_energy_difference"] < 1e-9
    return dict(reference=result, independent_check=read(base / "verification.json"))


def summarize(ritz, full, cert):
    rows = []
    for level in (1, 2):
        block = ritz[str(level)]
        ground = block["ground"]["selected_energy"]
        for tag in certificates.TAGS:
            r = block[tag]
            k = f"{tag}{level}.selected"
            f = full["states"][k]
            assert r["selected_index"] == 0
            assert f["internal_norm"] < 1e-8
            close(f["norm_squared"], 1, 1e-10)
            close(r["selected_energy"], cert[k]["energy"], 1e-8)
            close(f["full_residual"], cert[k]["residual"], 1e-6)
            close(r["selected_trial_fraction"], cert[k]["fraction"], 1e-8)
            for momentum in ["Gamma"] if tag == "ground" else ["R", "Kstar"]:
                rows.append(
                    dict(
                        level=level,
                        momentum=momentum,
                        channel=tag,
                        dimension=r["point_dimension"],
                        energy=r["selected_energy"],
                        relative_to_same_level_Gamma=r["selected_energy"] - ground,
                        normalized_trial_fraction=r["selected_trial_fraction"]
                        if tag != "ground"
                        else None,
                        internal_residual=f["internal_norm"],
                        full_residual=f["full_residual"],
                        integer_trial_full_residual=cert[k]["residual"],
                        integer_trial_window_weight_lower=cert[k][
                            "full_trial_source_window_weight_lower"
                        ],
                    )
                )
    assert full["states"]["cross2.selected"]["shared_raw_targets_per_pair"] == 40
    return rows


def compare(records):
    ref = read(PUBLISHED / "results.json")
    new = read(records / "results.json")
    assert ref["shells"] == new["shells"]
    assert len(ref["rows"]) == len(new["rows"]) == 10
    worst = 0.0
    for row, old in zip(new["rows"], ref["rows"]):
        for key in ("channel", "level", "momentum", "dimension"):
            assert row[key] == old[key]
        for key in (
            "energy",
            "relative_to_same_level_Gamma",
            "full_residual",
            "normalized_trial_fraction",
        ):
            if row[key] is not None:
                close(row[key], old[key], 1e-8)
                worst = max(worst, abs(row[key] - old[key]))
    for name in ("certificates.json", "moments.json", "paths.json", "bounds.json", "support.json"):
        assert read(records / name) == read(PUBLISHED / name), name
    for name in (
        "distances8.txt",
        "distances8.txt.words",
        "distances8.txt.seeds",
        "plus.entries",
        "cross.entries",
    ):
        assert sha(records / name) == sha(PUBLISHED / name), name
    for tag in ("plus", "cross"):
        old = read(PUBLISHED / "bridge.json")[tag]
        row = read(records / "bridge.json")[tag]
        assert old["dimension"] == row["dimension"]
        assert abs(Decimal(row["Kstar_minus_R"]) - Decimal(old["Kstar_minus_R"])) < Decimal("1e-50")
        for k in ("R", "Kstar"):
            close(float(row[k]["full_residual"]), float(old[k]["full_residual"]), 1e-10)
    return dict(
        matched=True,
        max_main_table_absolute_difference=worst,
        main_table_tolerance=1e-8,
        integer_moments_identical=True,
        path_tables_identical=True,
        exact_bounds_identical=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New working directory")
    parser.add_argument(
        "--unfiltered",
        action="store_true",
        help="Disable the three-step sieve in the exhaustive path search",
    )
    args = parser.parse_args()
    if not __debug__ or sys.byteorder != "little":
        parser.error("Use a little-endian host and enable Python assertions")
    work = args.out.resolve()
    if work.exists() and any(work.iterdir()):
        parser.error("Choose an empty output directory to keep previous calculations intact")
    records = work / "records"
    records.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timings = {}

    def run(name, *argv):
        print(f"{name} ...", flush=True)
        start = time.monotonic()
        log = work / (name + ".log")
        with log.open("w") as stream:
            status = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT)
        if status.returncode:
            raise RuntimeError(f"{name} failed\n{log.read_text()[-2000:]}")
        timings[name] = time.monotonic() - start

    original = anchor(work, run)
    write(records / "anchor.json", original)
    for name in ("shells", "point", "distance", "full", "bridge"):
        run(
            "compile_" + name, "clang++", "-O3", "-std=c++17", ROOT / (name + ".cpp"), "-o", work / name
        )
    models, counts, checks = {}, {}, {}
    for L in (2, 4):
        d = work / f"s{L}"
        models[str(L)] = geometry.prepare(L, work)
        run(f"shells_{L}", work / "shells", work / f"model{L}.dat", d)
        counts[str(L)] = read(d / "shells.json")
        checks[str(L)] = dict(model=audit.test_model(d, L), projectors=audit.test_projection(d, L))
    assert counts["2"]["A3"] == 651201 and counts["4"]["A2"] == 818561
    assert models["4"]["rank"] == 315 and not any(models["4"]["curvature_labels"])
    assert checks["4"]["projectors"]["R"]["dimension"] == 12860
    assert checks["4"]["projectors"]["Kstar"]["dimension"] == 12780
    checks["probes"] = audit.test_probe()
    checks["groups"] = symmetry.prepare(4, work)
    d = work / "s4"
    model = work / "model4.dat"
    run("point", work / "point", model, d, work)
    ritz = solve.run(d)
    write(records / "ritz.json", ritz)
    with (d / "jobs.txt").open("w") as f:
        for level, block in ritz.items():
            for j, tag in enumerate(certificates.TAGS):
                print(
                    f"{tag}{level}.selected", j, format(block[tag]["selected_energy"], ".17g"), file=f
                )
    table = records / "distances8.txt"
    sieve = d / "a3filter.bin"
    run(
        "distance8",
        work / "distance",
        model,
        "8",
        table,
        work / "cubic.perms",
        *([] if args.unfiltered else [sieve]),
    )
    # The checksum was obtained with the full depth-eight search, without a sieve.
    assert sha(table) == "9c3221624c029f07675fd3eefab2c018a3463564f02eb0f735b9f2233a1fd5c8"
    metric = paths.run(table, 8)
    write(records / "paths.json", metric)
    words = Path(str(table) + ".words")
    small = work / "s2"
    run("full2", work / "full", work / "model2.dat", small, small / "jobs.txt", words)
    checks["2"]["raw_full_check"] = read(small / "full.json")
    ref = original["reference"]["runs"]
    for key, label in (("Gamma", "A2"), ("R", "A2K")):
        close(checks["2"]["projectors"][key]["energy"], ref[label]["energy_rayleigh"], 1e-9)
    close(
        checks["2"]["raw_full_check"]["states"]["R.selected"]["full_residual"],
        ref["A2K"]["full_action"]["residual"],
        1e-8,
    )
    run("full4", work / "full", model, d, d / "jobs.txt", words)
    full = read(d / "full.json")
    write(records / "full.json", full)
    published = PUBLISHED / "trial-witnesses.npz"
    witnesses = records / "trial-witnesses.npz"
    if published.exists():
        certificates.prepare(d, published=published)
        shutil.copyfile(published, witnesses)
    else:
        certificates.prepare(d, output=witnesses)
    run("integer4", work / "full", model, d, d / "jobs.txt", words, "--integer")
    cert = certificates.certify(d)
    write(records / "moments.json", read(d / "moments.json"))
    write(records / "certificates.json", cert)
    lower_file = PUBLISHED / "lower-witness.npy"
    bounds, witness = audit.bounds(d, lower_file if lower_file.exists() else None)
    np.save(records / "lower-witness.npy", witness, allow_pickle=False)
    assert bounds["global_upper_exact"] == cert["ground2.selected"]["energy_exact"]
    write(records / "bounds.json", bounds)
    write(records / "support.json", certificates.support_intervals(cert, bounds))
    write(records / "checks.json", checks)
    report = bridge.prepare(work, metric)
    run("bridge4", work / "bridge", model, d, sieve)
    write(records / "bridge.json", bridge.run(work, report))
    for tag in ("plus", "cross"):
        shutil.copyfile(d / (tag + ".entries"), records / (tag + ".entries"))
    rows = summarize(ritz, full, cert)
    data = dict(
        parameters=dict(
            n_G=3, lattice=[4, 4, 4], periodic=True, tilde_U1=1, tilde_U2=1, tilde_J=1, tilde_g=1
        ),
        momenta_in_units_of_pi=dict(Gamma=[0, 0, 0], R=[1, 1, 1], Kstar=[1, 1, 0.5]),
        model=models,
        shells=counts,
        rows=rows,
        window_halfwidth=2,
        interpretation="Same-level Gamma variational reference. Window weights refer to the integer trial source. Momentum copies are related by exact disjoint support at levels one and two.",
    )
    write(records / "results.json", data)
    comparison = compare(records) if (PUBLISHED / "results.json").exists() else {"initial_run": True}
    usage = max(
        resource.getrusage(k).ru_maxrss for k in (resource.RUSAGE_CHILDREN, resource.RUSAGE_SELF)
    )
    runtime = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        compiler=subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0],
        wall_seconds=time.monotonic() - started,
        subprocess_seconds=timings,
        largest_individual_maxrss_bytes=usage if sys.platform == "darwin" else usage * 1024,
        unfiltered_path_search=args.unfiltered,
        comparison=comparison,
    )
    write(records / "run.json", runtime)
    print(json.dumps(runtime, indent=2), flush=True)


if __name__ == "__main__":
    main()
