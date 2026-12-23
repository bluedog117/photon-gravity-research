"""Rebuild the round-64 finite-volume states and their full-space residuals."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from build import compile_in
from choose import select
from check_shell import verify as check_shell
from damped import correct
from optimize import optimize

HERE = Path(__file__).resolve().parent
ROUND62 = HERE.parent / "guwen62"
PUBLISHED = HERE / "records"
TAGS = ("ground", "plus", "cross")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(*argv):
    print("+", *argv, flush=True)
    subprocess.run(argv, check=True)


def verify_parent(root):
    # The exhaustive short-path table fixes the support exclusions in both
    # polarized states. The other arrays are checked in rank and inside.
    for name in ("distances8.txt", "distances8.txt.words"):
        require(sha(root / "records" / name) == sha(ROUND62 / "records" / name), name)
    shells = read(root / "s4/shells.json")
    require(shells["A2"] == 818561 and shells["A3"] == 347891329, "round-62 shell sizes")


def solve_stage(parent, work, budget, witness):
    stage = work / f"b{budget}"
    archive = PUBLISHED / witness["file"]
    require(sha(archive) == witness["sha256"], f"witness checksum: {archive.name}")
    select(work, stage, budget)
    with np.load(archive, allow_pickle=False) as published:
        chosen = np.fromfile(stage / "chosen.bin", "<i4")
        require(np.array_equal(chosen, published["orbit_ids"]), "selected orbits differ")
    run(work / "graph", parent, work, stage)
    run(work / "quotient", parent, work, stage)
    check_shell(stage)
    for tag in TAGS:
        meta = witness["channels"][tag]
        require(sha(stage / (tag + ".labels")) == meta["labels_sha256"], "orbit basis: " + tag)
        if budget == 1500000 and tag == "cross":
            correct(parent, stage, tag, tag)
        else:
            optimize(parent, stage, tag, check=True, witness=archive)
        require(sha(stage / (tag + ".iw")) == meta["raw_sha256"], "integer vector: " + tag)
    return stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run62", type=Path, help="Completed work directory of guwen62/replay.py."
                        " If omitted, build round 62 in a new subdirectory.")
    parser.add_argument("--out", type=Path, required=True, help="Empty round-64 work directory")
    parser.add_argument("--budgets", type=int, nargs="+", choices=(60000, 300000, 1500000),
                        default=[60000, 300000, 1500000], help="Translation orbit budgets")
    parser.add_argument("--threads", type=int, default=3, help="Concurrent fourth-shell buckets")
    args = parser.parse_args()
    if not __debug__ or sys.byteorder != "little":
        parser.error("Use a little-endian host and enable Python assertions")
    if not 1 <= args.threads <= 128 or len(set(args.budgets)) != len(args.budgets):
        parser.error("Use 1 to 128 threads and unique budgets")
    work = args.out.resolve()
    if work.exists() and any(work.iterdir()):
        parser.error("Choose an empty work directory")
    work.mkdir(parents=True, exist_ok=True)
    if args.run62 is None:
        parent = work / "round62"
        run(sys.executable, "-B", ROUND62 / "replay.py", "--out", parent)
    else:
        parent = args.run62.resolve()
    verify_parent(parent)
    compile_in(work, ("rank", "boundary", "graph", "quotient", "inside", "outside", "audit"))
    run(work / "rank", parent, work)
    run(work / "boundary", parent, work)
    witnesses = read(PUBLISHED / "witnesses.json")
    for budget in args.budgets:
        stage = solve_stage(parent, work, budget, witnesses[str(budget)])
        run(work / "inside", parent, stage)
        if budget == 300000:
            run(sys.executable, "-B", HERE / "damped.py", parent, stage)
            run(work / "inside", parent, stage, "cross_damped")
        run(work / "audit", parent, stage)
        run(work / "outside", parent, stage, str(args.threads))
        run(sys.executable, "-B", HERE / "results.py", parent, stage)
        measured, published = read(stage / "results.json"), read(PUBLISHED / f"b{budget}.json")
        expected = published["states"]
        require(measured["states"].keys() == expected.keys(), "state count differs")
        require(measured["fourth_graph"] == published["fourth_graph"], "fourth-shell topology differs")
        for tag, fields in expected.items():
            require(measured["states"][tag]["moments"] == fields["moments"],
                    f"{tag}: full-action integer moments differ")
            require(measured["states"][tag]["integer_vector_sha256"] == fields["integer_vector_sha256"],
                    f"{tag}: integer vector differs")
        print("Matched every published integer moment:", stage / "results.json", flush=True)


if __name__ == "__main__":
    main()
