"""Reproduce both full-variance solves, optionally reusing the round-64 working files."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

from build65 import prepare, HERE, PREV
from certify65 import measure, prepare_stage, read
from extend import profile
from variance import optimize, TAGS
from check_shell import verify as check_shell

ARCHIVE = HERE/"records"


def run(*cmd):
    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True)


def compare(data, record):
    published = read(ARCHIVE/record)
    assert published["graph"] == data["graph"]
    assert published["fourth_graph"] == data["fourth_graph"]
    for tag in TAGS:
        for key in ("moments", "integer_vector_sha256", "full_residual_squared_exact"):
            assert data["states"][tag][key] == published["states"][tag][key], (record,tag,key)
    print("All integer moments and coefficient hashes matched",record,flush=True)


def solve(root, work, stage, out, threads, archive):
    prepare_stage(stage,out,work/"normal.so")
    for tag in TAGS:
        optimize(root,stage,out,tag,threads,archive)
    run(work/"check",root,out)
    run(work/"audit",root,out)
    return measure(root,stage,out,True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--run62",type=Path)
    parser.add_argument("--run64",type=Path)
    parser.add_argument("--threads",type=int,default=5)
    parser.add_argument("--core-only",action="store_true",help="Stop after the 1500004-orbit variance solve")
    opt=parser.parse_args()
    work=opt.out.resolve()
    if not __debug__ or sys.byteorder!="little" or not 1<=opt.threads<=32:
        parser.error("Keep assertions enabled, use a little-endian machine and 1 to 32 threads")
    if work.exists() and any(work.iterdir()):
        parser.error("Choose an empty work folder")
    work.mkdir(parents=True,exist_ok=True)
    if opt.run64:
        prev=opt.run64.resolve()
        root=opt.run62.resolve() if opt.run62 else prev/"round62"
    else:
        prev=work/"round64"
        root=opt.run62.resolve() if opt.run62 else prev/"round62"
        extra=["--run62",root] if opt.run62 else []
        run(sys.executable,"-Bu",PREV/"replay.py","--out",prev,"--threads",str(opt.threads),
            "--budgets","1500000",*extra)
    initial=prev/"b1500000"
    original=read(PREV/"records/b1500000.json")
    for name, s in read(initial/"results.json")["states"].items():
        assert s["moments"]==original["states"][name]["moments"]
    prepare(work)
    first=work/"fixed"
    data=solve(root,work,initial,first,opt.threads,ARCHIVE/"fixed.npz")
    compare(data,"fixed.json")
    if opt.core_only:
        return
    stage=work/"b3000000"
    run(sys.executable,"-B",work/"select65.py",prev,stage,"3000000")
    digest = hashlib.sha256((stage/"chosen.bin").read_bytes()).hexdigest()
    assert digest == read(ARCHIVE/"replay.json")["selected_orbit_ids_sha256"]
    run(work/"graph65",root,prev,stage,str(opt.threads))
    run(work/"check_edges",root,stage)
    run(work/"quotient",root,prev,stage)
    check_shell(stage)
    for tag in TAGS:
        profile(first,stage,tag)
    run(work/"check",root,stage)
    run(work/"audit",root,stage)
    run(work/"outside65",root,stage,str(opt.threads))
    compare(measure(root,stage,stage,False),"extended.json")
    data=solve(root,work,stage,work/"final",opt.threads,ARCHIVE/"final.npz")
    compare(data,"final.json")


if __name__=="__main__":
    main()
