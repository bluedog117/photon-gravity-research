"""Compile against the archived Hamiltonian and its exact moment checks."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "guwen64"
sys.path.insert(0, str(PREV))
from build import compile_in


def prepare(work):
    compile_in(work, ["quotient", "audit"])
    # The 32nd bit is now part of the source ID. Move the stabilizer to
    # bit 32, leaving 31 fingerprint bits above it. Match full keys on ties.
    outside = (PREV/"outside.cpp").read_text()
    for before, after in [
        ("uint32_t(record)&0x7fffffffU", "uint32_t(record)"),
        ("(h>>32)==(record>>32)", "(h>>33)==(record>>33)"),
        ("bool(uint32_t(record)>>31)", "bool((record>>32)&1)"),
        ("(records[j]>>32)==(records[i]>>32)", "(records[j]>>33)==(records[i]>>33)"),
        ("!(uint32_t(records[i])>>31)", "!((records[i]>>32)&1)"),
    ]:
        assert outside.count(before)==1
        outside=outside.replace(before,after)
    (work/"outside65.cpp").write_text(outside)
    inside = (PREV/"inside.cpp").read_text()
    assert inside.count("I(1)<<45")==2
    inside=inside.replace("I(1)<<45","I(1)<<46")
    inside=inside.replace('  save(out/(witness+".raw3"),w3);',
                          '  if(!fs::exists(out/"fourth.json")) save(out/(witness+".raw3"),w3);')
    (work/"check.cpp").write_text(inside)
    choose=(PREV/"choose.py").read_text()
    assert choose.count("(1<<31)")==1
    (work/"select65.py").write_text(choose.replace("(1<<31)","(1<<32)"))
    for src, dest in [(HERE/"graph.cpp", "graph65"), (HERE/"normal.cpp", "normal.so"),
                      (HERE/"check_edges.cpp", "check_edges"),
                      (work/"check.cpp", "check"), (work/"outside65.cpp","outside65")]:
        options = ["-fPIC","-shared"] if dest=="normal.so" else []
        subprocess.run(["clang++","-std=c++17","-O3","-I",PREV,"-I",work,*options,src,"-o",work/dest],
                       check=True)


if __name__=="__main__":
    prepare(Path(sys.argv[1]))
