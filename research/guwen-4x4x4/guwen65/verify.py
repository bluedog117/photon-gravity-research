"""Verify the bundle, moment identities, unchanged outer profiles and spectral bounds."""
from fractions import Fraction as F
from math import isclose, sqrt, hypot
from pathlib import Path
from ast import literal_eval
from zipfile import ZipFile
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def raw_array(file, key, count, width=8):
    """Read the archived NPY v1 little-endian integer payload without NumPy."""
    with ZipFile(file) as z, z.open(key+".npy") as f:
        assert f.read(8) == b"\x93NUMPY\x01\x00"
        header = literal_eval(f.read(int.from_bytes(f.read(2),"little")).decode("ascii"))
        assert header == dict(descr=f"<i{width}", fortran_order=False, shape=(count,))
        raw = f.read()
        assert len(raw) == width*count
        return raw


def check_coefficients(parent, fixed, extended, final):
    prev = ROOT.parent/"guwen64"/"records"
    here = ROOT/"records"
    repeat = read(here/"replay.json")
    edges = repeat["edge_check"]
    assert edges["verified_source_orbits"] == final["selection"]["selected_orbits"]
    assert edges["distinct_fourth_hops"] == final["graph"]["third_to_fourth"]
    assert edges["high_bit_hops"] > 0 and edges["high_bit_checked_targets"] > 0
    ids = raw_array(here/"third.npz","orbit_ids",edges["verified_source_orbits"],4)
    assert hashlib.sha256(ids).hexdigest() == repeat["selected_orbit_ids_sha256"]
    for tag,row in final["states"].items():
        n = row["variance_solver"]["old_core_dimension"]
        old = fixed["states"][tag]
        parent_row = parent["states"][tag]
        archive, key = ("cross-damped.npz","b1500000") if tag=="cross" else ("b1500000-witness.npz",tag)
        full = raw_array(prev/archive,key,old["support_dimension"])
        assert hashlib.sha256(full).hexdigest() == parent_row["integer_vector_sha256"]
        first = raw_array(here/"fixed.npz",tag,n)
        seed = int.from_bytes(first[:8],"little",signed=True)
        assert seed > 0
        core = bytearray()
        for j in range(0,len(first),8):
            a = int.from_bytes(first[j:j+8],"little",signed=True)
            scaled = ((abs(a)<<45)+seed//2)//seed
            core.extend((-scaled if a<0 else scaled).to_bytes(8,"little",signed=True))
        third = raw_array(here/"third.npz",tag,row["support_dimension"]-n)
        for state, inner, tail in [(old,first,full[n*8:]),(extended["states"][tag],core,third),
                                  (row,raw_array(here/"final.npz",tag,n),third)]:
            assert hashlib.sha256(tail).hexdigest() == state["outer_sha256"]
            digest = hashlib.sha256(inner)
            digest.update(tail)
            assert digest.hexdigest() == state["integer_vector_sha256"]
        assert repeat["final_replay"][tag]["integer_vector_sha256"] == row["integer_vector_sha256"]
        assert repeat["final_replay"][tag]["independent_quantization_differences"] == 0
    print("All nine coefficient vectors reconstructed and verified")


def verify(file, previous):
    result = read(ROOT/"records"/file)
    graph, fourth = result["graph"], result["fourth_graph"]
    assert graph["total"] == 1280 * result["selection"]["selected_orbits"]
    assert graph["total"] == sum(graph["third_to_"+k] for k in ("second","third","fourth"))
    assert graph["third_to_fourth"] * 64 == fourth["raw_edges"]
    assert fourth["direct_pull_checks"] >= 256
    for tag, row in result["states"].items():
        m = {k:int(v) for k,v in row["moments"].items()}
        n = m["norm"]
        energy = F(m["first16"], 16*n)
        b = m["included_second256"] + m["missed_third256"] - m["signed_center_subtraction256"] + m["fourth256"]
        variance = F(b,256*n)-energy**2
        parts = (F(m["included_second256"],256*n)-energy**2,
                 F(m["missed_third256"]-m["signed_center_subtraction256"],256*n),
                 F(m["fourth256"],256*n))
        assert all(row["components"][k]==sqrt(v) for k,v in
                   zip(("included","omitted_third","fourth"),parts))
        assert energy == F(row["energy_exact"]) and variance == F(row["full_residual_squared_exact"])
        assert float(energy) == row["energy"] and sqrt(variance) == row["full_residual"]
        assert isclose(hypot(*row["components"].values()),sqrt(variance),rel_tol=2e-15)
        if "two_step_probe" in row:
            source=row["two_step_probe"]
            p=F(source["overlap_squared_exact"])
            low, high=map(lambda v:F(str(v)),source["eigenvalue_interval_outward"])
            assert low<energy<high and p*min(energy-low,high-energy)**2>=variance
            b=variance/4
            bound=max(0,sqrt(p*(1-b))-sqrt((1-p)*b))**2
            assert -1e-14 <= bound-source["window_weight_lower"] < 1.1e-8
        if previous:
            parent=previous["states"][tag]
            assert variance<F(parent["full_residual_squared_exact"])
            assert row["moments"]["fourth256"]==parent["moments"]["fourth256"]
            assert row["fixed_outer_coefficients_identical"]
            if "outer_sha256" in parent:
                assert row["outer_sha256"]==parent["outer_sha256"]
            else:
                assert row["outer_sha256"]==read(ROOT/"records/replay.json")["parent_tail_sha256"][tag]
            assert row["variance_check_error"]<1e-9
        print(file,tag,f"E={float(energy):.12f}  eta={sqrt(variance):.12f}")
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    for folder in [ROOT.parent/"guwen62",ROOT.parent/"guwen64",ROOT]:
        for line in (folder/"SHA256SUMS.txt").read_text().splitlines():
            digest, name=line.split("  ",1)
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,name
    parent=read(ROOT.parent/"guwen64/records/b1500000.json")
    fixed=verify("fixed.json",parent)
    extended=verify("extended.json",None)
    final=verify("final.json",extended)
    check_coefficients(parent,fixed,extended,final)
    for tag, row in final["states"].items():
        assert row["full_residual"]<parent["states"][tag]["full_residual"]
    control=read(ROOT/"records/control.json")
    for key,value in control["previous"].items():
        if key!="fingerprint_split_groups":
            assert value==control["wide_index"][key]
