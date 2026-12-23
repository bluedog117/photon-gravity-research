"""Full integer checks before and after every restricted variance solve."""
from fractions import Fraction as F
import hashlib
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
from variance import HERE, TAGS

sys.path.insert(0,str(HERE.parent/"guwen64"))
from results import source_weight


def read(file):
    return json.loads(file.read_text())


def save(file, data):
    file.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def prepare_stage(stage, out, lib):
    out.mkdir(parents=True,exist_ok=True)
    files = ["chosen.bin", "sameptr.bin", "same.bin", "third.bin"]
    files += [f"{tag}.{extension}" for tag in TAGS for extension in ("labels","diag","counts","coo")]
    for file in files:
        if (out/file).resolve() != (stage/file).resolve():
            (out/file).symlink_to((stage/file).resolve())
    if (out/"normal.so").resolve() != lib.resolve():
        (out/"normal.so").symlink_to(lib.resolve())
    save(out/"fourth.json",read(stage/"fourth.json"))


def measure(root, stage, out, optimized):
    original=read(HERE.parent/"guwen64/records/b1500000.json")
    fourth=read(stage/"fourth.json")
    graph=read(stage/"graph.json")
    selection=read(stage/"selection.json")
    assert fourth["tags"]==list(TAGS) and fourth["direct_pull_checks"]>=256
    assert graph["total"]==selection["selected_orbits"]*1280
    assert sum(graph["third_to_"+s] for s in ("second","third","fourth"))==graph["total"]
    assert graph["third_to_fourth"]==fourth["directed_orbit_edges"]==fourth["raw_edges"]//64
    states={}
    for tag, string in zip(TAGS,fourth["fourth_squared_action"]):
        old=original["states"][tag]
        coef=np.memmap(out/(tag+".iw"),mode="r",dtype="<i8")
        n,a,b,miss,correction=map(int,(out/(tag+".moments")).read_text().split())
        b4=int(string)
        assert 0<n<2**91 and b4>0 and miss>=correction
        assert tag=="cross" or correction==0
        energy=F(a,16*n)
        components=[F(b,256*n)-energy**2,F(miss-correction,256*n),F(b4,256*n)]
        var=F(n*(b+miss-correction+b4)-a*a,256*n*n)
        assert min(components)>=0 and sum(components)==var
        assert np.max(abs(coef))<1<<46
        ncore=len(coef)-(out/(tag+".diag")).stat().st_size//4
        assert ncore==old["calculation"].get("old_dimension",61932)
        details={}
        if optimized:
            initial=read(stage/"results.json")["states"][tag]
            prev=np.memmap(stage/(tag+".iw"),mode="r",dtype="<i8")
            assert np.array_equal(coef[ncore:],prev[ncore:])
            assert string==initial["moments"]["fourth256"]
            log=read(out/(tag+".iteration.json"))
            assert log["old_core_dimension"]==ncore
            discrepancy=abs(float(var)-log["expected_variance"])
            assert discrepancy<1e-9 and abs(float(energy)-log["expected_energy"])<1e-9
            assert var < F(initial["full_residual_squared_exact"])
            details.update(variance_solver=log, variance_check_error=discrepancy,
                           fixed_outer_coefficients_identical=True,
                           before_optimization=initial["full_residual"],
                           reduction_at_fixed_profile=1-sqrt(var)/initial["full_residual"])
        else:
            details["profile"]=read(out/(tag+".method.json"))
        counts=np.fromfile(out/(tag+".counts"),"<i4")
        raw=818561+int(counts.sum())
        if tag!="ground":
            details["two_step_probe"]=source_weight(root,out,tag,tag,n,var,energy)
        states[tag]=dict(energy=float(energy), energy_exact=str(energy),
                         full_residual=sqrt(var),full_residual_squared_exact=str(var),
                         momenta=old["momenta"], support_dimension=len(coef),
                         included_raw_per_center=raw,
                         excluded_raw=818561+64*selection["selected_orbits"]-raw,
                         original_round64_residual=old["full_residual"],
                         reduction_vs_round64=1-sqrt(var)/old["full_residual"],
                         components=dict(zip(("included","omitted_third","fourth"),map(sqrt,components))),
                         moments=dict(norm=str(n),first16=str(a),included_second256=str(b),
                                      missed_third256=str(miss),signed_center_subtraction256=str(correction),
                                      fourth256=string),
                         integer_vector_sha256=hashlib.sha256(coef).hexdigest(),
                         outer_sha256=hashlib.sha256(coef[ncore:]).hexdigest(), **details)
        print(out.name,tag,"energy",float(energy),"eta",sqrt(var),"parts",list(map(sqrt,components)),flush=True)
    for row in states.values():
        row["relative_to_same_stage_Gamma"]=float(F(row["energy_exact"])-F(states["ground"]["energy_exact"]))
    result=dict(parameters=original["parameters"],momenta_in_units_of_pi=original["momenta_in_units_of_pi"],
                selection=selection,graph=graph,states=states,
                fourth_graph={k:v for k,v in fourth.items() if k not in ("tags","fourth_squared_action")})
    save(out/"results.json",result)
    return result
