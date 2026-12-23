"""Reconstruct full-H variances from exact integer moments, including all exterior rows."""
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "guwen62"))
from certificates import sqrt_bounds


def load(path):
    return json.loads(path.read_text())


def source_weight(root, stage, tag, name, norm, variance, energy):
    # Fixed, normalized round-62 integer probe B(K) phi_2. Its relative
    # support is the old two-step ball. Disjoint centers cancel the common
    # factors from the sine combination and the normalized character sum.
    ground = np.fromfile(root / "s4/ground2.selected.iw", "<i8")
    labels = np.fromfile(root / "s4" / (tag + ".labels"), "<i4")
    reps = np.unique(labels, return_index=True)[1]
    mult = np.bincount(labels)
    core = np.fromfile(stage / (name + ".iw"), "<i8", count=len(reps))
    assert np.array_equal(ground[reps][labels], ground)
    scalar = sum(int(m) * int(a) * int(b) for m, a, b in zip(mult, ground[reps], core))
    source_norm = sum(int(m) * int(a)**2 for m, a in zip(mult, ground[reps]))
    p = F(scalar**2, norm * source_norm)
    assert 0 < p <= 1
    b = min(F(1), variance / 4)
    amp = sqrt_bounds(p * (1-b))[0] - sqrt_bounds((1-p) * b)[1]
    weight_lower = max(F(0), amp)**2
    radius = sqrt_bounds(variance / p)[1]
    scale = 10**8
    left = (energy-radius)*scale // 1
    right = -((-(energy+radius))*scale // 1)
    assert F(left, scale) <= energy-radius < energy+radius <= F(right, scale)
    return dict(overlap_squared=float(p), overlap_squared_exact=str(p),
                source="round62 integer phi_2 with the indicated probe",
                window_halfwidth=2, window_weight_lower=(weight_lower * scale // 1) / scale,
                eigenvalue_interval_outward=[left / scale, right / scale])


def certify(root, stage, name, fourth, baseline):
    tag = name.split("_")[0]
    n, a, inside, missed, interference = map(int, (stage / (name + ".moments")).read_text().split())
    assert 0 < n < 2**91 and inside > 0 and missed >= interference and fourth > 0
    assert tag == "cross" or interference == 0
    energy = F(a, 16*n)
    internal = F(inside, 256*n) - energy**2
    third = F(missed-interference, 256*n)
    far = F(fourth, 256*n)
    variance = F(n*(inside+missed-interference+fourth)-a*a, 256*n*n)
    assert internal >= 0 and internal + third + far == variance
    residual = sqrt(variance)
    raw_moments = dict(norm=n, first16=a, included_second256=inside, missed_third256=missed,
                       signed_center_subtraction256=interference, fourth256=fourth)
    method = stage / (name + ".method.json")
    damped = method.exists()
    details = load(method if damped else stage / (name + ".solve.json"))
    if not damped:
        assert abs(float(energy)-details["energy"]) < 1e-9
        assert abs(sqrt(internal)-details["integer_projected_residual"]) < 1e-10
        assert details["hermiticity_error"] < 1e-12 and details["solver_residual"] < 1e-9
        if details["restart"]:
            assert abs(float(energy)-details["restart"]["lowest_restart_energy"]) < 1e-8
            assert details["restart"]["absolute_overlap"] > .9999999
    counts = np.fromfile(stage / (tag+".counts"), "<i4")
    assert len(counts) == details["new_dimension"] and counts.min() > 0
    raw = 818561 + int(counts.sum())
    old = baseline[tag]
    with (stage / (name+".iw")).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    record = dict(method="damped" if damped else "Ritz", channel=tag,
                  momenta=["Gamma"] if tag == "ground" else ["R", "Kstar"],
                  energy=float(energy), energy_exact=str(energy),
                  full_residual=residual, full_residual_squared_exact=str(variance),
                  relative_reduction=1-residual/old["full_residual"],
                  original_energy=old["energy"], original_full_residual=old["full_residual"],
                  dimension=details["dimension"], included_raw_per_center=raw,
                  excluded_raw=818561 + 16*(stage/"chosen.bin").stat().st_size - raw,
                  residual_components=dict(included=sqrt(internal), omitted_third=sqrt(third),
                                           fourth=sqrt(far), omitted_third_fraction=float(third/variance),
                                           fourth_fraction=float(far/variance)),
                  moments={k:str(v) for k,v in raw_moments.items()}, integer_vector_sha256=digest,
                  calculation=details)
    if tag != "ground":
        record["two_step_probe"] = source_weight(root, stage, tag, name, n, variance, energy)
    return record


def report(root, stage):
    old = load(root/"records/results.json")
    baseline = {x["channel"]:x for x in old["rows"] if x["level"] == 2}
    graph = load(stage/"graph.json")
    selection = load(stage/"selection.json")
    fourth = load(stage/"fourth.json")
    names = fourth.pop("tags")
    norms = fourth.pop("fourth_squared_action")
    assert names[:3] == ["ground","plus","cross"] and len(names) == len(norms)
    assert graph["total"] == selection["selected_orbits"]*1280
    assert sum(graph["third_to_"+key] for key in ("second","third","fourth")) == graph["total"]
    assert fourth["directed_orbit_edges"] == graph["third_to_fourth"]
    assert fourth["raw_edges"] == graph["third_to_fourth"]*64
    assert fourth["direct_pull_checks"] >= 256
    states = {name:certify(root,stage,name,int(b),baseline) for name,b in zip(names,norms)}
    upper = F(states["ground"]["energy_exact"])
    bounds = load(root/"records/bounds.json")
    assert F(bounds["global_lower_exact"]) <= upper <= F(bounds["global_upper_exact"])
    for key, row in states.items():
        row["relative_to_same_stage_Gamma"] = float(F(row["energy_exact"])-upper)
        print(stage.name, key, row["method"], row["energy"], row["full_residual"],
              row["relative_reduction"], flush=True)
    result = dict(parameters=old["parameters"], momenta_in_units_of_pi=old["momenta_in_units_of_pi"],
                  selection=selection, graph=graph, fourth_graph=fourth, states=states,
                  global_ground_lower_exact=bounds["global_lower_exact"],
                  global_ground_upper_exact=str(upper))
    (stage/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    report(*map(Path,sys.argv[1:]))
