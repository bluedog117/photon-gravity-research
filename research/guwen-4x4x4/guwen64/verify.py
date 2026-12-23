"""Quick arithmetic check of the archived moments. Uses only Python's standard library."""
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(stage):
    records = json.loads(stage.read_text())
    graph = records["graph"]
    exterior = records["fourth_graph"]
    assert graph["total"] == 1280 * records["selection"]["selected_orbits"]
    assert graph["total"] == sum(graph[k] for k in ("third_to_second", "third_to_third", "third_to_fourth"))
    assert graph["third_to_fourth"] * 64 == exterior["raw_edges"]
    assert exterior["target_orbits"] * 64 >= exterior["raw_targets"]
    for key, row in records["states"].items():
        data = {k: int(v) for k,v in row["moments"].items()}
        n, a = data["norm"], data["first16"]
        b = data["included_second256"] + data["missed_third256"] + data["fourth256"]
        b -= data["signed_center_subtraction256"]
        energy = Fraction(a, 16*n)
        eta2 = Fraction(b, 256*n) - energy**2
        assert str(energy) == row["energy_exact"] and str(eta2) == row["full_residual_squared_exact"]
        assert float(energy) == row["energy"] and math.isclose(math.sqrt(eta2), row["full_residual"], rel_tol=1e-15)
        v = row["residual_components"]
        norm = math.hypot(v["included"], v["omitted_third"], v["fourth"])
        assert math.isclose(norm, row["full_residual"], rel_tol=1e-15)
        if "two_step_probe" in row:
            source = row["two_step_probe"]
            p = Fraction(source["overlap_squared_exact"])
            left, right = map(lambda x: Fraction(str(x)), source["eigenvalue_interval_outward"])
            assert left < energy < right and min(energy-left, right-energy)**2 * p >= eta2
            with localcontext() as context:
                context.prec = 70
                prob = Decimal(p.numerator) / Decimal(p.denominator)
                leakage = Decimal(eta2.numerator) / (4 * Decimal(eta2.denominator))
                bound = max(Decimal(0), (prob*(1-leakage)).sqrt()-((1-prob)*leakage).sqrt())**2
                assert 0 <= bound - Decimal(str(source["window_weight_lower"])) < Decimal("0.000000011")
        print(stage.stem, key, row["method"], f"E={float(energy):.12f}", f"eta={math.sqrt(eta2):.12f}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to run this check")
    for root in (HERE.parent/"guwen62", HERE):
        for line in (root/"SHA256SUMS.txt").read_text().splitlines():
            digest, name = line.split("  ", 1)
            assert sha256((root/name).read_bytes()).hexdigest() == digest, name
    for budget in (60000, 300000, 1500000):
        check(HERE/"records"/f"b{budget}.json")
