# Gu–Wen N-type lattice spectrum · Round 67

## Full fifth-shell interference

Round 67 includes the full fifth-shell action in the joint optimization. The cross-polarization residual is 0.122265774. Residual breakdowns identify substantial unselected third- and fourth-shell contributions.

The study uses a periodic 4 × 4 × 4 lattice, n_G = 3, and unit compact couplings. The model is H = H_U + H_J + H_g. The cross-polarization probe is the antisymmetric b_xy combination. The R = (π, π, π) and K* = (π, π, π/2) results agree for the selected support. This does not establish equality of the exact dispersions.

## Reproduction

From the directory containing the guwen folders, create a Python environment and install the pinned dependencies.

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r guwen62/requirements.txt
.venv/bin/python -Bu guwen67/replay.py --out run67 --threads 6
~~~

For round 64 and later, run from the parent directory containing all guwen folders. Reconstruction may require substantial temporary disk space. See the [Chinese detailed report](README.zh-CN.md) for tables, implementation details and limitations.

Quick checks, where provided, use the archived integer witnesses. Full reconstruction requires Clang and may use over 160 GiB of temporary disk space for the later rounds.

Numerical records are in [records](records/). The full residual is the norm of (H − E)ψ for the normalized trial state. Energies are total lattice energies. The Rayleigh values and residuals describe the specified trial states and do not identify the exact global spectrum.
