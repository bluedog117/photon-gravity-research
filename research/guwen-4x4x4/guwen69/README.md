# Gu–Wen N-type lattice spectrum · Round 69

## Cross-center contact interference

Round 69 fixes the fourth-shell coefficients and optimizes selected lower-shell directions, including 38,448 previously excluded physical configurations. The final full residual is 0.111995331041 and the Rayleigh energy is 440.866233164447. An independent enumeration checked 18,854 nonzero ordered contact entries. Five- and seven-thread runs gave identical integer increments.

The study uses a periodic 4 × 4 × 4 lattice, n_G = 3, and unit compact couplings. The model is H = H_U + H_J + H_g. The cross-polarization probe is the antisymmetric b_xy combination. The R = (π, π, π) and K* = (π, π, π/2) results agree for the selected support. This does not establish equality of the exact dispersions.

## Reproduction

From the directory containing the guwen folders, create a Python environment and install the pinned dependencies.

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r guwen62/requirements.txt
.venv/bin/python -Bu guwen69/replay69.py --out run69 --threads 6 --check-witness
~~~

For round 64 and later, run from the parent directory containing all guwen folders. Reconstruction may require substantial temporary disk space. See the [Chinese detailed report](README.zh-CN.md) for tables, implementation details and limitations.

Quick checks, where provided, use the archived integer witnesses. Full reconstruction requires Clang and may use over 160 GiB of temporary disk space for the later rounds.

Numerical records are in [records](records/). The full residual is the norm of (H − E)ψ for the normalized trial state. Energies are total lattice energies. The Rayleigh values and residuals describe the specified trial states and do not identify the exact global spectrum.
