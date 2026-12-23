# Gu–Wen N-type lattice spectrum · Round 62

## Initial 4 × 4 × 4 calculation

Round 62 constructs the compact Hamiltonian and curvature probes, compares one- and two-hop variational states, and records spectral bounds and checks. The two-hop cross-polarization full residual is 0.896402119. The separate 2 × 2 × 2 three-hop regression has dimension 81,360, lowest Ritz energy 90.652195448 and full residual 0.686806432.

The study uses a periodic 4 × 4 × 4 lattice, n_G = 3, and unit compact couplings. The model is H = H_U + H_J + H_g. The cross-polarization probe is the antisymmetric b_xy combination. The R = (π, π, π) and K* = (π, π, π/2) results agree for the selected support. This does not establish equality of the exact dispersions.

## Reproduction

From the directory containing the guwen folders, create a Python environment and install the pinned dependencies.

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r guwen62/requirements.txt
.venv/bin/python -Bu guwen62/replay.py --out run62
~~~

Run from the parent directory containing the guwen folders. Requires a little-endian machine, Python, NumPy, SciPy and Clang with C++17 and 128-bit integer support.

Numerical records are in [records](records/). The full residual is the norm of (H − E)ψ for the normalized trial state. Energies are total lattice energies. The Rayleigh values and residuals describe the specified trial states and do not identify the exact global spectrum.
