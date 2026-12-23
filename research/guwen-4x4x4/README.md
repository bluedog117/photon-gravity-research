# Gu–Wen N-type spectrum on a 4 × 4 × 4 lattice

This follow-up to the [2 × 2 × 2 study](../../README.md) uses a periodic 4 × 4 × 4 lattice with n_G = 3 and unit compact couplings. All energies are total lattice energies. The calculation follows the antisymmetric cross-polarization probe and evaluates the norm of the full-space residual.

## Results through round 69

| Round | Cross-polarization full residual |
| --- | ---: |
| 62 | 0.896402119 |
| 64 | 0.219073247 |
| 65 | 0.163689357 |
| 66 | 0.131400189 |
| 67 | 0.122265774 |
| 68 | 0.115507969 |
| 69 | **0.111995331** |

The round-69 Rayleigh energy is 440.866233164447. The residual decreased by 3.041% from round 68 and remains above the target of 0.1. The round-69 residual components through shell 3, on shell 4, and on shell 5 have norms 0.078813778117, 0.078769329762, and 0.011257674837. Their squared norms sum to the full residual squared.

The round-69 calculation includes signed interference between overlapping outputs from different centers. An independent enumeration checked all 18,854 nonzero ordered contact entries. Five- and seven-thread runs produced identical integer increments. The result is a trial-state Rayleigh quotient and residual. The exact lowest energy and dispersion remain undetermined.

The reference and plus-polarization residuals from round 65 are 0.073111128 and 0.080301154. Equality between R and K* for the selected trial support does not establish equality of the exact spectra.

## Files and reproduction

- [Round 62](guwen62/README.md) establishes the model and initial bounds.
- [Round 64](guwen64/README.md) expands the third shell.
- [Round 65](guwen65/README.md) minimizes the variance.
- [Round 66](guwen66/README.md) adds fourth-shell directions.
- [Round 67](guwen67/README.md) includes fifth-shell interference.
- [Round 68](guwen68/README.md) compares third- and fourth-shell expansions.
- [Round 69](guwen69/README.md) checks cross-center contact interference and gives the final result.
- [Final integer moments and exact residual](guwen69/records/final.json)
- [Independent physical-basis checks](guwen69/records/checks.json)

Large numerical archives are stored in checked parts. From the repository root, run the assembler once before verification or replay. It reconstructs the original files and verifies their SHA-256 hashes.

~~~sh
python3.12 research/guwen-4x4x4/assemble.py
~~~

Run the quick verification using Python 3.12 and a little-endian system.

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r research/guwen-4x4x4/guwen62/requirements.txt
.venv/bin/python -B research/guwen-4x4x4/guwen69/verify.py
~~~

Full reconstruction also needs Clang with C++17 and 128-bit integers, sufficient memory, and substantial temporary disk space. The later rounds can require over 160 GiB. Run from the directory containing the guwen folders and choose an empty output directory.

~~~sh
cd research/guwen-4x4x4
../../.venv/bin/python -Bu guwen69/replay69.py --out run69 --threads 6 --check-witness
~~~

The original calculation, independent physical audit, compiler checks, baseline reconstruction, and quick verification were run. The complete round-69 replay entry point has not been rerun from an empty directory. Detailed original Chinese reports are retained beside each English guide.
