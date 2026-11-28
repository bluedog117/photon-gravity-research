# Reproducibility guide

Create a Python environment, install the pinned dependencies and use a C++17 Clang compiler. Run these commands from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r src/three_hop/requirements.txt
python -B verification/check_release.py
python -B src/three_hop/run.py --out replay/a3
python -B src/three_hop/verify.py --out replay/a3
```

For the nested spectral and optical certificates, follow the full replay command in the [README](../README.md). Compare replay outputs against the [validation record](../verification/replay-results.json). Runtime and floating-point roundoff can vary with the platform.
