# Numerical methods and repository layout

| Path | Purpose |
| --- | --- |
| `src/three_hop/` | Standalone model construction, reachability, sparse Ritz solve and independent verification |
| `results/` | Reviewable numerical records, exact endpoints and certificate summaries |
| `assets/guwen61-reproducible.zip` | Full replay source, integer witnesses and earlier certificate dependencies |
| `paper/` | Editable manuscript, frequency interval figure and PDF renderer |

The three-hop solver generates the compact Weyl model, forms translation orbits at R, constructs a sparse Hermitian matrix and computes its lowest Ritz pair. The full residual includes every outgoing hop from the trial support. The full replay checks finite-volume spectral and optical bounds with integer or rational arithmetic and recomputes the leading perturbative coefficient.
