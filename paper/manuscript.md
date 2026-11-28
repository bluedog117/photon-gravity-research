# Certified finite-volume spectrum and curvature response of the Gu–Wen N-type lattice model

bluedog · diuhs

## Abstract

We study the compact Gu–Wen N-type Hamiltonian on a periodic 2 × 2 × 2 lattice at clock parameter n_G = 3 and unit couplings. Exact symmetry reduction takes the 651,201 configurations reachable within three Weyl hops from the zero configuration to 81,360 states at R = (π, π, π). The lowest Ritz energy is 90.65219544788553 and its full-space residual is 0.6868064323497743. Independently, finite-volume spectral certificates establish a unique ground state and a global gap of approximately 4.49458. We bound the spectral responses of two curvature probes. At least one nonzero cross-polarization line lies between 62.3532627367419 and 63.3257730759301. The lowest symmetry-allowed cross state has relative weight at most 1.572350627688 × 10⁻¹². Its probe amplitude first appears at ninth order about the diagonal limit.

## 1. Introduction and model

Gu and Wen proposed two microscopic models for emergent helicity-two excitations [1]. For their N-type model, the proposed linear dispersion rests on a spin-wave and quantum-freeze argument in a strongly interacting regime. We examine the original compact Hamiltonian in a finite volume without making that approximation. Related lattice constructions include the algebraic spin liquid with soft graviton excitations studied by Xu [2] and the Lifshitz gravity phases studied by Xu and Hořava [3]. Here the aim is to certify spectral data for the specific compact Hamiltonian of Ref. [1]. Our contributions are reproducible finite-volume spectral certificates, bounds for specified curvature probes, and a calculation of the first perturbative order of a weak transition.

We use H = H_U + H_J + H_g of Eq. (60) of Ref. [1], with all four tilded couplings set to one. There are 48 three-level variables, ordered by xx, yy, zz, xy, yz, zx and then by the periodic cell. In the L basis, let X_a shift a configuration by a modulo three. The implementation writes H = D + T, with T the sum of 160 directed shifts, each paired with its inverse with the same real coefficient. The diagonal energy is given by 16D = 672 + 72(N_Q + N_site) + 144N_face − 36N_trace. Here N_Q counts nonzero vector constraint forms, N_site and N_face count nonzero site and face variables, and N_trace counts nonzero site traces. The finite-volume term and form tables are generated from [1] in the accompanying code. The shift span has rank 35 over the field with three elements, yielding 13 independent conserved labels.

## 2. Weyl reachability and independent residual check

Define A_j by adjoining all configurations reachable in at most j directed hops from the zero configuration. We project its linear span with the eight-element translation character χ_R(a) = (−1)^(a_x+a_y+a_z). An orbit contributes one normalized vector if its stabilizer lies in the kernel of χ_R. The trace of the character projector gives an independent dimension check. The fixed configuration counts for shifts with zero, one, two and three nonzero components are respectively 651,201, 157, 77 and 81, per shift. The resulting dimension is (651201 − 3 × 157 + 3 × 77 − 81)/8 = 81360.

| Trial space | Dimension | Lowest Ritz energy | Full residual |
|---|---:|---:|---:|
| A₂, unprojected | 12,685 | 41.61365083802485 | 0.03457387158882 |
| A₂ at R | 1,568 | 91.12357475431656 | 6.78115496094398 |
| A₃ at R | 81,360 | 90.65219544788553 | 0.68680643234977 |

The Ritz residual is the norm of (H − ε)v for a normalized v. Its square splits into the sum of squared residual norms inside and outside the trial space. The internal residual for A₃ at R was 2.73 × 10⁻¹³. The external term was computed by applying the untruncated operator to the entire trial vector, combining amplitudes before summing squared moduli. An independent raw-coordinate reconstruction agreed on all 957,292 nonzero entries and recovered the same full residual in double precision. Weighted Hermiticity was also verified in integer arithmetic.

## 3. Finite-volume spectral certification

The global ground state is unique and lies at Γ. Its total energy lies in [41.6136449372770, 41.6136449522757]. A certified enclosure for the global first gap is [4.49457923974, 4.49458135978]. Exactly 25 eigenstates, counted with multiplicity, lie below total energy 49.2. The 24 excited states in this count carry nonzero conserved labels. Curvature probes that preserve the labels therefore have exactly zero overlap with them when acting on the ground state.

The certificates combine a diagonal-cutoff enumeration with lower bounds on the complementary operator. For a threshold β, a positive complementary block Q(H − β)Q permits elimination of that block by the Schur complement. Positive comparison margins give upper bounds on the number of low roots. Bare-seed trial subspaces give matching lower bounds via the variational principle. For the cross symmetry sector, there is exactly one root below total energy 94. With a normalized trial Rayleigh quotient μ below β and full residual r, the isolated lowest eigenvalue is bounded below by μ − r²/(β − μ). The bound uses the certified lower threshold for the second eigenvalue. Floating-point eigenvectors supply trial data, and the certificate inequalities use exact integer or rational arithmetic.

## 4. Curvature spectral response

Let g be the exact ground state and let B denote a staggered curvature probe. For each excited state e_j with energy E_j, the relative response is |⟨e_j,Bg⟩|²/‖Bg‖² at frequency ω_j = E_j − E_g. Using the curvatures of Eqs. (47)–(48) of Ref. [1], the plus probe is one quarter of the staggered sum of sin Θ_xx − sin Θ_yy. The cross probe is 1/√8 times the staggered sum of sin Θ_xy. Both probes are odd under simultaneous reversal of the trits. Their reflection and axis-exchange characters select distinct symmetry sectors.

| Probe and statement | Frequency interval | Certified relative weight |
|---|---:|---:|
| Plus, dominant band | [47.05, 47.15] | ≥ 0.9365512 |
| Cross, lowest allowed state | [49.3958702072309, 49.3958920814969] | 0 to 1.572350627688 × 10⁻¹² |
| Cross, at least one nonzero line | [62.3532627367419, 63.3257730759301] | Strictly positive in the interval |
| Cross, dominant band | [97.5, 99.5] | ≥ 0.9554754 |

![Certified frequency intervals](frequency-intervals.svg)

Figure 1. Certified frequency intervals in model energy units. The marks show interval positions and widths. The lower cross interval locates an allowed eigenstate whose weight may be zero. The precise endpoints and weight statements appear in the table.

A filtered trial overlap and its full residual certify the existence of the intermediate cross line. Specifically, if the optical source has no spectral support within δ of the trial energy μ, its overlap with the trial vector is bounded by the trial residual times the source norm divided by δ. Applying this argument to a first-degree polynomial in H acting on the source suppresses the dominant high-frequency band. The verified nonzero filtered overlap then bounds the distance to a nonzero line. In the wider interval [62, 64], the certified cross weight is at least 1.944449268506 × 10⁻⁸. The first visible plus frequency lies in [13.4826211366643, 47.1022673562063].

For the lowest allowed cross state we instead bound the overlap from above. Put O = √32 iB_cross. With normalized trial states v and φ and energy interval centers ê and ĝ, introduce auxiliary vectors z_e and z_g and compute R_e = Oφ − (H − ê)z_e and R_g = O* v − (H − ĝ)z_g. The estimator ⟨v,R_e⟩ + ⟨R_g,φ⟩ − ⟨v,Oφ⟩ vanishes exactly. If d_e and d_g are trial-state norm-error bounds, expanding about v and φ gives residual contributions d_e‖R_e‖ + d_g‖R_g‖ and a product error at most 16 d_e d_g. The energy-center errors add the terms Δ_e(|⟨v,z_e⟩| + d_e‖z_e‖) and Δ_g(|⟨φ,z_g⟩| + d_g‖z_g‖), where Δ denotes the respective interval half-width. Integer full-space moments and outward rounding yield the upper bound in the table. Its interval includes zero.

## 5. Perturbative order of the weak cross transition

We interpolate H(t) = D + tT, with the unit-coupling physical model at t = 1. Starting from the bare vacuum, the probe produces 16 directed curvature configurations. Their shortest Weyl distances to a representative of the lowest bare cross state are nine for eight configurations and ten for the other eight. An affine ternary code with 45 free coefficients encodes the shortest-word problem. A dynamic program over a cut of at most 16 trits recovers every optimal word. Reversing the elimination order reproduces the same solutions. There are 24 globally shortest words.

We sum their hop orders and probe insertion positions with exact rational energy denominators. An independent projected-orbit recurrence reproduces all coefficients through order nine. With a fixed real phase convention, the leading amplitude is −1.1174504892766496 × 10⁻¹⁷ t⁹. The normalized relative weight begins at 2.4973911919692463 × 10⁻³⁴ t¹⁸. This expansion establishes a nonzero response for sufficiently small positive t. At t = 1, the finite-basis estimates have magnitudes near 10⁻¹⁷ and move by approximately 27% on the last basis expansion. The full-space upper bound in Section 4 is used for the original couplings.

## 6. Scope and reproducibility

The certificates concern one periodic volume and one coupling point. Establishing gapless helicity-two excitations would require controlled multi-volume spectra at momenta near R, polarization identification, and a positive continuum pole residue. A separate argument is needed to identify a shared microscopic origin of photon and graviton excitations and to establish universal gravitational coupling.

The data and code accompanying this manuscript include the projected sparse matrix and trial states, exact moment and shortest-word records, and a replay program for the spectral and optical certificates. The README maps the tables to their source records.

## References

[1] Z.-C. Gu and X.-G. Wen, “Emergence of helicity ± 2 modes (gravitons) from qubit models,” Nuclear Physics B 863, 90–129 (2012). DOI 10.1016/j.nuclphysb.2012.04.018. arXiv:0907.1203v3.

[2] C. Xu, “Gapless bosonic excitation without symmetry breaking: An algebraic spin liquid with soft gravitons,” Physical Review B 74, 224433 (2006). DOI 10.1103/PhysRevB.74.224433.

[3] C. Xu and P. Hořava, “Emergent Gravity at a Lifshitz Point from a Bose Liquid on the Lattice,” arXiv:1003.0009.
