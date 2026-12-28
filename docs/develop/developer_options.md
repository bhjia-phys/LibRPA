# Developer options

These internal options are read from the standalone driver's input and stored
in the C++ `DevOptions` structure (`src/utils/dev_options.h`). They are intended
for development and prototype comparisons rather than the public C/Fortran
options interface.

## Crystal symmetry in periodic calculations

Space-group operations first assign each real-space atom-pair image to
its first generating operation, including lattice returns and periodic
wrapping. After this assignment only seeds with at least one target enter
the contraction. This preserves the operation, spin and gauge of every
restored image. The standalone finite-image builder still returns the
unfolded representatives.

The driver keyword `use_symmetry` sets the EXX, RPA and GW switches
together. Each stage enables the following reductions automatically when
its symmetry switch is on and the input supports them. For a direct
reference, run the full grid with `use_symmetry = f` and the same tolerances.
Use a full-grid dataset for this comparison so the reference has all the
wavefunctions it needs.

Full-grid scalar reuse requires identical occupations and occupied
eigenvalues within `1e-11` Ha throughout each star. When this check fails,
LibRPA keeps the original Green functions and direct C-G products while
retaining the existing output-sector reductions. Input files containing
only irreducible k points still use their usual reconstruction.

### Irreducible X intermediates in periodic χ₀ and GW

LibGDLA can reuse X half-products with real scalar orbitals, one spin,
complete unmasked bands and AO and auxiliary shell layouts. This requires
a LibGDLA build with `set_x_stars`. For a fixed atom pair the ABF, partner
AO and local AO axes transform with transposed real shell rotations.
Missing representatives, different atom pairs and sources in other memory
batches retain direct products.

Inspect `LibGDLA chi0 X stars restored_local_both_signs` in each rank log.
The count includes both signs and may be replicated across ranks. Screening
and symmetry errors in C or G can affect reconstructed products.

The real periodic GW solver also reuses C-G products when it supports
`set_x_stars`. Its shared plan covers both time signs. On a full grid it
checks each rotation against all bands, including empty states, and drops
rotations that map a k point outside its star or violate the spectral
tolerance `1e-11 * max(1, |E|, |E'|)` in Hartree. Inspect
`GW C-G spectrum-compatible operations` and `LibGDLA GW X stars
restored_local_last_call`. The latter counts local reconstructions in the
last solver call, including recomputation across GPU slices. The CPU solver
requires a local source. Compact GPU panels require it in the same slice.

A small error in a C-G product does not bound the error of a quasiparticle
root after analytic continuation. Check the full spectrum as well as the
band edges. For a numerical audit, compare each restored tile with a
direct contraction of the same screened inputs before using it in GW.

### Magnetic projection of real-space SOC operators

For an explicit magnetic operation table and an unshifted periodic mesh,
set `LIBRPA_SOC_SECTOR_PROJECTION=1` on every rank to test projection
before the EXX and GW operators enter the band basis. The default is off.
Enable the crystal symmetry routes for EXX and GW. Supply both spinor
components and the complete band space to GW. A missing spin table,
incomplete periodic coverage, or inconsistent switch values are errors.
The active magnetic actions must form a group, including the spin part
up to a global phase. Equivalent copies must have equal multiplicities.
Each active rotation must preserve the Born-von Karman translation
lattice. For a row rotation \(g\) and periods \(n_i\), each
\(n_i g_{ij}/n_j\) must be integral. Otherwise the same periodic block
would acquire different images depending on which copy was rotated.
Only the supplied group acts on the spin channels. A magnetic subgroup
without time reversal retains its spin polarization.

Let \(b=(I,J,R)\), and let \(H_b\) be the operations that fix this label
modulo the simulation cell. Average each representative over \(H_b\),
including the orbital rotation, spin mixing and, for an antiunitary
operation, the conjugation and spin reversal. Expand the resulting block
once to each distinct target. For any target \(g b\), all operations
taking \(b\) there are \(gH_b\). This gives the same average as projecting
the expanded operator on the full group. It cannot recover independent
contributions discarded by screening the representative.

Pair the expanded spinor blocks by
\[
   X_{IJ}^{ab}(R) \gets
   \tfrac12 [X_{IJ}^{ab}(R) + X_{JI}^{ba}(-R)^\dagger].
\]
Each process supplies both halves to the additive redistribution. The two
signs of imaginary time are handled separately. Neither operation makes
a positive-frequency self-energy Hermitian. Raw per-rank time files can
contain partial contributions and must be summed by key.

This switch changes the computed operator. QSGW checkpoints record it
and reject a mismatch on restart. Compare runs with and without projection
and check the changes to spectral quantities. Keep the independent
endpoint covariance test enabled. The separate time-reversal reuse
switch can save contractions without changing the chosen projector.

### Time-reversed spin channels in periodic SOC calculations

Set the internal environment variable `LIBRPA_SOC_TR_REUSE=1` on every
MPI rank to test spin-pair reuse (default off). This optimization uses
the complex periodic LibGDLA route with two spinor components, one spin
channel, k-distributed eigenvectors, complete bands and zero LibRI G
threshold. The response also requires an empty band mask. It is independent
of the crystal symmetry switches and of the GW signed-time batching option.

In a real orbital basis, time reversal gives
\(G_{11}(R,\tau)=G_{00}(R,\tau)^*\) and
\(G_{10}(R,\tau)=-G_{01}(R,\tau)^*\). The real RI coefficients preserve
these relations in C-G. For each channel pair and time node the solver
checks the actual local G blocks at both time signs. The MPI-wide maximum
absolute residual must be at most `1e-10` and at most `1e-8` times the
maximum partner magnitude for each sign. A mismatch in support, shape or
values on any rank keeps both direct contractions for that pair.

The two signs from the off-diagonal spin partners cancel in the bubble,
so the pair contributes twice the real part of the upper-channel bubble.
GW also checks that the imaginary part of the screened interaction in
cell and time space meets the same bounds. It restores the missing spin
channel with the appropriate sign before the frequency transform and
before joint spatial spin restoration. This operation does not enable
scalar X-star rotations for spinors.

For each accepted GPU spin pair, a LibGDLA build providing
`cal_chi0s_spinor()` also checks the screened periodic G blocks for
both signs. Hermitian fields allow adjoint mirrors. Two skew-symmetric
fields allow transpose mirrors because their signs cancel in χ₀.
The test requires real C and reversed support, including self-mirrors.
Each sign must meet absolute and relative bounds of 1e-11 and 1e-8.
Check `SOC chi0 mirror` for the selected relation and the number of
local blocks restored. A failed check retains direct evaluation of
both orientations. Older builds use the ordinary χ₀ call.

With this same setting, the periodic SOC GPU driver requests checked
adjoint mirrors for paired GW on full real-space rows when LibGDLA
supports them. The library verifies real C, Hermitian W and both signs
of G after folding and screening. Each call chooses direct or mirrored
closures using the same communication plan. In the `GW compact` log,
`mirrored` counts restored blocks per sign across all ranks. Check
`reused_w` on the second spin call and `reused_x` on each call.
An older library continues to use the ordinary paired calculation.

Inspect `SOC TR chi0`, `SOC TR Wc` and `SOC TR GW` in the rank logs.
Count successful checks on **one** rank and confirm the counts against
`Call cal_chi0s` and `Call LibGDLA cal_Sigmas`. Compare every imaginary-axis
self-energy and quasiparticle root with a run omitting the variable.
Analytic continuation may amplify small changes in the imaginary-axis data.

For periodic complex GW with a positive W threshold, read
`SOC TR screened Wc` once per time node. `tiles` counts all blocks and
`retained` counts those whose largest magnitude exceeds that threshold.
With one contributor per periodic atom-pair image, either the raw or
retained set may pass the reality check. On aliasing or unsupported
layouts the solver uses the original full-field check. The G check
still applies. An empty retained set can save calls without saving
appreciable time.

### Spinor C-G products from a fixed-site operation

Set `LIBRPA_SOC_X_REUSE=1` on all ranks to request this independent
optimization (default off). Use a periodic complex LibGDLA build with
conjugating X images, explicit SOC actions and AO and auxiliary shells.
The corresponding real-space symmetry route must be active. Use one
spin channel, two components, k-distributed states, complete bands and
zero G threshold. The response also requires unordered, unmasked bands.

The solver selects a site-preserving involution with real diagonal
orbital signs. The spin action, including time reversal for an
antiunitary operation, must preserve each channel up to a real sign.
For such an operation, write \(s_a\) for the AO signs and \(\eta\)
for the channel sign. The G test compares the mapped block to
\(\eta s_a s_b G_{ab}\), conjugating G for an antiunitary operation.
C has a third (auxiliary) sign and no spin sign. Periodic ownership and
support must match after screening. C must meet an additional absolute
bound of `1e-12`. G must pass the spin-pair bounds above at both time
signs. Failure clears the active image plan before the next contraction.

Inspect `SOC X C` for the chosen operation and `SOC X G` for each
channel tested. A zero phase selects direct products. Local error
prints can stop after the first failed tile. A nonzero phase permits
reuse in compatible batches. Check backend counters and wall time to
measure actual savings.

### Full-grid Green's functions with irreducible k points

The scalar kBLACS path uses representatives for one spin, one process
per k-point matrix, AO shell layouts, complete unmasked bands and a
complete reduced star mapping. The input AO products must respect the
declared symmetry. The cRPA q-star-only route keeps the original grid.

The algorithm subdivides the crystal stars using the input occupations and
eigenvalues. Members must have identical occupations and agree within
`1e-11` Ha on each band contributing to the requested time signs. A paired
call checks the union of both sign selections. Read `representatives` and
`crystal_stars` in the rank log to distinguish the number of products
per time from the nominal star count. This prefilter cannot detect
inconsistent wavefunctions or bound the AO error.

Each representative owner forms one product per time and rotates it into
all target k gauges before the existing Fourier transform and reduction.
Full-grid occupations already have per-member weights. The separate path
for input files containing only irreducible k points retains its original
star weights. Spinors, masked full-grid calculations and matrices split
across BLACS ranks keep their existing routes.

## Distributed QSGW work

The following internal environment switches default to off. Set each
one consistently across MPI ranks. For a control, omit that variable
and keep inputs, cutoffs, MPI layout and other switches fixed.

- `LIBRPA_SIGC_K_BATCH=1` groups the real-space self-energy transform
  and projection onto complete target k points. It requires replicated
  target wavefunctions, full matrix storage, more than one k point and
  no simultaneous AO matrix dump. Existing k-local and dense root
  projection paths take precedence. For coefficients stored as
  (band, AO), the product is
  \(\overline C_a\,\Sigma^{ab}\,C_b^T\), including the off-diagonal
  spin components. The solver restores distributed matrix ownership
  and gathers only the band diagonals to the root. A 64 MiB limit
  applies to each packing array. Large layouts or Fourier support keep
  the previous path. `Sigma rotation batched over` records eligible
  targets. Check the timer as an individual transform can fall back.
- `LIBRPA_HARTREE_K_OWNER=1` requires an active Hartree inner loop and
  multiple ranks. Each owner diagonalizes its trial k points. Ranks
  determine occupations from the complete spectrum and reduce the AO
  density over owners. The periodic Hartree kernel receives the same
  grid and reference density. Intermediate potential projections use
  bounded panels on eligible layouts. The residual test still includes
  both AO and reference-band matrices on the mesh and requested path.
  The solver publishes a full set of trial eigenvectors only on
  acceptance. Include `QSGW Hartree accepted eigenpair sync_s` in the
  timing in addition to the per-step grid, field and feedback timers.
  Check each residual, gap and acceptance decision, both exported
  Hartree representations and the first step after a restart.

## Real FP64 Gamma screening

For scalar, non-SOC calculations on a single Gamma k point and q point
with one BvK cell, Wc screening uses real FP64 under the real orbital and
auxiliary-basis input convention. Selection uses this mesh and spinor metadata;
it does not scan matrix values or apply an imaginary-part tolerance. Arbitrary
complex auxiliary-basis representations are outside this real-path contract.

The caller must supply real-valued scalar orbitals and a real-valued auxiliary
basis in the representation actually used for screening. This condition must
remain true after any auxiliary-basis compression or transformation. Complex
storage of real-valued data is allowed, but an arbitrary complex rephasing or
basis transformation is not covered. A single Gamma point and the absence of
SOC alone do not establish this input condition. The implementation assumes
this contract; it neither verifies it by scanning matrix entries nor provides
an automatic complex fallback for inputs that violate it.

This includes no head correction and real head-only corrections (ordinary or
s-projected). Imaginary-frequency scalar dielectric heads use real storage
throughout the internal interface, matching the existing public input.
Dense GW keeps these tiles real through
the cosine transform. Full head/wing, spinor and symmetry-restored chi0
calculations use complex FP64. On a multi-k mesh every q uses complex FP64,
including Gamma, for the Coulomb powers, dielectric solve and Wc products.

## Gamma optical correction inputs

When a head correction is supplied at Gamma, options `5` and `53` construct
the head direction from the s-only submatrix of the bare Coulomb matrix used
in the dielectric. This submatrix must have a real symmetric representation
in the active auxiliary basis, including after compression or transformation.
Complex storage of real-valued entries is allowed. Auxiliary l-shell metadata
must describe that basis, with at least one s shell and a positive s-head mode.
For option `5`, the supplied real imaginary-frequency dielectric heads must
match the calculation's frequency grid.

These s-head conditions also apply to Gamma on a multi-k mesh, where the Wc
calculation uses complex arithmetic. They are separate from the single-Gamma
real-Wc conditions above. Full head/wing options `3` and `53` retain complex
screening; option `3` does not use the s-only head construction.

The s-head implementation extracts real components and uses a real symmetric
eigensolver. It does not test imaginary components against a tolerance or
switch to a complex s-head construction. Inputs with a nonzero imaginary
s-only Coulomb block are outside this contract, including arbitrary complex
rephasings of s functions that produce such a block. Removing the old
imaginary-part diagnostic does not extend the supported input representation.

## `use_mixed_type_ddla`

- Default: `false`.
- Prerequisites: a `LIBRPA_USE_DDLA=ON` build and `linear_algorithm = ddla`.
- Enable with `use_mixed_type_ddla = true` in the driver input.

The option selects mixed real/complex FP64 products in eligible cRPA
pair-density contractions. The CPU-handle path keeps the real coefficients
in native storage. Wc selects its scalar type independently.

## Default-on acceleration fast paths

The following `DevOptions` switches default to `true` and can be set to `false`
in the standalone driver input for reference comparisons without changing the
public C/Fortran options ABI:

| Option | Default | Effect |
| --- | --- | --- |
| `sigc_ks_fast` | `true` | Frequency-distributed dense BLAS R-to-k Fourier transform and OpenMP AO-to-KS projection for serial-eigenvector `Sigma_c` (`n_aos <= 1024`, `n_bands <= 1024`). |
| `chi0_q_batch_auto` | `true` | Automatic batched dense-panel R-to-q Fourier transform and ABF shrink/unfold for scalar `chi0` and `Wc`. |
| `chi0_q_batch_auto_gpu` | `true` | Device execution of automatic `chi0_q_batch_auto` projection products when `use_gpu` is active. |
| `wc_q_pool` | `true` | Automatic 1x1 per-rank q-group pool parallelism in `compute_Wc_freq_q` when multiple non-Gamma q-points fit on a single rank (`n_abf <= 1024`). |
