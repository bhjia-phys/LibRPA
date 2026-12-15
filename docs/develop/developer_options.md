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

### Testing irreducible X intermediates in periodic χ₀

Set `LIBRPA_CHI0_X_STARS=1` to reuse X half-products in a symmetry-enabled
LibGDLA calculation with real scalar orbitals, one spin, complete unmasked
bands and AO and auxiliary shell layouts. This requires a LibGDLA build
with `set_x_stars`. The default computes every required X directly.
For a fixed atom pair the ABF, partner AO and local AO axes transform
with transposed real shell rotations. Missing representatives, different
atom pairs and sources in other memory batches retain direct products.

Inspect `LibGDLA chi0 X stars restored_local_both_signs` in each rank log.
The count includes both signs and may be replicated across ranks. Compare
with this variable unset on the same inputs. Screening and symmetry errors
in the original C or G matrices can affect the reconstructed products.
The Green's function check below tests a different operation.

### Testing full-grid Green's functions with irreducible k points

`LIBRPA_GF_FULL_KSTARS` is a process environment variable. The default
uses the supplied full grid. For a symmetry-enabled scalar kBLACS run
with one spin, one process per k-point matrix, AO shell layouts, unmasked
bands and a complete reduced star mapping, the following modes are available.

- `check` evaluates both paths. It compares every requested complex AO
  matrix over all ranks and falls back to the direct result for that call
  if a difference is nonfinite or exceeds `1e-10` in absolute value.
  Inspect `GF full-grid k-star check` in the rank logs for both signs
  and all times. This mode includes duplicate work.
- `1` uses the representative products without a comparison. Use it only
  after checking the same input, settings and gauge. Symmetry-related
  eigenvalues, occupations and AO products must agree. A complete grid
  alone cannot establish this property.

Both modes subdivide the crystal stars using the input occupations and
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
