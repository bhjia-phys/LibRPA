# Theory notes

These notes explain the theory and numerical methods used by LibRPA. They are
read directly from the source tree and are outside the code and documentation
builds through the Sphinx `theory/**` exclusion. User and developer guides
remain in the built documentation sections.

## Shared numerical methods

- [Selectable Padé, AAA and ridge continuation](analytic_continuation.md)

- [Padé continuation and numerical breakdown](numerical_methods/pade.md)
- [Bloch phases in k-star reconstruction](numerical_methods/bloch_phase.md)
- [Crystal symmetry of periodic C-G products](numerical_methods/cg_symmetry.md)
- [Real-space screened interaction from an irreducible q grid](numerical_methods/wr_real_space.md)

## GW

- [Correlation part of the screened Coulomb interaction](gw/correlation_screened_coulomb.md)
- [Analytic head and wing of the dielectric matrix](gw/analytical_head_wing.md)

## RPA

- [Conventional k-space RPA](rpa/conventional.md)
- [Ordered spinor charge response](rpa/ordered_soc.md)

## QSGW

- [Self-energy staticization](qsgw/staticization.md)
