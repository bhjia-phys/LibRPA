# Crystal symmetry of periodic C-G products

For one real scalar spin channel let $C_{AI}^{upq}(T)$ be a local RI
coefficient with auxiliary index $u$ and AO index $p$ on site $A$.
The contracted AO $q$ is on $I+T$. One half-product at either time sign
is

$$
 X_{AK}^{upj}(V,\tau)
 =\sum_{I,T,q} C_{AI}^{upq}(T)\,G_{IK}^{qj}(V-T,\tau).
$$

The other orientation uses $G_{KI}^{jq}(T-V,\tau)$. The same rotation
rule holds for this orientation. A real-space symmetry maps all three
sites, including each site's lattice return. Relative cell labels are
taken modulo the Born–von Kármán period.

Let $D_{A,\mathrm{aux}}$, $D_A$, $D_I$ and $D_K$ be the real orthogonal
shell rotations from source to destination components. Under the operation,
$C$ acquires one factor on each of its three indices and $G$ one on each
of its two indices. The mapped sum over $I,T$ is a permutation of the
original sum. Orthogonality gives
$\sum_{q'}(D_I)_{q'q}(D_I)_{q'r}=\delta_{qr}$. The remaining factors give

$$
 X_{A'K'}^{u'p'j'}(V',\tau)
 =\sum_{u,p,j}(D_{A,\mathrm{aux}})_{u'u}
             (D_A)_{p'p}(D_K)_{j'j}\,X_{AK}^{upj}(V,\tau).
$$

LibGDLA stores the last two axes in opposite orders for χ₀ and GW.
Both reuse paths require the same ordered site pair and the original
direct source tile. The code only rotates a complete sum, before any
closure or exchange that consumes the restored tile.

The identity assumes that the screened inputs transform covariantly.
Full-grid orbital products also need the [Bloch phase and time-reversal
conventions](bloch_phase.md). Checking occupations and eigenvalues can
exclude incompatible rotations but cannot establish covariance of the
orbital coefficients. Reconstructing a star from one member copies the
source's numerical errors. It does not average them over the group.
