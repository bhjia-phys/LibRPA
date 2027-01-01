# Quasiparticle self-consistent GW

In one-shot GW, the mean-field
orbitals and energies used to construct $G^0$ and $W^0$ remain
fixed. Quasiparticle self-consistent GW (QSGW) updates both by
replacing the frequency-dependent self-energy with a static Hermitian
exchange-correlation potential {cite:p}`KotaniS07,JiaB26`.
Diagonalizing the resulting Hamiltonian gives the orbitals and
energies for the next iteration.

## Static correlation potential

The exchange self-energy is already static. The remaining task is to
construct a static correlation potential $V^c$ from the dynamical
correlation self-energy $\Sigma^{\rm c}_t$. At iteration $t$, the
current orbitals and energies determine the Green's function and
the screened interaction that enter $\Sigma^{\rm c}_t$.
For each wave vector, the matrix elements can be expressed in the
current eigenbasis or in the initial Kohn–Sham basis {cite:p}`JiaB26`.
In the fixed-basis formulation considered here, they are

$$
\Sigma^{\rm c}_{nm}(i\omega_\ell)
=\langle\psi_n^{(0)}|\Sigma^{\rm c}_t(i\omega_\ell)|\psi_m^{(0)}\rangle.
$$

The basis states $\psi_n^{(0)}$ remain fixed throughout the cycle.
The energy assigned to row $n$, however, is the current eigenvalue
with the same band index, measured from the current Fermi energy.
Denoting analytic continuation by
$\mathcal A$, define

$$
P_{nm}(z)=\mathcal{A}\{\Sigma^{\rm c}_{nm}(i\omega_\ell)\}(z),\qquad
e_n=\epsilon_n^{(t)}-E_F^{(t)}.
$$

At a given positive imaginary frequency, the self-energy matrix need
not be Hermitian. The elements $P_{nm}$ and $P_{mn}$ are therefore
continued separately. At a real energy $E$ relative to $E_F^{(t)}$,
the Hermitian part of the continued matrix is

$$
H_{nm}(E)=\frac{P_{nm}(E)+P_{mn}(E)^*}{2}.
$$

For a diagonal element, $H_{nn}(e_n)=\operatorname{Re}P_{nn}(e_n)$.
For an off-diagonal pair, evaluating each row at its own energy would
give $H_{nm}(e_n)$ and $H_{mn}(e_m)$. These are generally not complex
conjugates when $e_n\ne e_m$. Two common prescriptions use the same
energies for both elements {cite:p}`KotaniS07,JiaB26`,

$$
V^{c,A}_{nm}=\frac{H_{nm}(e_n)+H_{nm}(e_m)}2,
\qquad
V^{c,B}_{nm}=\begin{cases}H_{nn}(e_n),&n=m,\\H_{nm}(0),&n\ne m.\end{cases}
$$

For singleton levels, **Mode A** averages the Hermitian part at the two
state energies, while **Mode B** evaluates off-diagonal elements at the
Fermi energy ($E=0$). Both give $V^c_{mn}=(V^c_{nm})^*$.

An exact analytic continuation commutes with a frequency-independent
basis rotation. Constructing the static potential is a separate step:
a rotation can mix diagonal and off-diagonal elements, which Mode B
evaluates at different energies, so applying Mode B in the current
eigenbasis and rotating back can differ from applying it in the fixed basis.

## Multiplets

When two states have the same energy, a change of basis can convert an
on-shell diagonal correction into an off-diagonal entry. Evaluating that
entry at zero would then change the operator. For each level let $P_a$
select its whole index block in the fixed frame. The Mode B extension is

$$
V^{c,B}=H(0)+\sum_a P_a[H(e_a)-H(0)]P_a .
$$

This formula specifies the required matrix elements. The implementation
skips unused targets. Mode A uses the mean of the two on-shell values.
Under `qsgw_static_basis = fixed_reference`, grouping uses current energies
and the original fixed-reference indices, so the covariance statement applies
to rotations inside a common level of those labels; when symmetry-distinct
representations cross across outer iterations (for example a singlet crossing
a doublet), fixed-reference index labels no longer align with sorted live
energies. By default, `qsgw_static_basis = live_eigenbasis` rotates
$\Sigma^c(i\omega)$ into the entering live eigenstates $U$, applies the same
multiplet-block Mode B formula in that basis, and rotates $V^c$ back by
$U V^{c,\mathrm{live}} U^\dagger$, restoring exact crystal-symmetry
covariance across arbitrary band crossings and state hybridization. To make
Mode B continuous across accidental near-degeneracies far from $E_F$ without
introducing global Mode A continuation noise on separated bands,
`qsgw_smooth_degeneracy_ev` ($\sigma$, default `0.3` eV) blends distinct-level
off-diagonals using an energy-windowed Gaussian weight
$w(\Delta e, \bar{e}) = \exp(-((e_a - e_b)/\sigma)^2 - (\bar{e}/E_{\mathrm{win}})^8)$
($\bar{e} = (e_a + e_b)/2$, $E_{\mathrm{win}} = 22\text{ eV}$):

$$
V^{c,B,\mathrm{smooth}}_{ab} = w(\Delta e, \bar{e})\,H_{ab}(\bar{e})
+ \bigl(1 - w(\Delta e, \bar{e})\bigr)\,V^{c,B}_{ab}(0),
$$

with $w$ clamped to zero for $|e_a - e_b| \ge 6\sigma$, $|\bar{e}| \ge 1.55\,E_{\mathrm{win}}$
($34.1\text{ eV}$), or $\sigma = 0$. This leaves well-separated pairs and deep
semi-core shells (where real-axis Padé continuation enters the Auger branch cut)
bit-for-bit identical to pure $E = 0$ Mode B while eliminating discontinuous jumps
across valence and conduction accidental near-degeneracies.

For a block pair, let $X_l$ denote the matrix of samples at $i\omega_l$.
Independent rotations act by $X_l\mapsto U_a^\dagger X_l U_b$. Scalar
Padé fits of individual entries generally do not commute with this action.
The implementation builds an orthonormal basis $Q_j$ of the sample span
by two-pass Gram-Schmidt in frequency order with Frobenius inner products.
Directions with residual norm below 64 machine epsilons times the maximum
sample norm are discarded. A fixed orthogonal reflection spreads the first
coordinate over all retained channels to avoid structural zero pivots.
The basis follows the block rotations and the samples
$c_{jl}=\mathrm{Tr}(Q_j^\dagger X_l)$ are invariant. Continue each scalar
channel with the selected method, reconstruct the block, then form the
Hermitian part with the reverse block. A zero block needs no fits.
Rank decisions and ill-conditioned continuations are sensitive to finite
precision. Covariance alone does not establish real-axis accuracy.

The tests include separate complex rotations of a doublet and a singleton,
underresolved and resolved pole counts, and an isolated PT pair with a
numerical splitting. An anisotropic model residue probes an accidental
degeneracy. It need not describe a physical, isolated PT pair.

## Hamiltonian update

Replacing the DFT exchange-correlation potential by the static exchange
and correlation operators gives the effective Hamiltonian

$$
H_{\rm eff}=H_{\rm DFT}-V_{\rm xc}+\Sigma^{\rm x}+V^c+\Delta V_{\rm H},
$$

where $H_{\rm DFT}$ and $V_{\rm xc}$ refer to the initial Kohn–Sham
calculation. The change in the Hartree potential is
$\Delta V_{\rm H}=V_{\rm H}[D_t-D_{\rm DFT}]$, with $D_t$ and
$D_{\rm DFT}$ the current and initial density matrices.
Holding the Hartree potential at its initial value, as in
{cite:t}`JiaB26`, amounts to setting $\Delta V_{\rm H}=0$.

Diagonalizing $H_{\rm eff}$ gives the orbitals and energies for the
next iteration. The occupied states determine the new density matrix
and hence exchange. Both occupied and empty states enter
the response that determines $W$. At self-consistency the resulting
static potential reproduces the Hamiltonian from which these states
were obtained. This Hamiltonian describes the mixing of quasiparticle
states through the off-diagonal elements of the potential. Satellite
peaks in the spectral function arise from the frequency dependence of
the self-energy and are absent from this static description.

### Singleton evaluation cost

Let $N$ be the number of fitted states. The counts below assume singletons
and no resampling. For shifted cuts without a full matrix trace, $N$ is
the retained count. For a multiplet pair the number of fitted channels is
bounded by the smaller of the block size in elements and the sample count.
The block workspace holds samples and basis vectors for one ordered block.

| Work per k point | Original Mode A | Original Mode B | Pairwise Mode A | Pairwise Mode B |
| --- | ---: | ---: | ---: | ---: |
| Padé fits | $N^3$ | $(N+1)N^2$ | $N^2$ | $N^2$ |
| Real-energy evaluations | $N^3$ | $(N+1)N^2$ | $2N^2-N$ | $N^2$ |

With resampling, there are two Padé fits per ordered entry and the first
stage's imaginary-grid evaluations. The fit-count ratios are unchanged.
The existing Thiele coefficient workspace, quadratic in the parameter count,
is unchanged.

The original implementation retained $N$ full $N\times N$ state-energy
matrices, an $O(N^3)$ auxiliary allocation. The pairwise route retains only
the $O(N^2)$ output and pairwise continuation work. The $O(n_\omega N^2)$
source data and driver-side maps over all k points are unchanged. MPI rank
ownership is also unchanged: this removes redundant work inside the existing
root stage rather than introducing a new parallel scheme.

For $N=220$ and 317 grid/path points, Mode B's fit count changes from
3,390,758,800 to 15,342,800, or 221 times fewer fits. Its removed state-energy
matrix cache alone occupies 170,368,000 bytes per k point. These are work and
allocation counts, not a measurement of whole-GW acceleration or peak memory.

## Numerical checks

The registered `test_qsgw_correlation_potential` evaluates an independent
analytic rational self-energy through spectral-projector formulas. It covers
asymmetric complex ordered entries, nonzero Fermi energy, different state
energies, both modes, direct/subsampled/two-stage fits, a full-spinor fixture,
and multiple collinear spin/k indices. Release assertions remain enabled.

Existing numerical end-to-end QSGW cases check the complete iteration traces
for molecular, periodic head-only and band/mixing/cut paths with multiple MPI
ranks. Agreement of these numerical controls establishes implementation
equivalence within their tolerances; it does not establish material convergence,
causal continuation or a physically accepted spectrum.

## Active window under the shifted-reference cut

For a live spectrum $\{\epsilon_i\}_{i=0}^{N-1}$ with Fermi energy $E_F$, let
$N_{\mathrm{occ}} = |\{i : \epsilon_i < E_F\}| \in [0, N]$ and let
$k = \texttt{qsgw\_unoccupied\_keep} \ge 0$ be the requested number of retained
unoccupied bands. The shifted-reference cut (`qsgw_cut_mode = 1`) retains the
leading square block of dimension

$$
d = N_{\mathrm{occ}} + \min(N - N_{\mathrm{occ}},\, k) \in [0, N].
$$

Because $0 \le N - N_{\mathrm{occ}} \le N$, subtracting $N_{\mathrm{occ}}$
from $N$ before taking the minimum avoids signed-integer overflow even when
$k = \texttt{INT\_MAX}$. For $d = N$, the excluded index set $\{d, \dots, N-1\}$
is empty, so the cut leaves every entry of the effective Hamiltonian unchanged.
For $d < N$, the cut replaces every entry with $\max(i,j) \ge d$ by
$\delta_{ij}(H^{(0)}_{ii} + \Delta_{\mathrm{cut}})$, independently of
$V^c_{ij}$. When full pre-cut matrix traces are not requested, static
continuation therefore fits only the $d \times d$ active block while keeping
complete input validation over all $N \times N$ elements.
