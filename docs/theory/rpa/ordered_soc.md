# Ordered spinor charge response

The internal method `Chi0::build_ordered_soc` computes a full response on a
full k and q grid with real localized charge probes, the minimax time grid
and the spinor LibRI or LibGDLA contraction. It returns a separate set of
ordered blocks and leaves the usual Hermitian result map empty.

For positive imaginary time let $P(R,t)$ be the charge bubble after the
spin trace. Real local probes imply $P(R,-t)=P(R,t)^*$. With the cosine
and sine weights $C_{ft}$ and $S_{ft}$ that already include the two
halves of the time integral, the transform is

$$
\chi(R,i\omega_f)=\sum_{t>0}
\left(C_{ft}\operatorname{Re}P(R,t)-S_{ft}\operatorname{Im}P(R,t)\right).
$$

Apply the existing spatial transform to each ordered pair and, when
requested, form $U(q)\chi(q,i\omega_f)U(q)^\dagger$. The second time
direction enters before the q-dependent projection. Mirroring the upper
triangle would destroy information because
$\chi(q,i\omega)^\dagger=\chi(q,-i\omega)$.
Both orientations of a distinct atom pair have the same owner. The
ordered method bypasses triangular q distribution, early projection,
time-reversal shortcuts and symmetry reduction.

The standard SOC screening route prints the separate maxima of real and
imaginary parts of the real-space charge bubble. They describe the input
to the transform. They do not bound errors in the dielectric inverse.
That route omits the odd time term. For nonreciprocal charge response
the dielectric solver, both wings and the two time directions of the
screened interaction require an ordered implementation before using GW.

The signed SOC test constructs independent forward and backward Lehmann
sums, checks both orientations on the full mesh, and repeats the test
after a spin rotation and a complex rectangular auxiliary projection.
