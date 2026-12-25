#pragma once

#include <array>
#include <map>
#include <vector>

#include "../math/localized_operator.h"
#include "../math/matrix3.h"
#include "../math/vector3_order.h"

namespace librpa_int
{

// Localized matrices with independent real-space supports. H is full complex;
// S and r use the upper-triangle Fourier completion specified below. Matrices
// may be row-major or column-major. No filenames or reader units enter here.
using HeadwingAoOperators = LocalizedAoOperators;

struct LocalizedVelocityResult
{
    std::vector<double> eigenvalues_ha;
    // AO rows, band columns: H C = S C E and C^dagger S C = I.
    Matz ket_coefficients;
    Matz overlap;
    std::array<Matz, 3> velocity_ha_bohr;
    double metric_residual = 0.0;
    double hamiltonian_frame_residual_ha = 0.0;
    double hamiltonian_hermiticity_residual_ha = 0.0;
    double velocity_upper_diagonal_imaginary_ha_bohr = 0.0;
};

// Precomputed k-space AO operators (S(k), dS/dk(k), r(k)) that depend only on
// geometry, overlap/position matrices, and k-point, invariant across QSGW updates.
struct CachedKOperators
{
    Matz overlap;
    std::array<Matz, 3> overlap_derivative;
    std::array<Matz, 3> position;
};

struct VelocityOperatorCache
{
    const HeadwingAoOperators* operators_ptr = nullptr;
    int dimension = 0;
    Matrix3 lattice{};
    std::vector<Vector3_Order<double>> kpoints;
    std::map<int, CachedKOperators> by_k;

    void clear()
    {
        operators_ptr = nullptr;
        dimension = 0;
        kpoints.clear();
        by_k.clear();
    }
};

// A single spin and entering state. Borrow immutable blocks only for the
// duration of the k loop. A missing translation in one operator contributes
// nothing even when that translation occurs in another operator.
class LocalizedVelocityPlan
{
    struct Blocks
    {
        const Matz* h = nullptr;
        const Matz* s = nullptr;
        std::array<const Matz*, 3> position{};
    };
    std::map<Vector3_Order<int>, Blocks> support_;
    std::vector<std::pair<Vector3_Order<int>, const Matz*>> h_support_;
    Matrix3 lattice_;
    int n_;

public:
    LocalizedVelocityPlan(const LocalizedMatrix& hamiltonian, const HeadwingAoOperators& operators,
                          const Matrix3& lattice);
    CachedKOperators evaluate_invariant_operators(const Vector3_Order<double>& k) const;
    LocalizedVelocityResult project(const Vector3_Order<double>& k,
                                    const std::vector<double>& energies, const Matz& ket,
                                    const CachedKOperators* cached_ops = nullptr) const;
};

// Native localized-orbital velocity. H is in Ha, S is dimensionless, r and the row
// lattice vectors are in Bohr. k is fractional and the Fourier phase is
// exp(+i 2*pi*k.R); derivatives are with respect to Cartesian k in Bohr^-1.
// At each k, native S and dS completion takes their upper triangles with a real
// diagonal and conjugate lower triangle. Position is completed as r_ij =
// conj(raw_r_ji + i*dS_ji) for i >= j. Band velocity uses the Hermitian upper
// triangle and an explicitly real diagonal. These inherited real-diagonal
// conventions agree with executed PyATB on physically Hermitian models;
// PyATB's upper selfadjoint view preserves invalid complex diagonal entries,
// which are outside the claimed model consistency scope.
// Evaluate the model in an already selected complete eigenframe. This preserves
// the supplied C/E frame instead of introducing a new solve and arbitrary phases
// or rotations inside a degenerate subspace.
LocalizedVelocityResult compute_localized_velocity_in_frame(
    const LocalizedMatrix& hamiltonian, const HeadwingAoOperators& operators,
    const Vector3_Order<double>& kpoint_fractional, const Matrix3& lattice_bohr,
    const std::vector<double>& eigenvalues_ha, const Matz& ket_coefficients);

}  // namespace librpa_int
