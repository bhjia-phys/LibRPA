#pragma once

#include <array>
#include <memory>
#include <vector>

#include "../headwing_velocity.h"
#include "fixed_basis.h"

namespace librpa_int
{
class SpatialFFT;
}

namespace librpa_int::qsgw
{
using ::librpa_int::compute_localized_velocity_in_frame;
using ::librpa_int::HeadwingAoOperators;
using ::librpa_int::LocalizedMatrix;
using ::librpa_int::LocalizedVelocityResult;
using ::librpa_int::VelocityOperatorCache;

// Geometry/reference-invariant caches reused across outer QSGW iterations in
// reconstruct_qsgw_hamiltonian.
struct QsgwHamiltonianCache
{
    const MeanField* reference_ptr = nullptr;
    const HeadwingAoOperators* operators_ptr = nullptr;
    int n_spins = 0;
    int n_bands = 0;
    int nk = 0;
    Vector3_Order<int> period{};
    Matrix3 lattice{};
    std::vector<Vector3_Order<double>> kpoints;
    std::vector<Vector3_Order<double>> centers_fractional;
    bool preserve_native = false;
    bool has_centers = false;

    double reference_metric_residual = 0.0;
    double native_dft_reference_residual_ha = 0.0;
    double native_dft_hermiticity_residual_ha = 0.0;

    std::vector<Matz> overlap;
    std::vector<std::vector<Matz>> dual;         // [spin][ik]
    std::vector<std::vector<Matz>> native_mesh;  // [spin][ik]
    std::vector<Vector3_Order<int>> residues;
    std::vector<std::vector<int>> center_row_groups;
    // [i_r0][from_grp * n_grp + to_grp] -> nearest BvK cells
    std::vector<std::vector<std::vector<Vector3_Order<int>>>> bvk_images;
    std::shared_ptr<SpatialFFT> fft;

    ~QsgwHamiltonianCache();
    void clear();
};

// Reusable LAPACK workspace for repeated localized generalized eigensolves.
struct LocalizedVelocityWorkspace
{
    std::vector<cplxdb> work;
    std::vector<double> rwork;
    int dim = 0;
};

// Model-control eigensolve. H/S/r conventions and the resulting velocity
// projection are shared with the native velocity kernel in core/headwing_velocity.h.
// Production QSGW refreshes retain their live entering E/C frame instead.
LocalizedVelocityResult solve_localized_velocity(const LocalizedMatrix& hamiltonian,
                                                 const HeadwingAoOperators& operators,
                                                 const Vector3_Order<double>& kpoint_fractional,
                                                 const Matrix3& lattice_bohr);

// Workspace-reusing overload for streaming k-point evaluation using a
// pre-built LocalizedVelocityPlan.
LocalizedVelocityResult solve_localized_velocity(const LocalizedMatrix& hamiltonian,
                                                 const HeadwingAoOperators& operators,
                                                 const LocalizedVelocityPlan& plan,
                                                 const Vector3_Order<double>& kpoint_fractional,
                                                 const Matrix3& lattice_bohr,
                                                 LocalizedVelocityWorkspace& workspace);

struct HamiltonianReconstructionResult
{
    std::vector<LocalizedMatrix> hamiltonian;
    double reference_metric_residual = 0.0;
    double fourier_roundtrip_residual_ha = 0.0;
    double native_dft_reference_residual_ha = 0.0;
    double native_dft_hermiticity_residual_ha = 0.0;
};

// Embed the complete fixed-reference operator as D h D^dagger, where
// D = S U0 (U0^dagger S U0)^-1 is the dual reference frame, then
// reconstruct its complex H(R). With native DFT baselines, the result is
// H_DFT(R) + IFT[H_current(k) - FT(H_DFT)(k)]; otherwise reconstruct whole H.
// With one fractional center per AO row, split each correction over all
// shortest atom-pair images. Empty centers retain cell-boundary splitting.
// Requires a complete unshifted mesh and the immutable square reference;
// neither live eigenpairs nor r(R) are needed. A supplied baseline must match
// the original DFT reference within the existing 1e-4 eV eigenframe gate.
HamiltonianReconstructionResult reconstruct_qsgw_hamiltonian(
    const MeanField& reference, const SpinKMatrixMap& current_hamiltonian,
    const HeadwingAoOperators& operators, const std::vector<Vector3_Order<double>>& kpoints,
    const Vector3_Order<int>& period, const Matrix3& lattice_bohr,
    const std::vector<Vector3_Order<double>>& centers_fractional = {},
    QsgwHamiltonianCache* cache = nullptr);

struct LiveVelocityResult
{
    VelocityMatrix velocity;
    double reference_metric_residual = 0.0;
    double live_metric_residual = 0.0;
    double hamiltonian_frame_residual_ha = 0.0;
    double fourier_roundtrip_residual_ha = 0.0;
    double native_dft_reference_residual_ha = 0.0;
    double native_dft_hermiticity_residual_ha = 0.0;
    double velocity_upper_diagonal_imaginary_ha_bohr = 0.0;
    // Complete reconstructed Hamiltonian, preserving an optional native DFT
    // baseline. The correction uses the chosen BvK image convention.
    // The velocity differentiates this same final H(R).
    std::vector<LocalizedMatrix> hamiltonian;
};

// An optional prepared reconstruction is consumed. With owners, project only
// the local points, then call share_live_velocity after collective error checks.
void share_live_velocity(LiveVelocityResult& result, const MpiCommHandler& comm);

LiveVelocityResult compute_live_headwing_velocity(
    const MeanField& reference, const MeanField& live,
    const SpinKMatrixMap& current_hamiltonian, const HeadwingAoOperators& operators,
    const std::vector<Vector3_Order<double>>& kpoints, const Vector3_Order<int>& period,
    const Matrix3& lattice_bohr, HamiltonianReconstructionResult* prepared = nullptr,
    const MpiCommHandler* owners = nullptr, VelocityOperatorCache* operator_cache = nullptr);

}  // namespace librpa_int::qsgw
