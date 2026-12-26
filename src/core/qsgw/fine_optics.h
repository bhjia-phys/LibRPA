#pragma once

#include <cstddef>
#include <vector>

#include "../atomic_basis.h"
#include "../meanfield.h"
#include "../pbc.h"
#include "../ri.h"
#include "../symmetry_context.h"
#include "../../mpi/global_mpi.h"
#include "headwing_velocity.h"

namespace librpa_int::qsgw
{

struct RefinedOpticsSettings
{
    int base_factor = 1;
    int refine_depth = 0;
    double refine_tol = 1.0e-3;
    int max_refined_parents_per_level = 1024;
    // Set true when headwing_cs holds an identical full copy on every rank
    // (for example, QSGW Task's broadcast unwrapped hartree_cs_raw), so each
    // physical (Mu, J, R) block is assigned deterministically to one rank.
    // Leave false when headwing_cs already uses additive distributed ownership.
    bool cs_is_replicated = false;
};

struct RefinedOpticsResult
{
    // [n_omega], each 3x3 MAJOR::COL, dimensionless macroscopic dielectric head H(i omega).
    std::vector<Matz> head;
    // [n_omega], each n_abf x 3 MAJOR::COL, auxiliary-basis optical wing (empty when !need_wing).
    std::vector<Matz> wing_mu;
    std::size_t total_points = 0;
    int levels_executed = 0;
    double min_direct_gap_ha = 0.0;
    double indirect_gap_ha = 0.0;
    double weight_sum = 0.0;
};

// Evaluate 3D QSGW optical head (and, when need_wing is true, auxiliary-basis wing)
// on a symmetry-closed adaptive fine k-quadrature built from the reconstructed
// localized operators H(R), S(R), r(R) and unwrapped real-space RI coefficients Cs(R).
//
// Requires an insulating entering state with uniform integer band occupancy per spin
// channel across the native mesh and positive direct and indirect fine-mesh gaps.
// Streams k-points in bounded chunks across MPI ranks and OpenMP threads so chunked
// eigensolution and wing-contraction buffers stay bounded independently of total_points
// (while adaptive cell/quadrature point metadata scales with total_points).
// Does not modify diele_func's GW q-mesh Gamma cell (pbc.period).
RefinedOpticsResult evaluate_refined_qsgw_headwing(
    const MeanField& live_mf,
    const std::vector<LocalizedMatrix>& hr_hamiltonian,
    const HeadwingAoOperators& ao_operators,
    const PeriodicBoundaryData& pbc,
    const SymmetryContext* symmetry_context,
    const AtomicBasis& basis_wfc,
    const AtomicBasis& basis_aux,
    const Cs_LRI* headwing_cs,
    const std::vector<double>& frequencies_ha,
    const MpiCommHandler& comm,
    bool need_wing,
    const RefinedOpticsSettings& settings);

}  // namespace librpa_int::qsgw
