#pragma once

#include <cstddef>

#include "../../mpi/base_mpi.h"
#include "../atomic_basis.h"
#include "../meanfield.h"
#include "../pbc.h"
#include "../symmetry_context.h"
#include "matrix_map.h"

namespace librpa_int
{
namespace qsgw
{

struct HamiltonianSymmetryAuditResult
{
    double raw_max_residual = 0.0;
    double projected_max_residual = 0.0;
    double reference_unitarity_max = 0.0;
    std::size_t n_operations = 0;
    int worst_spin = -1;
    int worst_kpoint = -1;
    int worst_source = -1;
    int worst_operation = -1;
    int worst_row = -1;
    int worst_col = -1;
};

// Audit fixed-reference QSGW Hamiltonian covariance under every space-group and
// magnetic symmetry operation BEFORE projecting. Throws without modifying
// hamiltonian if the raw covariance residual exceeds audit_tolerance (so genuine
// symmetry bugs are never hidden). If the raw audit passes, applies the exact
// Reynolds group average
//   H_bar(t) = (1/|G_t|) sum_g B_g^ref(t <- s) H(s)^{(*_g)} B_g^ref(t <- s)^dagger
// and verifies the projected covariance residual.
HamiltonianSymmetryAuditResult audit_and_symmetrize_hamiltonian(
    SpinKMatrixMap& hamiltonian,
    const MeanField& reference,
    const AtomicBasis& basis,
    const PeriodicBoundaryData& pbc,
    const SymmetryContext& symmetry,
    double audit_tolerance = 2.0e-6,
    const MpiCommHandler* comm = nullptr);

}  // namespace qsgw
}  // namespace librpa_int
