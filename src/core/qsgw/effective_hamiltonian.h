#pragma once

#include "../meanfield.h"
#include "matrix_map.h"

namespace librpa_int
{
namespace qsgw
{

SpinKMatrixMap build_reference_hamiltonian(
    const MeanField& reference);

struct HermiticityResidual
{
    double maximum_ha = 0.0;
    int spin = 0, kpoint = 0, row = 0, column = 0;
};

SpinKMatrixMap assemble_effective_hamiltonian(const SpinKMatrixMap& reference_hamiltonian,
                                              const SpinKMatrixMap& dft_vxc,
                                              const SpinKMatrixMap& exchange,
                                              const SpinKMatrixMap& correlation,
                                              const SpinKMatrixMap* delta_hartree = nullptr,
                                              HermiticityResidual* before_upper = nullptr);

// The QP equation subtracts the exchange/correlation static operator already
// contained in the entering Hamiltonian. Its explicit Hartree feedback remains.
SpinKMatrixMap build_qp_static_subtraction(const SpinKMatrixMap& entering_hamiltonian,
                                           const SpinKMatrixMap& reference_hamiltonian,
                                           const SpinKMatrixMap& dft_vxc,
                                           const SpinKMatrixMap* delta_hartree = nullptr);

} // namespace qsgw
} // namespace librpa_int
