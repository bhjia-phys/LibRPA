#pragma once
#include "../../math/matrix_m.h"
#include "../meanfield.h"

namespace librpa_int
{
namespace qsgw
{
enum class VxcBasis
{
    Nao,
    State,
};

// The covariant AO matrix includes every spinor block. Its row/column order
// is ao * n_spinor + spinor, matching the complete reference coefficients.
void validate_vxc_reference_meanfield(const MeanField& reference);

Matz project_vxc_nao_to_fixed_basis(const Matz& vxc_nao,
                                    const MeanField& reference,
                                    int spin,
                                    int kpoint);

// Project a spin-independent spatial AO operator (nao x nao) directly using
// reference eigenvectors without lifting to (nao * n_spinor)^2 or copying P/adjP.
Matz project_spatial_ao_to_fixed_basis(const Matz& spatial_ao,
                                       const MeanField& reference,
                                       int spin,
                                       int kpoint,
                                       bool validate_reference = true);

Matz prepare_vxc_in_fixed_state_basis(const Matz& input,
                                      VxcBasis basis,
                                      const MeanField& reference,
                                      int spin,
                                      int kpoint);

} // namespace qsgw
} // namespace librpa_int
