#pragma once

#include "../math/lapack_connector.h"
#include "../math/matrix_m.h"
#include "meanfield.h"

namespace librpa_int
{
// In column-major AO x band layout, each occupied spinor contributes
// C diag(w) C^H. w already includes the k weight and spin degeneracy.
inline void add_hartree_channel(Matz& density, Matz& coefficients,
                                const MeanField& mf, int spin, int k)
{
    const int nao = mf.get_n_aos(), nb = mf.get_n_bands();
    Matz weighted = coefficients.copy();
    for (int band = 0; band != nb; ++band)
    {
        const double weight = mf.get_weight()[spin](k, band);
        for (int i = 0; i != nao; ++i) weighted(i, band) *= weight;
    }
    LapackConnector::gemm_f('N', 'C', nao, nao, nb, cplxdb(1.0), weighted.ptr(),
                            nao, coefficients.ptr(), nao, cplxdb(1.0),
                            density.ptr(), nao);
}
} // namespace librpa_int
