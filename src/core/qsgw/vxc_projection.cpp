#include "vxc_projection.h"
#include <cmath>
#include <stdexcept>
#include <vector>

#include "../../math/lapack_connector.h"

namespace librpa_int
{
namespace qsgw
{
namespace
{
constexpr double HERMITIAN_TOLERANCE = 1.0e-10;
bool finite_complex(const cplxdb value)
{
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

void validate_hermitian_matrix(const Matz& matrix,
                               const int expected_dimension,
                               const std::string& label)
{
    if (matrix.nr() != expected_dimension ||
        matrix.nc() != expected_dimension)
    {
        throw std::invalid_argument(label + " has an invalid shape");
    }
    for (int row = 0; row < matrix.nr(); ++row)
    {
        for (int column = row; column < matrix.nc(); ++column)
        {
            const cplxdb v_rc = matrix(row, column);
            const cplxdb v_cr = matrix(column, row);
            if (!finite_complex(v_rc) || !finite_complex(v_cr))
            {
                throw std::invalid_argument(label + " contains non-finite data");
            }
            if (std::abs(v_rc - std::conj(v_cr)) > HERMITIAN_TOLERANCE)
            {
                throw std::invalid_argument(label + " is not Hermitian");
            }
        }
    }
}

void validate_reference_wfc(const MeanField& reference,
                            const int spin,
                            const int kpoint)
{
    if (!reference.initialized() || spin < 0 ||
        spin >= reference.get_n_spins() || kpoint < 0 ||
        kpoint >= reference.get_n_kpoints())
    {
        throw std::invalid_argument(
            "QSGW Vxc projection received an invalid mean-field index");
    }
    for (int spinor = 0; spinor < reference.get_n_spinor(); ++spinor)
    {
        const ComplexMatrix* wfc = reference.find_wfc(spin, spinor, kpoint);
        if (wfc == nullptr || wfc->nr != reference.get_n_bands() ||
            wfc->nc != reference.get_n_aos())
        {
            throw std::invalid_argument(
                "QSGW Vxc projection reference wavefunction is incomplete");
        }
        for (int index = 0; index < wfc->size; ++index)
        {
            if (!finite_complex(wfc->c[index]))
            {
                throw std::invalid_argument(
                    "QSGW Vxc projection wavefunction contains non-finite data");
            }
        }
    }
}

}  // namespace

void validate_vxc_reference_meanfield(const MeanField& reference)
{
    if (!reference.initialized() || reference.get_n_spins() <= 0 ||
        reference.get_n_kpoints() <= 0 || reference.get_n_spinor() <= 0)
    {
        throw std::invalid_argument(
            "QSGW Vxc projection received an uninitialized mean field");
    }
    for (int spin = 0; spin < reference.get_n_spins(); ++spin)
        for (int kpoint = 0; kpoint < reference.get_n_kpoints(); ++kpoint)
            validate_reference_wfc(reference, spin, kpoint);
}

Matz project_spatial_ao_to_fixed_basis(const Matz& spatial_ao,
                                       const MeanField& reference,
                                       const int spin,
                                       const int kpoint,
                                       const bool validate_reference)
{
    if (validate_reference) validate_reference_wfc(reference, spin, kpoint);
    const int nao = reference.get_n_aos();
    const int nb = reference.get_n_bands();
    const int spinor_count = reference.get_n_spinor();
    validate_hermitian_matrix(spatial_ao, nao, "QSGW NAO Vxc matrix");

    // In MeanField, C_s is row-major (nb x nao), so its raw storage is already
    // column-major P_s(nao, nb) with P_s(a, b) = C_s(b, a).
    // For a spin-diagonal AO operator V, P^H (I_s (x) V) P = sum_s P_s^H (V P_s).
    std::vector<cplxdb> work_col(std::size_t(nao) * nb);
    std::vector<cplxdb> res_col(std::size_t(nb) * nb, cplxdb{0.0, 0.0});
    const char op_v = spatial_ao.is_col_major() ? 'N' : 'T';
    const cplxdb one(1.0, 0.0), zero(0.0, 0.0);
    for (int s = 0; s < spinor_count; ++s)
    {
        const auto& c = reference.get_eigenvectors().at(spin).at(s).at(kpoint);
        LapackConnector::gemm_f(op_v, 'N', nao, nb, nao, one, spatial_ao.ptr(), nao, c.c, nao,
                                zero, work_col.data(), nao);
        LapackConnector::gemm_f('C', 'N', nb, nb, nao, one, c.c, nao, work_col.data(), nao,
                                s == 0 ? zero : one, res_col.data(), nb);
    }
    Matz result(nb, nb, MAJOR::ROW);
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < nb; ++j)
            result(i, j) = res_col[std::size_t(i) + std::size_t(nb) * j];
    validate_hermitian_matrix(result, nb, "QSGW projected Vxc matrix");
    return result;
}

Matz project_vxc_nao_to_fixed_basis(const Matz& vxc_nao,
                                    const MeanField& reference,
                                    const int spin,
                                    const int kpoint)
{
    if (reference.get_n_spinor() == 1)
        return project_spatial_ao_to_fixed_basis(vxc_nao, reference, spin, kpoint, true);
    validate_reference_wfc(reference, spin, kpoint);
    const int spinor_count = reference.get_n_spinor();
    validate_hermitian_matrix(vxc_nao, reference.get_n_aos() * spinor_count, "QSGW NAO Vxc matrix");
    const int nb = reference.get_n_bands();
    const int nao = reference.get_n_aos();
    const int dim = nao * spinor_count;
    // Build column-major P(dim, nb) directly and evaluate P^H (V P) with zgemm.
    std::vector<cplxdb> p_col(std::size_t(dim) * nb);
    for (int s = 0; s < spinor_count; ++s)
    {
        const auto& c = reference.get_eigenvectors().at(spin).at(s).at(kpoint);
        for (int b = 0; b < nb; ++b)
            for (int a = 0; a < nao; ++a)
                p_col[std::size_t(a * spinor_count + s) + std::size_t(dim) * b] = c(b, a);
    }
    std::vector<cplxdb> work_col(std::size_t(dim) * nb);
    std::vector<cplxdb> res_col(std::size_t(nb) * nb);
    const char op_v = vxc_nao.is_col_major() ? 'N' : 'T';
    const cplxdb one(1.0, 0.0), zero(0.0, 0.0);
    LapackConnector::gemm_f(op_v, 'N', dim, nb, dim, one, vxc_nao.ptr(), dim, p_col.data(), dim,
                            zero, work_col.data(), dim);
    LapackConnector::gemm_f('C', 'N', nb, nb, dim, one, p_col.data(), dim, work_col.data(), dim,
                            zero, res_col.data(), nb);
    Matz result(nb, nb, MAJOR::ROW);
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < nb; ++j)
            result(i, j) = res_col[std::size_t(i) + std::size_t(nb) * j];
    validate_hermitian_matrix(result, nb, "QSGW projected Vxc matrix");
    return result;
}

Matz prepare_vxc_in_fixed_state_basis(const Matz& input,
                                      const VxcBasis basis,
                                      const MeanField& reference,
                                      const int spin,
                                      const int kpoint)
{
    validate_reference_wfc(reference, spin, kpoint);
    if (basis == VxcBasis::Nao)
    {
        return project_vxc_nao_to_fixed_basis(
            input, reference, spin, kpoint);
    }
    if (basis == VxcBasis::State)
    {
        validate_hermitian_matrix(input, reference.get_n_bands(),
                                  "QSGW state-basis Vxc matrix");
        return input.copy();
    }
    throw std::invalid_argument("QSGW Vxc basis is invalid");
}

} // namespace qsgw
} // namespace librpa_int
