#include "localized_operator.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace librpa_int::localized_operator
{
constexpr double two_pi = 6.283185307179586476925286766559;

Matz zero_matrix(const int n)
{
    Matz result(n, n, MAJOR::ROW);
    std::fill(result.ptr(), result.ptr() + result.size(), cplxdb{});
    return result;
}

double maximum_entry(const Matz& matrix)
{
    double result = 0.0;
    for (std::size_t i = 0; i < matrix.size(); ++i)
    {
        if (!std::isfinite(matrix.ptr()[i].real()) || !std::isfinite(matrix.ptr()[i].imag()))
            throw std::runtime_error("Localized operator contains non-finite matrix data");
        result = std::max(result, std::abs(matrix.ptr()[i]));
    }
    return result;
}

cplxdb phase(const Vector3_Order<double>& k, const Vector3_Order<int>& r)
{
    return std::polar(1.0, two_pi * (k.x * r.x + k.y * r.y + k.z * r.z));
}

void validate_block(const Matz& matrix, int n)
{
    if (matrix.nr() != n || matrix.nc() != n)
        throw std::invalid_argument("Localized operator basis dimensions differ");
    for (std::size_t i = 0; i < matrix.size(); ++i)
        if (!std::isfinite(matrix.ptr()[i].real()) || !std::isfinite(matrix.ptr()[i].imag()))
            throw std::runtime_error("Localized operator contains non-finite matrix data");
}

FourierWeights::FourierWeights(const Vector3_Order<double>& k, const Vector3_Order<int>& r,
                               const Matrix3& lattice, bool derivatives)
    : value(phase(k, r))
{
    if (!derivatives) return;
    const std::array<double, 3> distance{
        r.x * lattice.e11 + r.y * lattice.e21 + r.z * lattice.e31,
        r.x * lattice.e12 + r.y * lattice.e22 + r.z * lattice.e32,
        r.x * lattice.e13 + r.y * lattice.e23 + r.z * lattice.e33};
    for (int a = 0; a < 3; ++a) gradient[a] = value * cplxdb(0.0, distance[a]);
}

void FourierWeights::add(const Matz& block, Matz& result, std::array<Matz, 3>* grad,
                         int derivative) const
{
    const auto w = derivative < 0 ? value : gradient.at(derivative);
    if (block.is_row_major() && !grad)
    {
        for (std::size_t i = 0; i < result.size(); ++i) result.ptr()[i] += w * block.ptr()[i];
        return;
    }
    for (int i = 0; i < block.nr(); ++i)
        for (int j = 0; j < block.nc(); ++j)
        {
            const auto z = block(i, j);
            result(i, j) += w * z;
            if (grad)
                for (int a = 0; a < 3; ++a) (*grad)[a](i, j) += gradient[a] * z;
        }
}

FourierSum::FourierSum(const LocalizedMatrix& blocks, int n) : blocks_(blocks), n_(n)
{
    for (const auto& item : blocks_) validate_block(item.second, n_);
}

Matz FourierSum::evaluate(const Vector3_Order<double>& k, const Matrix3& lattice,
                          std::array<Matz, 3>* gradient, int derivative) const
{
    Matz result = zero_matrix(n_);
    if (gradient)
        for (auto& a : *gradient) a = zero_matrix(n_);
    for (const auto& [r, matrix] : blocks_)
        FourierWeights(k, r, lattice, gradient || derivative >= 0)
            .add(matrix, result, gradient, derivative);
    return result;
}

Matz fourier(const LocalizedMatrix& blocks, const Vector3_Order<double>& k, const int n,
             const Matrix3& lattice, const int derivative)
{
    return FourierSum(blocks, n).evaluate(k, lattice, nullptr, derivative);
}

// S/r use the audited PyATB upper-triangle storage and completion convention.
Matz complete_hermitian_upper(Matz upper)
{
    for (int i = 0; i < upper.nr(); ++i)
    {
        upper(i, i) = upper(i, i).real();
        for (int j = i + 1; j < upper.nc(); ++j) upper(j, i) = std::conj(upper(i, j));
    }
    return upper;
}

}  // namespace librpa_int::localized_operator
