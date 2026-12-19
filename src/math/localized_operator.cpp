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

FourierSum::FourierSum(const LocalizedMatrix& blocks, int n) : blocks_(blocks), n_(n)
{
    for (const auto& item : blocks_)
    {
        const auto& matrix = item.second;
        if (matrix.nr() != n_ || matrix.nc() != n_)
            throw std::invalid_argument("Localized operator basis dimensions differ");
        for (std::size_t i = 0; i < matrix.size(); ++i)
            if (!std::isfinite(matrix.ptr()[i].real()) || !std::isfinite(matrix.ptr()[i].imag()))
                throw std::runtime_error("Localized operator contains non-finite matrix data");
    }
}

Matz FourierSum::evaluate(const Vector3_Order<double>& k, const Matrix3& lattice,
                          std::array<Matz, 3>* gradient, int derivative) const
{
    Matz result = zero_matrix(n_);
    if (gradient)
        for (auto& a : *gradient) a = zero_matrix(n_);
    for (const auto& [r, matrix] : blocks_)
    {
        const cplxdb weight = phase(k, r);
        std::array<cplxdb, 3> dw{};
        if (gradient || derivative >= 0)
        {
            const std::array<double, 3> distance{
                r.x * lattice.e11 + r.y * lattice.e21 + r.z * lattice.e31,
                r.x * lattice.e12 + r.y * lattice.e22 + r.z * lattice.e32,
                r.x * lattice.e13 + r.y * lattice.e23 + r.z * lattice.e33};
            for (int a = 0; a < 3; ++a) dw[a] = weight * cplxdb(0.0, distance[a]);
        }
        const auto w = derivative < 0 ? weight : dw.at(derivative);
        // H, S and their Cartesian derivatives use the same ordered R sum.
        if (matrix.is_row_major() && !gradient)
        {
            for (std::size_t i = 0; i < result.size(); ++i)
                result.ptr()[i] += w * matrix.ptr()[i];
            continue;
        }
        for (int i = 0; i < n_; ++i)
            for (int j = 0; j < n_; ++j)
            {
                const auto z = matrix(i, j);
                result(i, j) += w * z;
                if (gradient)
                    for (int a = 0; a < 3; ++a) (*gradient)[a](i, j) += dw[a] * z;
            }
    }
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
