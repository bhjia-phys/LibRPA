#include "headwing_velocity.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../utils/constants.h"

namespace librpa_int
{
namespace
{
using localized_operator::complete_hermitian_upper;
using localized_operator::maximum_entry;
using localized_operator::zero_matrix;

struct FourierVelocityModel
{
    Matz hamiltonian;
    Matz overlap;
    std::array<Matz, 3> hamiltonian_derivative;
    std::array<Matz, 3> overlap_derivative;
    std::array<Matz, 3> position;
};

LocalizedVelocityResult project_velocity(const FourierVelocityModel& model,
                                         const std::vector<double>& eigenvalues,
                                         const Matz& coefficients)
{
    const int n = model.hamiltonian.nr();
    if (static_cast<int>(eigenvalues.size()) != n || coefficients.nr() != n ||
        coefficients.nc() != n)
        throw std::invalid_argument("Localized velocity requires complete matching E/C dimensions");
    for (const double energy : eigenvalues)
        if (!std::isfinite(energy))
            throw std::invalid_argument("Localized velocity contains a non-finite eigenvalue");
    maximum_entry(coefficients);
    LocalizedVelocityResult result;
    result.eigenvalues_ha = eigenvalues;
    result.ket_coefficients = coefficients.copy();
    result.ket_coefficients.swap_to_row_major();
    result.overlap = model.overlap.copy();
    const Matz& u = result.ket_coefficients;
    const Matz ud = transpose(u, true);
    Matz metric = ud * model.overlap * u;
    for (int i = 0; i < n; ++i) metric(i, i) -= 1.0;
    result.metric_residual = maximum_entry(metric);
    Matz state_h = ud * model.hamiltonian * u;
    for (int i = 0; i < n; ++i) state_h(i, i) -= eigenvalues[i];
    result.hamiltonian_frame_residual_ha = maximum_entry(state_h);
    result.hamiltonian_hermiticity_residual_ha =
        maximum_entry(model.hamiltonian - transpose(model.hamiltonian, true));
    for (int a = 0; a < 3; ++a)
    {
        const Matz dh = ud * model.hamiltonian_derivative[a] * u;
        const Matz ds = ud * model.overlap_derivative[a] * u;
        const Matz r = ud * model.position[a] * u;
        Matz v = zero_matrix(n);
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j)
            {
                const cplxdb value = dh(i, j) - eigenvalues[i] * ds(i, j) +
                                     cplxdb(0.0, eigenvalues[i] - eigenvalues[j]) * r(i, j);
                if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                    throw std::runtime_error("Localized velocity contains non-finite values");
                if (i == j)
                    result.velocity_upper_diagonal_imaginary_ha_bohr = std::max(
                        result.velocity_upper_diagonal_imaginary_ha_bohr, std::abs(value.imag()));
                v(i, j) = i == j ? cplxdb(value.real(), 0.0) : value;
                v(j, i) = std::conj(v(i, j));
            }
        result.velocity_ha_bohr[a] = std::move(v);
    }
    // Retain the existing live-path gates. The Hermiticity residual is reported
    // independently; an inconsistent full H also enters the eigenframe check.
    if (result.metric_residual > 1e-6 || result.hamiltonian_frame_residual_ha > 1e-4 / HA2EV ||
        result.velocity_upper_diagonal_imaginary_ha_bohr > 1e-8)
    {
        std::ostringstream message;
        message << std::scientific
                << "Localized velocity check failed: metric=" << result.metric_residual
                << " frame_Ha=" << result.hamiltonian_frame_residual_ha
                << " diagonal_imag_HaBohr=" << result.velocity_upper_diagonal_imaginary_ha_bohr;
        throw std::runtime_error(message.str());
    }
    return result;
}

}  // namespace

LocalizedVelocityPlan::LocalizedVelocityPlan(const LocalizedMatrix& hamiltonian,
                                             const HeadwingAoOperators& operators,
                                             const Matrix3& lattice)
    : lattice_(lattice), n_(operators.dimension)
{
    if (n_ <= 0 || hamiltonian.empty() || operators.overlap.empty())
        throw std::invalid_argument("Localized velocity requires a nonempty square H/S model");
    for (const double value : {lattice.e11, lattice.e12, lattice.e13, lattice.e21, lattice.e22,
                               lattice.e23, lattice.e31, lattice.e32, lattice.e33})
        if (!std::isfinite(value))
            throw std::invalid_argument("Localized velocity requires finite k and lattice vectors");
    h_support_.reserve(hamiltonian.size());
    for (const auto& [r, block] : hamiltonian)
    {
        localized_operator::validate_block(block, n_);
        support_[r].h = &block;
        h_support_.emplace_back(r, &block);
    }
    for (const auto& [r, block] : operators.overlap)
    {
        localized_operator::validate_block(block, n_);
        support_[r].s = &block;
    }
    for (int a = 0; a < 3; ++a)
        for (const auto& [r, block] : operators.position[a])
        {
            localized_operator::validate_block(block, n_);
            support_[r].position[a] = &block;
        }
}

CachedKOperators LocalizedVelocityPlan::evaluate_invariant_operators(
    const Vector3_Order<double>& k) const
{
    if (!std::isfinite(k.x) || !std::isfinite(k.y) || !std::isfinite(k.z))
        throw std::invalid_argument("Localized velocity requires finite k and lattice vectors");
    CachedKOperators ops;
    ops.overlap = zero_matrix(n_);
    for (int a = 0; a < 3; ++a)
    {
        ops.overlap_derivative[a] = zero_matrix(n_);
        ops.position[a] = zero_matrix(n_);
    }
    for (const auto& [r, block] : support_)
    {
        if (!block.s && !block.position[0] && !block.position[1] && !block.position[2]) continue;
        const localized_operator::FourierWeights w(k, r, lattice_, block.s != nullptr);
        if (block.s) w.add(*block.s, ops.overlap, &ops.overlap_derivative);
        for (int a = 0; a < 3; ++a)
            if (block.position[a]) w.add(*block.position[a], ops.position[a]);
    }
    ops.overlap = complete_hermitian_upper(ops.overlap);
    for (int a = 0; a < 3; ++a)
    {
        auto& ds = ops.overlap_derivative[a];
        ds = complete_hermitian_upper(ds);
        auto& r = ops.position[a];
        for (int i = 0; i < n_; ++i)
            for (int j = 0; j <= i; ++j)
                r(i, j) = std::conj(r(j, i) + cplxdb(0.0, 1.0) * ds(j, i));
    }
    return ops;
}

LocalizedVelocityResult LocalizedVelocityPlan::project(
    const Vector3_Order<double>& k, const std::vector<double>& energies, const Matz& ket,
    const CachedKOperators* cached_ops) const
{
    if (!std::isfinite(k.x) || !std::isfinite(k.y) || !std::isfinite(k.z))
        throw std::invalid_argument("Localized velocity requires finite k and lattice vectors");
    FourierVelocityModel model;
    model.hamiltonian = zero_matrix(n_);
    for (int a = 0; a < 3; ++a) model.hamiltonian_derivative[a] = zero_matrix(n_);
    if (cached_ops)
    {
        for (const auto& [r, h_block] : h_support_)
        {
            const localized_operator::FourierWeights w(k, r, lattice_, true);
            w.add(*h_block, model.hamiltonian, &model.hamiltonian_derivative);
        }
        model.overlap = cached_ops->overlap;
        model.overlap_derivative = cached_ops->overlap_derivative;
        model.position = cached_ops->position;
    }
    else
    {
        model.overlap = zero_matrix(n_);
        for (int a = 0; a < 3; ++a)
        {
            model.overlap_derivative[a] = zero_matrix(n_);
            model.position[a] = zero_matrix(n_);
        }
        // Walk the ordered union once. This preserves each operator's original
        // accumulation order and shares the phase and derivative weights.
        for (const auto& [r, block] : support_)
        {
            const localized_operator::FourierWeights w(k, r, lattice_, block.h || block.s);
            if (block.h) w.add(*block.h, model.hamiltonian, &model.hamiltonian_derivative);
            if (block.s) w.add(*block.s, model.overlap, &model.overlap_derivative);
            for (int a = 0; a < 3; ++a)
                if (block.position[a]) w.add(*block.position[a], model.position[a]);
        }
        model.overlap = complete_hermitian_upper(model.overlap);
        for (int a = 0; a < 3; ++a)
        {
            auto& ds = model.overlap_derivative[a];
            ds = complete_hermitian_upper(ds);
            auto& r = model.position[a];
            // Only the upper triangle is read. Each diagonal is read before
            // its single write, so a second copy of the raw r is unnecessary.
            for (int i = 0; i < n_; ++i)
                for (int j = 0; j <= i; ++j)
                    r(i, j) = std::conj(r(j, i) + cplxdb(0.0, 1.0) * ds(j, i));
        }
    }
    return project_velocity(model, energies, ket);
}

LocalizedVelocityResult compute_localized_velocity_in_frame(
    const LocalizedMatrix& hamiltonian, const HeadwingAoOperators& operators,
    const Vector3_Order<double>& kpoint_fractional, const Matrix3& lattice_bohr,
    const std::vector<double>& eigenvalues_ha, const Matz& ket_coefficients)
{
    return LocalizedVelocityPlan(hamiltonian, operators, lattice_bohr)
        .project(kpoint_fractional, eigenvalues_ha, ket_coefficients);
}

}  // namespace librpa_int
