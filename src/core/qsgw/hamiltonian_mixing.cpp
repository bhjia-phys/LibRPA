#include "hamiltonian_mixing.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "../../math/lapack_connector.h"

namespace librpa_int
{
namespace qsgw
{
namespace
{

void require_matching_hamiltonians(const SpinKMatrixMap& input,
                                   const SpinKMatrixMap& output)
{
    if (input.empty() || input.size() != output.size())
        throw std::invalid_argument("QSGW Hamiltonian spin maps do not match");
    for (const auto& [spin, by_kpoint] : input)
    {
        const auto out_spin = output.find(spin);
        if (by_kpoint.empty() || out_spin == output.end() ||
            by_kpoint.size() != out_spin->second.size())
            throw std::invalid_argument("QSGW Hamiltonian k-point maps do not match");
        for (const auto& [kpoint, value] : by_kpoint)
        {
            const auto out_k = out_spin->second.find(kpoint);
            if (out_k == out_spin->second.end() || value.nr() <= 0 ||
                value.nr() != value.nc() ||
                value.nr() != out_k->second.nr() ||
                value.nc() != out_k->second.nc())
                throw std::invalid_argument("QSGW Hamiltonian matrix dimensions do not match");
        }
    }
}

double spin_k_frobenius_inner(const SpinKMatrixMap& a, const SpinKMatrixMap& b)
{
    double sum = 0.0;
    for (const auto& [spin, by_kpoint] : a)
    {
        const auto& b_spin = b.at(spin);
        for (const auto& [kpoint, x] : by_kpoint)
        {
            const auto& y = b_spin.at(kpoint);
            for (int row = 0; row < x.nr(); ++row)
                for (int col = 0; col < x.nc(); ++col)
                    sum += std::real(std::conj(x(row, col)) * y(row, col));
        }
    }
    if (!std::isfinite(sum))
        throw std::runtime_error("Nonfinite QSGW Pulay residual inner product");
    return sum;
}

SpinKMatrixMap combine_weighted(const std::vector<const SpinKMatrixMap*>& maps,
                                const std::vector<double>& weights)
{
    SpinKMatrixMap result;
    const auto& proto = *maps.back();
    for (const auto& [spin, by_kpoint] : proto)
    {
        for (const auto& [kpoint, ref] : by_kpoint)
        {
            Matz acc(ref.nr(), ref.nc(), ref.major());
            acc.zero_out();
            for (std::size_t m = 0; m < maps.size(); ++m)
            {
                const double w = weights[m];
                if (w == 0.0) continue;
                const auto& src = maps[m]->at(spin).at(kpoint);
                for (int row = 0; row < ref.nr(); ++row)
                    for (int col = 0; col < ref.nc(); ++col)
                        acc(row, col) += w * src(row, col);
            }
            // Enforce exact Hermiticity against floating-point accumulation rounding.
            for (int row = 0; row < ref.nr(); ++row)
            {
                acc(row, row) = {acc(row, row).real(), 0.0};
                for (int col = row + 1; col < ref.nc(); ++col)
                {
                    const auto avg = 0.5 * (acc(row, col) + std::conj(acc(col, row)));
                    acc(row, col) = avg;
                    acc(col, row) = std::conj(avg);
                }
            }
            result[spin][kpoint] = std::move(acc);
        }
    }
    return result;
}

} // namespace

SpinKHamiltonianResidual measure_spin_k_hamiltonian_residual(
    const SpinKMatrixMap& output,
    const SpinKMatrixMap& input)
{
    require_matching_hamiltonians(input, output);
    double square_sum = 0.0;
    double maximum = 0.0;
    for (const auto& [spin, by_kpoint] : input)
        for (const auto& [kpoint, value] : by_kpoint)
        {
            const Matz& target = output.at(spin).at(kpoint);
            for (int row = 0; row < value.nr(); ++row)
                for (int column = 0; column < value.nc(); ++column)
                {
                    const double magnitude = std::abs(
                        target(row, column) - value(row, column));
                    square_sum += magnitude * magnitude;
                    maximum = std::max(maximum, magnitude);
                }
        }
    if (!std::isfinite(square_sum))
        throw std::invalid_argument("QSGW Hamiltonian residual is non-finite");
    return {std::sqrt(square_sum), maximum};
}

SpinKMatrixMap mix_spin_k_hamiltonian(
    const SpinKMatrixMap& input,
    const SpinKMatrixMap& output,
    const double beta)
{
    if (!(beta > 0.0 && beta <= 1.0))
        throw std::invalid_argument("QSGW mixing beta must be in (0, 1]");
    require_matching_hamiltonians(input, output);
    if (beta == 1.0) return output;
    SpinKMatrixMap result;
    for (const auto& [spin, by_kpoint] : input)
        for (const auto& [kpoint, value] : by_kpoint)
        {
            const Matz& target = output.at(spin).at(kpoint);
            // Matz copies share storage. Allocate a new matrix so the immutable
            // reference and the driver's current input cannot be changed here.
            Matz mixed(value.nr(), value.nc(), value.major());
            for (int row = 0; row < value.nr(); ++row)
                for (int column = 0; column < value.nc(); ++column)
                    mixed(row, column) = value(row, column) + beta *
                        (target(row, column) - value(row, column));
            result[spin][kpoint] = std::move(mixed);
        }
    return result;
}

FixedBasisPulayMixer::FixedBasisPulayMixer(double beta, std::size_t max_history)
    : beta_(beta), max_history_(std::max<std::size_t>(2, max_history))
{
    if (!(beta_ > 0.0 && beta_ <= 1.0) || !std::isfinite(beta_))
        throw std::invalid_argument("QSGW Pulay mixing beta must be in (0, 1]");
}

void FixedBasisPulayMixer::reset()
{
    samples_.clear();
    gram_.clear();
    last_weights_.clear();
}

std::vector<double> FixedBasisPulayMixer::solve_weights() const
{
    const int n = static_cast<int>(samples_.size());
    std::vector<double> fallback(n, 0.0);
    fallback.back() = 1.0;
    if (n <= 1) return fallback;

    double scale = 1.0e-30;
    for (int i = 0; i < n; ++i) scale = std::max(scale, gram_[i][i]);
    if (!(scale > 0.0) || !std::isfinite(scale)) return fallback;

    std::vector<double> g(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
    std::vector<double> c(n, 1.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            g[static_cast<std::size_t>(i) + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)] =
                gram_[i][j] / scale + (i == j ? 1.0e-13 : 0.0);
    std::vector<int> pivots(n, 0);
    int info = 0;
    LapackConnector::gesv_f(n, 1, g.data(), n, pivots.data(), c.data(), n, info);
    const double sum = std::accumulate(c.begin(), c.end(), 0.0);
    if (info != 0 || !std::isfinite(sum) || sum <= 0.0) return fallback;
    for (double& w : c)
    {
        w /= sum;
        if (!std::isfinite(w) || std::abs(w) > 20.0) return fallback;
    }
    return c;
}

SpinKMatrixMap FixedBasisPulayMixer::advance(
    const SpinKMatrixMap& input,
    const SpinKMatrixMap& output,
    const SpinKMatrixMap* band_input,
    const SpinKMatrixMap* band_output,
    SpinKMatrixMap* band_mixed,
    std::vector<int> active_window)
{
    require_matching_hamiltonians(input, output);
    const bool has_band = band_input != nullptr && band_output != nullptr && band_mixed != nullptr;
    if ((band_input != nullptr || band_output != nullptr || band_mixed != nullptr) && !has_band)
        throw std::invalid_argument("QSGW Pulay mixer requires all or none of band arguments");
    if (has_band) require_matching_hamiltonians(*band_input, *band_output);

    Sample next;
    next.has_band = has_band;
    next.active_window = std::move(active_window);
    for (const auto& [spin, by_kpoint] : input)
    {
        for (const auto& [kpoint, x] : by_kpoint)
        {
            const Matz& y = output.at(spin).at(kpoint);
            Matz r(x.nr(), x.nc(), x.major());
            Matz f(x.nr(), x.nc(), x.major());
            for (int row = 0; row < x.nr(); ++row)
            {
                for (int col = 0; col < x.nc(); ++col)
                {
                    const auto diff = y(row, col) - x(row, col);
                    r(row, col) = diff;
                    f(row, col) = x(row, col) + beta_ * diff;
                }
            }
            next.residual[spin][kpoint] = std::move(r);
            next.damped[spin][kpoint] = std::move(f);
        }
    }
    if (has_band)
    {
        next.band_damped = mix_spin_k_hamiltonian(*band_input, *band_output, beta_);
    }

    const double norm2 = spin_k_frobenius_inner(next.residual, next.residual);
    if (!samples_.empty() &&
        (samples_.back().has_band != has_band ||
         samples_.back().active_window != next.active_window ||
         norm2 > 4.0 * gram_.back().back()))
    {
        reset();
    }
    if (samples_.size() == max_history_)
    {
        samples_.pop_front();
        gram_.pop_front();
        for (auto& row : gram_) row.pop_front();
    }

    std::deque<double> row;
    for (std::size_t i = 0; i < samples_.size(); ++i)
    {
        const double ip = spin_k_frobenius_inner(next.residual, samples_[i].residual);
        row.push_back(ip);
        gram_[i].push_back(ip);
    }
    row.push_back(norm2);
    gram_.push_back(std::move(row));
    samples_.push_back(std::move(next));

    last_weights_ = solve_weights();
    std::vector<const SpinKMatrixMap*> grid_maps;
    grid_maps.reserve(samples_.size());
    for (const auto& s : samples_) grid_maps.push_back(&s.damped);
    SpinKMatrixMap result = combine_weighted(grid_maps, last_weights_);

    if (has_band)
    {
        std::vector<const SpinKMatrixMap*> band_maps;
        band_maps.reserve(samples_.size());
        for (const auto& s : samples_) band_maps.push_back(&s.band_damped);
        *band_mixed = combine_weighted(band_maps, last_weights_);
    }
    return result;
}

} // namespace qsgw
} // namespace librpa_int
