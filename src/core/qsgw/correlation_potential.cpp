#include "correlation_potential.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include "../analycont.h"
#include "degeneracy.h"

namespace librpa_int
{
namespace qsgw
{
namespace
{

bool finite_complex(const cplxdb value)
{
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

void validate_parameter_count(const int count,
                              const std::size_t data_size,
                              const char* label)
{
    if (count < -1 || count == 0 || (count == 1 && data_size > 1))
    {
        throw std::invalid_argument(
            std::string(label) +
            " must be -1 or at least 2 for a multi-point continuation");
    }
}

void validate_contract(
    const MeanField& meanfield,
    const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma,
    const int spin,
    const int kpoint,
    const CorrelationPotentialSettings& settings)
{
    if (!meanfield.initialized() || spin < 0 ||
        spin >= meanfield.get_n_spins() || kpoint < 0 ||
        kpoint >= meanfield.get_n_kpoints())
    {
        throw std::invalid_argument(
            "QSGW correlation potential received an invalid mean-field index");
    }
    if (!std::isfinite(meanfield.get_efermi()))
    {
        throw std::invalid_argument(
            "QSGW correlation potential Fermi energy is non-finite");
    }
    for (int band = 0; band < meanfield.get_n_bands(); ++band)
    {
        if (!std::isfinite(meanfield.get_eigenvals()[spin](kpoint, band)))
        {
            throw std::invalid_argument(
                "QSGW correlation potential eigenvalue is non-finite");
        }
    }

    if (source_frequencies.size() < 2 ||
        sigma.size() != source_frequencies.size())
    {
        throw std::invalid_argument(
            "QSGW correlation potential requires matching multi-point frequency data");
    }
    double previous = -1.0;
    for (const double frequency : source_frequencies)
    {
        if (!std::isfinite(frequency) || frequency <= 0.0 ||
            frequency <= previous)
        {
            throw std::invalid_argument(
                "QSGW imaginary frequencies must be finite, positive, and strictly increasing");
        }
        previous = frequency;
        const auto sigma_it = sigma.find(frequency);
        if (sigma_it == sigma.end())
        {
            throw std::invalid_argument(
                "QSGW self-energy map is missing a requested frequency");
        }
        const Matz& matrix = sigma_it->second;
        if (matrix.nr() != meanfield.get_n_bands() ||
            matrix.nc() != meanfield.get_n_bands())
        {
            throw std::invalid_argument(
                "QSGW self-energy matrix has an invalid shape");
        }
        for (int row = 0; row < matrix.nr(); ++row)
        {
            for (int column = 0; column < matrix.nc(); ++column)
            {
                if (!finite_complex(matrix(row, column)))
                {
                    throw std::invalid_argument(
                        "QSGW self-energy matrix contains non-finite data");
                }
            }
        }
    }

    validate_parameter_count(settings.n_params_anacon,
                             settings.resample_imagfreqs.empty()
                                 ? source_frequencies.size()
                                 : settings.resample_imagfreqs.size(),
                             "n_params_anacon");
    if (!settings.resample_imagfreqs.empty())
    {
        if (settings.is_fd_matsubara)
            throw std::invalid_argument("Thermal QSGW requires the supplied fermionic grid");
        validate_parameter_count(settings.n_params_anacon_resample,
                                 source_frequencies.size(),
                                 "n_params_anacon_resample");
        double previous_imaginary = -1.0;
        for (const cplxdb frequency : settings.resample_imagfreqs)
        {
            if (!finite_complex(frequency) || frequency.real() != 0.0 ||
                frequency.imag() <= 0.0 ||
                frequency.imag() <= previous_imaginary)
            {
                throw std::invalid_argument(
                    "QSGW resampling points must be strictly increasing positive imaginary frequencies");
            }
            previous_imaginary = frequency.imag();
        }
    }

    if (settings.mode != CorrelationPotentialMode::ModeA &&
        settings.mode != CorrelationPotentialMode::ModeB)
    {
        throw std::invalid_argument(
            "QSGW correlation potential mode is invalid");
    }
    if (!std::isfinite(settings.symmetry_degeneracy_tol_ha) ||
        settings.symmetry_degeneracy_tol_ha < 0.0)
    {
        throw std::invalid_argument(
            "QSGW symmetry degeneracy tolerance must be finite and non-negative");
    }
}

std::unique_ptr<AnalyCont> fit_channel(const std::vector<cplxdb>& source_points,
                                       const std::vector<cplxdb>& source_data,
                                       const CorrelationPotentialSettings& settings,
                                       const double target_energy_offset_ha)
{
    if (settings.resample_imagfreqs.empty())
    {
        if (settings.is_fd_matsubara)
            return make_matsubara_analycont(
                settings.anacon_method, settings.n_params_anacon, source_points, source_data,
                target_energy_offset_ha, settings.anacon_ridge_lambda,
                settings.anacon_ridge_den_weight, settings.anacon_aaa_tolerance);
        return make_analycont(settings.anacon_method, settings.n_params_anacon, source_points,
                              source_data, settings.anacon_ridge_lambda,
                              settings.anacon_ridge_den_weight, settings.anacon_aaa_tolerance);
    }

    const auto source_pade =
        make_analycont(settings.anacon_method, settings.n_params_anacon_resample, source_points,
                       source_data, settings.anacon_ridge_lambda, settings.anacon_ridge_den_weight,
                       settings.anacon_aaa_tolerance);
    std::vector<cplxdb> resampled_data;
    resampled_data.reserve(settings.resample_imagfreqs.size());
    for (const cplxdb frequency : settings.resample_imagfreqs)
    {
        const cplxdb value = source_pade->get(frequency);
        if (!finite_complex(value))
        {
            throw std::runtime_error(
                "QSGW first-stage analytic continuation produced non-finite data");
        }
        resampled_data.push_back(value);
    }
    return make_analycont(settings.anacon_method, settings.n_params_anacon,
                          settings.resample_imagfreqs, resampled_data, settings.anacon_ridge_lambda,
                          settings.anacon_ridge_den_weight, settings.anacon_aaa_tolerance);
}

std::unique_ptr<AnalyCont> fit_element(const std::vector<cplxdb>& source_points,
                                       const std::vector<const Matz*>& source_matrices,
                                       const int row, const int column,
                                       const CorrelationPotentialSettings& settings,
                                       const double target_energy_offset_ha)
{
    std::vector<cplxdb> source_data;
    source_data.reserve(source_matrices.size());
    for (const Matz* matrix : source_matrices)
    {
        source_data.push_back((*matrix)(row, column));
    }

    return fit_channel(source_points, source_data, settings, target_energy_offset_ha);
}

cplxdb evaluate_element(const AnalyCont& pade, const double target_energy)
{
    const cplxdb result = pade.get(cplxdb(target_energy, 0.0));
    if (!finite_complex(result))
    {
        throw std::runtime_error("QSGW analytic continuation produced non-finite data");
    }
    return result;
}

using Channel = std::vector<cplxdb>;
using Level = std::vector<int>;

cplxdb inner(const Channel& left, const Channel& right)
{
    cplxdb value{};
    for (std::size_t i = 0; i < left.size(); ++i) value += std::conj(left[i]) * right[i];
    return value;
}

// Under an independent unitary change of each level, every sample transforms
// by the same isometry X -> U^dagger X V. Orthogonalize the samples themselves
// so scalar continuation only sees invariant Frobenius coordinates.
std::vector<Channel> block_basis(const std::vector<Channel>& samples,
                                 const double noise_floor = 0.0)
{
    double scale = 0;
    for (const auto& x : samples)
    {
        const double norm = std::sqrt(inner(x, x).real());
        if (!std::isfinite(norm))
            throw std::runtime_error("QSGW block norm overflow");
        scale = std::max(scale, norm);
    }
    const double cutoff = std::max(64 * std::numeric_limits<double>::epsilon() * scale, noise_floor);
    std::vector<Channel> basis;
    for (auto x : samples)
    {
        for (int pass = 0; pass < 2; ++pass)
            for (const auto& q : basis)
            {
                const auto alpha = inner(q, x);
                for (std::size_t i = 0; i < x.size(); ++i) x[i] -= q[i] * alpha;
            }
        const double norm = std::sqrt(inner(x, x).real());
        if (norm <= cutoff) continue;
        for (auto& value : x) value /= norm;
        basis.push_back(std::move(x));
        if (basis.size() == samples.front().size()) break;
    }
    // QR gives zero first samples for every trailing channel. Rotate the
    // first coordinate onto (1,...,1)/sqrt(rank) to avoid zero Padé pivots.
    if (basis.size() > 1)
    {
        const double a = 1.0 / std::sqrt(double(basis.size()));
        for (std::size_t i = 0; i < basis.front().size(); ++i)
        {
            cplxdb projection = (1.0 - a) * basis[0][i];
            for (std::size_t j = 1; j < basis.size(); ++j) projection -= a * basis[j][i];
            basis[0][i] -= projection;
            for (std::size_t j = 1; j < basis.size(); ++j)
                basis[j][i] += a / (1.0 - a) * projection;
        }
    }
    return basis;
}

Channel continue_block(const Level& rows, const Level& cols,
                       const std::vector<cplxdb>& points, const std::vector<const Matz*>& matrices,
                       double left, double right, const CorrelationPotentialSettings& settings,
                       double noise_floor = 0.0)
{
    const auto size = rows.size() * cols.size();
    std::vector<Channel> samples(matrices.size(), Channel(size));
    for (std::size_t f = 0; f < matrices.size(); ++f)
    {
        std::size_t index = 0;
        for (int row : rows)
            for (int col : cols) samples[f][index++] = (*matrices[f])(row, col);
    }
    Channel result(size), data(points.size());
    for (const auto& q : block_basis(samples, noise_floor))
    {
        for (std::size_t f = 0; f < points.size(); ++f) data[f] = inner(q, samples[f]);
        const auto fit = fit_channel(points, data, settings, std::max(std::abs(left), std::abs(right)));
        auto value = evaluate_element(*fit, left);
        if (left != right) value = 0.5 * (value + evaluate_element(*fit, right));
        for (std::size_t i = 0; i < size; ++i) result[i] += value * q[i];
    }
    for (auto value : result)
        if (!finite_complex(value))
            throw std::runtime_error("QSGW block continuation produced non-finite data");
    return result;
}

void fill_multiplets(Matz& result, const std::vector<Level>& levels,
                     const std::vector<double>& energies, const std::vector<cplxdb>& points,
                     const std::vector<const Matz*>& matrices,
                     const CorrelationPotentialSettings& settings,
                     const double offdiag_noise_floor)
{
    for (std::size_t a = 0; a < levels.size(); ++a)
        for (std::size_t b = a; b < levels.size(); ++b)
        {
            const auto& rows = levels[a];
            const auto& cols = levels[b];
            if (rows.size() == 1 && cols.size() == 1) continue;
            const bool at_zero = a != b && settings.mode == CorrelationPotentialMode::ModeB;
            const double left = at_zero ? 0.0 : energies[rows.front()];
            const double right = at_zero ? 0.0 : energies[cols.front()];
            const double floor = a == b ? 0.0 : offdiag_noise_floor;
            const auto forward =
                continue_block(rows, cols, points, matrices, left, right, settings, floor);
            const auto reverse = a == b ? forward :
                continue_block(cols, rows, points, matrices, left, right, settings, floor);
            for (std::size_t i = 0; i < rows.size(); ++i)
                for (std::size_t j = 0; j < cols.size(); ++j)
                {
                    const auto value = 0.5 * (forward[i * cols.size() + j] +
                                              std::conj(reverse[j * rows.size() + i]));
                    result(rows[i], cols[j]) = value;
                    result(cols[j], rows[i]) = std::conj(value);
                }
        }
}

void group_energy_levels(const MeanField& meanfield, int spin, int kpoint, int count,
                         const CorrelationPotentialSettings& settings,
                         std::vector<Level>& levels, std::vector<double>& energies,
                         std::vector<bool>& multiple)
{
    const int dimension = meanfield.get_n_bands();
    const double fermi_energy = meanfield.get_efermi();
    levels.clear();
    energies.assign(count, 0.0);
    multiple.assign(count, false);
    if (settings.spinor_pt && (count % 2 || dimension % 2 || meanfield.get_n_spinor() != 2))
        throw std::invalid_argument("QSGW PT doublets require a complete spinor window");
    if (settings.symmetry_degeneracy_tol_ha > 0.0)
    {
        std::vector<int> order(count);
        std::iota(order.begin(), order.end(), 0);
        const auto energy = [&](int j) { return meanfield.get_eigenvals()[spin](kpoint, j); };
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return energy(a) < energy(b); });
        for (int start = 0; start < count;)
        {
            int end = start + 1;
            const double e_min = energy(order[start]);
            while (end < count &&
                   (same_level(energy(order[end]), e_min) ||
                    energy(order[end]) - e_min <= settings.symmetry_degeneracy_tol_ha))
                ++end;
            const double e_max = energy(order[end - 1]);
            const double width = e_max - e_min;
            bool isolated = true;
            if (end - start > 1 && !same_level(e_min, e_max))
            {
                if (start > 0 && e_min - energy(order[start - 1]) <= 2.0 * width)
                    isolated = false;
                if (end < count && energy(order[end]) - e_max <= 2.0 * width)
                    isolated = false;
                for (int j = count; j < dimension && isolated; ++j)
                {
                    const double ej = energy(j);
                    if (ej >= e_min - 2.0 * width && ej <= e_max + 2.0 * width)
                        isolated = false;
                }
            }
            if (end - start > 1 && isolated)
            {
                double sum = 0.0;
                Level level;
                level.reserve(end - start);
                for (int pos = start; pos < end; ++pos)
                {
                    const int idx = order[pos];
                    level.push_back(idx);
                    multiple[idx] = true;
                    sum += energy(idx);
                }
                const double mean_offset = sum / static_cast<double>(level.size()) - fermi_energy;
                for (int idx : level) energies[idx] = mean_offset;
                levels.push_back(std::move(level));
            }
            else
            {
                for (int pos = start; pos < end; ++pos)
                {
                    const int idx = order[pos];
                    const double e = energy(idx);
                    energies[idx] = e - fermi_energy;
                    auto it = std::find_if(levels.begin(), levels.end(), [&](const Level& level)
                    {
                        return same_level(e, energy(level.front()));
                    });
                    if (it == levels.end())
                        levels.push_back({idx});
                    else
                    {
                        multiple[idx] = multiple[it->front()] = true;
                        it->push_back(idx);
                    }
                }
            }
            start = end;
        }
    }
    else
    {
        for (int i = 0; i < count; ++i)
        {
            const double e = meanfield.get_eigenvals()[spin](kpoint, i);
            energies[i] = e - fermi_energy;
            // Lift only the energy roundoff of isolated PT doublets in a sorted
            // spectrum. Do not infer PT from nonmagnetism or a small gap.
            if (settings.spinor_pt && i % 2 == 1)
            {
                const auto energy = [&](int j) { return meanfield.get_eigenvals()[spin](kpoint, j); };
                const double width = std::abs(e - energy(i - 1));
                if (width <= 1.0e-10 && (i == 1 || energy(i - 1) - energy(i - 2) > 2 * width) &&
                    (i + 1 == dimension || energy(i + 1) - e > 2 * width) &&
                    levels.back().size() == 1 && levels.back().front() == i - 1)
                {
                    multiple[i] = multiple[i - 1] = true;
                    energies[i - 1] += 0.5 * (e - energy(i - 1));
                    energies[i] = energies[i - 1];
                    levels.back().push_back(i);
                    continue;
                }
            }
            auto it = std::find_if(levels.begin(), levels.end(), [&](const Level& level)
            {
                return same_level(e, meanfield.get_eigenvals()[spin](kpoint, level.front()));
            });
            if (it == levels.end())
                levels.push_back({i});
            else
            {
                multiple[i] = multiple[it->front()] = true;
                it->push_back(i);
            }
        }
    }
}

void staticize_active_block(Matz& result, int active, const std::vector<Level>& levels,
                            const std::vector<double>& energies, const std::vector<bool>& multiple,
                            const std::vector<cplxdb>& source_points,
                            const std::vector<const Matz*>& source_matrices,
                            const CorrelationPotentialSettings& settings)
{
    double active_matrix_scale = 0.0;
    for (const Matz* matrix : source_matrices)
    {
        double max_abs = 0.0;
        for (int i = 0; i < active; ++i)
            for (int j = 0; j < active; ++j)
                max_abs = std::max(max_abs, std::abs((*matrix)(i, j)));
        if (max_abs > 0.0)
        {
            double norm2 = 0.0;
            for (int i = 0; i < active; ++i)
                for (int j = 0; j < active; ++j)
                    norm2 += std::norm((*matrix)(i, j) / max_abs);
            active_matrix_scale = std::max(active_matrix_scale, max_abs * std::sqrt(norm2));
        }
    }
    const double offdiag_noise_floor =
        64.0 * std::numeric_limits<double>::epsilon() * active_matrix_scale;

    if (levels.size() < static_cast<std::size_t>(active))
        fill_multiplets(result, levels, energies, source_points, source_matrices, settings,
                        offdiag_noise_floor);

    for (int row = 0; row < active; ++row)
    {
        if (multiple[row]) continue;
        const double row_energy = energies[row];
        const auto diagonal_pade =
            fit_element(source_points, source_matrices, row, row, settings, std::abs(row_energy));
        const cplxdb diagonal = evaluate_element(*diagonal_pade, row_energy);
        result(row, row) = 0.5 * (diagonal + std::conj(diagonal));

        for (int column = row + 1; column < active; ++column)
        {
            if (multiple[column]) continue;
            double pair_scale = 0.0;
            for (const Matz* matrix : source_matrices)
                pair_scale = std::max({pair_scale, std::abs((*matrix)(row, column)),
                                       std::abs((*matrix)(column, row))});
            if (pair_scale <= offdiag_noise_floor)
            {
                result(row, column) = {0.0, 0.0};
                result(column, row) = {0.0, 0.0};
                continue;
            }
            const double column_energy = energies[column];
            const double offdiag_offset =
                settings.mode == CorrelationPotentialMode::ModeB
                    ? 0.0
                    : std::max(std::abs(row_energy), std::abs(column_energy));
            // Fit both ordered elements: Sigma(i omega) need not be Hermitian.
            // Reuse each fit only at the energies required by the static potential.
            const auto forward_pade =
                fit_element(source_points, source_matrices, row, column, settings, offdiag_offset);
            const auto reverse_pade =
                fit_element(source_points, source_matrices, column, row, settings, offdiag_offset);
            if (settings.mode == CorrelationPotentialMode::ModeB)
            {
                result(row, column) = 0.5 * (evaluate_element(*forward_pade, 0.0) +
                                             std::conj(evaluate_element(*reverse_pade, 0.0)));
            }
            else
            {
                const cplxdb at_row_energy =
                    0.5 * (evaluate_element(*forward_pade, row_energy) +
                           std::conj(evaluate_element(*reverse_pade, row_energy)));
                const cplxdb at_column_energy =
                    0.5 * (evaluate_element(*forward_pade, column_energy) +
                           std::conj(evaluate_element(*reverse_pade, column_energy)));
                result(row, column) = 0.5 * (at_row_energy + at_column_energy);
            }
            result(column, row) = std::conj(result(row, column));
        }
    }
}

Matz validate_live_unitary(const Matz& unitary, int dimension)
{
    if (unitary.nr() != dimension || unitary.nc() != dimension)
        throw std::invalid_argument("QSGW live-eigenbasis rotation has an invalid shape");
    Matz rotation(dimension, dimension, unitary.ptr(), unitary.major(), MAJOR::ROW);
    for (int i = 0; i < dimension; ++i)
        for (int j = 0; j < dimension; ++j)
            if (!finite_complex(rotation(i, j)))
                throw std::invalid_argument("QSGW live-eigenbasis rotation contains non-finite data");
    const Matz gram = transpose(rotation, true) * rotation;
    for (int i = 0; i < dimension; ++i)
        for (int j = 0; j < dimension; ++j)
            if (std::abs(gram(i, j) - (i == j ? 1.0 : 0.0)) > 1.0e-8)
                throw std::invalid_argument("QSGW live-eigenbasis rotation is not unitary");
    return rotation;
}

}  // namespace

Matz build_qsgw_correlation_potential(
    const MeanField& meanfield,
    const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis,
    const int spin,
    const int kpoint,
    const CorrelationPotentialSettings& settings)
{
    return build_active_correlation_potential(meanfield, source_frequencies, sigma_imaginary_axis,
                                               spin, kpoint, settings, meanfield.get_n_bands());
}

Matz build_active_correlation_potential(
    const MeanField& meanfield, const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis, int spin, int kpoint,
    const CorrelationPotentialSettings& settings, int active)
{
    validate_contract(meanfield, source_frequencies, sigma_imaginary_axis,
                      spin, kpoint, settings);
    const int dimension = meanfield.get_n_bands();
    if (active < 0 || active > dimension)
        throw std::invalid_argument("QSGW active band count outside matrix");

    std::vector<cplxdb> source_points;
    std::vector<const Matz*> source_matrices;
    source_points.reserve(source_frequencies.size());
    source_matrices.reserve(source_frequencies.size());
    for (const double frequency : source_frequencies)
    {
        source_points.emplace_back(0.0, frequency);
        source_matrices.push_back(&sigma_imaginary_axis.at(frequency));
    }

    Matz result(dimension, dimension, MAJOR::ROW);
    if (active != dimension) result.zero_out();
    if (active == 0) return result;
    std::vector<Level> levels;
    std::vector<double> energies;
    std::vector<bool> multiple;
    group_energy_levels(meanfield, spin, kpoint, active, settings, levels, energies, multiple);
    staticize_active_block(result, active, levels, energies, multiple, source_points,
                           source_matrices, settings);
    return result;
}

Matz build_qsgw_correlation_potential_in_live_basis(
    const MeanField& meanfield,
    const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis,
    const Matz& unitary,
    const int spin,
    const int kpoint,
    const CorrelationPotentialSettings& settings)
{
    return build_active_correlation_potential_in_live_basis(
        meanfield, source_frequencies, sigma_imaginary_axis, unitary, spin, kpoint, settings,
        meanfield.get_n_bands());
}

Matz build_active_correlation_potential_in_live_basis(
    const MeanField& meanfield, const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis, const Matz& unitary, int spin, int kpoint,
    const CorrelationPotentialSettings& settings, int active)
{
    validate_contract(meanfield, source_frequencies, sigma_imaginary_axis,
                      spin, kpoint, settings);
    const int dimension = meanfield.get_n_bands();
    if (active < 0 || active > dimension)
        throw std::invalid_argument("QSGW active band count outside matrix");
    const Matz rotation = validate_live_unitary(unitary, dimension);

    Matz result(dimension, dimension, MAJOR::ROW);
    if (active == 0)
    {
        result.zero_out();
        return result;
    }

    // Group the complete live spectrum first so multiplet isolation checks and
    // symmetry-invariant block selection never split a degenerate live level.
    std::vector<Level> all_levels;
    std::vector<double> all_energies;
    std::vector<bool> all_multiple;
    group_energy_levels(meanfield, spin, kpoint, dimension, settings, all_levels, all_energies,
                        all_multiple);

    std::vector<int> selected_live;
    std::vector<Level> sub_levels;
    std::vector<double> sub_energies;
    std::vector<bool> sub_multiple;
    constexpr double active_support_tol = 1.0e-10;
    for (const auto& level : all_levels)
    {
        bool keep = active == dimension;
        if (!keep)
        {
            // Frobenius weight of the complete live multiplet on the retained
            // reference subspace [0, active) is invariant under both reference
            // symmetry actions and live multiplet gauge rotations.
            double weight2 = 0.0;
            for (int col : level)
                for (int row = 0; row < active; ++row)
                    weight2 += std::norm(rotation(row, col));
            keep = std::sqrt(weight2) > active_support_tol;
        }
        if (!keep) continue;
        Level mapped;
        mapped.reserve(level.size());
        for (int col : level)
        {
            const int compact = static_cast<int>(selected_live.size());
            selected_live.push_back(col);
            mapped.push_back(compact);
            sub_energies.push_back(all_energies[col]);
            sub_multiple.push_back(all_multiple[col]);
        }
        sub_levels.push_back(std::move(mapped));
    }

    const int sub_dim = static_cast<int>(selected_live.size());
    if (sub_dim == 0)
    {
        result.zero_out();
        return result;
    }

    Matz u_sub(dimension, sub_dim, MAJOR::ROW);
    for (int row = 0; row < dimension; ++row)
        for (int col = 0; col < sub_dim; ++col)
            u_sub(row, col) = rotation(row, selected_live[col]);
    const Matz u_sub_dag = transpose(u_sub, true);

    std::vector<cplxdb> source_points;
    std::vector<Matz> rotated_storage;
    std::vector<const Matz*> rotated_matrices;
    source_points.reserve(source_frequencies.size());
    rotated_storage.reserve(source_frequencies.size());
    rotated_matrices.reserve(source_frequencies.size());
    for (const double frequency : source_frequencies)
    {
        source_points.emplace_back(0.0, frequency);
        const auto& raw = sigma_imaginary_axis.at(frequency);
        const Matz aligned(raw.nr(), raw.nc(), raw.ptr(), raw.major(), MAJOR::ROW);
        rotated_storage.push_back(u_sub_dag * aligned * u_sub);
        rotated_matrices.push_back(&rotated_storage.back());
    }

    Matz live_potential(sub_dim, sub_dim, MAJOR::ROW);
    staticize_active_block(live_potential, sub_dim, sub_levels, sub_energies, sub_multiple,
                           source_points, rotated_matrices, settings);
    return u_sub * live_potential * u_sub_dag;
}

}  // namespace qsgw
}  // namespace librpa_int
