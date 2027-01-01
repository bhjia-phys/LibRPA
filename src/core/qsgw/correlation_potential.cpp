#include "correlation_potential.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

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
    validate_analycont_settings(settings.anacon_method, settings.anacon_ridge_lambda,
                                settings.anacon_ridge_den_weight, settings.anacon_aaa_tolerance);
    if (!settings.offdiag_zero_weights.empty())
    {
        if (settings.mode != CorrelationPotentialMode::ModeB)
        {
            throw std::invalid_argument(
                "QSGW offdiag_zero_weights is only valid for ModeB");
        }
        if (settings.offdiag_zero_weights.size() != source_frequencies.size())
        {
            throw std::invalid_argument(
                "QSGW offdiag_zero_weights size must match source_frequencies");
        }
        for (const double weight : settings.offdiag_zero_weights)
        {
            if (!std::isfinite(weight))
            {
                throw std::invalid_argument(
                    "QSGW offdiag_zero_weights must be finite");
            }
        }
    }
    if (!std::isfinite(settings.symmetry_degeneracy_tol_ha) ||
        settings.symmetry_degeneracy_tol_ha < 0.0)
    {
        throw std::invalid_argument(
            "QSGW symmetry degeneracy tolerance must be finite and non-negative");
    }
    if (!std::isfinite(settings.smooth_degeneracy_width_ha) ||
        settings.smooth_degeneracy_width_ha < 0.0)
    {
        throw std::invalid_argument(
            "QSGW smooth degeneracy width must be finite and non-negative");
    }
    if (!std::isfinite(settings.smooth_degeneracy_window_ha) ||
        settings.smooth_degeneracy_window_ha < 0.0)
    {
        throw std::invalid_argument(
            "QSGW smooth degeneracy window must be finite and non-negative");
    }
}

double smooth_mode_b_weight(const double row_energy, const double column_energy,
                            const CorrelationPotentialSettings& settings)
{
    if (settings.mode != CorrelationPotentialMode::ModeB ||
        !(settings.smooth_degeneracy_width_ha > 0.0))
        return 0.0;
    const double ratio = (row_energy - column_energy) / settings.smooth_degeneracy_width_ha;
    if (std::abs(ratio) >= 6.0) return 0.0;
    double env_arg = 0.0;
    if (settings.smooth_degeneracy_window_ha > 0.0)
    {
        const double mean_ratio =
            std::abs(0.5 * (row_energy + column_energy)) / settings.smooth_degeneracy_window_ha;
        if (mean_ratio >= 1.55) return 0.0;
        const double r2 = mean_ratio * mean_ratio;
        const double r4 = r2 * r2;
        env_arg = r4 * r4;
    }
    const double total_arg = ratio * ratio + env_arg;
    if (total_arg >= 36.0) return 0.0;
    const double weight = std::exp(-total_arg);
    return weight <= 1.0e-14 ? 0.0 : weight;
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
    const bool use_linear_zero =
        settings.mode == CorrelationPotentialMode::ModeB &&
        !settings.offdiag_zero_weights.empty();
    for (std::size_t a = 0; a < levels.size(); ++a)
        for (std::size_t b = a; b < levels.size(); ++b)
        {
            const auto& rows = levels[a];
            const auto& cols = levels[b];
            if (rows.size() == 1 && cols.size() == 1) continue;
            if (a != b && use_linear_zero)
            {
                const double row_e = energies[rows.front()];
                const double col_e = energies[cols.front()];
                const double blend = smooth_mode_b_weight(row_e, col_e, settings);
                Channel forward_mean;
                Channel reverse_mean;
                if (blend > 0.0)
                {
                    const double mean_e = 0.5 * (row_e + col_e);
                    forward_mean =
                        continue_block(rows, cols, points, matrices, mean_e, mean_e, settings);
                    reverse_mean =
                        continue_block(cols, rows, points, matrices, mean_e, mean_e, settings);
                }
                for (std::size_t i = 0; i < rows.size(); ++i)
                    for (std::size_t j = 0; j < cols.size(); ++j)
                    {
                        const int row = rows[i];
                        const int col = cols[j];
                        cplxdb v_zero{0.0, 0.0};
                        for (std::size_t f = 0; f < matrices.size(); ++f)
                        {
                            const cplxdb herm =
                                0.5 * ((*matrices[f])(row, col) + std::conj((*matrices[f])(col, row)));
                            v_zero += settings.offdiag_zero_weights[f] * herm;
                        }
                        if (!finite_complex(v_zero))
                            throw std::runtime_error(
                                "QSGW linear zero-frequency staticization produced non-finite data");
                        cplxdb value = v_zero;
                        if (blend > 0.0)
                        {
                            const cplxdb v_mean =
                                0.5 * (forward_mean[i * cols.size() + j] +
                                       std::conj(reverse_mean[j * rows.size() + i]));
                            value = blend * v_mean + (1.0 - blend) * v_zero;
                            if (!finite_complex(value))
                                throw std::runtime_error(
                                    "QSGW smooth Mode B staticization produced non-finite data");
                        }
                        result(row, col) = value;
                        result(col, row) = std::conj(value);
                    }
                continue;
            }
            const bool at_zero = a != b && settings.mode == CorrelationPotentialMode::ModeB;
            const double left = at_zero ? 0.0 : energies[rows.front()];
            const double right = at_zero ? 0.0 : energies[cols.front()];
            const double floor = a == b ? 0.0 : offdiag_noise_floor;
            const auto forward =
                continue_block(rows, cols, points, matrices, left, right, settings, floor);
            const auto reverse = a == b ? forward :
                continue_block(cols, rows, points, matrices, left, right, settings, floor);
            const double blend =
                at_zero ? smooth_mode_b_weight(energies[rows.front()], energies[cols.front()],
                                               settings)
                        : 0.0;
            Channel forward_mean;
            Channel reverse_mean;
            if (blend > 0.0)
            {
                const double mean_e = 0.5 * (energies[rows.front()] + energies[cols.front()]);
                forward_mean =
                    continue_block(rows, cols, points, matrices, mean_e, mean_e, settings, floor);
                reverse_mean =
                    continue_block(cols, rows, points, matrices, mean_e, mean_e, settings, floor);
            }
            for (std::size_t i = 0; i < rows.size(); ++i)
                for (std::size_t j = 0; j < cols.size(); ++j)
                {
                    const auto v_base = 0.5 * (forward[i * cols.size() + j] +
                                               std::conj(reverse[j * rows.size() + i]));
                    auto value = v_base;
                    if (blend > 0.0)
                    {
                        const auto v_mean =
                            0.5 * (forward_mean[i * cols.size() + j] +
                                   std::conj(reverse_mean[j * rows.size() + i]));
                        value = blend * v_mean + (1.0 - blend) * v_base;
                    }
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
            const double blend = smooth_mode_b_weight(row_energy, column_energy, settings);
            if (settings.mode == CorrelationPotentialMode::ModeB &&
                !settings.offdiag_zero_weights.empty())
            {
                cplxdb v_zero{0.0, 0.0};
                for (std::size_t f = 0; f < source_matrices.size(); ++f)
                {
                    const cplxdb herm = 0.5 * ((*source_matrices[f])(row, column) +
                                               std::conj((*source_matrices[f])(column, row)));
                    v_zero += settings.offdiag_zero_weights[f] * herm;
                }
                if (!finite_complex(v_zero))
                    throw std::runtime_error(
                        "QSGW linear zero-frequency staticization produced non-finite data");
                cplxdb value = v_zero;
                if (blend > 0.0)
                {
                    const double mean_energy = 0.5 * (row_energy + column_energy);
                    const auto forward_pade = fit_element(
                        source_points, source_matrices, row, column, settings,
                        std::abs(mean_energy));
                    const auto reverse_pade = fit_element(
                        source_points, source_matrices, column, row, settings,
                        std::abs(mean_energy));
                    const cplxdb v_mean =
                        0.5 * (evaluate_element(*forward_pade, mean_energy) +
                               std::conj(evaluate_element(*reverse_pade, mean_energy)));
                    value = blend * v_mean + (1.0 - blend) * v_zero;
                    if (!finite_complex(value))
                        throw std::runtime_error(
                            "QSGW smooth Mode B staticization produced non-finite data");
                }
                result(row, column) = value;
                result(column, row) = std::conj(value);
                continue;
            }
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
                const cplxdb v_zero = 0.5 * (evaluate_element(*forward_pade, 0.0) +
                                             std::conj(evaluate_element(*reverse_pade, 0.0)));
                if (blend > 0.0)
                {
                    const double mean_energy = 0.5 * (row_energy + column_energy);
                    cplxdb v_mean;
                    if (settings.is_fd_matsubara)
                    {
                        const auto forward_mean_pade = fit_element(
                            source_points, source_matrices, row, column, settings,
                            std::abs(mean_energy));
                        const auto reverse_mean_pade = fit_element(
                            source_points, source_matrices, column, row, settings,
                            std::abs(mean_energy));
                        v_mean = 0.5 * (evaluate_element(*forward_mean_pade, mean_energy) +
                                        std::conj(evaluate_element(*reverse_mean_pade, mean_energy)));
                    }
                    else
                    {
                        v_mean = 0.5 * (evaluate_element(*forward_pade, mean_energy) +
                                        std::conj(evaluate_element(*reverse_pade, mean_energy)));
                    }
                    result(row, column) = blend * v_mean + (1.0 - blend) * v_zero;
                }
                else
                {
                    result(row, column) = v_zero;
                }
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

std::vector<double> compute_minimax_zero_frequency_weights(const TFGrids& tfg)
{
    if (tfg.get_grid_type() != LIBRPA_TFGRID_MINIMAX || !tfg.has_time_grids())
    {
        throw std::invalid_argument(
            "QSGW minimax zero-frequency weights require a minimax grid with time nodes");
    }
    const std::size_t n = tfg.get_n_grids();
    const auto time_weights = tfg.get_time_weights();
    const auto& cmat = tfg.get_costrans_t2f();
    if (n < 2 || time_weights.size() != n || static_cast<std::size_t>(cmat.nr) != n ||
        static_cast<std::size_t>(cmat.nc) != n)
    {
        throw std::invalid_argument(
            "QSGW minimax zero-frequency weights received malformed transform dimensions");
    }

    // Solve C^T w = 2 * w_tau in extended precision with partial pivoting.
    std::vector<std::vector<long double>> a(n, std::vector<long double>(n, 0.0L));
    std::vector<long double> b(n, 0.0L);
    long double rhs_scale = 0.0L;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(time_weights[i]))
            throw std::invalid_argument("QSGW minimax time weight is non-finite");
        b[i] = 2.0L * static_cast<long double>(time_weights[i]);
        rhs_scale = std::max(rhs_scale, std::abs(b[i]));
        for (std::size_t j = 0; j < n; ++j)
        {
            const double entry = cmat(static_cast<int>(j), static_cast<int>(i));
            if (!std::isfinite(entry))
                throw std::invalid_argument("QSGW minimax cosine transform is non-finite");
            a[i][j] = static_cast<long double>(entry);
        }
    }
    const auto a_orig = a;
    const auto b_orig = b;

    for (std::size_t k = 0; k < n; ++k)
    {
        std::size_t pivot = k;
        long double best = std::abs(a[k][k]);
        for (std::size_t i = k + 1; i < n; ++i)
        {
            const long double cand = std::abs(a[i][k]);
            if (cand > best)
            {
                best = cand;
                pivot = i;
            }
        }
        if (!(best > 1.0e-28L))
            throw std::runtime_error("QSGW minimax cosine transform is numerically singular");
        if (pivot != k)
        {
            std::swap(a[k], a[pivot]);
            std::swap(b[k], b[pivot]);
        }
        for (std::size_t i = k + 1; i < n; ++i)
        {
            const long double factor = a[i][k] / a[k][k];
            a[i][k] = 0.0L;
            for (std::size_t j = k + 1; j < n; ++j) a[i][j] -= factor * a[k][j];
            b[i] -= factor * b[k];
        }
    }

    std::vector<long double> x(n, 0.0L);
    for (std::size_t ii = n; ii-- > 0;)
    {
        long double sum = b[ii];
        for (std::size_t j = ii + 1; j < n; ++j) sum -= a[ii][j] * x[j];
        if (!(std::abs(a[ii][ii]) > 1.0e-28L))
            throw std::runtime_error("QSGW minimax cosine transform back-substitution failed");
        x[ii] = sum / a[ii][ii];
    }

    long double max_residual = 0.0L;
    for (std::size_t i = 0; i < n; ++i)
    {
        long double lhs = 0.0L;
        for (std::size_t j = 0; j < n; ++j) lhs += a_orig[i][j] * x[j];
        max_residual = std::max(max_residual, std::abs(lhs - b_orig[i]));
    }
    if (!std::isfinite(static_cast<double>(max_residual)) ||
        max_residual > 1.0e-10L * std::max(1.0L, rhs_scale))
    {
        throw std::runtime_error(
            "QSGW minimax cosine transform inversion residual exceeded tolerance");
    }

    std::vector<double> weights(n);
    double l1 = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        weights[i] = static_cast<double>(x[i]);
        if (!std::isfinite(weights[i]))
            throw std::runtime_error("QSGW minimax zero-frequency weight is non-finite");
        l1 += std::abs(weights[i]);
    }
    if (!std::isfinite(l1) || l1 > 20.0)
    {
        throw std::runtime_error(
            "QSGW minimax zero-frequency weights are ill-conditioned");
    }
    return weights;
}

std::vector<double> compute_even_lagrange_zero_weights(
    const std::vector<double>& source_frequencies)
{
    const std::size_t n = source_frequencies.size();
    if (n < 2)
    {
        throw std::invalid_argument(
            "QSGW even Lagrange zero-frequency weights require at least two frequencies");
    }
    double prev = 0.0;
    for (const double freq : source_frequencies)
    {
        if (!std::isfinite(freq) || freq <= prev)
        {
            throw std::invalid_argument(
                "QSGW even Lagrange frequencies must be finite, positive, and strictly increasing");
        }
        prev = freq;
    }
    std::vector<double> weights(n);
    double l1 = 0.0;
    for (std::size_t j = 0; j < n; ++j)
    {
        const long double zj = static_cast<long double>(source_frequencies[j]) *
                               static_cast<long double>(source_frequencies[j]);
        long double prod = 1.0L;
        for (std::size_t l = 0; l < n; ++l)
        {
            if (l == j) continue;
            const long double zl = static_cast<long double>(source_frequencies[l]) *
                                   static_cast<long double>(source_frequencies[l]);
            prod *= zl / (zl - zj);
        }
        weights[j] = static_cast<double>(prod);
        if (!std::isfinite(weights[j]))
            throw std::runtime_error("QSGW even Lagrange zero-frequency weight is non-finite");
        l1 += std::abs(weights[j]);
    }
    if (!std::isfinite(l1) || l1 > 20.0)
    {
        throw std::runtime_error(
            "QSGW even Lagrange zero-frequency weights are ill-conditioned");
    }
    return weights;
}

std::vector<double> compute_thermal_even_lagrange_zero_weights(
    const std::vector<double>& source_frequencies,
    const std::size_t max_nodes)
{
    const std::size_t n = source_frequencies.size();
    if (n < 2)
    {
        throw std::invalid_argument(
            "QSGW thermal even Lagrange zero-frequency weights require at least two frequencies");
    }
    double prev = 0.0;
    for (const double freq : source_frequencies)
    {
        if (!std::isfinite(freq) || freq <= prev)
        {
            throw std::invalid_argument(
                "QSGW thermal even Lagrange frequencies must be finite, positive, and strictly increasing");
        }
        prev = freq;
    }
    const std::size_t upper = std::min(n, std::max<std::size_t>(2, max_nodes));
    std::vector<double> prefix_weights;
    for (std::size_t k = upper; k >= 2; --k)
    {
        std::vector<double> sub(source_frequencies.begin(), source_frequencies.begin() + k);
        try
        {
            auto cand = compute_even_lagrange_zero_weights(sub);
            double l1 = 0.0;
            for (const double w : cand) l1 += std::abs(w);
            if (l1 <= 5.0 || k == 2)
            {
                prefix_weights = std::move(cand);
                break;
            }
        }
        catch (const std::runtime_error&)
        {
            if (k == 2) throw;
        }
    }
    std::vector<double> weights(n, 0.0);
    for (std::size_t j = 0; j < prefix_weights.size(); ++j) weights[j] = prefix_weights[j];
    return weights;
}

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

const HamiltonianCutOptions* select_correlation_cut_window(
    const bool apply_cut, const bool write_iteration_matrices,
    const HamiltonianCutOptions& cut_options)
{
    return apply_cut && !write_iteration_matrices ? &cut_options : nullptr;
}

SpinKMatrixMap build_qsgw_correlation_map(
    const MeanField& live, const SpinKFrequencyMatrixMap& sigma,
    const std::vector<double>& frequencies, const CorrelationPotentialSettings& settings,
    const HamiltonianCutOptions* cut)
{
    SpinKMatrixMap result;
    const int nk = live.get_n_kpoints();
    for (int spin = 0; spin < live.get_n_spins(); ++spin)
    {
        const auto& data = sigma.at(spin);
        std::vector<Matz> blocks(nk);
        std::vector<std::exception_ptr> errors(nk);
        // Keep independent continuation fits local. Do not modify a shared map or unwind
        // through the OpenMP region. The enclosing root stage propagates failures.
#pragma omp parallel for schedule(static) if (nk > 1)
        for (int kpoint = 0; kpoint < nk; ++kpoint)
        {
            try
            {
                const int active =
                    cut ? active_band_count(live, spin, kpoint, *cut) : live.get_n_bands();
                blocks[kpoint] = build_active_correlation_potential(
                    live, frequencies, data.at(kpoint), spin, kpoint, settings, active);
            }
            catch (...)
            {
                errors[kpoint] = std::current_exception();
            }
        }
        for (int kpoint = 0; kpoint < nk; ++kpoint)
        {
            if (errors[kpoint]) std::rethrow_exception(errors[kpoint]);
            result[spin].emplace(kpoint, std::move(blocks[kpoint]));
        }
    }
    return result;
}

}  // namespace qsgw
}  // namespace librpa_int
