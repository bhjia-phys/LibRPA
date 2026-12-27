#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../utils/constants.h"
#include "epsilon.h"
#include "meanfield.h"

namespace librpa_int
{
namespace
{
using WcFrequency = std::map<double, std::map<Vector3_Order<double>, Matz>>;

bool finite(const cplxdb value)
{
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

bool finite(const Vector3<double>& value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

void collective_rethrow(const MpiCommHandler& comm, const std::exception_ptr& error)
{
    int failed = error ? 1 : 0;
    comm.allreduce(MPI_IN_PLACE, &failed, 1, MPI_MAX);
    if (failed)
    {
        if (error) std::rethrow_exception(error);
        throw std::runtime_error("thermal Wc spacetime transform failed on another MPI rank");
    }
}

void validate_pbc(const PeriodicBoundaryData& pbc)
{
    const auto& a = pbc.latvec;
    for (double value : {a.e11, a.e12, a.e13, a.e21, a.e22, a.e23, a.e31, a.e32, a.e33})
        if (!std::isfinite(value))
            throw std::invalid_argument("thermal Wc requires a finite lattice");

    std::size_t cells = 1;
    for (int period : {pbc.period.x, pbc.period.y, pbc.period.z})
    {
        if (period <= 0 || cells > std::size_t(std::numeric_limits<int>::max()) / period)
            throw std::invalid_argument("thermal Wc requires a positive representable BvK grid");
        cells *= period;
    }
    if (pbc.Rlist.size() != cells || pbc.klist_full.size() != cells)
        throw std::invalid_argument("thermal Wc requires complete full-q and R grids");

    std::set<Vector3_Order<int>> unique_r;
    for (const auto& r : pbc.Rlist)
    {
        // Use the same canonical BvK cell as construct_R_grid, independent of list order.
        if (r.x < -pbc.period.x / 2 || r.x > (pbc.period.x - 1) / 2 || r.y < -pbc.period.y / 2 ||
            r.y > (pbc.period.y - 1) / 2 || r.z < -pbc.period.z / 2 ||
            r.z > (pbc.period.z - 1) / 2 || !unique_r.insert(r).second)
            throw std::invalid_argument("thermal Wc Rlist must uniquely cover the BvK cell");
    }
    std::set<Vector3_Order<double>> unique_q;
    for (const auto& q : pbc.klist_full)
        if (!finite(q) || !unique_q.insert(q).second)
            throw std::invalid_argument("thermal Wc full-q metadata must be finite and unique");
}

void validate_rlist(const std::vector<Vector3_Order<int>>& rlist)
{
    if (rlist.empty())
        throw std::invalid_argument("thermal Wc requires a nonempty real-space image list");
    std::set<Vector3_Order<int>> unique;
    for (const auto& r : rlist)
        if (!unique.insert(r).second)
            throw std::invalid_argument("thermal Wc real-space image list contains duplicates");
}

void validate_matrix(const Matz& matrix)
{
    const int rows = matrix.nr(), cols = matrix.nc();
    if (rows < 0 || cols < 0 || (matrix.major() != ROW && matrix.major() != COL) ||
        (cols != 0 && std::size_t(rows) > std::size_t(std::numeric_limits<int>::max()) / cols))
        throw std::invalid_argument("thermal Wc local matrix has invalid dimensions or major");
    const auto size = std::size_t(rows) * cols;
    const auto storage = matrix.sptr();
    if (matrix.size() != size || matrix.ld() != (matrix.major() == ROW ? cols : rows) ||
        (size != 0 && (!storage || storage->size() != size)) ||
        (size == 0 && storage && storage->size() > 1))
        throw std::invalid_argument("thermal Wc local matrix has inconsistent storage");
    // Empty matrix_m objects may have null storage or a dummy entry, neither is a sample.
    for (std::size_t k = 0; k < size; ++k)
        if (!finite(matrix.ptr()[k]))
            throw std::invalid_argument("thermal Wc local matrix contains a nonfinite value");
}

void validate_samples(const WcFrequency& wc, const PeriodicBoundaryData& pbc,
                      const std::vector<double>& frequencies)
{
    if (frequencies.empty() || wc.size() != frequencies.size())
        throw std::invalid_argument("thermal Wc requires the exact signed physical frequency set");
    for (const auto& [frequency, qmap] : wc)
        if (!std::isfinite(frequency))
            throw std::invalid_argument("thermal Wc frequency keys must be finite");
    const Matz* layout = nullptr;
    for (double frequency : frequencies)
    {
        const auto it = wc.find(frequency);
        if (it == wc.end())
            throw std::invalid_argument("thermal Wc is missing an exact signed physical frequency");
        const auto& qmap = it->second;
        if (qmap.size() != pbc.klist_full.size())
            throw std::invalid_argument(
                "thermal Wc requires every full-q matrix at every frequency");
        for (const auto& [q, matrix] : qmap)
            if (!finite(q)) throw std::invalid_argument("thermal Wc q keys must be finite");
        for (const auto& q : pbc.klist_full)
        {
            const auto iq = qmap.find(q);
            if (iq == qmap.end())
                throw std::invalid_argument("thermal Wc is missing an explicit full-q matrix");
            const auto& matrix = iq->second;
            validate_matrix(matrix);
            if (layout && (matrix.nr() != layout->nr() || matrix.nc() != layout->nc() ||
                           matrix.major() != layout->major()))
                throw std::invalid_argument("thermal Wc local shapes and majors must agree");
            layout = &matrix;
        }
    }
}

constexpr std::size_t MAX_DENSE_ENTRIES =
    std::min(std::size_t(std::numeric_limits<int>::max()),
             std::numeric_limits<std::size_t>::max() / sizeof(cplxdb));

void validate_dense_dimensions(std::size_t rows, std::size_t cols)
{
    // ComplexMatrix forms its storage size and all element indices in int arithmetic.
    if (rows == 0 || cols == 0 || rows > MAX_DENSE_ENTRIES || cols > MAX_DENSE_ENTRIES ||
        rows > MAX_DENSE_ENTRIES / cols)
        throw std::overflow_error("thermal Wc dense dimensions must fit positive int storage");
}

struct SpatialBatch
{
    std::size_t r_count;
    std::size_t elements;
};

SpatialBatch choose_spatial_batch(std::size_t nq, std::size_t nr, std::size_t nb, std::size_t nt,
                                  std::size_t elements)
{
    validate_dense_dimensions(nq, 1);
    validate_dense_dimensions(nr, 1);
    validate_dense_dimensions(nb, 1);
    validate_dense_dimensions(nt, 1);
    constexpr std::size_t MAX_R_COUNT = 64;
    constexpr std::size_t TARGET_ENTRIES = 8 * 1024 * 1024 / sizeof(cplxdb);
    const auto max_grid = std::max(nb, nt);
    auto r_count =
        std::min({MAX_R_COUNT, nr, MAX_DENSE_ENTRIES / nq, MAX_DENSE_ENTRIES / max_grid});
    for (;; --r_count)
    {
        const auto phase_entries = r_count * nq;
        // Count phase + qpack + spatial result + B input + B output together.
        // Each product fits int; their sum uses wider arithmetic for large grids.
        const std::uint64_t entries_per_element =
            std::uint64_t(nq) + r_count + r_count * nb + r_count * nt;
        const auto budget_elements =
            phase_entries < TARGET_ENTRIES
                ? std::size_t((TARGET_ENTRIES - phase_entries) / entries_per_element)
                : 0;
        if (budget_elements != 0 || r_count == 1)
        {
            // If a single R/element exceeds 8 MiB, use that unavoidable minimum.
            // The int-storage limits remain mandatory even in this fallback.
            return {r_count, std::min({std::max<std::size_t>(1, elements), MAX_DENSE_ENTRIES / nq,
                                       MAX_DENSE_ENTRIES / (r_count * max_grid),
                                       std::max<std::size_t>(1, budget_elements)})};
        }
    }
}

bool tetra_q2r_requested()
{
    const char* value = std::getenv("LIBRPA_TETRA_Q2R_DIAG");
    const char* full_value = std::getenv("LIBRPA_TETRA_FULL_GW");
    const bool full_requested = full_value != nullptr && *full_value != '\0';
    if (full_requested && std::string(full_value) != "enabled")
        throw std::invalid_argument("LIBRPA_TETRA_FULL_GW must be unset or 'enabled'");
    if ((value == nullptr || *value == '\0') && !full_requested) return false;
    if (value != nullptr && *value != '\0' && std::string(value) != "enabled")
        throw std::invalid_argument("LIBRPA_TETRA_Q2R_DIAG must be unset or 'enabled'");
    return true;
}

bool tetra_gamma_cell_average_requested()
{
    const char* value = std::getenv("LIBRPA_TETRA_GAMMA_CELL_AVERAGE");
    if (value == nullptr || *value == '\0') return false;
    if (std::string(value) != "enabled")
        throw std::invalid_argument(
            "LIBRPA_TETRA_GAMMA_CELL_AVERAGE must be unset or 'enabled'");
    return true;
}

std::size_t find_gamma_q_index(const PeriodicBoundaryData& pbc)
{
    if (pbc.kfrac_list_full.size() != pbc.klist_full.size())
        throw std::invalid_argument("tetra Gamma-cell treatment requires fractional q metadata");

    constexpr double tolerance = 1.0e-10;
    std::size_t gamma_index = pbc.kfrac_list_full.size();
    for (std::size_t iq = 0; iq < pbc.kfrac_list_full.size(); ++iq)
    {
        const auto& q = pbc.kfrac_list_full[iq];
        const bool is_gamma = std::abs(q.x - std::round(q.x)) <= tolerance &&
                              std::abs(q.y - std::round(q.y)) <= tolerance &&
                              std::abs(q.z - std::round(q.z)) <= tolerance;
        if (is_gamma)
        {
            if (gamma_index != pbc.kfrac_list_full.size())
                throw std::invalid_argument("tetra Gamma-cell treatment found duplicate Gamma q");
            gamma_index = iq;
        }
    }
    if (gamma_index == pbc.kfrac_list_full.size())
        throw std::invalid_argument("tetra Gamma-cell treatment requires Gamma on the q grid");
    return gamma_index;
}

double sinc(const double value)
{
    return std::abs(value) < 1.0e-14 ? 1.0 : std::sin(value) / value;
}

cplxdb gamma_cell_fourier_moment(const PeriodicBoundaryData& pbc,
                                  const Vector3_Order<int>& r)
{
    if (pbc.period.x <= 0 || pbc.period.y <= 0 || pbc.period.z <= 0)
        throw std::invalid_argument("tetra Gamma-cell treatment requires positive q-grid periods");
    // The Gamma control volume is the centered rectangular cell of the
    // uniform fractional q mesh. Its normalized Fourier average is a product
    // of one-dimensional sinc factors.
    const double phase = sinc(PI * r.x / pbc.period.x) *
                         sinc(PI * r.y / pbc.period.y) *
                         sinc(PI * r.z / pbc.period.z);
    return {phase, 0.0};
}

void isolate_static_gamma_cell_average(const ComplexMatrix& phases, const ComplexMatrix& qpack,
                                       ComplexMatrix& spatial, const PeriodicBoundaryData& pbc,
                                       const std::vector<Vector3_Order<int>>& rlist,
                                       const std::size_t r_offset,
                                       const std::size_t gamma_index, const double frequency)
{
    if (std::abs(frequency) > 1.0e-14) return;
    const auto n_q = static_cast<std::size_t>(qpack.nr);
    if (n_q == 0 || gamma_index >= n_q || qpack.nc != spatial.nc || phases.nr != spatial.nr ||
        phases.nc != qpack.nr)
        throw std::invalid_argument("invalid dimensions in tetra Gamma-cell treatment");

    // The metallic static Gamma sample is already the average over the Gamma
    // control volume. Remove its ordinary tetrahedral nodal shape function and
    // add the control-volume Fourier average of the centered uniform q cell.
    const cplxdb gamma_weight = 1.0 / static_cast<double>(n_q);
    for (int ir = 0; ir < spatial.nr; ++ir)
        for (int column = 0; column < spatial.nc; ++column)
            spatial(ir, column) +=
                (gamma_weight * gamma_cell_fourier_moment(pbc, rlist[r_offset + ir]) -
                 phases(ir, static_cast<int>(gamma_index))) *
                qpack(static_cast<int>(gamma_index), column);
}

ComplexMatrix build_tetra_q2r_phases(const PeriodicBoundaryData& pbc,
                                     const std::vector<Vector3_Order<int>>& rlist,
                                     const std::size_t r_offset, const std::size_t r_count)
{
    const auto& qfrac = pbc.kfrac_list_full;
    const auto n_q = pbc.klist_full.size();
    if (qfrac.size() != n_q || n_q != static_cast<std::size_t>(pbc.get_n_cells_bvk()))
        throw std::invalid_argument("tetra q->R requires a complete uniform full-q grid");

    ComplexMatrix phases(static_cast<int>(r_count), static_cast<int>(n_q));
    for (std::size_t ir = 0; ir < r_count; ++ir)
    {
        const auto weights = build_tetrahedron_fourier_weights(qfrac, rlist[r_offset + ir]);
        for (std::size_t iq = 0; iq < n_q; ++iq)
            phases(static_cast<int>(ir), static_cast<int>(iq)) = weights[iq];
    }
    return phases;
}

ComplexMatrix build_spatial_phases(const PeriodicBoundaryData& pbc,
                                   const std::vector<Vector3_Order<int>>& rlist,
                                   const std::size_t r_offset, const std::size_t r_count,
                                   const bool use_tetra)
{
    const auto& qlist = pbc.klist_full;
    if (use_tetra) return build_tetra_q2r_phases(pbc, rlist, r_offset, r_count);

    ComplexMatrix phases(static_cast<int>(r_count), static_cast<int>(qlist.size()));
    for (std::size_t ir = 0; ir < r_count; ++ir)
    {
        const auto cartesian_r = rlist[r_offset + ir] * pbc.latvec;
        if (!finite(cartesian_r))
            throw std::overflow_error("thermal Wc lattice translation is nonfinite");
        for (std::size_t q = 0; q < qlist.size(); ++q)
        {
            const double angle = -TWO_PI * (qlist[q] * cartesian_r);
            if (!std::isfinite(angle))
                throw std::overflow_error("thermal Wc spatial phase is nonfinite");
            phases(static_cast<int>(ir), static_cast<int>(q)) =
                cplxdb(std::cos(angle), std::sin(angle)) / double(qlist.size());
        }
    }
    return phases;
}
}  // namespace

std::map<double, std::map<Vector3_Order<int>, Matz>> thermal_Wc_freq_q_to_tau_R(
    const MpiCommHandler& comm_h,
    const std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform)
{
    return thermal_Wc_freq_q_to_tau_R(comm_h, Wc_freq_q, pbc, transform, pbc.Rlist);
}

std::map<double, std::map<Vector3_Order<int>, Matz>> thermal_Wc_freq_q_to_tau_R(
    const MpiCommHandler& comm_h,
    const std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const std::vector<Vector3_Order<int>>& rlist)
{
    std::exception_ptr error;
    std::vector<double> frequencies;
    try
    {
        validate_pbc(pbc);
        validate_rlist(rlist);
        frequencies = transform.get_bosonic_frequencies_ha();
        if (transform.get_times().empty())
            throw std::invalid_argument("thermal Wc requires a nonempty time grid");
        validate_samples(Wc_freq_q, pbc, frequencies);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_rethrow(comm_h, error);

    const auto& layout = Wc_freq_q.begin()->second.begin()->second;
    int major_mask = 1 << layout.major();
    comm_h.allreduce(MPI_IN_PLACE, &major_mask, 1, MPI_BOR);
    if (major_mask != (1 << ROW) && major_mask != (1 << COL))
        throw std::invalid_argument("thermal Wc storage major must agree on every MPI rank");

    std::map<double, std::map<Vector3_Order<int>, Matz>> result;
    try
    {
        const auto& times = transform.get_times();
        const auto& qlist = pbc.klist_full;
        const bool use_tetra = tetra_q2r_requested();
        const bool isolate_gamma = use_tetra && tetra_gamma_cell_average_requested();
        const auto gamma_index = isolate_gamma ? find_gamma_q_index(pbc) : qlist.size();
        if (comm_h.is_root())
            global::lib_printf_root("Thermal Wc q->R integration: %s\n",
                                    use_tetra ? "periodic tetrahedron interpolation" : "uniform grid");
        if (comm_h.is_root() && isolate_gamma)
            global::lib_printf_root(
                "Thermal Wc q->R Gamma treatment: isolated static Gamma-cell average\n");
        const auto size = layout.size();
        for (double time : times)
            for (const auto& r : rlist)
                result[time].emplace(r, Matz(layout.nr(), layout.nc(), layout.major()));

        // Full Wc input/output stays resident. The O(NB*Nq) pointer index is separate
        // metadata, not part of the 8 MiB numerical work-buffer target below.
        std::vector<const Matz*> indexed_samples;
        if (frequencies.size() > std::numeric_limits<std::size_t>::max() / qlist.size() ||
            frequencies.size() * qlist.size() > indexed_samples.max_size())
            throw std::overflow_error("thermal Wc frequency/q pointer index is too large");
        indexed_samples.reserve(frequencies.size() * qlist.size());
        for (double frequency : frequencies)
        {
            const auto& qmap = Wc_freq_q.at(frequency);
            for (const auto& q : qlist) indexed_samples.push_back(&qmap.at(q));
        }

        const auto batch = choose_spatial_batch(qlist.size(), rlist.size(), frequencies.size(),
                                                times.size(), size);
        for (std::size_t r_offset = 0; r_offset < rlist.size(); r_offset += batch.r_count)
        {
            const auto r_count = std::min(batch.r_count, rlist.size() - r_offset);
            validate_dense_dimensions(r_count, qlist.size());
            const auto phases =
                build_spatial_phases(pbc, rlist, r_offset, r_count, use_tetra);
            // Empty owners still validate every R/phase and join the final collective,
            // but never call either spatial GEMM or the B helper with empty storage.
            for (std::size_t offset = 0; offset < size; offset += batch.elements)
            {
                const auto count = std::min(batch.elements, size - offset);
                validate_dense_dimensions(qlist.size(), count);
                validate_dense_dimensions(r_count, count);
                const auto columns = r_count * count;
                validate_dense_dimensions(frequencies.size(), columns);
                validate_dense_dimensions(times.size(), columns);
                ComplexMatrix qpack(static_cast<int>(qlist.size()), static_cast<int>(count));
                ComplexMatrix samples(static_cast<int>(frequencies.size()),
                                      static_cast<int>(columns));
                for (std::size_t m = 0; m < frequencies.size(); ++m)
                {
                    for (std::size_t q = 0; q < qlist.size(); ++q)
                        std::copy_n(indexed_samples[m * qlist.size() + q]->ptr() + offset, count,
                                    qpack.c + q * count);
                    auto spatial = phases * qpack;
                    if (isolate_gamma)
                        isolate_static_gamma_cell_average(phases, qpack, spatial, pbc, rlist,
                                                          r_offset, gamma_index, frequencies[m]);
                    // B columns enumerate (R, flat local entry), without changing ROW/COL
                    // semantics or completing any complex entries by conjugation.
                    std::copy_n(spatial.c, columns, samples.c + m * columns);
                }
                const auto transformed = transform.apply_bosonic_frequency_to_time(samples);
                for (std::size_t j = 0; j < times.size(); ++j)
                    for (std::size_t ir = 0; ir < r_count; ++ir)
                        std::copy_n(
                            transformed.c + j * columns + ir * count, count,
                            result.at(times[j]).at(rlist[r_offset + ir]).ptr() + offset);
            }
        }
    }
    catch (...)
    {
        error = std::current_exception();
    }
    // No collectives inside the local batch loops: ranks can have different local sizes,
    // including zero, and any rank-local allocation/arithmetic failure reaches this point.
    collective_rethrow(comm_h, error);
    return result;
}

void thermal_Wc_freq_q_to_tau_R_stream_impl(
    const MpiCommHandler& comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const std::vector<Vector3_Order<int>>& rlist, const ThermalWcGroupedTimeConsumer& consume,
    const bool positive_even_only, const bool group_identical_times)
{
    std::exception_ptr error;
    std::vector<double> frequencies;
    std::vector<double> required_freqs;
    try
    {
        validate_pbc(pbc);
        validate_rlist(rlist);
        frequencies = transform.get_bosonic_frequencies_ha();
        if (transform.get_times().empty())
            throw std::invalid_argument("thermal Wc requires a nonempty time grid");
        if (!consume) throw std::invalid_argument("thermal Wc requires a time-slice consumer");
        if (positive_even_only)
        {
            std::set<double> nonneg;
            for (double f : frequencies) nonneg.insert(std::abs(f));
            required_freqs.assign(nonneg.begin(), nonneg.end());
            validate_samples(Wc_freq_q, pbc, required_freqs);
        }
        else
        {
            required_freqs = frequencies;
            validate_samples(Wc_freq_q, pbc, frequencies);
        }
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_rethrow(comm_h, error);

    const auto& input_layout = Wc_freq_q.begin()->second.begin()->second;
    const int rows = input_layout.nr();
    const int columns = input_layout.nc();
    const auto major = input_layout.major();
    const auto matrix_size = input_layout.size();
    int major_mask = 1 << major;
    comm_h.allreduce(MPI_IN_PLACE, &major_mask, 1, MPI_BOR);
    if (major_mask != (1 << ROW) && major_mask != (1 << COL))
        throw std::invalid_argument("thermal Wc storage major must agree on every MPI rank");

    // Detect even frequency symmetry Wc(q, -iw) == Wc(q, +iw) dynamically so real-response
    // systems halve both the q->R transform work and resident frequency_r memory.
    const auto find_freq_key = [](const auto& map_ref, double target)
    {
        auto it = map_ref.lower_bound(target);
        const double tol = 1.0e-12 * std::max(1.0, std::abs(target));
        if (it != map_ref.end() && std::abs(it->first - target) <= tol) return it;
        if (it != map_ref.begin())
        {
            --it;
            if (std::abs(it->first - target) <= tol) return it;
        }
        return map_ref.end();
    };
    bool use_even_folding = positive_even_only;
    if (!use_even_folding)
    {
        std::vector<double> neg_freqs;
        for (double f : frequencies)
            if (f < 0.0) neg_freqs.push_back(f);
        bool all_paired = true;
        const std::size_t n_q = pbc.klist_full.size();
        std::vector<double> pair_stats(2 * neg_freqs.size() * n_q, 0.0);
        for (std::size_t if_neg = 0; if_neg < neg_freqs.size(); ++if_neg)
        {
            const double f = neg_freqs[if_neg];
            auto it_neg = find_freq_key(Wc_freq_q, f);
            auto it_pos = find_freq_key(Wc_freq_q, -f);
            if (it_neg == Wc_freq_q.end() || it_pos == Wc_freq_q.end())
            {
                all_paired = false;
                break;
            }
            if (matrix_size == 0) continue;
            for (std::size_t iq = 0; iq < n_q; ++iq)
            {
                const auto& q = pbc.klist_full[iq];
                const auto& m_neg = it_neg->second.at(q);
                const auto& m_pos = it_pos->second.at(q);
                const cplxdb* p_neg = m_neg.ptr();
                const cplxdb* p_pos = m_pos.ptr();
                double blk_diff = 0.0;
                double blk_amp = 0.0;
                for (std::size_t idx = 0; idx < matrix_size; ++idx)
                {
                    blk_diff = std::max(blk_diff, std::abs(p_neg[idx] - p_pos[idx]));
                    blk_amp = std::max(blk_amp, std::abs(p_pos[idx]));
                }
                const std::size_t slot = 2 * (if_neg * n_q + iq);
                pair_stats[slot] = blk_diff;
                pair_stats[slot + 1] = blk_amp;
            }
        }
        int paired_flag = all_paired ? 1 : 0;
        comm_h.allreduce(MPI_IN_PLACE, &paired_flag, 1, MPI_MIN);
        if (paired_flag && !pair_stats.empty())
            comm_h.allreduce(MPI_IN_PLACE, pair_stats.data(),
                             static_cast<int>(pair_stats.size()), MPI_MAX);
        bool all_even = (paired_flag != 0);
        if (all_even)
        {
            for (std::size_t slot = 0; slot < pair_stats.size(); slot += 2)
            {
                if (pair_stats[slot] > 1.0e-13 * pair_stats[slot + 1] + 1.0e-15)
                {
                    all_even = false;
                    break;
                }
            }
        }
        if (all_even)
        {
            use_even_folding = true;
            for (auto it = Wc_freq_q.begin(); it != Wc_freq_q.end();)
            {
                if (it->first < 0.0)
                    it = Wc_freq_q.erase(it);
                else
                    ++it;
            }
        }
    }

    // Build folded bosonic transform coefficients matching unique resident frequencies.
    std::vector<double> unique_freqs;
    if (use_even_folding)
    {
        std::set<double> nonneg;
        for (double f : frequencies) nonneg.insert(std::abs(f));
        unique_freqs.assign(nonneg.begin(), nonneg.end());
    }
    else
    {
        unique_freqs = frequencies;
    }
    const auto bosonic = transform.copy_bosonic_frequency_to_time();
    const std::size_t n_times = transform.get_times().size();
    const std::size_t n_unique = unique_freqs.size();
    std::vector<cplxdb> bosonic_folded(n_times * n_unique, cplxdb{0.0, 0.0});
    if (use_even_folding)
    {
        std::vector<std::size_t> freq_to_unique(frequencies.size(), 0);
        for (std::size_t m = 0; m < frequencies.size(); ++m)
        {
            const double target = std::abs(frequencies[m]);
            std::size_t found = n_unique;
            for (std::size_t u = 0; u < n_unique; ++u)
            {
                if (std::abs(unique_freqs[u] - target) <= 1.0e-12 * std::max(1.0, target))
                {
                    found = u;
                    break;
                }
            }
            if (found == n_unique)
                throw std::logic_error("thermal Wc even-frequency mapping failed");
            freq_to_unique[m] = found;
        }
        for (std::size_t it = 0; it < n_times; ++it)
            for (std::size_t m = 0; m < frequencies.size(); ++m)
                bosonic_folded[it * n_unique + freq_to_unique[m]] += bosonic(it, m);
    }
    else
    {
        for (std::size_t it = 0; it < n_times; ++it)
            for (std::size_t m = 0; m < n_unique; ++m)
                bosonic_folded[it * n_unique + m] = bosonic(it, m);
    }

    using SpatialMap = std::map<Vector3_Order<int>, Matz>;
    std::map<double, SpatialMap> frequency_r;
    try
    {
        const auto& qlist = pbc.klist_full;
        const bool use_tetra = tetra_q2r_requested();
        const bool isolate_gamma = use_tetra && tetra_gamma_cell_average_requested();
        const auto gamma_index = isolate_gamma ? find_gamma_q_index(pbc) : qlist.size();
        if (comm_h.is_root())
            global::lib_printf_root("Thermal Wc q->R integration: %s (freqs=%zu%s)\n",
                                    use_tetra ? "periodic tetrahedron diagnostic" : "uniform grid",
                                    n_unique, use_even_folding ? ", even-folded" : "");
        if (comm_h.is_root() && isolate_gamma)
            global::lib_printf_root(
                "Thermal Wc q->R Gamma treatment: isolated static Gamma-cell average\n");
        const auto spatial_batch =
            choose_spatial_batch(qlist.size(), rlist.size(), 1, 1, matrix_size);
        // Keep per-thread work tiles compact (~1 MiB) for OpenMP q->R parallelization,
        // and stream spatial phase slabs if total phase storage would exceed 64 MiB/rank.
        const std::size_t tile_elements = std::max<std::size_t>(
            1, std::min<std::size_t>(
                   spatial_batch.elements,
                   (1024ULL * 1024ULL / sizeof(cplxdb)) /
                       std::max<std::size_t>(1, qlist.size() + spatial_batch.r_count)));
        const bool cache_all_phases =
            (rlist.size() <= (64ULL << 20) / std::max<std::size_t>(1, qlist.size() * sizeof(cplxdb)));
        struct RSlab
        {
            std::size_t r_offset;
            std::size_t r_count;
        };
        std::vector<RSlab> r_slabs;
        std::vector<ComplexMatrix> phase_batches;
        struct Q2RTile
        {
            std::size_t slab_idx;
            std::size_t r_offset;
            std::size_t r_count;
            std::size_t offset;
            std::size_t count;
        };
        std::vector<Q2RTile> q2r_tiles;
        for (std::size_t r_offset = 0; r_offset < rlist.size();
             r_offset += spatial_batch.r_count)
        {
            const auto r_count = std::min(spatial_batch.r_count, rlist.size() - r_offset);
            validate_dense_dimensions(r_count, qlist.size());
            const std::size_t sidx = r_slabs.size();
            r_slabs.push_back({r_offset, r_count});
            if (cache_all_phases && matrix_size > 0)
                phase_batches.emplace_back(
                    build_spatial_phases(pbc, rlist, r_offset, r_count, use_tetra));
            for (std::size_t offset = 0; offset < matrix_size; offset += tile_elements)
            {
                const auto count = std::min(tile_elements, matrix_size - offset);
                validate_dense_dimensions(qlist.size(), count);
                validate_dense_dimensions(r_count, count);
                q2r_tiles.push_back({sidx, r_offset, r_count, offset, count});
            }
        }
        std::vector<const cplxdb*> q_ptrs(qlist.size(), nullptr);
        std::vector<cplxdb*> r_ptrs(rlist.size(), nullptr);
        while (!Wc_freq_q.empty())
        {
            auto frequency_node = Wc_freq_q.begin();
            const double frequency = frequency_node->first;
            const auto& qmap = frequency_node->second;
            auto& rmap = frequency_r[frequency];
            for (std::size_t ir = 0; ir < rlist.size(); ++ir)
            {
                auto inserted = rmap.emplace(rlist[ir], Matz(rows, columns, major)).first;
                r_ptrs[ir] = matrix_size > 0 ? inserted->second.ptr() : nullptr;
            }
            if (matrix_size > 0)
            {
                for (std::size_t q = 0; q < qlist.size(); ++q)
                    q_ptrs[q] = qmap.at(qlist[q]).ptr();

                if (cache_all_phases)
                {
                    const std::size_t n_tiles = q2r_tiles.size();
#pragma omp parallel for schedule(dynamic)
                    for (std::size_t itile = 0; itile < n_tiles; ++itile)
                    {
                        const auto& tile = q2r_tiles[itile];
                        const auto& phases = phase_batches[tile.slab_idx];
                        ComplexMatrix qpack(static_cast<int>(qlist.size()),
                                            static_cast<int>(tile.count));
                        for (std::size_t q = 0; q < qlist.size(); ++q)
                            std::copy_n(q_ptrs[q] + tile.offset, tile.count,
                                        qpack.c + q * tile.count);
                        auto spatial = phases * qpack;
                        if (isolate_gamma)
                            isolate_static_gamma_cell_average(phases, qpack, spatial, pbc, rlist,
                                                              tile.r_offset, gamma_index,
                                                              frequency);
                        for (std::size_t ir = 0; ir < tile.r_count; ++ir)
                            std::copy_n(spatial.c + ir * tile.count, tile.count,
                                        r_ptrs[tile.r_offset + ir] + tile.offset);
                    }
                }
                else
                {
                    for (std::size_t sidx = 0; sidx < r_slabs.size(); ++sidx)
                    {
                        const auto& slab = r_slabs[sidx];
                        const auto phases = build_spatial_phases(pbc, rlist, slab.r_offset,
                                                                 slab.r_count, use_tetra);
                        const std::size_t n_elem_tiles =
                            (matrix_size + tile_elements - 1) / tile_elements;
#pragma omp parallel for schedule(dynamic)
                        for (std::size_t et = 0; et < n_elem_tiles; ++et)
                        {
                            const std::size_t offset = et * tile_elements;
                            const std::size_t count = std::min(tile_elements, matrix_size - offset);
                            ComplexMatrix qpack(static_cast<int>(qlist.size()),
                                                static_cast<int>(count));
                            for (std::size_t q = 0; q < qlist.size(); ++q)
                                std::copy_n(q_ptrs[q] + offset, count, qpack.c + q * count);
                            auto spatial = phases * qpack;
                            if (isolate_gamma)
                                isolate_static_gamma_cell_average(phases, qpack, spatial, pbc,
                                                                  rlist, slab.r_offset,
                                                                  gamma_index, frequency);
                            for (std::size_t ir = 0; ir < slab.r_count; ++ir)
                                std::copy_n(spatial.c + ir * count, count,
                                            r_ptrs[slab.r_offset + ir] + offset);
                        }
                    }
                }
            }
            Wc_freq_q.erase(frequency_node);
        }
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_rethrow(comm_h, error);

    // Pre-index flat source pointers once before the time loop (zero std::map lookups per tau)
    // and collect per-frequency global max |Re|, |Im|, |abs| to certify realness and time-row
    // equivalence directly on the transformed output amplitude.
    const std::size_t n_r = rlist.size();
    std::vector<const cplxdb*> freq_ptrs(n_unique * n_r, nullptr);
    for (std::size_t u = 0; u < n_unique; ++u)
    {
        auto it_f = find_freq_key(frequency_r, unique_freqs[u]);
        if (it_f == frequency_r.end())
            throw std::logic_error("thermal Wc missing resident R-space frequency");
        const auto& rmap = it_f->second;
        if (matrix_size > 0)
        {
            for (std::size_t ir = 0; ir < n_r; ++ir)
                freq_ptrs[u * n_r + ir] = rmap.at(rlist[ir]).ptr();
        }
    }

    // Per-frequency stats layout: [3*u + 0] = max|Re|, [3*u + 1] = max|Im|, [3*u + 2] = max|abs|.
    std::vector<double> freq_stats(3 * n_unique, 0.0);
    if (matrix_size > 0)
    {
        for (std::size_t u = 0; u < n_unique; ++u)
        {
            double max_re = 0.0;
            double max_im = 0.0;
            double max_ab = 0.0;
#pragma omp parallel for schedule(static) reduction(max : max_re, max_im, max_ab)
            for (std::size_t ir = 0; ir < n_r; ++ir)
            {
                const cplxdb* p = freq_ptrs[u * n_r + ir];
                for (std::size_t k = 0; k < matrix_size; ++k)
                {
                    max_re = std::max(max_re, std::abs(p[k].real()));
                    max_im = std::max(max_im, std::abs(p[k].imag()));
                    max_ab = std::max(max_ab, std::abs(p[k]));
                }
            }
            freq_stats[3 * u + 0] = max_re;
            freq_stats[3 * u + 1] = max_im;
            freq_stats[3 * u + 2] = max_ab;
        }
    }
    if (!freq_stats.empty())
        comm_h.allreduce(MPI_IN_PLACE, freq_stats.data(), static_cast<int>(freq_stats.size()),
                         MPI_MAX);

    bool all_slices_real = true;
    bool need_direct_slice_real_check = false;
    for (std::size_t it = 0; it < n_times; ++it)
    {
        double im_bound = 0.0;
        double term_sum = 0.0;
        for (std::size_t u = 0; u < n_unique; ++u)
        {
            const cplxdb c = bosonic_folded[it * n_unique + u];
            im_bound += std::abs(c.real()) * freq_stats[3 * u + 1] +
                        std::abs(c.imag()) * freq_stats[3 * u + 0];
            term_sum += std::abs(c) * freq_stats[3 * u + 2];
        }
        if (im_bound > 1.0e-12)
        {
            if (im_bound <= 1.0e-11 * term_sum)
                need_direct_slice_real_check = true;
            else
            {
                all_slices_real = false;
                break;
            }
        }
    }
    if (all_slices_real && need_direct_slice_real_check)
    {
        std::vector<double> slice_stats(2 * n_times, 0.0);
        if (matrix_size > 0)
        {
            for (std::size_t it = 0; it < n_times; ++it)
            {
                const cplxdb* row_coeffs = bosonic_folded.data() + it * n_unique;
                double s_im = 0.0;
                double s_ab = 0.0;
#pragma omp parallel for schedule(static) reduction(max : s_im, s_ab)
                for (std::size_t ir = 0; ir < n_r; ++ir)
                {
                    for (std::size_t k = 0; k < matrix_size; ++k)
                    {
                        cplxdb acc{0.0, 0.0};
                        for (std::size_t u = 0; u < n_unique; ++u)
                            acc += row_coeffs[u] * freq_ptrs[u * n_r + ir][k];
                        s_im = std::max(s_im, std::abs(acc.imag()));
                        s_ab = std::max(s_ab, std::abs(acc));
                    }
                }
                slice_stats[2 * it] = s_im;
                slice_stats[2 * it + 1] = s_ab;
            }
        }
        if (!slice_stats.empty())
            comm_h.allreduce(MPI_IN_PLACE, slice_stats.data(),
                             static_cast<int>(slice_stats.size()), MPI_MAX);
        for (std::size_t it = 0; it < n_times; ++it)
        {
            if (slice_stats[2 * it] > 1.0e-12 * std::max(1.0, slice_stats[2 * it + 1]))
            {
                all_slices_real = false;
                break;
            }
        }
    }

    // Group time slices with equivalent bosonic_folded rows, weighting row differences by
    // the actual per-frequency sample magnitudes so large samples can never incur output drift.
    std::vector<std::vector<std::size_t>> time_groups;
    if (group_identical_times)
    {
        std::vector<char> assigned(n_times, 0);
        for (std::size_t it = 0; it < n_times; ++it)
        {
            if (assigned[it]) continue;
            assigned[it] = 1;
            std::vector<std::size_t> grp{it};
            double row_max = 0.0;
            for (std::size_t u = 0; u < n_unique; ++u)
                row_max = std::max(row_max, std::abs(bosonic_folded[it * n_unique + u]));
            const double raw_tol = 1.0e-13 * std::max(1.0, row_max);
            for (std::size_t jt = it + 1; jt < n_times; ++jt)
            {
                if (assigned[jt]) continue;
                bool same = true;
                double weighted_diff = 0.0;
                for (std::size_t u = 0; u < n_unique; ++u)
                {
                    const double d = std::abs(bosonic_folded[it * n_unique + u] -
                                              bosonic_folded[jt * n_unique + u]);
                    if (d > raw_tol)
                    {
                        same = false;
                        break;
                    }
                    weighted_diff += d * freq_stats[3 * u + 2];
                }
                if (same && weighted_diff <= 1.0e-13)
                {
                    assigned[jt] = 1;
                    grp.push_back(jt);
                }
            }
            time_groups.push_back(std::move(grp));
        }
    }
    else
    {
        time_groups.reserve(n_times);
        for (std::size_t it = 0; it < n_times; ++it) time_groups.push_back({it});
    }

    constexpr std::size_t kChunk = 1024;
    const std::size_t n_chunks = matrix_size > 0 ? (matrix_size + kChunk - 1) / kChunk : 0;
    const std::size_t total_tasks = n_r * n_chunks;
    std::vector<cplxdb*> out_ptrs(n_r, nullptr);
    for (const auto& grp : time_groups)
    {
        const std::size_t rep_index = grp.front();
        const cplxdb* row_coeffs = bosonic_folded.data() + rep_index * n_unique;
        SpatialMap time_r;
        try
        {
            for (std::size_t ir = 0; ir < n_r; ++ir)
            {
                auto inserted = time_r.emplace(rlist[ir], Matz(rows, columns, major)).first;
                out_ptrs[ir] = matrix_size > 0 ? inserted->second.ptr() : nullptr;
            }
            int nonfinite_found = 0;
            if (matrix_size > 0)
            {
#pragma omp parallel for schedule(static) reduction(| : nonfinite_found)
                for (std::size_t task = 0; task < total_tasks; ++task)
                {
                    const std::size_t ir = task / n_chunks;
                    const std::size_t k0 = (task % n_chunks) * kChunk;
                    const std::size_t len = std::min(kChunk, matrix_size - k0);
                    cplxdb* dst = out_ptrs[ir] + k0;
                    std::fill_n(dst, len, cplxdb{0.0, 0.0});
                    for (std::size_t u = 0; u < n_unique; ++u)
                    {
                        const cplxdb coeff = row_coeffs[u];
                        if (coeff == cplxdb{0.0, 0.0}) continue;
                        const cplxdb* src = freq_ptrs[u * n_r + ir] + k0;
                        for (std::size_t j = 0; j < len; ++j)
                            dst[j] += coeff * src[j];
                    }
                    for (std::size_t j = 0; j < len; ++j)
                        if (!finite(dst[j])) nonfinite_found = 1;
                }
            }
            if (nonfinite_found)
                throw std::overflow_error("thermal Wc time transform produced a nonfinite result");
        }
        catch (...)
        {
            error = std::current_exception();
        }
        collective_rethrow(comm_h, error);
        consume(grp, all_slices_real, std::move(time_r));
    }
}

void thermal_Wc_freq_q_to_tau_R_stream(
    const MpiCommHandler& comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const ThermalWcTimeConsumer& consume)
{
    thermal_Wc_freq_q_to_tau_R_stream(comm_h, Wc_freq_q, pbc, transform, pbc.Rlist, consume);
}

void thermal_Wc_freq_q_to_tau_R_stream(
    const MpiCommHandler& comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const std::vector<Vector3_Order<int>>& rlist, const ThermalWcTimeConsumer& consume)
{
    if (!consume)
    {
        thermal_Wc_freq_q_to_tau_R_stream_impl(comm_h, Wc_freq_q, pbc, transform, rlist,
                                               ThermalWcGroupedTimeConsumer{}, false, false);
        return;
    }
    const auto& times = transform.get_times();
    thermal_Wc_freq_q_to_tau_R_stream_impl(
        comm_h, Wc_freq_q, pbc, transform, rlist,
        [&](const std::vector<std::size_t>& grp, bool, std::map<Vector3_Order<int>, Matz>&& slice)
        {
            const std::size_t idx = grp.front();
            consume(idx, times[idx], std::move(slice));
        },
        false, false);
}

void thermal_Wc_freq_q_to_tau_R_stream_grouped(
    const MpiCommHandler& comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const std::vector<Vector3_Order<int>>& rlist, const ThermalWcGroupedTimeConsumer& consume,
    const bool positive_even_only)
{
    thermal_Wc_freq_q_to_tau_R_stream_impl(comm_h, Wc_freq_q, pbc, transform, rlist, consume,
                                           positive_even_only, true);
}
}  // namespace librpa_int
