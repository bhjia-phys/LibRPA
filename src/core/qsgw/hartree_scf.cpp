#include "hartree_scf.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "../../math/lapack_connector.h"
#include "../../mpi/collective_stage.h"
#include "vxc_projection.h"

namespace librpa_int::qsgw
{
namespace
{
double dot(const HartreeGrid& a, const HartreeGrid& b)
{
    std::vector<int> keys;
    keys.reserve(a.size());
    for (const auto& [k, x] : a) keys.push_back(k);
    std::vector<double> partials(keys.size(), 0.0);
#pragma omp parallel for schedule(static) if (keys.size() > 1)
    for (std::size_t idx = 0; idx < keys.size(); ++idx)
    {
        const auto& x = a.at(keys[idx]);
        const auto& y = b.at(keys[idx]);
        double local_sum = 0.0;
        const std::size_t count = x.size();
        const auto* xp = x.ptr();
        const auto* yp = y.ptr();
        for (std::size_t n = 0; n < count; ++n)
            local_sum += std::real(std::conj(xp[n]) * yp[n]);
        partials[idx] = local_sum;
    }
    const double sum = std::accumulate(partials.begin(), partials.end(), 0.0);
    if (!std::isfinite(sum)) throw std::runtime_error("Nonfinite Hartree inner product");
    return sum;
}
}  // namespace

double hartree_error(const HartreeGrid& trial, const HartreeGrid& output)
{
    if (trial.empty() || trial.size() != output.size())
        throw std::invalid_argument("Inconsistent Hartree grids");
    std::vector<int> keys;
    keys.reserve(trial.size());
    for (const auto& [k, x] : trial)
    {
        const auto& y = output.at(k);
        if (x.nr() != y.nr() || x.nc() != y.nc() || x.major() != y.major())
            throw std::invalid_argument("Inconsistent Hartree matrix layouts");
        keys.push_back(k);
    }
    std::vector<double> peaks(keys.size(), 0.0);
    std::vector<int> nonfinite(keys.size(), 0);
#pragma omp parallel for schedule(static) if (keys.size() > 1)
    for (std::size_t idx = 0; idx < keys.size(); ++idx)
    {
        const auto& x = trial.at(keys[idx]);
        const auto& y = output.at(keys[idx]);
        double local_peak = 0.0;
        const std::size_t count = x.size();
        const auto* xp = x.ptr();
        const auto* yp = y.ptr();
        for (std::size_t n = 0; n < count; ++n)
        {
            const double d = std::abs(yp[n] - xp[n]);
            if (!std::isfinite(d))
            {
                nonfinite[idx] = 1;
                break;
            }
            if (d > local_peak) local_peak = d;
        }
        peaks[idx] = local_peak;
    }
    double peak = 0.0;
    for (std::size_t idx = 0; idx < keys.size(); ++idx)
    {
        if (nonfinite[idx]) throw std::runtime_error("Nonfinite Hartree residual");
        peak = std::max(peak, peaks[idx]);
    }
    return peak;
}

std::vector<double> HartreeMixer::weights() const
{
    const int n = static_cast<int>(samples_.size());
    std::vector<double> fallback(n, 0.0);
    fallback.back() = 1.0;
    if (n == 1) return fallback;
    // Minimise the squared residual subject to sum(c)=1. If the full history
    // is ill-conditioned, try progressively shorter recent windows before
    // falling back to a single damped step.
    for (int m = n; m >= 2; --m)
    {
        const int shift = n - m;
        std::vector<double> g(m * m), c(m, 1.0);
        double scale = 1.e-30;
        for (int i = 0; i < m; ++i) scale = std::max(scale, gram_[shift + i][shift + i]);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                g[i + m * j] = gram_[shift + i][shift + j] / scale + (i == j ? 1.e-13 : 0.0);
        std::vector<int> pivots(m);
        int info = 0;
        LapackConnector::gesv_f(m, 1, g.data(), m, pivots.data(), c.data(), m, info);
        const double sum = std::accumulate(c.begin(), c.end(), 0.0);
        if (info || !std::isfinite(sum) || sum <= 0) continue;
        bool valid = true;
        for (auto& x : c)
        {
            x /= sum;
            if (!std::isfinite(x) || std::abs(x) > 20.0)
            {
                valid = false;
                break;
            }
        }
        if (valid)
        {
            std::vector<double> full(n, 0.0);
            for (int i = 0; i < m; ++i) full[shift + i] = c[i];
            return full;
        }
    }
    return fallback;
}

HartreeGrid HartreeMixer::advance(const HartreeGrid& trial, const HartreeGrid& output)
{
    constexpr double beta = 0.20;
    constexpr std::size_t depth = 10;
    hartree_error(trial, output);
    std::vector<int> keys;
    keys.reserve(trial.size());
    for (const auto& [k, x] : trial) keys.push_back(k);

    std::vector<Matz> residuals(keys.size()), dampeds(keys.size());
#pragma omp parallel for schedule(static) if (keys.size() > 1)
    for (std::size_t idx = 0; idx < keys.size(); ++idx)
    {
        const auto& x = trial.at(keys[idx]);
        const auto& y = output.at(keys[idx]);
        Matz r(x.nr(), x.nc(), x.major());
        Matz f(x.nr(), x.nc(), x.major());
        const std::size_t count = x.size();
        const auto* xp = x.ptr();
        const auto* yp = y.ptr();
        auto* rp = r.ptr();
        auto* fp = f.ptr();
        for (std::size_t n = 0; n < count; ++n)
        {
            const auto diff = yp[n] - xp[n];
            rp[n] = diff;
            fp[n] = xp[n] + beta * diff;
        }
        residuals[idx] = std::move(r);
        dampeds[idx] = std::move(f);
    }
    Sample next;
    for (std::size_t idx = 0; idx < keys.size(); ++idx)
    {
        next.residual.emplace(keys[idx], std::move(residuals[idx]));
        next.damped.emplace(keys[idx], std::move(dampeds[idx]));
    }
    const double norm2 = dot(next.residual, next.residual);
    if (!gram_.empty())
    {
        const double prev_norm2 = gram_.back().back();
        if (norm2 > 16.0 * prev_norm2)
        {
            samples_.clear();
            gram_.clear();
        }
        else if (norm2 > 2.25 * prev_norm2 && samples_.size() > 2)
        {
            samples_.pop_front();
            gram_.pop_front();
            for (auto& row : gram_) row.pop_front();
        }
    }
    if (samples_.size() == depth)
    {
        samples_.pop_front();
        gram_.pop_front();
        for (auto& row : gram_) row.pop_front();
    }
    std::deque<double> row;
    for (std::size_t i = 0; i < samples_.size(); ++i)
    {
        row.push_back(dot(next.residual, samples_[i].residual));
        gram_[i].push_back(row.back());
    }
    row.push_back(norm2);
    gram_.push_back(std::move(row));
    samples_.push_back(std::move(next));
    const auto c = weights();
    std::vector<Matz> mixed(keys.size());
#pragma omp parallel for schedule(static) if (keys.size() > 1)
    for (std::size_t idx = 0; idx < keys.size(); ++idx)
    {
        const int k = keys[idx];
        const auto& x = trial.at(k);
        Matz f(x.nr(), x.nc(), x.major());
        const std::size_t count = x.size();
        auto* fp = f.ptr();
        for (std::size_t i = 0; i < samples_.size(); ++i)
        {
            if (c[i] == 0.0) continue;
            const auto* yp = samples_[i].damped.at(k).ptr();
            const double ci = c[i];
            for (std::size_t n = 0; n < count; ++n) fp[n] += ci * yp[n];
        }
        mixed[idx] = std::move(f);
    }
    HartreeGrid result;
    for (std::size_t idx = 0; idx < keys.size(); ++idx)
        result.emplace(keys[idx], std::move(mixed[idx]));
    return result;
}

SpinKMatrixMap project_hartree(const HartreeGrid& ao, const MeanField& reference,
                               const bool validate_reference)
{
    if (validate_reference) validate_vxc_reference_meanfield(reference);
    const int nk = reference.get_n_kpoints();
    const int ns = reference.get_n_spins();
    for (int k = 0; k < nk; ++k)
    {
        const auto& a = ao.at(k);
        if (a.nr() != reference.get_n_aos() || a.nc() != reference.get_n_aos())
            throw std::invalid_argument("QSGW Hartree AO dimension mismatch");
    }
    std::vector<Matz> blocks(std::size_t(ns) * nk);
    std::vector<std::exception_ptr> errors(std::size_t(ns) * nk);
#pragma omp parallel for schedule(static) if (ns * nk > 1)
    for (int idx = 0; idx < ns * nk; ++idx)
    {
        const int s = idx / nk;
        const int k = idx % nk;
        try
        {
            blocks[idx] = project_spatial_ao_to_fixed_basis(ao.at(k), reference, s, k, false);
        }
        catch (...)
        {
            errors[idx] = std::current_exception();
        }
    }
    SpinKMatrixMap result;
    for (int idx = 0; idx < ns * nk; ++idx)
    {
        if (errors[idx]) std::rethrow_exception(errors[idx]);
        result[idx / nk].emplace(idx % nk, std::move(blocks[idx]));
    }
    return result;
}

SpinKMatrixMap project_hartree_root(const HartreeGrid& ao, const MeanField& ref,
                                    const MpiCommHandler& comm, const bool validate_reference)
{
    SpinKMatrixMap result;
    const int nk = ref.get_n_kpoints(), ns = ref.get_n_spins(), na = ref.get_n_aos();
    const int nb = ref.get_n_bands(), p = comm.nprocs, rank = comm.myid;
    int dims[] = {nk, ns, na, nb, ref.get_n_spinor()};
    comm.bcast(dims, 5, 0);
    collective_all_stage(comm, "QSGW Hartree projection dimensions", [&] {
        if (!ref.initialized() || dims[0] != nk || dims[1] != ns || dims[2] != na ||
            dims[3] != nb || dims[4] != ref.get_n_spinor() || dims[4] < 1 ||
            na > std::numeric_limits<int>::max() / dims[4])
            throw std::invalid_argument("Inconsistent Hartree projection dimensions");
    });

    // Each MPI payload fits one 32 MiB panel. Reuse the root's scatter
    // storage for the return trip. All spinors of a k point stay together.
    constexpr int cap = (32u << 20) / sizeof(cplxdb);
    if (p == 1 || nk == 1 || na > cap / na || nb > cap / nb / ns)
    {
        collective_all_stage(comm, "QSGW serial Hartree projection", [&] {
            if (rank == 0) result = project_hartree(ao, ref, validate_reference);
        });
        return result;
    }
    if (validate_reference)
        collective_all_stage(comm, "QSGW Hartree projection reference validation",
                             [&] { validate_vxc_reference_meanfield(ref); });
    const int wa = na * na, ws = ns * nb * nb;
    const int batch = std::min(nk, cap / std::max(wa, ws));
    std::vector<int> counts, offsets;
    std::vector<cplxdb> panel, local_ao, local_ks;
    collective_all_stage(comm, "QSGW Hartree projection storage", [&] {
        const int local = 1 + (batch - 1) / p;
        panel.resize(rank == 0 ? batch * std::max(wa, ws) : 1);
        local_ao.resize(local * wa);
        local_ks.resize(local * ws);
        counts.resize(p);
        offsets.resize(p);
    });
    for (int first = 0; first < nk;)
    {
        const int n = std::min(batch, nk - first);
        auto split = [=](int r) { return static_cast<int>(std::size_t(n) * r / p); };
        const auto layout = [&](int width) {
            for (int r = 0; r < p; ++r)
            {
                offsets[r] = split(r) * width;
                counts[r] = (split(r + 1) - split(r)) * width;
            }
        };
        collective_all_stage(comm, "QSGW Hartree projection scatter", [&] {
            if (rank != 0) return;
            for (int j = 0; j < n; ++j)
            {
                const auto& a = ao.at(first + j);
                if (a.nr() != na || a.nc() != na)
                    throw std::invalid_argument("QSGW Hartree AO dimension mismatch");
                if (a.is_row_major())
                    std::copy_n(a.ptr(), wa, panel.data() + j * wa);
                else
                    for (int b = 0; b < na; ++b)
                        for (int c = 0; c < na; ++c) panel[j * wa + b * na + c] = a(b, c);
            }
        });
        layout(wa);
        MPI_Scatterv(panel.data(), counts.data(), offsets.data(), MPI_CXX_DOUBLE_COMPLEX,
                     local_ao.data(), counts[rank], MPI_CXX_DOUBLE_COMPLEX, 0, comm.comm);
        collective_all_stage(comm, "QSGW Hartree projection products", [&] {
            const int count_j = split(rank + 1) - split(rank);
            std::vector<std::exception_ptr> errors(count_j);
#pragma omp parallel for schedule(static) if (count_j > 1)
            for (int j = 0; j < count_j; ++j)
            {
                try
                {
                    const Matz a(na, na, local_ao.data() + j * wa, MAJOR::ROW);
                    for (int s = 0; s < ns; ++s)
                    {
                        const auto m = project_spatial_ao_to_fixed_basis(
                            a, ref, s, first + split(rank) + j, false);
                        std::copy_n(m.ptr(), m.size(), local_ks.data() + j * ws + s * nb * nb);
                    }
                }
                catch (...)
                {
                    errors[j] = std::current_exception();
                }
            }
            for (const auto& err : errors)
                if (err) std::rethrow_exception(err);
        });
        layout(ws);
        MPI_Gatherv(local_ks.data(), counts[rank], MPI_CXX_DOUBLE_COMPLEX, panel.data(),
                    counts.data(), offsets.data(), MPI_CXX_DOUBLE_COMPLEX, 0, comm.comm);
        collective_all_stage(comm, "QSGW Hartree projection gather", [&] {
            if (rank != 0) return;
            for (int j = 0; j < n; ++j)
                for (int s = 0; s < ns; ++s)
                    result[s].try_emplace(first + j, nb, nb, panel.data() + j * ws + s * nb * nb,
                                          MAJOR::ROW);
        });
        first += n;
    }
    return result;
}

SpinKMatrixMap replace_hartree(const SpinKMatrixMap& initial, const SpinKMatrixMap& entering,
                               const SpinKMatrixMap& trial, const SpinKMatrixMap& reference,
                               const MeanField& frozen, const HamiltonianCutOptions& cut)
{
    // The entering field occurs once in the mixed Hamiltonian. Replace it at
    // unit weight, independently of outer mixing. Freeze the entering cut.
    std::vector<std::pair<int, int>> keys;
    for (const auto& [s, grid] : initial)
        for (const auto& [k, h] : grid) keys.emplace_back(s, k);
    std::vector<Matz> blocks(keys.size());
#pragma omp parallel for schedule(static) if (keys.size() > 1)
    for (std::size_t idx = 0; idx < keys.size(); ++idx)
    {
        const auto [s, k] = keys[idx];
        const auto& h = initial.at(s).at(k);
        const auto& a = entering.at(s).at(k);
        const auto& b = trial.at(s).at(k);
        auto block = h.copy();
        const int nr = block.nr(), nc = block.nc();
        if (block.major() == a.major() && block.major() == b.major())
        {
            const std::size_t count = block.size();
            auto* dst = block.ptr();
            const auto* ap = a.ptr();
            const auto* bp = b.ptr();
            for (std::size_t n = 0; n < count; ++n) dst[n] += bp[n] - ap[n];
        }
        else
        {
            for (int i = 0; i < nr; ++i)
                for (int j = 0; j < nc; ++j) block(i, j) += b(i, j) - a(i, j);
        }
        blocks[idx] = std::move(block);
    }
    SpinKMatrixMap result;
    for (std::size_t idx = 0; idx < keys.size(); ++idx)
        result[keys[idx].first][keys[idx].second] = std::move(blocks[idx]);
    if (cut.mode == HamiltonianCutMode::Uncut) return result;
    return apply_hamiltonian_cut(result, reference, frozen, cut);
}
}  // namespace librpa_int::qsgw
