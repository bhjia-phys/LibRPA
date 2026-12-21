#include "hartree_scf.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "../../math/lapack_connector.h"
#include "../../mpi/collective_stage.h"
#include "vxc_projection.h"

namespace librpa_int::qsgw
{
namespace
{
double dot(const HartreeGrid& a, const HartreeGrid& b)
{
    double sum = 0.0;
    for (const auto& [k, x] : a)
    {
        const auto& y = b.at(k);
        for (std::size_t n = 0; n < x.size(); ++n)
            sum += std::real(std::conj(x.ptr()[n]) * y.ptr()[n]);
    }
    if (!std::isfinite(sum)) throw std::runtime_error("Nonfinite Hartree inner product");
    return sum;
}
}  // namespace

double hartree_error(const HartreeGrid& trial, const HartreeGrid& output)
{
    if (trial.empty() || trial.size() != output.size())
        throw std::invalid_argument("Inconsistent Hartree grids");
    double peak = 0.0;
    for (const auto& [k, x] : trial)
    {
        const auto& y = output.at(k);
        if (x.nr() != y.nr() || x.nc() != y.nc() || x.major() != y.major())
            throw std::invalid_argument("Inconsistent Hartree matrix layouts");
        for (std::size_t n = 0; n < x.size(); ++n)
        {
            const double d = std::abs(y.ptr()[n] - x.ptr()[n]);
            if (!std::isfinite(d)) throw std::runtime_error("Nonfinite Hartree residual");
            peak = std::max(peak, d);
        }
    }
    return peak;
}

std::vector<double> HartreeMixer::weights() const
{
    const int n = static_cast<int>(samples_.size());
    std::vector<double> fallback(n, 0.0);
    fallback.back() = 1.0;
    if (n == 1) return fallback;
    // Minimise the squared residual subject to sum(c)=1. Scale the ridge
    // with the largest squared residual so it also works near convergence.
    std::vector<double> g(n * n), c(n, 1.0);
    double scale = 1.e-30;
    for (int i = 0; i < n; ++i) scale = std::max(scale, gram_[i][i]);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) g[i + n * j] = gram_[i][j] / scale + (i == j ? 1.e-13 : 0.0);
    std::vector<int> pivots(n);
    int info = 0;
    LapackConnector::gesv_f(n, 1, g.data(), n, pivots.data(), c.data(), n, info);
    const double sum = std::accumulate(c.begin(), c.end(), 0.0);
    if (info || !std::isfinite(sum) || sum <= 0) return fallback;
    for (auto& x : c)
    {
        x /= sum;
        if (!std::isfinite(x) || std::abs(x) > 20.0) return fallback;
    }
    return c;
}

HartreeGrid HartreeMixer::advance(const HartreeGrid& trial, const HartreeGrid& output)
{
    constexpr double beta = 0.20;
    constexpr std::size_t depth = 6;
    hartree_error(trial, output);
    Sample next;
    for (const auto& [k, x] : trial)
    {
        const auto& y = output.at(k);
        auto& r = next.residual[k] = y.copy();
        auto& f = next.damped[k] = x.copy();
        for (std::size_t n = 0; n < x.size(); ++n)
        {
            r.ptr()[n] -= x.ptr()[n];
            f.ptr()[n] += beta * r.ptr()[n];
        }
    }
    const double norm2 = dot(next.residual, next.residual);
    if (!gram_.empty() && norm2 > 1.4 * 1.4 * gram_.back().back())
    {
        samples_.clear();
        gram_.clear();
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
    HartreeGrid result;
    for (const auto& [k, x] : trial)
    {
        Matz f(x.nr(), x.nc(), x.major());
        for (std::size_t i = 0; i < samples_.size(); ++i)
        {
            const auto& y = samples_[i].damped.at(k);
            for (std::size_t n = 0; n < x.size(); ++n) f.ptr()[n] += c[i] * y.ptr()[n];
        }
        result.emplace(k, std::move(f));
    }
    return result;
}

namespace
{
Matz lift_spatial_block(const Matz& spatial, const MeanField& reference)
{
    const int nao = reference.get_n_aos(), ns = reference.get_n_spinor();
    if (spatial.nr() != nao || spatial.nc() != nao)
        throw std::invalid_argument("QSGW Hartree AO dimension mismatch");
    Matz lifted(nao * ns, nao * ns, MAJOR::ROW);
    for (int i = 0; i < nao; ++i)
        for (int j = 0; j < nao; ++j)
            for (int s = 0; s < ns; ++s) lifted(i * ns + s, j * ns + s) = spatial(i, j);
    return lifted;
}
} // namespace

SpinKMatrixMap project_hartree(const HartreeGrid& ao, const MeanField& reference)
{
    SpinKMatrixMap result;
    for (int k = 0; k < reference.get_n_kpoints(); ++k)
    {
        const auto lifted = lift_spatial_block(ao.at(k), reference);
        for (int s = 0; s < reference.get_n_spins(); ++s)
            result[s][k] = project_vxc_nao_to_fixed_basis(lifted, reference, s, k);
    }
    return result;
}

SpinKMatrixMap project_hartree_root(const HartreeGrid& ao, const MeanField& ref,
                                    const MpiCommHandler& comm)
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
            if (rank == 0) result = project_hartree(ao, ref);
        });
        return result;
    }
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
                for (int b = 0; b < na; ++b)
                    for (int c = 0; c < na; ++c) panel[j * wa + b * na + c] = a(b, c);
            }
        });
        layout(wa);
        MPI_Scatterv(panel.data(), counts.data(), offsets.data(), MPI_CXX_DOUBLE_COMPLEX,
                     local_ao.data(), counts[rank], MPI_CXX_DOUBLE_COMPLEX, 0, comm.comm);
        collective_all_stage(comm, "QSGW Hartree projection products", [&] {
            for (int j = 0; j < split(rank + 1) - split(rank); ++j)
            {
                const Matz a(na, na, local_ao.data() + j * wa, MAJOR::ROW);
                const auto lifted = lift_spatial_block(a, ref);
                for (int s = 0; s < ns; ++s)
                {
                    const auto m = project_vxc_nao_to_fixed_basis(lifted, ref, s,
                                                                  first + split(rank) + j);
                    std::copy_n(m.ptr(), m.size(), local_ks.data() + j * ws + s * nb * nb);
                }
            }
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
    SpinKMatrixMap result;
    for (const auto& [s, grid] : initial)
        for (const auto& [k, h] : grid)
        {
            const auto& a = entering.at(s).at(k);
            const auto& b = trial.at(s).at(k);
            auto block = h.copy();
            for (int i = 0; i < block.nr(); ++i)
                for (int j = 0; j < block.nc(); ++j) block(i, j) += b(i, j) - a(i, j);
            result[s][k] = std::move(block);
        }
    if (cut.mode == HamiltonianCutMode::Uncut) return result;
    return apply_hamiltonian_cut(result, reference, frozen, cut);
}
}  // namespace librpa_int::qsgw
