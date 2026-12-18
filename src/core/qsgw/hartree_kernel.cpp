#include "../../mpi/collective_stage.h"
#include "../hartree.h"

#ifdef LIBRPA_USE_LIBGDLA
#include <algorithm>
#include <cmath>
#include <gdla/contractions/periodic_hartree.hpp>
#include <limits>
#include <memory>

#include "../../io/global_io.h"
#include "../gdla_backend.h"
#endif

namespace librpa_int
{
#ifdef LIBRPA_USE_LIBGDLA
namespace
{
namespace periodic = gdla::contractions::periodic_detail;
#if DDLA_HAS_GPU
namespace device = gdla::contractions::detail::GPU_Backend;
#endif

// The unshifted QSGW fit and metric are real. Keep the two components of
// each complex vector as two columns through both real matrix products.
struct Panel
{
    int rows = 0, cols = 0, offset = 0;
    struct Block
    {
        int x, y, p, q, first;
        std::vector<cplxdb> phase;
    };
    std::vector<Block> blocks;
    std::vector<double> a, pairs;
#if DDLA_HAS_GPU
    std::unique_ptr<ddla::vector<double>> resident;
#endif
};

struct Plan
{
    const MpiCommHandler& comm;
    const int n, m, nk;
#if DDLA_HAS_GPU
    std::shared_ptr<device::Context> ctx;
    std::unique_ptr<ddla::vector<double>> input, output;
#endif
    Panel metric;
    std::map<int, Panel> centers;
    std::vector<double> rho, potential;
    std::vector<cplxdb> local;

    Plan(const MpiCommHandler& c, int ao, int aux, int count) : comm(c), n(ao), m(aux), nk(count) {}

    void prepare(Panel& panel)
    {
#if DDLA_HAS_GPU
        if (ctx)
        {
            auto queue = ctx->queue();
            panel.resident = std::make_unique<ddla::vector<double>>(queue);
            panel.resident->resize(panel.a.size());
            device::upload(panel.a.size(), panel.a.data(), panel.resident->data(), queue);
            device::sync(queue);
            std::vector<double>().swap(panel.a);
        }
#endif
    }

    void product(Panel& p, bool transpose, const double* x, double* y)
    {
        const int rows = transpose ? p.cols : p.rows;
        const int inner = transpose ? p.rows : p.cols;
#if DDLA_HAS_GPU
        if (ctx)
        {
            auto queue = ctx->queue();
            input->resize(2ull * inner);
            output->resize(2ull * rows);
            device::upload(2ull * inner, x, input->data(), queue);
            // Row-major A X corresponds to X^T A^T in column-major storage.
            ddla::gemm(queue, 'N', transpose ? 'T' : 'N', 2, rows, inner, 1.0, input->data(), 2,
                       p.resident->data(), p.cols, 0.0, output->data(), 2);
            device::download(2ull * rows, output->data(), y, queue);
            device::sync(queue);
            return;
        }
#endif
        periodic::gemm(transpose, false, rows, 2, inner, p.a.data(), x, y);
    }

    std::map<int, Matz> compute(const std::vector<Matz>& density)
    {
        collective_all_stage(
            comm, "QSGW packed Hartree charge",
            [&]
            {
                if (density.size() != static_cast<std::size_t>(nk))
                    throw std::invalid_argument("Wrong Hartree mesh size");
                for (const auto& d : density)
                    check_hartree_matrix(d, n, "Hartree weighted density");
                std::fill(rho.begin(), rho.end(), 0.0);
                for (auto& [atom, panel] : centers)
                {
                    std::fill(panel.pairs.begin(), panel.pairs.end(), 0.0);
                    for (const auto& block : panel.blocks)
                        for (int k = 0; k < nk; ++k)
                        {
                            const auto z = block.phase[k];
                            const auto& d = density[k];
                            for (int i = 0; i < block.p; ++i)
                                for (int j = 0; j < block.q; ++j)
                                {
                                    const int x = block.x + i, y = block.y + j;
                                    const auto pair = z * d(y, x) + std::conj(z) * d(x, y);
                                    const auto t = 2ull * (block.first + i * block.q + j);
                                    panel.pairs[t] += pair.real();
                                    panel.pairs[t + 1] += pair.imag();
                                }
                        }
                    product(panel, false, panel.pairs.data(), rho.data() + 2ull * panel.offset);
                }
            });
        comm.allreduce(MPI_IN_PLACE, rho.data(), 2 * m, MPI_SUM);
        collective_all_stage(
            comm, "QSGW packed Hartree field",
            [&]
            {
                product(metric, false, rho.data(), potential.data());
                std::fill(local.begin(), local.end(), cplxdb{});
                for (auto& [atom, panel] : centers)
                {
                    product(panel, true, potential.data() + 2ull * panel.offset,
                            panel.pairs.data());
                    for (const auto& block : panel.blocks)
                        for (int k = 0; k < nk; ++k)
                        {
                            const auto z = block.phase[k];
                            auto* h = local.data() + std::size_t(k) * n * n;
                            for (int i = 0; i < block.p; ++i)
                                for (int j = 0; j < block.q; ++j)
                                {
                                    const auto x = std::size_t(block.x + i),
                                               y = std::size_t(block.y + j);
                                    const auto t = 2ull * (block.first + i * block.q + j);
                                    const cplxdb v(panel.pairs[t], panel.pairs[t + 1]);
                                    h[x + n * y] += z * v;
                                    h[y + n * x] += std::conj(z) * v;
                                }
                        }
                }
            });
        // Only the root projects the AO operator and owns the DIIS history.
        constexpr std::size_t chunk = 1u << 23;
        for (std::size_t i = 0; i < local.size(); i += chunk)
            comm.reduce(MPI_IN_PLACE, local.data() + i,
                        static_cast<int>(std::min(chunk, local.size() - i)), 0, MPI_SUM);
        std::map<int, Matz> result;
        collective_all_stage(comm, "QSGW packed Hartree validation",
                             [&]
                             {
                                 if (!comm.is_root()) return;
                                 for (int k = 0; k < nk; ++k)
                                 {
                                     Matz h(n, n, MAJOR::COL);
                                     std::copy_n(local.data() + k * h.size(), h.size(), h.ptr());
                                     check_hartree_matrix(h, n, "Hartree AO operator");
                                     result.emplace(k, std::move(h));
                                 }
                             });
        return result;
    }
};
}  // namespace
#endif

HartreeKernel prepare_qsgw_hartree(const AtomicBasis& ao, const AtomicBasis& aux,
                                   const Cs_LRI& replicated, const Matz& metric,
                                   const PeriodicBoundaryData& pbc, const MpiCommHandler& comm,
                                   bool gpu)
{
#ifdef LIBRPA_USE_LIBGDLA
    const int n = ao.nb_total, m = aux.nb_total, nk = pbc.kfrac_list.size();
    // Bound additional coefficient memory per rank. Large cases use the
    // original streamed contraction. All ranks make the same decision.
    constexpr std::size_t limit = (1ull << 30) / sizeof(double);
    if (n <= 0 || m <= 0 || nk <= 0 || std::size_t(m) * m > limit ||
        std::size_t(n) * n > std::numeric_limits<std::size_t>::max() / nk)
        return {};
    std::shared_ptr<Plan> plan;
    bool fits = true;
    collective_all_stage(
        comm, "QSGW Hartree distribution",
        [&]
        {
            plan = std::make_shared<Plan>(comm, n, m, nk);
            std::vector<std::size_t> load(comm.nprocs, std::size_t(m) * m);
            for (const auto& [i, row] : replicated.data_libri)
                for (const auto& [jr, t] : row)
                {
                    const auto owner = std::min_element(load.begin(), load.end());
                    if (t.data->size() > limit - *owner)
                    {
                        fits = false;
                        return;
                    }
                    *owner += t.data->size();
                    if (owner - load.begin() != comm.myid) continue;
                    auto& panel = plan->centers[i];
                    const int j = jr.first, p = ao.get_atom_nb(i), q = ao.get_atom_nb(j);
                    panel.rows = aux.get_atom_nb(i);
                    panel.offset = aux.get_global_index(i, 0);
                    Panel::Block block{static_cast<int>(ao.get_global_index(i, 0)),
                                       static_cast<int>(ao.get_global_index(j, 0)),
                                       p,
                                       q,
                                       panel.cols,
                                       {}};
                    panel.cols += p * q;
                    for (const auto& k : pbc.kfrac_list)
                    {
                        const auto& r = jr.second;
                        const auto& period = pbc.period_array;
                        const double dot = std::round(k.x * period[0]) * r[0] / period[0] +
                                           std::round(k.y * period[1]) * r[1] / period[1] +
                                           std::round(k.z * period[2]) * r[2] / period[2];
                        block.phase.push_back(std::polar(1.0, 2.0 * std::acos(-1.0) * dot));
                    }
                    panel.blocks.push_back(std::move(block));
                }
        });
    if (!fits) return {};
#if DDLA_HAS_GPU
    if (gpu) plan->ctx = periodic::make_gpu_context(comm.comm, true);
#else
    if (gpu) throw std::runtime_error("QSGW Hartree needs GPU-enabled DDLA");
#endif
    collective_all_stage(
        comm, "QSGW Hartree resident coefficients",
        [&]
        {
#if DDLA_HAS_GPU
            if (gpu)
            {
                plan->input = std::make_unique<ddla::vector<double>>(plan->ctx->queue());
                plan->output = std::make_unique<ddla::vector<double>>(plan->ctx->queue());
            }
#endif
            plan->rho.resize(2ull * m);
            plan->potential.resize(2ull * m);
            plan->local.resize(std::size_t(nk) * n * n);
            plan->metric.rows = plan->metric.cols = m;
            plan->metric.a.resize(std::size_t(m) * m);
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < m; ++j)
                    plan->metric.a[std::size_t(i) * m + j] = metric(i, j).real();
            plan->prepare(plan->metric);
            std::vector<std::size_t> load(comm.nprocs);
            for (const auto& [i, row] : replicated.data_libri)
            {
                int col = 0;
                for (const auto& [jr, t] : row)
                {
                    const auto owner = std::min_element(load.begin(), load.end());
                    *owner += t.data->size();
                    if (owner - load.begin() != comm.myid) continue;
                    auto& panel = plan->centers.at(i);
                    if (!col)
                    {
                        panel.a.resize(std::size_t(panel.rows) * panel.cols);
                        panel.pairs.resize(2ull * panel.cols);
                    }
                    const int width = t.shape[1] * t.shape[2];
                    for (int mu = 0; mu < panel.rows; ++mu)
                        std::copy_n(t.ptr() + std::size_t(mu) * width, width,
                                    panel.a.data() + std::size_t(mu) * panel.cols + col);
                    col += width;
                }
                if (col) plan->prepare(plan->centers.at(i));
            }
        });
    printf_comm_root(comm, "QSGW packed Hartree backend=%s ranks=%d root_panels=%zu\n",
                     gdla_contraction_device(gpu), comm.nprocs, plan->centers.size());
    return [plan](const std::vector<Matz>& d) { return plan->compute(d); };
#else
    return {};
#endif
}
}  // namespace librpa_int
