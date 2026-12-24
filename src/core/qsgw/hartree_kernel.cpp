#include "../../mpi/collective_stage.h"
#include "../hartree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../../io/global_io.h"
#include "../../math/lapack_connector.h"
#ifdef LIBRPA_USE_LIBGDLA
#include <gdla/contractions/periodic_hartree.hpp>
#include "../gdla_backend.h"
#endif

namespace librpa_int
{
namespace
{
#ifdef LIBRPA_USE_LIBGDLA
namespace periodic = gdla::contractions::periodic_detail;
#if DDLA_HAS_GPU
namespace device = gdla::contractions::detail::GPU_Backend;
#endif
#endif

// The unshifted QSGW fit, metric, and Hermitian density combinations are real.
// Transform D(k) -> D(R_mod) and V(R_mod) -> V(k) in real space so both packed
// contractions operate on a single real column instead of looping over k.
struct Panel
{
    int rows = 0, cols = 0, offset = 0;
    struct Block
    {
        int x, y, p, q, first, r_idx;
    };
    std::vector<Block> blocks;
    std::vector<double> a, pairs;
#if defined(LIBRPA_USE_LIBGDLA) && DDLA_HAS_GPU
    std::unique_ptr<ddla::vector<double>> resident;
#endif
};

struct Plan
{
    const MpiCommHandler& comm;
    const int n, m, nk, nr;
    const std::size_t n2;
#if defined(LIBRPA_USE_LIBGDLA) && DDLA_HAS_GPU
    std::shared_ptr<device::Context> ctx;
    std::unique_ptr<ddla::vector<double>> input, output;
#endif
    Panel metric;
    std::vector<Panel> panels;
    // Scatter tasks grouped by reduced BvK cell index r_idx -> (panel_idx, block_idx).
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> scatter_by_r;
    // Precomputed real phase tables:
    //   phi_inv: row-major (nr x 2*nk), col k = cos(theta), col nk+k = sin(theta)
    //   phi_cos / phi_sin: row-major (nk x nr), entry (k, r) = cos/sin(theta)
    std::vector<double> phi_inv, phi_cos, phi_sin;
    std::vector<double> rho, potential;
    std::vector<double> d_k_ri, d_real, v_ao_r;
    // Root-only scratch for R -> k transform.
    std::vector<double> re_a, im_a;

    Plan(const MpiCommHandler& c, int ao, int aux, int count, int r_count)
        : comm(c), n(ao), m(aux), nk(count), nr(r_count), n2(std::size_t(ao) * ao)
    {
    }

    void prepare(Panel& panel)
    {
#if defined(LIBRPA_USE_LIBGDLA) && DDLA_HAS_GPU
        if (ctx)
        {
            auto queue = ctx->queue();
            panel.resident = std::make_unique<ddla::vector<double>>(queue);
            panel.resident->resize(panel.a.size());
            device::upload(panel.a.size(), panel.a.data(), panel.resident->data(), queue);
            device::sync(queue);
            std::vector<double>().swap(panel.a);
        }
#else
        (void)panel;
#endif
    }

    void product(Panel& p, bool transpose, const double* x, double* y)
    {
        const int rows = transpose ? p.cols : p.rows;
        const int inner = transpose ? p.rows : p.cols;
        if (rows == 0 || inner == 0) return;
#if defined(LIBRPA_USE_LIBGDLA) && DDLA_HAS_GPU
        if (ctx)
        {
            auto queue = ctx->queue();
            input->resize(std::size_t(inner));
            output->resize(std::size_t(rows));
            device::upload(std::size_t(inner), x, input->data(), queue);
            // Row-major A x corresponds to x^T A^T in column-major storage.
            ddla::gemm(queue, 'N', transpose ? 'T' : 'N', 1, rows, inner, 1.0, input->data(), 1,
                       p.resident->data(), p.cols, 0.0, output->data(), 1);
            device::download(std::size_t(rows), output->data(), y, queue);
            device::sync(queue);
            return;
        }
#endif
        // Row-major A(p.rows, p.cols) is column-major A_col(p.cols, p.rows) with ld = p.cols.
        // !transpose: y = A_row * x = A_col^T * x.
        //  transpose: y = A_row^T * x = A_col * x.
        LapackConnector::gemm_f(transpose ? 'N' : 'T', 'N', rows, 1, inner, 1.0, p.a.data(),
                                p.cols, x, inner, 0.0, y, rows);
    }

    // Tile matrix products along n2 so BLAS int dimensions never overflow.
    static void gemm_row_major_tiled(int m_rows, std::size_t n_cols, int k_inner,
                                     const double* a_row, const double* b_row, double* c_row)
    {
        if (m_rows == 0 || n_cols == 0 || k_inner == 0) return;
        // Row-major C(m, n) = A(m, k) * B(k, n) is col-major C^T(n, m) = B^T(n, k) * A^T(k, m).
        constexpr std::size_t max_tile = 1u << 26;
        if (n_cols <= max_tile)
        {
            const int n_int = static_cast<int>(n_cols);
            LapackConnector::gemm_f('N', 'N', n_int, m_rows, k_inner, 1.0, b_row, n_int, a_row,
                                    k_inner, 0.0, c_row, n_int);
            return;
        }
        const int ldb = static_cast<int>(n_cols);  // unreachable unless n_cols > 67M
        (void)ldb;
        for (std::size_t col = 0; col < n_cols; col += max_tile)
        {
            const int width = static_cast<int>(std::min(max_tile, n_cols - col));
            std::vector<double> b_tile(std::size_t(k_inner) * width);
            std::vector<double> c_tile(std::size_t(m_rows) * width);
            for (int kk = 0; kk < k_inner; ++kk)
                std::copy_n(b_row + std::size_t(kk) * n_cols + col, width,
                            b_tile.data() + std::size_t(kk) * width);
            LapackConnector::gemm_f('N', 'N', width, m_rows, k_inner, 1.0, b_tile.data(), width,
                                    a_row, k_inner, 0.0, c_tile.data(), width);
            for (int mm = 0; mm < m_rows; ++mm)
                std::copy_n(c_tile.data() + std::size_t(mm) * width, width,
                            c_row + std::size_t(mm) * n_cols + col);
        }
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
                if (nr == 0) return;

                // Pack Hermitian density combinations for all k:
                //   Re(z*d(y,x) + conj(z)*d(x,y)) = cos(theta)*(Re d(x,y) + Re d(y,x))
                //                                 + sin(theta)*(Im d(x,y) - Im d(y,x)).
#pragma omp parallel for schedule(static) if (nk > 1)
                for (int k = 0; k < nk; ++k)
                {
                    const auto& d = density[k];
                    double* re_row = d_k_ri.data() + std::size_t(k) * n2;
                    double* im_row = d_k_ri.data() + std::size_t(nk + k) * n2;
                    for (int y = 0; y < n; ++y)
                        for (int x = 0; x < n; ++x)
                        {
                            const auto dxy = d(x, y);
                            const auto dyx = d(y, x);
                            const std::size_t idx = std::size_t(x) + std::size_t(n) * y;
                            re_row[idx] = dxy.real() + dyx.real();
                            im_row[idx] = dxy.imag() - dyx.imag();
                        }
                }
                gemm_row_major_tiled(nr, n2, 2 * nk, phi_inv.data(), d_k_ri.data(), d_real.data());

                for (auto& panel : panels)
                {
                    const auto n_blocks = panel.blocks.size();
#pragma omp parallel for schedule(static) if (n_blocks > 4)
                    for (std::size_t bi = 0; bi < n_blocks; ++bi)
                    {
                        const auto& block = panel.blocks[bi];
                        const double* d_r = d_real.data() + std::size_t(block.r_idx) * n2;
                        double* dst = panel.pairs.data() + block.first;
                        for (int i = 0; i < block.p; ++i)
                        {
                            const std::size_t x = std::size_t(block.x + i);
                            for (int j = 0; j < block.q; ++j)
                                dst[i * block.q + j] =
                                    d_r[x + std::size_t(n) * (block.y + j)];
                        }
                    }
                    product(panel, false, panel.pairs.data(), rho.data() + panel.offset);
                }
            });
        comm.allreduce(MPI_IN_PLACE, rho.data(), m, MPI_SUM);
        collective_all_stage(
            comm, "QSGW packed Hartree field",
            [&]
            {
                product(metric, false, rho.data(), potential.data());
                std::fill(v_ao_r.begin(), v_ao_r.end(), 0.0);
                for (auto& panel : panels)
                    product(panel, true, potential.data() + panel.offset, panel.pairs.data());
#pragma omp parallel for schedule(dynamic) if (nr > 1)
                for (int r = 0; r < nr; ++r)
                {
                    double* v_r = v_ao_r.data() + std::size_t(r) * n2;
                    for (const auto& [pi, bi] : scatter_by_r[r])
                    {
                        const auto& panel = panels[pi];
                        const auto& block = panel.blocks[bi];
                        const double* src = panel.pairs.data() + block.first;
                        for (int i = 0; i < block.p; ++i)
                        {
                            const std::size_t x = std::size_t(block.x + i);
                            for (int j = 0; j < block.q; ++j)
                                v_r[x + std::size_t(n) * (block.y + j)] += src[i * block.q + j];
                        }
                    }
                }
            });
        // Reduce real-space AO operator to root (half the volume of complex k-space).
        constexpr std::size_t chunk = 1u << 23;
        for (std::size_t i = 0; i < v_ao_r.size(); i += chunk)
            comm.reduce(MPI_IN_PLACE, v_ao_r.data() + i,
                        static_cast<int>(std::min(chunk, v_ao_r.size() - i)), 0, MPI_SUM);
        std::map<int, Matz> result;
        collective_all_stage(
            comm, "QSGW packed Hartree validation",
            [&]
            {
                if (!comm.is_root()) return;
                if (nr > 0)
                {
                    gemm_row_major_tiled(nk, n2, nr, phi_cos.data(), v_ao_r.data(), re_a.data());
                    gemm_row_major_tiled(nk, n2, nr, phi_sin.data(), v_ao_r.data(), im_a.data());
                }
                else
                {
                    std::fill(re_a.begin(), re_a.end(), 0.0);
                    std::fill(im_a.begin(), im_a.end(), 0.0);
                }
                std::vector<Matz> matrices(nk);
#pragma omp parallel for schedule(static) if (nk > 1)
                for (int k = 0; k < nk; ++k)
                {
                    Matz h(n, n, MAJOR::COL);
                    const double* re_k = re_a.data() + std::size_t(k) * n2;
                    const double* im_k = im_a.data() + std::size_t(k) * n2;
                    for (int y = 0; y < n; ++y)
                        for (int x = 0; x < n; ++x)
                        {
                            const std::size_t xy = std::size_t(x) + std::size_t(n) * y;
                            const std::size_t yx = std::size_t(y) + std::size_t(n) * x;
                            h(x, y) = cplxdb(re_k[xy] + re_k[yx], im_k[xy] - im_k[yx]);
                        }
                    matrices[k] = std::move(h);
                }
                for (int k = 0; k < nk; ++k)
                {
                    check_hartree_matrix(matrices[k], n, "Hartree AO operator");
                    result.emplace(k, std::move(matrices[k]));
                }
            });
        return result;
    }
};
}  // namespace

HartreeKernel prepare_qsgw_hartree(const AtomicBasis& ao, const AtomicBasis& aux,
                                   const Cs_LRI& replicated, const Matz& metric,
                                   const PeriodicBoundaryData& pbc, const MpiCommHandler& comm,
                                   bool gpu)
{
    const int n = ao.nb_total, m = aux.nb_total, nk = static_cast<int>(pbc.kfrac_list.size());
    // Bound additional coefficient memory per rank. Large cases use the
    // original streamed contraction. All ranks make the same decision.
    constexpr std::size_t limit = (1ull << 30) / sizeof(double);
    if (n <= 0 || m <= 0 || nk <= 0 || std::size_t(m) * m > limit ||
        std::size_t(n) * n > std::numeric_limits<std::size_t>::max() / (2ull * nk))
        return {};
    std::shared_ptr<Plan> plan;
    bool fits = true;
    std::map<int, std::size_t> atom_to_panel;
    collective_all_stage(
        comm, "QSGW Hartree distribution",
        [&]
        {
            const auto& period = pbc.period_array;
            const auto mod_cell = [&](const std::array<int, 3>& r) -> std::array<int, 3>
            {
                std::array<int, 3> rm{};
                for (int d = 0; d < 3; ++d)
                {
                    const int p = period[d];
                    rm[d] = ((r[d] % p) + p) % p;
                }
                return rm;
            };
            std::map<std::array<int, 3>, int> r_index;
            std::vector<std::array<int, 3>> unique_r;
            for (const auto& [i, row] : replicated.data_libri)
                for (const auto& [jr, t] : row)
                {
                    const auto rm = mod_cell(jr.second);
                    if (r_index.try_emplace(rm, static_cast<int>(unique_r.size())).second)
                        unique_r.push_back(rm);
                }
            const int nr = static_cast<int>(unique_r.size());
            plan = std::make_shared<Plan>(comm, n, m, nk, nr);

            const double two_pi = 2.0 * std::acos(-1.0);
            plan->phi_inv.resize(std::size_t(nr) * 2 * nk);
            plan->phi_cos.resize(std::size_t(nk) * nr);
            plan->phi_sin.resize(std::size_t(nk) * nr);
            for (int k = 0; k < nk; ++k)
            {
                const auto& kf = pbc.kfrac_list[k];
                const double kx = std::round(kf.x * period[0]) / period[0];
                const double ky = std::round(kf.y * period[1]) / period[1];
                const double kz = std::round(kf.z * period[2]) / period[2];
                for (int r = 0; r < nr; ++r)
                {
                    const auto& rm = unique_r[r];
                    const double angle = two_pi * (kx * rm[0] + ky * rm[1] + kz * rm[2]);
                    const double c = std::cos(angle);
                    const double s = std::sin(angle);
                    plan->phi_inv[std::size_t(r) * (2 * nk) + k] = c;
                    plan->phi_inv[std::size_t(r) * (2 * nk) + nk + k] = s;
                    plan->phi_cos[std::size_t(k) * nr + r] = c;
                    plan->phi_sin[std::size_t(k) * nr + r] = s;
                }
            }

            plan->scatter_by_r.resize(nr);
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
                    auto [it_p, inserted] = atom_to_panel.emplace(i, plan->panels.size());
                    if (inserted) plan->panels.emplace_back();
                    const std::size_t panel_idx = it_p->second;
                    auto& panel = plan->panels[panel_idx];
                    const int j = jr.first, p = ao.get_atom_nb(i), q = ao.get_atom_nb(j);
                    panel.rows = aux.get_atom_nb(i);
                    panel.offset = aux.get_global_index(i, 0);
                    const int r_idx = r_index.at(mod_cell(jr.second));
                    Panel::Block block{static_cast<int>(ao.get_global_index(i, 0)),
                                       static_cast<int>(ao.get_global_index(j, 0)),
                                       p,
                                       q,
                                       panel.cols,
                                       r_idx};
                    panel.cols += p * q;
                    const std::size_t block_idx = panel.blocks.size();
                    panel.blocks.push_back(block);
                    plan->scatter_by_r[r_idx].emplace_back(panel_idx, block_idx);
                }
        });
    if (!fits) return {};
#if defined(LIBRPA_USE_LIBGDLA) && DDLA_HAS_GPU
    if (gpu) plan->ctx = periodic::make_gpu_context(comm.comm, true);
#else
    if (gpu) throw std::runtime_error("QSGW Hartree needs GPU-enabled DDLA");
#endif
    collective_all_stage(
        comm, "QSGW Hartree resident coefficients",
        [&]
        {
#if defined(LIBRPA_USE_LIBGDLA) && DDLA_HAS_GPU
            if (gpu)
            {
                plan->input = std::make_unique<ddla::vector<double>>(plan->ctx->queue());
                plan->output = std::make_unique<ddla::vector<double>>(plan->ctx->queue());
            }
#endif
            plan->rho.resize(std::size_t(m));
            plan->potential.resize(std::size_t(m));
            plan->d_k_ri.resize(std::size_t(2 * nk) * plan->n2);
            plan->d_real.resize(std::size_t(plan->nr) * plan->n2);
            plan->v_ao_r.resize(std::size_t(plan->nr) * plan->n2);
            if (comm.is_root())
            {
                plan->re_a.resize(std::size_t(nk) * plan->n2);
                plan->im_a.resize(std::size_t(nk) * plan->n2);
            }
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
                    auto& panel = plan->panels[atom_to_panel.at(i)];
                    if (!col)
                    {
                        panel.a.resize(std::size_t(panel.rows) * panel.cols);
                        panel.pairs.resize(std::size_t(panel.cols));
                    }
                    const int width = t.shape[1] * t.shape[2];
                    for (int mu = 0; mu < panel.rows; ++mu)
                        std::copy_n(t.ptr() + std::size_t(mu) * width, width,
                                    panel.a.data() + std::size_t(mu) * panel.cols + col);
                    col += width;
                }
                if (col) plan->prepare(plan->panels[atom_to_panel.at(i)]);
            }
        });
    const char* backend_name =
#ifdef LIBRPA_USE_LIBGDLA
        gdla_contraction_device(gpu);
#else
        gpu ? "GPU" : "CPU";
#endif
    printf_comm_root(comm, "QSGW packed Hartree backend=%s ranks=%d root_panels=%zu\n",
                     backend_name, comm.nprocs, plan->panels.size());
    return [plan](const std::vector<Matz>& d) { return plan->compute(d); };
}
}  // namespace librpa_int
