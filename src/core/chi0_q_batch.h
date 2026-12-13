#pragma once

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <map>
#include <vector>

#include "../io/global_io.h"
#include "../math/lapack_connector.h"
#include "../math/matrix3.h"
#include "../math/real_fft_grid.h"
#include "../mpi/base_blacs.h"
#include "../utils/constants.h"
#include "atomic_basis.h"
#include "ri.h"

namespace librpa_int::chi0_q_batch
{
using Z = std::complex<double>;
using Q = Vector3_Order<double>;
using RealBlocks = std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>>;
using QBlocks = std::map<Q, atom_mapping<ComplexMatrix>::pair_t_old>;

struct Block
{
    int i, j, owner;
    int large_offset, small_offset;
    std::vector<Vector3_Order<int>> cells;
    std::vector<double *> values;
    bool fft = false;
};

// Each source owns complete (I,J) blocks. Within each MPI message q is
// the slow index, followed by that source's blocks in dispatch order.
struct Layout
{
    std::vector<int> size, base;
    int total = 0;

    explicit Layout(int p) : size(p), base(p) {}
    int add(int rank, int count)
    {
        const int offset = size[rank];
        size[rank] += count;
        total += count;
        return offset;
    }
};

struct Exchange
{
    std::vector<int> send, start, recv, offset;

    Exchange(const Layout &blocks, int rank, const std::vector<int> &first)
        : send(blocks.size.size()), start(send.size()), recv(send.size()), offset(send.size())
    {
        const int local = first[rank + 1] - first[rank];
        for (std::size_t r = 0; r < send.size(); ++r)
        {
            send[r] = (first[r + 1] - first[r]) * blocks.size[rank];
            start[r] = first[r] * blocks.size[rank];
            recv[r] = local * blocks.size[r];
            offset[r] = local * blocks.base[r];
        }
    }
};

constexpr int tile = 384;

// A panel consists of consecutive matrix elements, not a subset of R.
// The two real rows for a q give Re/Im of the positive, unnormalized FT.
inline void fourier(const Block &b, int elements, const Matrix3 &lat, double spin, const Q *q,
                    int count, int stride, int threads, double *phase, double *scratch, Z *out)
{
    const int nr = static_cast<int>(b.cells.size());
    if (!nr)
    {
        for (int k = 0; k < count; ++k) std::fill_n(out + k * stride, elements, Z{});
        return;
    }
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int k = 0; k < count; ++k)
        for (int r = 0; r < nr; ++r)
        {
            const double a = q[k] * (b.cells[r] * lat) * TWO_PI;
            phase[(2 * k) * nr + r] = spin * std::cos(a);
            phase[(2 * k + 1) * nr + r] = spin * std::sin(a);
        }

#pragma omp parallel for num_threads(threads) schedule(static)
    for (int e = 0; e < elements; e += tile)
    {
        const int width = std::min(tile, elements - e);
        double *panel = scratch + std::size_t(omp_get_thread_num()) * (nr + 2 * count) * tile;
        double *ft = panel + nr * tile;
        for (int r = 0; r < nr; ++r) std::copy_n(b.values[r] + e, width, panel + r * width);
        LapackConnector::gemm('N', 'N', 2 * count, width, nr, 1., phase, nr, panel, width, 0., ft,
                              width);
        for (int k = 0; k < count; ++k)
        {
            const double *real = ft + 2 * k * width;
            Z *dst = out + k * stride + e;
            for (int x = 0; x < width; ++x) dst[x] = Z(real[x], real[width + x]);
        }
    }
}

// Reconstruct only the missing atom blocks. The diagonal atom blocks
// contain both triangles, just as in collect_block_from_ALL_IJ_Tensor.
inline void project(const std::vector<Block> &blocks, const AtomicBasis &large,
                    const AtomicBasis &small, const Layout &l, const Layout &s, const Z *u,
                    const Z *in, Z *out, int k, int local, Z *work)
{
    const int n = large.nb_total, m = small.nb_total;
    Z *chi = work, *tmp = chi + n * n, *result = tmp + m * n;
    for (const auto &b : blocks)
    {
        const int i0 = large.get_global_index(b.i, 0), j0 = large.get_global_index(b.j, 0);
        const int ni = large[b.i], nj = large[b.j];
        const Z *src = in + local * l.base[b.owner] + k * l.size[b.owner] + b.large_offset;
        for (int i = 0; i < ni; ++i) std::copy_n(src + i * nj, nj, chi + (i0 + i) * n + j0);
        if (b.i != b.j)
            for (int j = 0; j < nj; ++j)
                for (int i = 0; i < ni; ++i)
                    chi[(j0 + j) * n + i0 + i] = std::conj(src[i * nj + j]);
    }
    LapackConnector::gemm('N', 'N', m, n, n, Z(1), u, n, chi, n, Z(0), tmp, n);
    LapackConnector::gemm('N', 'C', m, m, n, Z(1), tmp, n, u, n, Z(0), result, m);
    for (const auto &b : blocks)
    {
        const int i0 = small.get_global_index(b.i, 0), j0 = small.get_global_index(b.j, 0);
        const int ni = small[b.i], nj = small[b.j];
        Z *dst = out + local * s.base[b.owner] + k * s.size[b.owner] + b.small_offset;
        for (int i = 0; i < ni; ++i) std::copy_n(result + (i0 + i) * m + j0, nj, dst + i * nj);
    }
}

// Collective on the shrink BLACS communicator. A false return leaves the
// output untouched so the distributed ScaLAPACK path can be used instead.
inline bool transform(RealBlocks &input, const std::vector<Q> &qs,
                      const std::vector<atpair_t> &pairs, const Matrix3 &lat, int spins,
                      const std::map<Q, ComplexMatrix> &u, const AtomicBasis &large,
                      const AtomicBasis &small, const BlacsCtxtHandler &grid, std::size_t limit,
                      QBlocks &output, std::array<int, 3> period = {})
{
    const auto &comm = grid.comm_h();
    const int rank = comm.myid, p = comm.nprocs;
    const auto n = large.nb_total, m = small.nb_total;
    // Cap every MPI count and displacement as well as the dense work arrays.
    constexpr std::size_t max_bytes = std::size_t(1) << 30;
    if (qs.size() < 2 || qs.size() > 65536 || !m || m > n || n > 8192 ||
        large.n_atoms != small.n_atoms || large.n_atoms > 256 || p > 65536)
        return false;
    const auto budget = limit ? std::min(limit, max_bytes) : max_bytes;
    const int nq = static_cast<int>(qs.size());
    Layout l(p), s(p);
    std::vector<Block> blocks;
    std::vector<atpair_t> expected;
    std::size_t nr = 0;
    bool valid = true;
    for (int r = 0; r < p; ++r)
    {
        l.base[r] = l.total;
        s.base[r] = s.total;
        const auto [row, col] = grid.get_pcoord(r);
        for (const auto &[i, j] :
             dispatch_upper_triangular_tasks(large.n_atoms, r, grid.nprows, grid.npcols, row, col))
        {
            Block b{i, j, r, l.add(r, large[i] * large[j]), s.add(r, small[i] * small[j]), {}, {}};
            valid = valid && large[i] && large[j] && small[i] && small[j];
            if (r == rank)
            {
                expected.emplace_back(i, j);
                auto it = input.find(i);
                if (it != input.end())
                    for (auto &[key, t] : it->second)
                        if (key.first == j)
                        {
                            if (!t.data.unique() || t.data->size() != large[i] * large[j])
                            {
                                valid = false;
                                continue;
                            }
                            b.cells.emplace_back(key.second);
                            b.values.push_back(t.ptr());
                        }
                nr = std::max(nr, b.cells.size());
            }
            blocks.push_back(std::move(b));
        }
    }
    valid = valid && pairs == expected && nr <= 65536;
    std::vector<const Z *> matrices;
    for (const auto &q : qs)
    {
        const auto it = u.find(q);
        if (it == u.end() || it->second.nr != int(m) || it->second.nc != int(n))
            valid = false;
        else
            matrices.push_back(it->second.c);
    }
    const RealFFTGrid fft(period, lat, qs);
    const std::size_t work_size = n * n + m * n + m * m;
    int workers = valid ? std::min(omp_get_max_threads(), (nq + p - 1) / p) : 0;
    while (workers > 0)
    {
        const std::size_t count = std::min(nq, p * workers);
        const auto elements =
            count * (l.size[rank] + s.size[rank]) + workers * (work_size + l.total + s.total);
        const auto doubles = 2 * count * nr + workers * tile * (nr + 2 * count);
        if (elements * sizeof(Z) + doubles * sizeof(double) + fft.scratch_bytes() <= budget) break;
        --workers;
    }
    // Even empty atom-pair ranks can own q points. Use the smallest feasible
    // batch across the communicator, including ranks with a smaller team.
    comm.allreduce(MPI_IN_PLACE, &workers, 1, MPI_MIN);
    if (!workers) return false;

    const int cap = std::min(nq, p * workers);
    std::vector<Z> send(cap * l.size[rank]), recv(workers * l.total);
    std::vector<Z> back(workers * s.total), result(cap * s.size[rank]);
    std::vector<Z> work(workers * work_size);
    std::vector<double> phase(2 * cap * nr), scratch(workers * tile * (nr + 2 * cap));
    // The R tensors were freshly accumulated and are discarded by the caller.
    // No mutation occurs until the collective workspace and ownership checks pass.
    for (auto &b : blocks)
        if (b.owner == rank)
            b.fft = fft.execute(b.cells, b.values, large[b.i] * large[b.j], workers, 2. / spins,
                                scratch.data());
    std::vector<int> first(p + 1);
    for (int begin = 0; begin < nq; begin += cap)
    {
        const int count = std::min(cap, nq - begin);
        for (int r = 0; r <= p; ++r) first[r] = r * (count / p) + std::min(r, count % p);
        const int local = first[rank + 1] - first[rank];
        for (const auto &b : blocks)
            if (b.owner == rank)
            {
                if (b.fft)
                    fft.unpack(b.values, large[b.i] * large[b.j], begin, count, l.size[rank],
                               workers, send.data() + b.large_offset);
                else
                    fourier(b, large[b.i] * large[b.j], lat, 2. / spins, qs.data() + begin, count,
                            l.size[rank], workers, phase.data(), scratch.data(),
                            send.data() + b.large_offset);
            }
        const Exchange forward(l, rank, first), reverse(s, rank, first);
        MPI_Alltoallv(send.data(), forward.send.data(), forward.start.data(), MPI_C_DOUBLE_COMPLEX,
                      recv.data(), forward.recv.data(), forward.offset.data(), MPI_C_DOUBLE_COMPLEX,
                      comm.comm);
#pragma omp parallel for num_threads(workers) schedule(static)
        for (int k = 0; k < local; ++k)
            project(blocks, large, small, l, s, matrices[begin + first[rank] + k], recv.data(),
                    back.data(), k, local, work.data() + k * work_size);
        MPI_Alltoallv(back.data(), reverse.recv.data(), reverse.offset.data(), MPI_C_DOUBLE_COMPLEX,
                      result.data(), reverse.send.data(), reverse.start.data(),
                      MPI_C_DOUBLE_COMPLEX, comm.comm);
        for (int k = 0; k < count; ++k)
            for (const auto &b : blocks)
                if (b.owner == rank)
                {
                    auto &dst = output[qs[begin + k]][b.i][b.j];
                    dst.create(small[b.i], small[b.j], false);
                    std::copy_n(result.data() + k * s.size[rank] + b.small_offset, dst.size, dst.c);
                }
    }
    global::ofs_myid << "chi0 q batch: workers=" << workers << " capacity=" << cap << " FFT blocks="
                     << std::count_if(blocks.begin(), blocks.end(),
                                      [](const Block &b) { return b.fft; })
                     << " local pairs=" << pairs.size() << " FFTW plan=" << fft.uses_fftw() << "\n";
    return true;
}
}  // namespace librpa_int::chi0_q_batch
