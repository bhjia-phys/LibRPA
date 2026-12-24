#pragma once

#include "atom.h"
#include "atomic_basis.h"
#include "utils_complexmatrix.h"
#include "../math/complexmatrix.h"
#include "../math/matrix_m.h"
#include "../math/vector3_order.h"
#include "../mpi/base_blacs.h"
#include "../mpi/collective_stage.h"
#include "../utils/constants.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <map>
#include <string_view>
#include <vector>

namespace librpa_int
{
// Replicated wavefunctions, distributed self-energy. Transpose the AO
// distribution to complete k points once per frequency and spin pair,
// multiply locally, then transpose back to the original KS descriptor.
// Eigenvectors, occupations and the real-space image convention are untouched.
class SigmaKBatch
{
    using Z = std::complex<double>;
    using Cell = Vector3_Order<int>;
    using Point = Vector3_Order<double>;
    struct Entry { int i, j, column; };
    const MpiCommHandler &comm_;
    const int rank_, ranks_;
    int nk_ = 0, na_ = 0, nb_ = 0;
    bool active_ = false;
    std::map<atpair_t, std::vector<Entry>> entries_;
    std::vector<int> diag_count_, diag_offset_;
    std::vector<Cell> cells_;
    Matz phases_;
    const void *cached_bra_ptr_ = nullptr;
    const void *cached_ket_ptr_ = nullptr;
    std::vector<ComplexMatrix> bra_conj_;
    std::vector<ComplexMatrix> ket_trans_;

    int start(int r) const { return (nk_ / ranks_) * r + std::min(nk_ % ranks_, r); }
    int count(int r) const { return start(r + 1) - start(r); }

    // In the BLACS -> k direction, send[d] packs the local submatrix for
    // every k assigned to d. recv[s] contains all local k points from s.
    // The reverse direction exchanges the same counts in reverse order.
    struct Layout
    {
        int local = 0;
        std::vector<int> send, send_at, recv, recv_at, size, offset, index;
    };
    Layout ao_, ks_;

    void prepare_layout(Layout &p, const ArrayDesc &desc)
    {
        std::vector<int> local;
        collective_all_stage(comm_, "Sigma rotation local indices", [&] {
            p.local = desc.m_loc() * desc.n_loc();
            local.reserve(p.local);
            for (int j = 0; j < desc.n_loc(); ++j)
                for (int i = 0; i < desc.m_loc(); ++i)
                    local.push_back(desc.indx_l2g_r(i) * desc.n() + desc.indx_l2g_c(j));
            for (auto *v : {&p.send, &p.send_at, &p.recv, &p.recv_at, &p.size, &p.offset})
                v->resize(ranks_);
            p.index.resize(desc.m() * desc.n());
        });
        MPI_Allgather(&p.local, 1, MPI_INT, p.size.data(), 1, MPI_INT, comm_.comm);
        int offset = 0;
        for (int r = 0; r < ranks_; ++r)
        {
            p.offset[r] = offset;
            p.send[r] = count(r) * p.local;
            p.send_at[r] = start(r) * p.local;
            p.recv[r] = count(rank_) * p.size[r];
            p.recv_at[r] = count(rank_) * offset;
            offset += p.size[r];
        }
        if (offset != int(p.index.size())) throw LIBRPA_RUNTIME_ERROR("Incomplete Sigma BLACS layout");
        MPI_Allgatherv(local.data(), p.local, MPI_INT, p.index.data(), p.size.data(),
                       p.offset.data(), MPI_INT, comm_.comm);
        collective_all_stage(comm_, "Sigma rotation layout coverage", [&] {
            std::vector<char> seen(p.index.size());
            for (int i : p.index)
                if (i < 0 || i >= offset || seen[i]++)
                    throw LIBRPA_RUNTIME_ERROR("Duplicate or invalid Sigma BLACS index");
        });
    }

    template <class Blocks>
    void fourier(const Blocks &source, const std::vector<Point> &kpoints,
                 const std::map<Cell, int> &index, Matz &local)
    {
        if (index.empty() || !ao_.local)
        {
            local = Matz(nk_, std::max(1, ao_.local), MAJOR::ROW);
            local.zero_out();
            return;
        }
        std::vector<Cell> support(index.size());
        for (const auto &[r, j] : index) support[j] = r;
        // This instance is scoped to one fixed target grid. Recompute the
        // phase table if screening or image remapping changes its support.
        if (support != cells_)
        {
            cells_ = std::move(support);
            phases_ = Matz(nk_, int(cells_.size()), MAJOR::ROW);
            for (int k = 0; k < nk_; ++k)
                for (int j = 0; j < phases_.nc(); ++j)
                {
                    const auto angle = (kpoints[k] * cells_[j]) * TWO_PI;
                    phases_(k, j) = {std::cos(angle), std::sin(angle)};
                }
        }
        Matz values(int(index.size()), ao_.local, MAJOR::ROW);
        values.zero_out();
        for (const auto &[i, row] : source)
            for (const auto &[j, blocks] : row)
            {
                const auto found = entries_.find({i, j});
                if (found == entries_.end()) continue;
                for (const auto &[r, block] : blocks)
                {
                    const int cell = index.at(r);
                    for (const auto &e : found->second)
                        values(cell, e.column) = block(e.i, e.j);
                }
            }
        local = phases_ * values;
        local.swap_to_row_major();
    }

  public:
    explicit SigmaKBatch(const MpiCommHandler &comm)
        : comm_(comm), rank_(comm.myid), ranks_(comm.nprocs) {}

    template<class States>
    void prepare(bool eligible, int nk, int spins, int components, const AtomicBasis &basis,
                 const ArrayDesc &ao, const ArrayDesc &ks, const States &states)
    {
        const char *opt = std::getenv("LIBRPA_SIGC_K_BATCH");
        int on = eligible && opt && std::string_view(opt) == "1" && nk > 1;
        nk_ = nk;
        na_ = ao.m();
        nb_ = ks.m();
        // Cap each work array at 64 MiB. This also bounds all MPI int
        // displacements, including the case of one large BLACS block.
        constexpr int limit = (64 << 20) / sizeof(Z);
        for (auto *desc : {&ao, &ks})
        {
            int m = desc->m();
            if (m <= 0 || m != desc->n() || nk <= 0 || m > limit / m ||
                std::max(1, count(rank_)) > limit / m / m ||
                nk > limit / m || desc->m_loc() * desc->n_loc() > limit / nk) on = 0;
        }
        if (on)
            for (int s = 0; s < spins && on; ++s)
                for (int c = 0; c < components && on; ++c)
                    for (int k = 0; k < nk_; ++k)
                    {
                        try
                        {
                            const auto &v = states.at(s).at(c).at(k);
                            if (v.nr != nb_ || v.nc != na_ || !v.c) { on = 0; break; }
                        }
                        catch (const std::out_of_range &) { on = 0; break; }
                    }
        MPI_Allreduce(MPI_IN_PLACE, &on, 1, MPI_INT, MPI_MIN, comm_.comm);
        if (!on) return;
        prepare_layout(ao_, ao);
        prepare_layout(ks_, ks);
        collective_all_stage(comm_, "Sigma packing indices", [&] {
            for (int j = 0; j < ao.n_loc(); ++j)
                for (int i = 0; i < ao.m_loc(); ++i)
                {
                    int I, J, a, b;
                    basis.get_local_index(ao.indx_l2g_r(i), I, a);
                    basis.get_local_index(ao.indx_l2g_c(j), J, b);
                    entries_[{atom_t(I), atom_t(J)}].push_back({a, b, j * ao.m_loc() + i});
                }
            for (int p = 0; p < ranks_; ++p)
            {
                diag_count_.push_back(count(p) * nb_);
                diag_offset_.push_back(start(p) * nb_);
            }
        });
        active_ = true;
    }

    bool active() const { return active_; }

    template <class Blocks, class States, class Store, class Diag>
    bool apply(const Blocks &source, const std::vector<Point> &kpoints,
               const States &bra, const States &ket, Matz &block, Store store, Diag diag)
    {
        if (!active_) return false;
        std::map<Cell, int> index;
        int too_large = 0;
        collective_all_stage(comm_, "Sigma Fourier support", [&] {
            constexpr int limit = (64 << 20) / sizeof(Z);
            const auto cap = std::size_t(limit / std::max(nk_, ao_.local));
            for (const auto &[i, row] : source)
                for (const auto &[j, blocks] : row)
                {
                    if (!entries_.count({i, j})) continue;
                    for (const auto &item : blocks)
                    {
                        index.try_emplace(item.first, int(index.size()));
                        if (index.size() > cap) { too_large = 1; return; }
                    }
                }
        });
        MPI_Allreduce(MPI_IN_PLACE, &too_large, 1, MPI_INT, MPI_MAX, comm_.comm);
        if (too_large) return false;
        const int mine = count(rank_);
        Matz local;
        std::vector<Z> gathered, projected, values, diagonal, all_diag;
        collective_all_stage(comm_, "Sigma Fourier batch", [&] {
            fourier(source, kpoints, index, local);
            gathered.resize(std::max(1, mine * na_ * na_));
            projected.resize(std::max(1, mine * nb_ * nb_));
            values.resize(std::max(1, nk_ * ks_.local));
            diagonal.resize(std::max(1, mine * nb_));
            if (rank_ == 0) all_diag.resize(nk_ * nb_);
        });
        MPI_Alltoallv(local.ptr(), ao_.send.data(), ao_.send_at.data(), MPI_CXX_DOUBLE_COMPLEX,
                      gathered.data(), ao_.recv.data(), ao_.recv_at.data(), MPI_CXX_DOUBLE_COMPLEX,
                      comm_.comm);
        collective_all_stage(comm_, "Sigma projection at complete k points", [&] {
            if (cached_bra_ptr_ != &bra || static_cast<int>(bra_conj_.size()) != mine)
            {
                bra_conj_.resize(mine);
#pragma omp parallel for schedule(static) if (mine > 1)
                for (int p = 0; p < mine; ++p)
                    bra_conj_[p] = conj(bra.at(start(rank_) + p));
                cached_bra_ptr_ = &bra;
            }
            if (cached_ket_ptr_ != &ket || static_cast<int>(ket_trans_.size()) != mine)
            {
                ket_trans_.resize(mine);
#pragma omp parallel for schedule(static) if (mine > 1)
                for (int p = 0; p < mine; ++p)
                    ket_trans_[p] = transpose(ket.at(start(rank_) + p), false);
                cached_ket_ptr_ = &ket;
            }
#pragma omp parallel if (mine > 1)
            {
                ComplexMatrix sigma(na_, na_);
#pragma omp for schedule(static)
                for (int p = 0; p < mine; ++p)
                {
                    for (int src = 0; src < ranks_; ++src)
                        for (int i = 0; i < ao_.size[src]; ++i)
                            sigma.c[ao_.index[ao_.offset[src] + i]] =
                                gathered[ao_.recv_at[src] + p * ao_.size[src] + i];
                    // C is stored as (band,AO). Different spin components
                    // require conjugating only the bra, including for 01/10.
                    const auto result = bra_conj_[p] * sigma * ket_trans_[p];
                    for (int dst = 0; dst < ranks_; ++dst)
                        for (int i = 0; i < ks_.size[dst]; ++i)
                            projected[ks_.recv_at[dst] + p * ks_.size[dst] + i] =
                                result.c[ks_.index[ks_.offset[dst] + i]];
                    for (int i = 0; i < nb_; ++i) diagonal[p * nb_ + i] = result(i, i);
                }
            }
        });
        MPI_Alltoallv(projected.data(), ks_.recv.data(), ks_.recv_at.data(), MPI_CXX_DOUBLE_COMPLEX,
                      values.data(), ks_.send.data(), ks_.send_at.data(), MPI_CXX_DOUBLE_COMPLEX,
                      comm_.comm);
        MPI_Gatherv(diagonal.data(), mine * nb_, MPI_CXX_DOUBLE_COMPLEX, all_diag.data(),
                    diag_count_.data(), diag_offset_.data(), MPI_CXX_DOUBLE_COMPLEX, 0, comm_.comm);
        collective_all_stage(comm_, "Sigma scattered KS blocks", [&] {
            for (int k = 0; k < nk_; ++k)
            {
                if (ks_.local) std::copy_n(values.data() + k * ks_.local, ks_.local, block.ptr());
                store(k, block);
                if (rank_ == 0) diag(k, all_diag.data() + k * nb_);
            }
        });
        return true;
    }
};
} // namespace librpa_int
