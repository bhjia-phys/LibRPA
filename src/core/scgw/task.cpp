#include "task.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "../../io/fs.h"
#include "../../io/global_io.h"
#include "../../math/utils_matrix_m_mpi.h"
#include "../../math/utils_matrix_mpi.h"
#include "../../mpi/collective_stage.h"
#include "../../utils/constants.h"
#include "../../utils/gw_options.h"
#include "../../utils/profiler.h"
#include "../../utils/utils_mem.h"
#include "../gw_qp.h"
#include "../hartree.h"
#include "../qsgw/band_output.h"
#include "../qsgw/band_remap.h"
#include "../qsgw/effective_hamiltonian.h"
#include "../qsgw/fixed_basis.h"
#include "../qsgw/hamiltonian_cut.h"
#include "../qsgw/hartree_scf.h"
#include "../qsgw/occupation.h"
#include "../qsgw/projection_target.h"

namespace librpa_int::scgw
{
namespace
{

template <class T>
bool enabled(T value)
{
    return value == LIBRPA_SWITCH_ON;
}

template <typename Function>
void collective_root_stage(const MpiCommHandler& communicator, const std::string& label,
                           Function&& function)
{
    std::exception_ptr root_error;
    int failed = 0;
    if (communicator.is_root())
    {
        try
        {
            function();
        }
        catch (const std::exception& error)
        {
            failed = 1;
            root_error = std::current_exception();
            global::lib_printf(LIBRPA_VERBOSE_CRITICAL, "%s failed: %s\n", label.c_str(),
                               error.what());
        }
        catch (...)
        {
            failed = 1;
            root_error = std::current_exception();
        }
    }
    communicator.bcast(&failed, 1, 0);
    if (failed)
    {
        if (communicator.is_root()) std::rethrow_exception(root_error);
        throw LIBRPA_RUNTIME_ERROR(label + " failed on root");
    }
}

void prepare_scgw_symmetry_context(TaskContext& dataset, const LibrpaOptions& opts)
{
    const bool symmetry_reduced_scf_grid =
        dataset.pbc.kfrac_list.size() < dataset.pbc.kfrac_list_full.size();
    if (!symmetry_reduced_scf_grid) return;

    const bool all_symmetry_routes_enabled = enabled(opts.use_symmetry_exx) &&
                                             enabled(opts.use_symmetry_gw) &&
                                             enabled(opts.use_symmetry_rpa);
    if (all_symmetry_routes_enabled) dataset.initialize_symmetry(true);
}

void validate_scgw_reference(const TaskContext& dataset, const bool compute_band,
                             const LibrpaOptions& opts)
{
    qsgw::validate_projection_target(dataset.mf, dataset.pbc.kfrac_list, dataset.mf.get_n_spins(),
                                     dataset.mf.get_n_spinor(), dataset.mf.get_n_aos(), "grid");
    const bool symmetry_reduced_scf_grid =
        dataset.pbc.kfrac_list.size() < dataset.pbc.kfrac_list_full.size();
    if (symmetry_reduced_scf_grid)
    {
        const bool all_symmetry_routes_enabled = enabled(opts.use_symmetry_exx) &&
                                                 enabled(opts.use_symmetry_gw) &&
                                                 enabled(opts.use_symmetry_rpa);
        if (!all_symmetry_routes_enabled || !dataset.symmetry_context.available ||
            dataset.symmetry_context.kstars.size() != dataset.pbc.kfrac_list.size() ||
            dataset.symmetry_context.count_kstar_members() != dataset.pbc.kfrac_list_full.size())
        {
            throw std::invalid_argument(
                "SCGW symmetry-reduced SCF input requires complete EXX/GW/RPA k-star restoration");
        }
    }
    if (compute_band)
    {
        const int complete_dimension = dataset.mf.get_n_aos() * dataset.mf.get_n_spinor();
        if (dataset.mf.get_n_bands() != complete_dimension ||
            dataset.mf_band.get_n_bands() != complete_dimension)
        {
            throw std::invalid_argument(
                "SCGW fixed-basis band projection requires complete square grid and band references");
        }
        qsgw::validate_projection_target(dataset.mf_band, dataset.kfrac_band_list,
                                         dataset.mf.get_n_spins(), dataset.mf.get_n_spinor(),
                                         dataset.mf.get_n_aos(), "band");
    }
}

SpinKMatrixMap copy_exx_root(const Exx& exchange, const MeanField& reference)
{
    SpinKMatrixMap result;
    for (int spin = 0; spin < reference.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < reference.get_n_kpoints(); ++kpoint)
        {
            const auto spin_it = exchange.exx_KS.find(spin);
            if (spin_it == exchange.exx_KS.end())
                throw std::runtime_error("SCGW EXX spin channel is missing");
            const auto k_it = spin_it->second.find(kpoint);
            if (k_it == spin_it->second.end() || k_it->second.nr() != reference.get_n_bands() ||
                k_it->second.nc() != reference.get_n_bands())
            {
                throw std::runtime_error("SCGW EXX fixed-basis matrix is missing or malformed");
            }
            result[spin][kpoint] = k_it->second.copy();
        }
    }
    return result;
}

SpinKFrequencyMatrixMap collect_sigma_root(
    const G0W0& self_energy, const MeanField& reference, const std::vector<double>& frequencies,
    const MpiCommHandler& communicator,
    const std::vector<std::vector<int>>* active_limits = nullptr)
{
    SpinKFrequencyMatrixMap result;
    for (int spin = 0; spin < reference.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < reference.get_n_kpoints(); ++kpoint)
        {
            const int target_dim =
                (active_limits != nullptr)
                    ? (*active_limits)[static_cast<std::size_t>(spin)]
                                      [static_cast<std::size_t>(kpoint)]
                    : reference.get_n_bands();
            for (const double frequency : frequencies)
            {
                const Matz* local = nullptr;
                const auto spin_it = self_energy.sigc_is_ik_f_KS.find(spin);
                if (spin_it != self_energy.sigc_is_ik_f_KS.end())
                {
                    const auto k_it = spin_it->second.find(kpoint);
                    if (k_it != spin_it->second.end())
                    {
                        const auto f_it = k_it->second.find(frequency);
                        if (f_it != k_it->second.end()) local = &f_it->second;
                    }
                }
                int valid = local != nullptr && local->major() == MAJOR::COL &&
                                    local->nr() == self_energy.desc_sigc_is_ik_f_KS.m_loc() &&
                                    local->nc() == self_energy.desc_sigc_is_ik_f_KS.n_loc()
                                ? 1
                                : 0;
                int all_valid = 0;
                communicator.allreduce(&valid, &all_valid, 1, MPI_MIN);
                if (!all_valid)
                    throw std::runtime_error("SCGW distributed fixed-basis Sigma is incomplete");
                Matz full = collect_blacs_matrix_root(*local, self_energy.desc_sigc_is_ik_f_KS);
                if (communicator.is_root())
                {
                    if (full.nr() != reference.get_n_bands() ||
                        full.nc() != reference.get_n_bands())
                    {
                        throw std::runtime_error("SCGW collected Sigma has an invalid shape");
                    }
                    if (target_dim < full.nr())
                    {
                        Matz compact(target_dim, target_dim, MAJOR::ROW);
                        for (int r = 0; r < target_dim; ++r)
                            for (int c = 0; c < target_dim; ++c)
                                compact(r, c) = full(r, c);
                        result[spin][kpoint][frequency] = std::move(compact);
                    }
                    else
                    {
                        result[spin][kpoint][frequency] = std::move(full);
                    }
                }
            }
        }
    }
    return result;
}

void broadcast_dyson_propagator(std::shared_ptr<DysonPropagatorState>& state,
                                const MpiCommHandler& comm,
                                const bool dmat_only = false)
{
    int header[5]{0, 0, 0, 0, 0};
    double scalars[2]{0.0, 0.0};
    if (comm.is_root())
    {
        if (!state) throw LIBRPA_RUNTIME_ERROR("Missing DysonPropagatorState on root");
        header[0] = state->n_spins;
        header[1] = state->n_spinor;
        header[2] = state->n_kpoints;
        header[3] = state->n_states;
        header[4] = static_cast<int>(state->time_nodes.size());
        scalars[0] = state->chemical_potential_ha;
        scalars[1] = state->electron_count;
    }
    comm.bcast(header, 5, 0);
    comm.bcast(scalars, 2, 0);

    const int ns = header[0];
    const int nspinor = header[1];
    const int nk = header[2];
    const int nb = header[3];
    const int nt = header[4];

    std::vector<int> active_dims(static_cast<std::size_t>(ns) * nk, nb);
    if (comm.is_root() && !dmat_only && nt > 0)
    {
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nk; ++k)
                active_dims[static_cast<std::size_t>(s * nk + k)] =
                    state->gf_pos_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][0]
                        .nr;
    }
    if (!dmat_only && comm.nprocs > 1)
        comm.bcast(active_dims.data(), static_cast<int>(active_dims.size()), 0);

    if (!comm.is_root())
    {
        state.reset();
        state = std::make_shared<DysonPropagatorState>();
        state->n_spins = ns;
        state->n_spinor = nspinor;
        state->n_kpoints = nk;
        state->n_states = nb;
        state->chemical_potential_ha = scalars[0];
        state->electron_count = scalars[1];
        state->kpoint_weights.resize(static_cast<std::size_t>(nk));
        state->time_nodes.resize(static_cast<std::size_t>(nt));
        state->dmat_ks.assign(
            static_cast<std::size_t>(ns),
            std::vector<ComplexMatrix>(static_cast<std::size_t>(nk), ComplexMatrix(nb, nb)));
        if (!dmat_only)
        {
            state->gf_pos_tau_ks.assign(
                static_cast<std::size_t>(ns),
                std::vector<std::vector<ComplexMatrix>>(static_cast<std::size_t>(nk)));
            state->gf_neg_tau_ks.assign(
                static_cast<std::size_t>(ns),
                std::vector<std::vector<ComplexMatrix>>(static_cast<std::size_t>(nk)));
            state->gf_pos_tail_ks.assign(
                static_cast<std::size_t>(ns),
                std::vector<std::vector<std::vector<cplxdb>>>(static_cast<std::size_t>(nk)));
            state->gf_neg_tail_ks.assign(
                static_cast<std::size_t>(ns),
                std::vector<std::vector<std::vector<cplxdb>>>(static_cast<std::size_t>(nk)));
            for (int s = 0; s < ns; ++s)
                for (int k = 0; k < nk; ++k)
                {
                    const int act = active_dims[static_cast<std::size_t>(s * nk + k)];
                    state->gf_pos_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)]
                        .assign(static_cast<std::size_t>(nt), ComplexMatrix(act, act));
                    state->gf_neg_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)]
                        .assign(static_cast<std::size_t>(nt), ComplexMatrix(act, act));
                    if (act < nb)
                    {
                        state->gf_pos_tail_ks[static_cast<std::size_t>(s)]
                                             [static_cast<std::size_t>(k)]
                            .assign(static_cast<std::size_t>(nt),
                                    std::vector<cplxdb>(static_cast<std::size_t>(nb - act)));
                        state->gf_neg_tail_ks[static_cast<std::size_t>(s)]
                                             [static_cast<std::size_t>(k)]
                            .assign(static_cast<std::size_t>(nt),
                                    std::vector<cplxdb>(static_cast<std::size_t>(nb - act)));
                    }
                }
        }
    }

    if (comm.nprocs == 1) return;

    comm.bcast(state->kpoint_weights.data(), nk, 0);
    comm.bcast(state->time_nodes.data(), nt, 0);

    // Chunked broadcast (<= ~64 MiB temporary buffer) to avoid duplicating the full propagator in RAM!
    const std::size_t nb2 = static_cast<std::size_t>(nb) * nb;
    std::vector<cplxdb> dmat_buf(static_cast<std::size_t>(ns) * nk * nb2);
    if (comm.is_root())
    {
        std::size_t offset = 0;
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nk; ++k)
            {
                const auto& p =
                    state->dmat_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
                std::copy_n(p.c, nb2, dmat_buf.data() + offset);
                offset += nb2;
            }
    }
    comm.bcast_large(dmat_buf.data(), dmat_buf.size(), 0);
    if (!comm.is_root())
    {
        std::size_t offset = 0;
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nk; ++k)
            {
                auto& p =
                    state->dmat_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
                std::copy_n(dmat_buf.data() + offset, nb2, p.c);
                offset += nb2;
            }
    }
    dmat_buf.clear();
    dmat_buf.shrink_to_fit();

    if (dmat_only || nt == 0) return;

    constexpr std::size_t kChunkMaxElems = 4ULL * 1024ULL * 1024ULL;  // 64 MiB
    std::vector<cplxdb> chunk_buf;
    const int n_sk = ns * nk;
    int sk_begin = 0;
    while (sk_begin < n_sk)
    {
        std::size_t chunk_elems = 0;
        int sk_end = sk_begin;
        while (sk_end < n_sk)
        {
            const int act = active_dims[static_cast<std::size_t>(sk_end)];
            const std::size_t sk_elems =
                2ULL * static_cast<std::size_t>(nt) *
                (static_cast<std::size_t>(act) * act + static_cast<std::size_t>(nb - act));
            if (sk_end > sk_begin && chunk_elems + sk_elems > kChunkMaxElems) break;
            chunk_elems += sk_elems;
            ++sk_end;
        }
        chunk_buf.resize(chunk_elems);
        if (comm.is_root())
        {
            std::size_t offset = 0;
            for (int sk = sk_begin; sk < sk_end; ++sk)
            {
                const int s = sk / nk;
                const int k = sk % nk;
                const int act = active_dims[static_cast<std::size_t>(sk)];
                const std::size_t act2 = static_cast<std::size_t>(act) * act;
                const std::size_t tail_n = static_cast<std::size_t>(nb - act);
                for (int j = 0; j < nt; ++j)
                {
                    if (act2 > 0)
                    {
                        const auto& gp =
                            state->gf_pos_tau_ks[static_cast<std::size_t>(s)]
                                                [static_cast<std::size_t>(k)]
                                                [static_cast<std::size_t>(j)];
                        std::copy_n(gp.c, act2, chunk_buf.data() + offset);
                        offset += act2;
                        const auto& gn =
                            state->gf_neg_tau_ks[static_cast<std::size_t>(s)]
                                                [static_cast<std::size_t>(k)]
                                                [static_cast<std::size_t>(j)];
                        std::copy_n(gn.c, act2, chunk_buf.data() + offset);
                        offset += act2;
                    }
                    if (tail_n > 0)
                    {
                        const auto& tp =
                            state->gf_pos_tail_ks[static_cast<std::size_t>(s)]
                                                 [static_cast<std::size_t>(k)]
                                                 [static_cast<std::size_t>(j)];
                        std::copy_n(tp.data(), tail_n, chunk_buf.data() + offset);
                        offset += tail_n;
                        const auto& tn =
                            state->gf_neg_tail_ks[static_cast<std::size_t>(s)]
                                                 [static_cast<std::size_t>(k)]
                                                 [static_cast<std::size_t>(j)];
                        std::copy_n(tn.data(), tail_n, chunk_buf.data() + offset);
                        offset += tail_n;
                    }
                }
            }
        }
        comm.bcast_large(chunk_buf.data(), chunk_elems, 0);
        if (!comm.is_root())
        {
            std::size_t offset = 0;
            for (int sk = sk_begin; sk < sk_end; ++sk)
            {
                const int s = sk / nk;
                const int k = sk % nk;
                const int act = active_dims[static_cast<std::size_t>(sk)];
                const std::size_t act2 = static_cast<std::size_t>(act) * act;
                const std::size_t tail_n = static_cast<std::size_t>(nb - act);
                for (int j = 0; j < nt; ++j)
                {
                    if (act2 > 0)
                    {
                        auto& gp = state->gf_pos_tau_ks[static_cast<std::size_t>(s)]
                                                       [static_cast<std::size_t>(k)]
                                                       [static_cast<std::size_t>(j)];
                        std::copy_n(chunk_buf.data() + offset, act2, gp.c);
                        offset += act2;
                        auto& gn = state->gf_neg_tau_ks[static_cast<std::size_t>(s)]
                                                       [static_cast<std::size_t>(k)]
                                                       [static_cast<std::size_t>(j)];
                        std::copy_n(chunk_buf.data() + offset, act2, gn.c);
                        offset += act2;
                    }
                    if (tail_n > 0)
                    {
                        auto& tp = state->gf_pos_tail_ks[static_cast<std::size_t>(s)]
                                                        [static_cast<std::size_t>(k)]
                                                        [static_cast<std::size_t>(j)];
                        std::copy_n(chunk_buf.data() + offset, tail_n, tp.data());
                        offset += tail_n;
                        auto& tn = state->gf_neg_tail_ks[static_cast<std::size_t>(s)]
                                                        [static_cast<std::size_t>(k)]
                                                        [static_cast<std::size_t>(j)];
                        std::copy_n(chunk_buf.data() + offset, tail_n, tn.data());
                        offset += tail_n;
                    }
                }
            }
        }
        sk_begin = sk_end;
    }
}

double max_active_abs_ev(const SpinKMatrixMap& map,
                         const SpinKMatrixMap& ref_h,
                         const MeanField& ref_mf,
                         const qsgw::HamiltonianCutOptions& cut_opts)
{
    double peak = 0.0;
    const bool has_cut = cut_opts.mode != qsgw::HamiltonianCutMode::Uncut;
    for (const auto& [s, by_k] : map)
        for (const auto& [k, m] : by_k)
        {
            const int act_lim =
                has_cut ? qsgw::active_band_count(ref_mf, s, k, cut_opts, &ref_h.at(s).at(k))
                        : m.nr();
            for (int r = 0; r < act_lim; ++r)
                for (int c = 0; c < act_lim; ++c)
                    peak = std::max(peak, std::abs(m(r, c)) * HA2EV);
        }
    return peak;
}

double max_active_diff_ev(const SpinKMatrixMap& a,
                          const SpinKMatrixMap& b,
                          const SpinKMatrixMap& ref_h,
                          const MeanField& ref_mf,
                          const qsgw::HamiltonianCutOptions& cut_opts)
{
    double peak = 0.0;
    const bool has_cut = cut_opts.mode != qsgw::HamiltonianCutMode::Uncut;
    for (const auto& [s, by_k] : a)
        for (const auto& [k, ma] : by_k)
        {
            const auto& mb = b.at(s).at(k);
            const int act_lim =
                has_cut ? qsgw::active_band_count(ref_mf, s, k, cut_opts, &ref_h.at(s).at(k))
                        : ma.nr();
            for (int r = 0; r < act_lim; ++r)
                for (int c = 0; c < act_lim; ++c)
                    peak = std::max(peak, std::abs(mb(r, c) - ma(r, c)) * HA2EV);
        }
    return peak;
}

SpinKMatrixMap add_static_with_cut(const SpinKMatrixMap& base_h,
                                   const SpinKMatrixMap& delta_v,
                                   const SpinKMatrixMap& ref_h,
                                   const MeanField& ref_mf,
                                   const qsgw::HamiltonianCutOptions& cut_opts)
{
    SpinKMatrixMap out;
    for (const auto& [s, by_k] : base_h)
        for (const auto& [k, hb] : by_k)
        {
            const auto& dv = delta_v.at(s).at(k);
            const int nb = hb.nr();
            Matz sum(nb, nb, MAJOR::ROW);
            for (int r = 0; r < nb; ++r)
                for (int c = 0; c < nb; ++c)
                {
                    const cplxdb v_herm = 0.5 * (dv(r, c) + std::conj(dv(c, r)));
                    sum(r, c) = 0.5 * (hb(r, c) + std::conj(hb(c, r))) + v_herm;
                }
            out[s].emplace(k, std::move(sum));
        }
    if (cut_opts.mode != qsgw::HamiltonianCutMode::Uncut)
        return qsgw::apply_hamiltonian_cut(out, ref_h, ref_mf, cut_opts);
    return out;
}

void apply_sigma_subspace_cut(SpinKFrequencyMatrixMap& sigma_c,
                              const SpinKMatrixMap& ref_h,
                              const MeanField& ref_mf,
                              const qsgw::HamiltonianCutOptions& cut_opts)
{
    if (cut_opts.mode == qsgw::HamiltonianCutMode::Uncut) return;
    for (auto& [spin, by_k] : sigma_c)
    {
        for (auto& [k, by_freq] : by_k)
        {
            const int active_limit =
                qsgw::active_band_count(ref_mf, spin, k, cut_opts, &ref_h.at(spin).at(k));
            for (auto& [freq, mat] : by_freq)
            {
                if (mat.nr() <= active_limit && mat.nc() <= active_limit) continue;
                Matz compact(active_limit, active_limit, MAJOR::ROW);
                for (int r = 0; r < active_limit; ++r)
                    for (int c = 0; c < active_limit; ++c)
                        compact(r, c) = mat(r, c);
                mat = std::move(compact);
            }
        }
    }
}

std::string resolve_scgw_path(const std::string& base_dir, const std::string& filename)
{
    return is_absolute_path(filename) ? filename : join_path(base_dir, filename);
}

template <typename T>
void write_bin(std::ostream& out, const T* data, const std::size_t count)
{
    if (count == 0) return;
    out.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(count * sizeof(T)));
    if (!out) throw LIBRPA_RUNTIME_ERROR("SCGW binary write failed");
}

template <typename T>
void read_bin(std::istream& in, T* data, const std::size_t count)
{
    if (count == 0) return;
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    if (!in) throw LIBRPA_RUNTIME_ERROR("SCGW binary read failed or truncated");
}

void write_matz_subblock(std::ostream& out, const Matz& mat, const int dim)
{
    if (dim == mat.nr() && dim == mat.nc() && mat.is_row_major())
    {
        write_bin(out, mat.ptr(), mat.size());
        return;
    }
    std::vector<cplxdb> buf(static_cast<std::size_t>(dim) * dim);
    for (int r = 0; r < dim; ++r)
        for (int c = 0; c < dim; ++c)
            buf[static_cast<std::size_t>(r) * dim + c] = mat(r, c);
    write_bin(out, buf.data(), buf.size());
}

void read_matz_subblock(std::istream& in, Matz& mat, const int full_dim, const int sub_dim)
{
    mat = Matz(full_dim, full_dim, MAJOR::ROW);
    if (sub_dim == full_dim)
    {
        read_bin(in, mat.ptr(), mat.size());
        return;
    }
    std::vector<cplxdb> buf(static_cast<std::size_t>(sub_dim) * sub_dim);
    read_bin(in, buf.data(), buf.size());
    for (int r = 0; r < sub_dim; ++r)
        for (int c = 0; c < sub_dim; ++c)
            mat(r, c) = buf[static_cast<std::size_t>(r) * sub_dim + c];
}

int compact_sigma_active_dim(const std::map<double, Matz>& by_freq,
                             const std::vector<double>& freq_nodes,
                             const int nb)
{
    int act = nb;
    if (!freq_nodes.empty())
    {
        const auto it = by_freq.find(freq_nodes.front());
        if (it != by_freq.end()) act = std::min(nb, it->second.nr());
    }
    while (act > 0)
    {
        const int idx = act - 1;
        bool zero_rc = true;
        for (double f : freq_nodes)
        {
            const auto& m = by_freq.at(f);
            const int dim = m.nr();
            if (idx >= dim) continue;
            for (int r = 0; r < dim; ++r)
            {
                if (m(r, idx) != cplxdb(0.0, 0.0) || m(idx, r) != cplxdb(0.0, 0.0))
                {
                    zero_rc = false;
                    break;
                }
            }
            if (!zero_rc) break;
        }
        if (!zero_rc) break;
        --act;
    }
    return act;
}

void atomic_rename_file(const std::string& tmp_path, const std::string& dst_path)
{
#ifdef _WIN32
    std::remove(dst_path.c_str());
#endif
    if (std::rename(tmp_path.c_str(), dst_path.c_str()) != 0)
        throw LIBRPA_RUNTIME_ERROR("SCGW failed to atomically replace " + dst_path);
}

void write_scgw_checkpoint(const std::string& path,
                           const int completed_iteration,
                           const MeanField& reference,
                           const PeriodicBoundaryData& pbc,
                           const std::vector<double>& freq_nodes,
                           const std::vector<double>& freq_weights,
                           const std::vector<double>& time_nodes,
                           const double current_mu_ha,
                           const double target_electrons,
                           const double capacity_factor,
                           const qsgw::HamiltonianCutOptions& cut_opts,
                           const SpinKMatrixMap& current_h_xc,
                           const SpinKMatrixMap& current_h_hf,
                           const SpinKFrequencyMatrixMap& current_sigma_c,
                           const DysonPropagatorState& current_prop,
                           const bool has_hartree,
                           const SpinKMatrixMap& delta_hartree,
                           const qsgw::HartreeGrid& hartree_mesh)
{
    const std::string tmp_path = path + ".tmp";
    if (const auto parent = std::filesystem::path(tmp_path).parent_path();
        !parent.empty() && !std::filesystem::is_directory(parent))
        std::filesystem::create_directories(parent);
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) throw LIBRPA_RUNTIME_ERROR("Cannot open SCGW checkpoint for writing: " + tmp_path);

    const char magic[4] = {'L', 'R', 'S', 'G'};
    const std::uint32_t version = 1;
    const int ns = reference.get_n_spins();
    const int nspinor = reference.get_n_spinor();
    const int nk = reference.get_n_kpoints();
    const int nb = reference.get_n_bands();
    const int nw = static_cast<int>(freq_nodes.size());
    const int nt = static_cast<int>(time_nodes.size());
    const int nao = reference.get_n_aos();
    const std::int32_t header[11] = {completed_iteration,
                                     ns,
                                     nspinor,
                                     nk,
                                     nb,
                                     nw,
                                     nt,
                                     nao,
                                     has_hartree ? 1 : 0,
                                     static_cast<int>(cut_opts.mode),
                                     cut_opts.unoccupied_keep};
    const double scalars[4] = {current_mu_ha, target_electrons, capacity_factor, cut_opts.shift_ha};

    write_bin(out, magic, 4);
    write_bin(out, &version, 1);
    write_bin(out, header, 11);
    write_bin(out, scalars, 4);

    std::vector<double> kfrac_flat(static_cast<std::size_t>(nk) * 3);
    for (int k = 0; k < nk; ++k)
    {
        kfrac_flat[static_cast<std::size_t>(k) * 3 + 0] = pbc.kfrac_list[static_cast<std::size_t>(k)].x;
        kfrac_flat[static_cast<std::size_t>(k) * 3 + 1] = pbc.kfrac_list[static_cast<std::size_t>(k)].y;
        kfrac_flat[static_cast<std::size_t>(k) * 3 + 2] = pbc.kfrac_list[static_cast<std::size_t>(k)].z;
    }
    write_bin(out, kfrac_flat.data(), kfrac_flat.size());
    write_bin(out, pbc.weight_k.data(), static_cast<std::size_t>(nk));
    write_bin(out, freq_nodes.data(), static_cast<std::size_t>(nw));
    write_bin(out, freq_weights.data(), static_cast<std::size_t>(nw));
    write_bin(out, time_nodes.data(), static_cast<std::size_t>(nt));

    std::vector<std::int32_t> active_limits(static_cast<std::size_t>(ns) * nk, nb);
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
            active_limits[static_cast<std::size_t>(s * nk + k)] =
                compact_sigma_active_dim(current_sigma_c.at(s).at(k), freq_nodes, nb);
    write_bin(out, active_limits.data(), active_limits.size());

    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k) write_matz_subblock(out, current_h_xc.at(s).at(k), nb);
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k) write_matz_subblock(out, current_h_hf.at(s).at(k), nb);
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            const auto& dm =
                current_prop.dmat_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
            write_bin(out, dm.c, static_cast<std::size_t>(nb) * nb);
        }
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            const int act = active_limits[static_cast<std::size_t>(s * nk + k)];
            const auto& by_f = current_sigma_c.at(s).at(k);
            for (double f : freq_nodes) write_matz_subblock(out, by_f.at(f), act);
        }
    if (has_hartree)
    {
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nk; ++k)
                write_matz_subblock(out, delta_hartree.at(s).at(k), nb);
        for (int k = 0; k < nk; ++k)
            write_matz_subblock(out, hartree_mesh.at(k), nao);
    }
    out.flush();
    if (!out) throw LIBRPA_RUNTIME_ERROR("SCGW checkpoint flush failed: " + tmp_path);
    out.close();
    atomic_rename_file(tmp_path, path);
}

int read_scgw_checkpoint(const std::string& path,
                         const MeanField& reference,
                         const std::vector<double>& freq_nodes,
                         const bool expect_hartree,
                         double& out_mu_ha,
                         SpinKMatrixMap& out_h_xc,
                         SpinKMatrixMap& out_h_hf,
                         SpinKFrequencyMatrixMap& out_sigma_c,
                         SpinKMatrixMap& out_delta_hartree,
                         qsgw::HartreeGrid& out_hartree_mesh)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw LIBRPA_RUNTIME_ERROR("Cannot open SCGW restart checkpoint: " + path);

    char magic[4]{};
    std::uint32_t version = 0;
    std::int32_t header[11]{};
    double scalars[4]{};
    read_bin(in, magic, 4);
    if (std::string(magic, 4) != "LRSG")
        throw LIBRPA_RUNTIME_ERROR("SCGW restart checkpoint has invalid magic header: " + path);
    read_bin(in, &version, 1);
    if (version != 1)
        throw LIBRPA_RUNTIME_ERROR("Unsupported SCGW restart checkpoint version " +
                                   std::to_string(version));
    read_bin(in, header, 11);
    read_bin(in, scalars, 4);

    const int completed_iteration = header[0];
    const int ns = header[1];
    const int nspinor = header[2];
    const int nk = header[3];
    const int nb = header[4];
    const int nw = header[5];
    const int nt = header[6];
    const int nao = header[7];
    const bool has_hartree = header[8] != 0;

    if (completed_iteration < 1 || ns != reference.get_n_spins() ||
        nspinor != reference.get_n_spinor() || nk != reference.get_n_kpoints() ||
        nb != reference.get_n_bands() || nw != static_cast<int>(freq_nodes.size()) ||
        nao != reference.get_n_aos())
    {
        throw LIBRPA_RUNTIME_ERROR("SCGW restart checkpoint dimensions do not match active run");
    }
    if (expect_hartree && !has_hartree)
        throw LIBRPA_RUNTIME_ERROR(
            "SCGW restart checkpoint lacks Hartree state required by scgw_update_hartree = true");

    std::vector<double> kfrac_flat(static_cast<std::size_t>(nk) * 3);
    std::vector<double> kw_in(static_cast<std::size_t>(nk));
    std::vector<double> freqs_in(static_cast<std::size_t>(nw));
    std::vector<double> fweights_in(static_cast<std::size_t>(nw));
    std::vector<double> times_in(static_cast<std::size_t>(nt));
    read_bin(in, kfrac_flat.data(), kfrac_flat.size());
    read_bin(in, kw_in.data(), kw_in.size());
    read_bin(in, freqs_in.data(), freqs_in.size());
    read_bin(in, fweights_in.data(), fweights_in.size());
    read_bin(in, times_in.data(), times_in.size());
    for (int l = 0; l < nw; ++l)
    {
        if (std::abs(freqs_in[static_cast<std::size_t>(l)] -
                     freq_nodes[static_cast<std::size_t>(l)]) >
            1.0e-9 * std::max(1.0, std::abs(freq_nodes[static_cast<std::size_t>(l)])))
        {
            throw LIBRPA_RUNTIME_ERROR(
                "SCGW restart checkpoint frequency grid does not match active TFGrids");
        }
    }

    std::vector<std::int32_t> active_limits(static_cast<std::size_t>(ns) * nk);
    read_bin(in, active_limits.data(), active_limits.size());
    for (int act : active_limits)
        if (act < 0 || act > nb)
            throw LIBRPA_RUNTIME_ERROR("SCGW restart checkpoint has invalid active limit");

    out_h_xc.clear();
    out_h_hf.clear();
    out_sigma_c.clear();
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            Matz mat;
            read_matz_subblock(in, mat, nb, nb);
            out_h_xc[s].emplace(k, std::move(mat));
        }
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            Matz mat;
            read_matz_subblock(in, mat, nb, nb);
            out_h_hf[s].emplace(k, std::move(mat));
        }
    // Skip stored dmat_ks (rebuilt consistently from (H_HF, Sigma^c, mu) via Dyson solver)
    std::vector<cplxdb> dmat_skip(static_cast<std::size_t>(nb) * nb);
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k) read_bin(in, dmat_skip.data(), dmat_skip.size());

    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            const int act = active_limits[static_cast<std::size_t>(s * nk + k)];
            for (double f : freq_nodes)
            {
                Matz mat;
                read_matz_subblock(in, mat, act, act);
                out_sigma_c[s][k].emplace(f, std::move(mat));
            }
        }
    out_delta_hartree.clear();
    out_hartree_mesh.clear();
    if (has_hartree)
    {
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nk; ++k)
            {
                Matz mat;
                read_matz_subblock(in, mat, nb, nb);
                if (expect_hartree) out_delta_hartree[s].emplace(k, std::move(mat));
            }
        for (int k = 0; k < nk; ++k)
        {
            Matz mat;
            read_matz_subblock(in, mat, nao, nao);
            if (expect_hartree) out_hartree_mesh.emplace(k, std::move(mat));
        }
    }
    out_mu_ha = scalars[0];
    return completed_iteration;
}

void write_scgw_band_dyson(const std::string& path,
                           const int completed_iteration,
                           const MeanField& band_reference,
                           const std::vector<Vector3_Order<double>>& band_kfrac,
                           const std::vector<double>& freq_nodes,
                           const double current_mu_ha,
                           const SpinKMatrixMap& band_h_hf,
                           const SpinKFrequencyMatrixMap& band_sigma_c)
{
    const std::string tmp_path = path + ".tmp";
    if (const auto parent = std::filesystem::path(tmp_path).parent_path();
        !parent.empty() && !std::filesystem::is_directory(parent))
        std::filesystem::create_directories(parent);
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) throw LIBRPA_RUNTIME_ERROR("Cannot open SCGW band Dyson dump: " + tmp_path);

    const char magic[4] = {'L', 'R', 'S', 'B'};
    const std::uint32_t version = 1;
    const int ns = band_reference.get_n_spins();
    const int nspinor = band_reference.get_n_spinor();
    const int nk = band_reference.get_n_kpoints();
    const int nb = band_reference.get_n_bands();
    const int nw = static_cast<int>(freq_nodes.size());
    const std::int32_t header[6] = {completed_iteration, ns, nspinor, nk, nb, nw};

    write_bin(out, magic, 4);
    write_bin(out, &version, 1);
    write_bin(out, header, 6);
    write_bin(out, &current_mu_ha, 1);

    std::vector<double> kfrac_flat(static_cast<std::size_t>(nk) * 3);
    for (int k = 0; k < nk; ++k)
    {
        kfrac_flat[static_cast<std::size_t>(k) * 3 + 0] = band_kfrac[static_cast<std::size_t>(k)].x;
        kfrac_flat[static_cast<std::size_t>(k) * 3 + 1] = band_kfrac[static_cast<std::size_t>(k)].y;
        kfrac_flat[static_cast<std::size_t>(k) * 3 + 2] = band_kfrac[static_cast<std::size_t>(k)].z;
    }
    write_bin(out, kfrac_flat.data(), kfrac_flat.size());
    write_bin(out, freq_nodes.data(), static_cast<std::size_t>(nw));

    std::vector<std::int32_t> active_limits(static_cast<std::size_t>(ns) * nk, nb);
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
            active_limits[static_cast<std::size_t>(s * nk + k)] =
                compact_sigma_active_dim(band_sigma_c.at(s).at(k), freq_nodes, nb);
    write_bin(out, active_limits.data(), active_limits.size());

    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k) write_matz_subblock(out, band_h_hf.at(s).at(k), nb);
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            const int act = active_limits[static_cast<std::size_t>(s * nk + k)];
            const auto& by_f = band_sigma_c.at(s).at(k);
            for (double f : freq_nodes) write_matz_subblock(out, by_f.at(f), act);
        }
    out.flush();
    if (!out) throw LIBRPA_RUNTIME_ERROR("SCGW band Dyson dump flush failed: " + tmp_path);
    out.close();
    atomic_rename_file(tmp_path, path);
}

void write_iter1_g0w0_band(const MeanField& band_reference,
                           const std::vector<Vector3_Order<double>>& kpoints,
                           const SpinKMatrixMap& dft_vxc_band,
                           const SpinKMatrixMap& exchange_band,
                           const SpinKFrequencyMatrixMap& sigma_band,
                           const TFGrids& tfg,
                           const LibrpaOptions& opts,
                           const TaskControls& controls,
                           const std::function<void(OutputKind, const std::string&, int, int)>& emit)
{
    const int low = std::max(0, controls.i_state_low);
    const int high = std::min(band_reference.get_n_states(), controls.i_state_high);
    const int n = high - low;
    const int nk = band_reference.get_n_kpoints();
    const int ns = band_reference.get_n_spins();
    if (n <= 0 || nk <= 0) return;

    const auto frequencies = tfg.get_freq_nodes();
    std::vector<int> iks(static_cast<std::size_t>(nk));
    std::iota(iks.begin(), iks.end(), 0);
    std::vector<double> vxc_diag(static_cast<std::size_t>(ns * nk * n));
    std::vector<double> exx_diag(vxc_diag.size());
    std::vector<cplxdb> sigc_diag;
    sigc_diag.reserve(vxc_diag.size() * frequencies.size());

    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            const auto& vxc = dft_vxc_band.at(s).at(k);
            const auto& exx = exchange_band.at(s).at(k);
            for (int b = low; b < high; ++b)
            {
                const std::size_t idx = static_cast<std::size_t>((s * nk + k) * n + (b - low));
                vxc_diag[idx] = vxc(b, b).real();
                exx_diag[idx] = exx(b, b).real();
            }
            for (double freq : frequencies)
            {
                const auto& sc = sigma_band.at(s).at(k).at(freq);
                for (int b = low; b < high; ++b) sigc_diag.push_back(sc(b, b));
            }
        }

    std::vector<double> re_sc(vxc_diag.size()), im_sc(vxc_diag.size()), eqp(vxc_diag.size());
    std::vector<int> info(vxc_diag.size());
    gw_qp::solve_diagonal(band_reference, tfg, opts, sigc_diag, iks, nk, iks.data(), low, n,
                          vxc_diag.data(), exx_diag.data(), re_sc.data(), im_sc.data(),
                          eqp.data(), "SCGW iter-1 G0W0 band", info.data());

    std::vector<matrix> vxc_mat(static_cast<std::size_t>(ns));
    std::vector<cplxdb> corr(vxc_diag.size());
    for (int s = 0; s < ns; ++s)
    {
        vxc_mat[static_cast<std::size_t>(s)].create(nk, band_reference.get_n_states());
        vxc_mat[static_cast<std::size_t>(s)].zero_out();
        for (int k = 0; k < nk; ++k)
            for (int b = low; b < high; ++b)
            {
                const std::size_t idx = static_cast<std::size_t>((s * nk + k) * n + (b - low));
                vxc_mat[static_cast<std::size_t>(s)](k, b) = vxc_diag[idx];
                corr[idx] = cplxdb(re_sc[idx], im_sc[idx]);
            }
    }
    for (int s = 0; s < ns; ++s)
    {
        std::ostringstream table;
        qsgw::write_gw_band_spin_table(table, band_reference, kpoints, vxc_mat, exx_diag, corr, s,
                                       low, n);
        emit(OutputKind::GwBandIter1, table.str(), 1, s);
    }
}

}  // namespace

Task::Task(std::shared_ptr<TaskContext> dataset, const LibrpaOptions& opts, TaskControls controls)
    : dataset_(std::move(dataset)), options_(opts), controls_(std::move(controls))
{
}

void Task::output_text(OutputKind kind, const std::string& text, int iteration, int spin,
                       bool append) const
{
    if (sink_ && !text.empty()) sink_({kind, iteration, spin, append, text});
}

void Task::set_output(std::function<void(const TaskOutput&)> sink)
{
    sink_ = std::move(sink);
}

void Task::prepare()
{
    if (prepared_) return;
    const auto& opts = options_;
    const auto& dataset = dataset_;

    if (opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON)
        throw LIBRPA_RUNTIME_ERROR("SCGW requires replicated reference SCF eigenvectors (use_kpara_scf_eigvec = false)");

    if (dataset->pbc.kfrac_list.size() < dataset->pbc.kfrac_list_full.size() &&
        (controls_.expand_ibz || controls_.scgw_update_hartree))
    {
        collective_all_stage(
            dataset->comm_h, "SCGW IBZ source expansion",
            [&]
            {
                if (!enabled(opts.use_symmetry_exx) || !enabled(opts.use_symmetry_gw) ||
                    !enabled(opts.use_symmetry_rpa))
                    throw LIBRPA_RUNTIME_ERROR("SCGW IBZ expansion requires EXX/GW/RPA symmetry");
                dataset->initialize_symmetry(true);
                expanded_reference_ = expand_symmetry_meanfield(
                    dataset->mf, dataset->basis_wfc, dataset->pbc, dataset->symmetry_context);
                ibz_reference_ = dataset->mf;
            });
        const auto& full = expanded_reference_->meanfield;
        dataset->invalidate_compute_objects(false);
        dataset->mf = MeanField{};
        dataset->initialize_scf_dimension(full.get_n_spins(), full.get_n_kpoints(),
                                          full.get_n_bands(), full.get_n_aos(), full.get_n_spinor());
        dataset->mf = full;
        auto& pbc = dataset->pbc;
        pbc.klist = pbc.klist_full;
        pbc.kfrac_list = pbc.kfrac_list_full;
        pbc.weight_k.assign(static_cast<std::size_t>(full.get_n_kpoints()),
                            1.0 / static_cast<double>(full.get_n_kpoints()));
        pbc.k_to_kfull.resize(static_cast<std::size_t>(full.get_n_kpoints()));
        std::iota(pbc.k_to_kfull.begin(), pbc.k_to_kfull.end(), 0);
        pbc.kfull_to_k = pbc.k_to_kfull;
        pbc.kfull_to_k_relation.assign(static_cast<std::size_t>(full.get_n_kpoints()),
                                       KFullToKRelation::DIRECT);
        global::lib_printf_root(
            "SCGW: expanded %d paired IBZ source states to %d full-grid states\n",
            ibz_reference_->get_n_kpoints(), full.get_n_kpoints());
    }

    if (controls_.scgw_update_hartree)
    {
        collective_all_stage(
            dataset->comm_h, "SCGW Hartree geometry and Fourier convention",
            [&]
            {
                if (dataset->basis_convention.bloch_ratom != 0)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "SCGW Hartree requires native RI translation convention and bloch_ratom=0");
                const auto& pbc = dataset->pbc;
                const int nk = dataset->mf.get_n_kpoints();
                std::size_t mesh_size = 1;
                for (int period : pbc.period_array)
                {
                    if (period <= 0 || nk <= 0 || mesh_size > static_cast<std::size_t>(nk) / period)
                        throw LIBRPA_INVALID_ARGUMENT(
                            "SCGW Hartree requires a complete regular full-BZ SCF mesh");
                    mesh_size *= static_cast<std::size_t>(period);
                }
                if (mesh_size != static_cast<std::size_t>(nk) || pbc.klist.size() != mesh_size ||
                    pbc.kfrac_list.size() != mesh_size || pbc.kfrac_list_full.size() != mesh_size)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "SCGW Hartree requires a complete regular full-BZ SCF mesh");
                const bool has_gamma =
                    std::any_of(pbc.klist.begin(), pbc.klist.end(),
                                [](const auto& k) { return k.norm() < 1.0e-10; });
                if (!has_gamma)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "SCGW Hartree requires a Gamma-containing SCF mesh");
            });
    }

    if (!uses_libri_layout(opts.parallel_routing) &&
        opts.parallel_routing != LIBRPA_ROUTING_AUTO)
    {
        throw LIBRPA_RUNTIME_ERROR("SCGW requires parallel_routing=libri, libgdla, or auto");
    }
    prepared_ = true;
}

void Task::set_input(TaskInput input)
{
    if (ran_) throw LIBRPA_RUNTIME_ERROR("Cannot replace input after an SCGW run");
    input_set_ = false;
    input_ = std::move(input);

    double normalization[2]{input_.inplane_area_bohr2, input_.auxiliary_monopole_norm_squared};
    dataset_->comm_h.bcast(normalization, 2, 0);
    input_.inplane_area_bohr2 = normalization[0];
    input_.auxiliary_monopole_norm_squared = normalization[1];

    if (controls_.scgw_update_hartree)
    {
#if !defined(LIBRPA_LIBRI_HAS_HARTREE) && !defined(LIBRPA_USE_LIBGDLA)
        throw LIBRPA_INVALID_ARGUMENT("SCGW Hartree feedback requires LibRI or LibGDLA Hartree support");
#else
        const auto& comm = dataset_->comm_h;
        const auto& aux =
            enabled(options_.use_shrink_abfs) ? dataset_->basis_aux_shrink : dataset_->basis_aux;
        collective_root_stage(
            comm, "SCGW Hartree input",
            [&]
            {
                if (!input_.hartree_coulomb_q0 || !input_.hartree_cs_raw ||
                    input_.hartree_cs_raw->data_libri.empty())
                    throw LIBRPA_INVALID_ARGUMENT(
                        "SCGW Hartree requires a dedicated G0=0 q0 metric and unwrapped Cs on root");
                const auto& v = *input_.hartree_coulomb_q0;
                if (v.nr() != static_cast<int>(aux.nb_total) || v.nc() != v.nr())
                    throw LIBRPA_INVALID_ARGUMENT(
                        "SCGW Hartree metric does not match the selected auxiliary basis");
            });

        const int naux = static_cast<int>(aux.nb_total);
        Matz metric(naux, naux, MAJOR::ROW);
        if (comm.is_root())
            for (int i = 0; i != naux; ++i)
                for (int j = 0; j != naux; ++j) metric(i, j) = (*input_.hartree_coulomb_q0)(i, j);
        comm.bcast(metric.ptr(), metric.size(), 0);
        input_.hartree_coulomb_q0 = std::move(metric);

        using RawBlock = std::tuple<int, libri_types<int, int>::TAC, RI::Tensor<double>>;
        std::vector<RawBlock> source;
        if (comm.is_root())
            for (const auto& i : input_.hartree_cs_raw->data_libri)
                for (const auto& jr : i.second) source.emplace_back(i.first, jr.first, jr.second);
        int count = static_cast<int>(source.size());
        comm.bcast(&count, 1, 0);
        if (!comm.is_root()) input_.hartree_cs_raw.emplace();
        input_.hartree_cs_raw->use_libri = true;
        for (int block = 0; block != count; ++block)
        {
            int header[8]{};
            if (comm.is_root())
            {
                const auto& key = std::get<1>(source[block]);
                const auto& tensor = std::get<2>(source[block]);
                header[0] = std::get<0>(source[block]);
                header[1] = key.first;
                for (int d = 0; d != 3; ++d) header[2 + d] = key.second[d];
                for (int d = 0; d != 3; ++d) header[5 + d] = static_cast<int>(tensor.shape[d]);
            }
            comm.bcast(header, 8, 0);
            RI::Tensor<double> tensor({static_cast<std::size_t>(header[5]),
                                       static_cast<std::size_t>(header[6]),
                                       static_cast<std::size_t>(header[7])});
            if (comm.is_root())
                std::copy(std::get<2>(source[block]).ptr(),
                          std::get<2>(source[block]).ptr() + tensor.data->size(), tensor.ptr());
            comm.bcast(tensor.ptr(), tensor.data->size(), 0);
            if (!comm.is_root())
                input_.hartree_cs_raw
                    ->data_libri[header[0]][{header[1], {header[2], header[3], header[4]}}] =
                    std::move(tensor);
        }
#endif
    }
    input_set_ = true;
}

void Task::run()
{
    if (ran_) throw LIBRPA_RUNTIME_ERROR("An SCGW task can run only once");
    prepare();
    if (!input_set_) throw LIBRPA_RUNTIME_ERROR("SCGW numerical input is missing");
    ran_ = true;

    using namespace librpa_int::global;
    const auto& dataset = dataset_;
    const auto& opts = options_;
    const bool compute_band = dataset->mf_band.get_n_kpoints() > 0;
    const std::string mode_tag = controls_.scgw_update_w ? "scgw" : "scgw0";
    const auto emit = [&](OutputKind kind, const std::string& text, int iteration, int spin)
    { output_text(kind, text, iteration, spin); };

    profiler.start("scgw", "Dyson self-consistent GW calculation");

    // Ensure MeanField's interacting propagator hook is cleared when run() exits
    struct ScopedClearPropagator
    {
        MeanField& mf;
        ~ScopedClearPropagator() noexcept { mf.clear_interacting_propagator(); }
    } clear_prop_guard{dataset->mf};
    dataset->mf.clear_interacting_propagator();

    collective_root_stage(dataset->comm_h, "SCGW reference validation",
                          [&]
                          {
                              prepare_scgw_symmetry_context(*dataset, opts);
                              validate_scgw_reference(*dataset, compute_band, opts);
                          });

    const MeanField reference = dataset->mf;
    const double capacity_factor =
        2.0 / static_cast<double>(reference.get_n_spins() * reference.get_n_spinor());
    const double target_electrons =
        qsgw::physical_electron_count(reference, dataset->pbc.weight_k);
    const qsgw::OccupationResult initial_occ =
        qsgw::analyze_qsgw_occupations(reference, dataset->pbc.weight_k, target_electrons);
    const SpinKMatrixMap reference_hamiltonian = qsgw::build_reference_hamiltonian(reference);

    std::optional<MeanField> band_reference;
    SpinKMatrixMap band_reference_hamiltonian;
    if (compute_band)
    {
        dataset->mf_band.get_efermi() = reference.get_efermi();
        band_reference = dataset->mf_band;
        band_reference_hamiltonian = qsgw::build_reference_hamiltonian(*band_reference);
    }

    // Capture DFT reference density D_0 before attaching any Dyson propagator (FHI-aims hartree_pot0)
    const auto hartree_reference_density =
        controls_.scgw_update_hartree ? dataset->build_hartree_density() : std::vector<Matz>{};

    SpinKMatrixMap dft_vxc;
    SpinKMatrixMap dft_vxc_band;
    collective_root_stage(
        dataset->comm_h, "SCGW Vxc projection",
        [&]
        {
            const auto& source_ref = ibz_reference_ ? *ibz_reference_ : reference;
            for (int spin = 0; spin < source_ref.get_n_spins(); ++spin)
                for (int k = 0; k < source_ref.get_n_kpoints(); ++k)
                    dft_vxc[spin][k] = qsgw::prepare_vxc_in_fixed_state_basis(
                        input_.vxc.at(spin).at(k), input_.vxc_basis, source_ref, spin, k);
            if (expanded_reference_)
            {
                const auto source_vxc = dft_vxc;
                dft_vxc.clear();
                for (int spin = 0; spin < reference.get_n_spins(); ++spin)
                    for (int k = 0; k < reference.get_n_kpoints(); ++k)
                    {
                        auto block =
                            source_vxc.at(spin).at(expanded_reference_->source_k[k]).copy();
                        if (expanded_reference_->antiunitary[k])
                            for (std::size_t i = 0; i < block.size(); ++i)
                                block.ptr()[i] = std::conj(block.ptr()[i]);
                        dft_vxc[spin][k] = std::move(block);
                    }
            }
            if (compute_band)
                for (int spin = 0; spin < band_reference->get_n_spins(); ++spin)
                    for (int k = 0; k < band_reference->get_n_kpoints(); ++k)
                        dft_vxc_band[spin][k] = qsgw::prepare_vxc_in_fixed_state_basis(
                            input_.vxc_band.at(spin).at(k), input_.vxc_basis, *band_reference, spin,
                            k);
        });

    const auto bvk_remap = (compute_band || controls_.scgw_update_hartree)
                               ? qsgw::build_qsgw_band_bvk_remap(dataset->atoms, dataset->pbc,
                                                                 opts.option_bvk_remap)
                               : AtomPairBvKRemap<atom_t>{};

    HartreeKernel hartree_kernel;
    if (controls_.scgw_update_hartree && opts.parallel_routing == LIBRPA_ROUTING_LIBGDLA)
    {
        const auto& aux =
            enabled(opts.use_shrink_abfs) ? dataset->basis_aux_shrink : dataset->basis_aux;
        hartree_kernel = prepare_qsgw_hartree(
            dataset->basis_wfc, aux, *input_.hartree_cs_raw, *input_.hartree_coulomb_q0,
            dataset->pbc, dataset->comm_h, opts.use_gpu == LIBRPA_SWITCH_ON);
    }
    if (controls_.scgw_update_hartree && (!dataset->comm_h.is_root() || hartree_kernel))
    {
        input_.hartree_cs_raw.reset();
        release_free_mem();
    }

    double density_delta_frobenius = 0.0;
    const auto evaluate_hartree = [&](std::vector<Matz> density) -> qsgw::HartreeGrid
    {
        double norm2 = 0.0;
        for (std::size_t k = 0; k != density.size(); ++k)
            for (std::size_t n = 0; n != density[k].size(); ++n)
            {
                density[k].ptr()[n] -= hartree_reference_density[k].ptr()[n];
                norm2 += std::norm(density[k].ptr()[n]);
            }
        density_delta_frobenius = std::sqrt(norm2);
        if (hartree_kernel) return hartree_kernel(density);
        Cs_LRI unique_cs;
        unique_cs.use_libri = true;
        if (dataset->comm_h.is_root()) unique_cs = *input_.hartree_cs_raw;
        const auto& aux =
            enabled(opts.use_shrink_abfs) ? dataset->basis_aux_shrink : dataset->basis_aux;
        return compute_hartree_ao_k(dataset->basis_wfc, aux, unique_cs, *input_.hartree_coulomb_q0,
                                    dataset->pbc, density, dataset->comm_h, nullptr, bvk_remap,
                                    opts.parallel_routing, opts.use_gpu == LIBRPA_SWITCH_ON);
    };

    // Initialize fixed minimax time-frequency grid and logarithmic pole transform
    dataset->initialize_tfgrids(opts);
    if (!dataset->tfg.has_time_grids())
        throw LIBRPA_RUNTIME_ERROR("SCGW requires a space-time grid with time nodes (tfgrids_type = minimax)");
    const auto freq_nodes = dataset->tfg.get_freq_nodes();
    const auto freq_weights = dataset->tfg.get_freq_weights();
    const auto time_nodes = dataset->tfg.get_time_nodes();
    const auto time_weights = dataset->tfg.get_time_weights();

    PoleFitTransform pole_transform(dataset->tfg, controls_.scgw_n_poles);
    std::shared_ptr<DysonPropagatorState> current_prop;
    double current_mu_ha = std::isfinite(reference.get_efermi())
                               ? reference.get_efermi()
                               : initial_occ.chemical_potential;

    const bool use_inner_hf = controls_.scgw_hf_inner;
    const bool use_inner_hartree =
        controls_.scgw_update_hartree && (controls_.scgw_hartree_inner || use_inner_hf);
    const bool use_inner_loop = use_inner_hartree || use_inner_hf;

    collective_root_stage(
        dataset->comm_h, "SCGW startup FT diagnostic and trace header",
        [&]
        {
            const double ft_err = pole_transform.test_ft_on_meanfield(reference, current_mu_ha);
            lib_printf(
                "SCGW (%s): nfreq=%zu npoles=%zu mixer=%s beta=%.4f update_w=%s update_hartree=%s "
                "hartree_inner=%s hf_inner=%s fix_mu=%s cut_mode=%d unocc_keep=%d\n",
                mode_tag.c_str(), freq_nodes.size(), pole_transform.poles().size(),
                controls_.scgw_mixer.c_str(), controls_.scgw_mixing_beta,
                controls_.scgw_update_w ? "true" : "false",
                controls_.scgw_update_hartree ? "true" : "false",
                use_inner_hartree ? "true" : "false",
                use_inner_hf ? "true" : "false",
                controls_.scgw_fix_mu ? "true" : "false",
                controls_.scgw_cut_mode, controls_.scgw_unoccupied_keep);
            lib_printf("SCGW startup test_FT max|Delta G_fit - Delta G_exact| = %.6e\n", ft_err);
            if (gw_optics(opts).head && controls_.scgw_update_w)
            {
                lib_printf(
                    LIBRPA_VERBOSE_WARN,
                    "Warning: replace_w_head=true with scgw_update_w=true uses the initial KS "
                    "transition-dipole head/wing approximation rather than bare-vertex W\n");
            }
            current_prop =
                build_noninteracting_propagator(reference, dataset->pbc.weight_k, time_nodes);

            std::ostringstream hdr;
            hdr << "# iter mode mu_eV electrons ne_err error_on_G max_dG max_dP "
                   "max_dSigma_stat_eV max_dSigma_c_eV eff_gap_eV min_occ_eig max_occ_eig "
                   "p_quad_diff dvh_max_eV converged\n";
            hdr << std::scientific << std::setprecision(10)
                << 0 << ' ' << mode_tag << ' ' << current_mu_ha * HA2EV << ' '
                << target_electrons << ' ' << 0.0 << ' ' << 0.0 << ' ' << 0.0 << ' ' << 0.0 << ' '
                << 0.0 << ' ' << 0.0 << ' ' << initial_occ.gap * HA2EV << ' ' << 0.0 << ' ' << 1.0
                << ' ' << 0.0 << ' ' << 0.0 << ' ' << 0 << '\n';
            output_text(OutputKind::Iterations, hdr.str(), 0, 0, false);

            if (controls_.scgw_update_hartree || use_inner_hf)
            {
                output_text(OutputKind::Hartree,
                            "iteration,inner_steps,inner_residual_eV,density_delta_frobenius,"
                            "grid_dvh_max_eV,band_dvh_max_eV\n",
                            0, 0, false);
            }
        });

    qsgw::HamiltonianCutOptions cut_options;
    cut_options.unoccupied_keep = controls_.scgw_unoccupied_keep;
    cut_options.mode = qsgw::hamiltonian_cut_mode_from_int(controls_.scgw_cut_mode);
    cut_options.shift_ha = controls_.scgw_cut_shift_ha;
    cut_options.spinor_pt = qsgw::has_spinor_pt(reference, dataset->symmetry_context);
    const bool has_cut = cut_options.mode != qsgw::HamiltonianCutMode::Uncut;

    SpinKMatrixMap current_h_hf = reference_hamiltonian;
    std::vector<std::vector<int>> grid_active_limits(
        static_cast<std::size_t>(reference.get_n_spins()),
        std::vector<int>(static_cast<std::size_t>(reference.get_n_kpoints()),
                         reference.get_n_bands()));
    if (has_cut && dataset->comm_h.is_root())
    {
        current_h_hf =
            qsgw::apply_hamiltonian_cut(current_h_hf, reference_hamiltonian, reference, cut_options);
        for (int s = 0; s < reference.get_n_spins(); ++s)
            for (int k = 0; k < reference.get_n_kpoints(); ++k)
                grid_active_limits[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)] =
                    qsgw::active_band_count(reference, s, k, cut_options,
                                            &reference_hamiltonian.at(s).at(k));
    }
    SpinKMatrixMap current_h_xc = current_h_hf;
    SpinKFrequencyMatrixMap current_sigma_c;
    SpinKMatrixMap current_band_h_hf = band_reference_hamiltonian;
    SpinKFrequencyMatrixMap current_band_sigma_c;
    qsgw::HartreeGrid hartree_mesh;
    SpinKMatrixMap delta_hartree, delta_hartree_band;
    if (dataset->comm_h.is_root())
    {
        const int nb = reference.get_n_bands();
        for (int s = 0; s < reference.get_n_spins(); ++s)
            for (int k = 0; k < reference.get_n_kpoints(); ++k)
            {
                if (controls_.scgw_update_hartree)
                    delta_hartree[s].emplace(k, Matz(nb, nb, MAJOR::ROW));
                const int act =
                    grid_active_limits[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
                for (double f : freq_nodes)
                    current_sigma_c[s][k].emplace(f, Matz(act, act, MAJOR::ROW));
            }
    }

    ScgwSelfEnergyPulayMixer pulay_mixer(controls_.scgw_mixing_beta);

    bool converged = false;
    int starting_iteration = 0;
    int completed_iterations = 0;
    if (controls_.scgw_restart_file != "none")
    {
        collective_root_stage(
            dataset->comm_h, "SCGW restart checkpoint load",
            [&]
            {
                starting_iteration = read_scgw_checkpoint(
                    controls_.scgw_restart_file, reference, freq_nodes,
                    controls_.scgw_update_hartree, current_mu_ha, current_h_xc, current_h_hf,
                    current_sigma_c, delta_hartree, hartree_mesh);
                DysonStepResult restored_dyson = solve_dyson_step(
                    current_h_hf, current_sigma_c, pole_transform, dataset->pbc.weight_k,
                    capacity_factor, target_electrons, current_mu_ha, controls_.scgw_fix_mu,
                    1.0e-10, has_cut, /*compute_tau=*/true);
                current_prop = restored_dyson.propagator;
                current_mu_ha = restored_dyson.diagnostics.chemical_potential_ha;
                lib_printf(
                    "SCGW (%s) restored completed iteration %d from %s (mu=%.6f eV, N=%.8f, "
                    "eff_gap=%.4f eV)\n",
                    mode_tag.c_str(), starting_iteration, controls_.scgw_restart_file.c_str(),
                    current_mu_ha * HA2EV, restored_dyson.diagnostics.electron_count,
                    restored_dyson.diagnostics.effective_gap_ha * HA2EV);
            });
        dataset->comm_h.bcast(&starting_iteration, 1, 0);
        completed_iterations = starting_iteration;
    }

    for (int iteration = starting_iteration + 1; iteration <= controls_.scgw_max_iter; ++iteration)
    {
        completed_iterations = iteration;
        const double iter_start = MPI_Wtime();

        // Install the active Dyson propagator for iteration >= 2 (iteration 1 uses exact DFT G_0)
        if (iteration > 1)
        {
            dataset->mf.clear_interacting_propagator();
            broadcast_dyson_propagator(current_prop, dataset->comm_h, false);
            dataset->mf.set_interacting_propagator(current_prop);
        }
        else
        {
            dataset->mf.clear_interacting_propagator();
        }

        double grid_dvh_max_ev = 0.0;
        double band_dvh_max_ev = 0.0;
        if (controls_.scgw_update_hartree && !use_inner_hartree)
        {
            hartree_mesh = evaluate_hartree(dataset->build_hartree_density());
            delta_hartree =
                qsgw::project_hartree_root(hartree_mesh, reference, dataset->comm_h, false);
            collective_root_stage(
                dataset->comm_h, "SCGW Delta Hartree projection",
                [&]
                {
                    grid_dvh_max_ev = max_active_abs_ev(
                        delta_hartree, reference_hamiltonian, reference, cut_options);
                    if (compute_band && iteration == 1)
                    {
                        const auto path = interpolate_hartree(dataset->basis_wfc, dataset->pbc,
                                                              hartree_mesh, dataset->kfrac_band_list,
                                                              bvk_remap);
                        delta_hartree_band = qsgw::project_hartree(path, *band_reference, false);
                        for (const auto& [s, by_k] : delta_hartree_band)
                            for (const auto& [k, m] : by_k)
                                for (std::size_t idx = 0; idx < m.size(); ++idx)
                                    band_dvh_max_ev =
                                        std::max(band_dvh_max_ev, std::abs(m.ptr()[idx]) * HA2EV);
                    }
                });
        }

        dataset->invalidate_compute_objects(true);
        if (enabled(opts.use_symmetry_exx) || enabled(opts.use_symmetry_gw) ||
            enabled(opts.use_symmetry_rpa))
        {
            dataset->initialize_symmetry(true);
        }

        const bool cache_w0 = !controls_.scgw_update_w && iteration == starting_iteration + 1;
        const bool reuse_w0 = !controls_.scgw_update_w && iteration > starting_iteration + 1;
        dataset->build_sigma(opts, cache_w0, reuse_w0);
        if (!dataset->p_exx || !dataset->p_g0w0)
            throw LIBRPA_RUNTIME_ERROR("SCGW failed to build live EXX/Sigma real-space objects");

        {
            qsgw::ScopedReferenceEigenvectors fixed_basis_projection(dataset->mf, reference);
            dataset->p_exx->build_KS_kgrid_blacs(dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON);
            dataset->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(
                dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON, SigmaRetention::Full);
        }

        SpinKFrequencyMatrixMap raw_sigma_c = collect_sigma_root(
            *dataset->p_g0w0, reference, freq_nodes, dataset->comm_h,
            has_cut ? &grid_active_limits : nullptr);
        SpinKMatrixMap raw_exchange;
        collective_root_stage(dataset->comm_h, "SCGW EXX collection",
                              [&] { raw_exchange = copy_exx_root(*dataset->p_exx, reference); });

        SpinKFrequencyMatrixMap raw_band_sigma_c;
        SpinKMatrixMap raw_band_exchange;
        if (compute_band && iteration == 1)
        {
            dataset->p_exx->reset_kspace();
            dataset->p_g0w0->reset_kspace();
            dataset->p_exx->build_KS_band_blacs(
                band_reference->get_eigenvectors(), dataset->kfrac_band_list, bvk_remap,
                dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON);
            dataset->p_g0w0->build_sigc_matrix_KS_band_blacs(
                band_reference->get_eigenvectors(), dataset->kfrac_band_list, bvk_remap,
                dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON, nullptr, SigmaRetention::Full);
            raw_band_sigma_c =
                collect_sigma_root(*dataset->p_g0w0, *band_reference, freq_nodes, dataset->comm_h);
            collective_root_stage(
                dataset->comm_h, "SCGW band EXX collection",
                [&] { raw_band_exchange = copy_exx_root(*dataset->p_exx, *band_reference); });
        }
        // Release distributed k-space Sigma^c/EXX buffers before root Dyson/DIIS work
        dataset->p_g0w0->reset_kspace();
        dataset->p_exx->reset_kspace();

        if (iteration == 1 && compute_band && controls_.scgw_output_qp)
        {
            collective_root_stage(
                dataset->comm_h, "SCGW iter-1 G0W0 band baseline",
                [&]
                {
                    write_iter1_g0w0_band(*band_reference, dataset->kfrac_band_list, dft_vxc_band,
                                          raw_band_exchange, raw_band_sigma_c, dataset->tfg, opts,
                                          controls_, emit);
                    if (controls_.scgw_max_iter > 1)
                    {
                        raw_band_sigma_c.clear();
                        raw_band_exchange.clear();
                    }
                });
        }

        int converged_flag = 0;
        DysonStepResult unmixed_dyson;
        PropagatorResidual g_res{};
        SelfEnergyResidual se_res{};
        double max_se_ev = 0.0;
        SpinKMatrixMap target_h_xc;
        SpinKFrequencyMatrixMap target_sigma_c;

        collective_root_stage(
            dataset->comm_h, "SCGW unmixed Dyson check and outer mixing",
            [&]
            {
                double h_skew = 0.0;
                SpinKMatrixMap raw_h_xc = assemble_static_hf_hamiltonian(
                    reference_hamiltonian, dft_vxc, raw_exchange, nullptr, &h_skew);
                SpinKMatrixMap raw_h_hf = assemble_static_hf_hamiltonian(
                    reference_hamiltonian, dft_vxc, raw_exchange,
                    controls_.scgw_update_hartree ? &delta_hartree : nullptr, &h_skew);
                raw_exchange.clear();
                SpinKFrequencyMatrixMap eff_sigma_c = std::move(raw_sigma_c);
                if (has_cut)
                {
                    raw_h_xc = qsgw::apply_hamiltonian_cut(raw_h_xc, reference_hamiltonian,
                                                           reference, cut_options);
                    raw_h_hf = qsgw::apply_hamiltonian_cut(raw_h_hf, reference_hamiltonian,
                                                           reference, cut_options);
                    apply_sigma_subspace_cut(eff_sigma_c, reference_hamiltonian, reference,
                                             cut_options);
                }

                // 1. Solve UNMIXED Dyson equation to measure true unmixed error_on_G and N_e(mu)
                unmixed_dyson = solve_dyson_step(
                    raw_h_hf, eff_sigma_c, pole_transform, dataset->pbc.weight_k, capacity_factor,
                    target_electrons, current_mu_ha, controls_.scgw_fix_mu, 1.0e-10, has_cut);

                g_res = measure_propagator_residual(*current_prop, *unmixed_dyson.propagator,
                                                    time_weights);
                se_res = measure_self_energy_residual(current_h_hf, current_sigma_c, raw_h_hf,
                                                      eff_sigma_c);
                if (use_inner_loop)
                {
                    // Release unmixed propagator before DIIS and inner Hartree to save peak RAM.
                    unmixed_dyson.propagator.reset();
                }

                max_se_ev = se_res.max_total_ha * HA2EV;
                const bool g_ok = g_res.tau_weighted_l2 < controls_.scgw_convergence_tolerance_g;
                const bool se_ok = max_se_ev < controls_.scgw_convergence_tolerance_ev;
                if (iteration >= controls_.scgw_min_iter && g_ok &&
                    (controls_.scgw_mixer == "linear_g" || se_ok))
                {
                    converged_flag = 1;
                }

                if (!use_inner_loop)
                {
                    // Outer-only update (identical to single-level mixing)
                    if (converged_flag)
                    {
                        current_h_xc = std::move(raw_h_xc);
                        current_h_hf = std::move(raw_h_hf);
                        current_sigma_c = std::move(eff_sigma_c);
                        current_prop = unmixed_dyson.propagator;
                        current_mu_ha = unmixed_dyson.diagnostics.chemical_potential_ha;
                    }
                    else if (controls_.scgw_mixer == "linear_g")
                    {
                        current_prop = mix_propagator_linear(*current_prop, *unmixed_dyson.propagator,
                                                             controls_.scgw_mixing_beta);
                        current_mu_ha = unmixed_dyson.diagnostics.chemical_potential_ha;
                        current_h_xc = std::move(raw_h_xc);
                        current_h_hf = std::move(raw_h_hf);
                        current_sigma_c = std::move(eff_sigma_c);
                    }
                    else
                    {
                        SpinKMatrixMap mixed_h;
                        SpinKFrequencyMatrixMap mixed_sc;
                        if (controls_.scgw_mixer == "diis_sigma")
                        {
                            pulay_mixer.advance(current_h_hf, current_sigma_c, raw_h_hf,
                                                eff_sigma_c, freq_nodes, mixed_h, mixed_sc);
                        }
                        else
                        {
                            mix_self_energy_linear(current_h_hf, current_sigma_c, raw_h_hf,
                                                   eff_sigma_c, controls_.scgw_mixing_beta, mixed_h,
                                                   mixed_sc);
                        }
                        DysonStepResult mixed_dyson = solve_dyson_step(
                            mixed_h, mixed_sc, pole_transform, dataset->pbc.weight_k,
                            capacity_factor, target_electrons,
                            unmixed_dyson.diagnostics.chemical_potential_ha, controls_.scgw_fix_mu,
                            1.0e-10, has_cut);
                        current_h_hf = std::move(mixed_h);
                        current_sigma_c = std::move(mixed_sc);
                        current_prop = mixed_dyson.propagator;
                        current_mu_ha = mixed_dyson.diagnostics.chemical_potential_ha;
                    }
                }
                else
                {
                    // Separate outer non-local/dynamic self-energy mixing from inner static
                    // electrostatic/HF equilibration so outer DIIS history never double-counts
                    // inner-equilibrated potentials.
                    if (converged_flag || controls_.scgw_mixer == "linear_g")
                    {
                        target_h_xc = std::move(raw_h_xc);
                        target_sigma_c = std::move(eff_sigma_c);
                    }
                    else if (use_inner_hf)
                    {
                        if (iteration == 1)
                        {
                            // At iteration 1 current_sigma_c is still the zero placeholder while
                            // the inner HF loop applies full unit-weight Fock exchange
                            // (Sigma^x[P] - V_xc). Seed target_sigma_c with full unit-weight
                            // G0W0 correlation Sigma^c_1 so exchange and correlation remain
                            // balanced from iteration 1, and start outer DIIS at iteration >= 2.
                            target_sigma_c = std::move(eff_sigma_c);
                            pulay_mixer.reset();
                        }
                        else
                        {
                            SpinKMatrixMap dummy_h;
                            if (controls_.scgw_mixer == "diis_sigma")
                            {
                                pulay_mixer.advance(reference_hamiltonian, current_sigma_c,
                                                    reference_hamiltonian, eff_sigma_c, freq_nodes,
                                                    dummy_h, target_sigma_c);
                            }
                            else
                            {
                                mix_self_energy_linear(reference_hamiltonian, current_sigma_c,
                                                       reference_hamiltonian, eff_sigma_c,
                                                       controls_.scgw_mixing_beta, dummy_h,
                                                       target_sigma_c);
                            }
                            if (has_cut)
                                apply_sigma_subspace_cut(target_sigma_c, reference_hamiltonian,
                                                         reference, cut_options);
                        }
                        target_h_xc = std::move(raw_h_xc);
                    }
                    else
                    {
                        if (controls_.scgw_mixer == "diis_sigma")
                        {
                            pulay_mixer.advance(current_h_xc, current_sigma_c, raw_h_xc,
                                                eff_sigma_c, freq_nodes, target_h_xc,
                                                target_sigma_c);
                        }
                        else
                        {
                            mix_self_energy_linear(current_h_xc, current_sigma_c, raw_h_xc,
                                                   eff_sigma_c, controls_.scgw_mixing_beta,
                                                   target_h_xc, target_sigma_c);
                        }
                        if (has_cut)
                        {
                            target_h_xc = qsgw::apply_hamiltonian_cut(
                                target_h_xc, reference_hamiltonian, reference, cut_options);
                            apply_sigma_subspace_cut(target_sigma_c, reference_hamiltonian,
                                                     reference, cut_options);
                        }
                    }
                }
            });

        dataset->comm_h.bcast(&converged_flag, 1, 0);

        int inner_steps_taken = 0;
        double inner_final_res_ev = 0.0;
        double inner_elapsed_s = 0.0;
        if (use_inner_loop)
        {
            const double inner_start = MPI_Wtime();
            const double eff_inner_tol_ev = std::min(
                controls_.scgw_hartree_tol_ev, 0.05 * controls_.scgw_convergence_tolerance_ev);

            qsgw::HartreeMixer inner_vh_mixer;
            ScgwSelfEnergyPulayMixer inner_hf_mixer(0.25, 10);
            qsgw::HartreeGrid trial_vh_ao;
            SpinKMatrixMap trial_vh_ks;
            SpinKMatrixMap trial_h_hf;
            DysonStepResult accepted_dyson;
            double inner_mu_ha = 0.0;
            double step_tol_ev = eff_inner_tol_ev;

            collective_root_stage(
                dataset->comm_h, "SCGW inner static loop init",
                [&]
                {
                    trial_vh_ao = hartree_mesh;
                    trial_vh_ks = delta_hartree;
                    trial_h_hf = controls_.scgw_update_hartree
                                     ? add_static_with_cut(target_h_xc, trial_vh_ks,
                                                           reference_hamiltonian, reference,
                                                           cut_options)
                                     : target_h_xc;
                    inner_mu_ha = unmixed_dyson.diagnostics.chemical_potential_ha;
                    if (use_inner_hf && !converged_flag && iteration < controls_.scgw_max_iter)
                    {
                        // Eisenstat-Walker adaptive inner HF tolerance: avoid spending dozens of
                        // full EXX evaluations polishing H_HF to 1e-6 eV while outer Sigma^c still
                        // carries an O(1-10 eV) residual, while tightening to eff_inner_tol_ev as
                        // max_se_ev -> 0 and at convergence.
                        step_tol_ev =
                            std::clamp(5.0e-4 * max_se_ev, eff_inner_tol_ev, 5.0e-3);
                    }
                });

            for (int istep = 1; istep <= controls_.scgw_hartree_max_iter; ++istep)
            {
                inner_steps_taken = istep;
                std::shared_ptr<DysonPropagatorState> trial_prop;
                collective_root_stage(
                    dataset->comm_h, "SCGW inner Dyson step",
                    [&]
                    {
                        DysonStepResult trial_dyson = solve_dyson_step(
                            trial_h_hf, target_sigma_c, pole_transform, dataset->pbc.weight_k,
                            capacity_factor, target_electrons, inner_mu_ha, controls_.scgw_fix_mu,
                            1.0e-10, has_cut, /*compute_tau=*/false);
                        inner_mu_ha = trial_dyson.diagnostics.chemical_potential_ha;
                        trial_prop = trial_dyson.propagator;
                    });

                broadcast_dyson_propagator(trial_prop, dataset->comm_h, true);
                dataset->mf.set_interacting_propagator(trial_prop);

                qsgw::HartreeGrid out_vh_ao;
                SpinKMatrixMap out_vh_ks;
                if (controls_.scgw_update_hartree)
                {
                    out_vh_ao = evaluate_hartree(dataset->build_hartree_density());
                    out_vh_ks =
                        qsgw::project_hartree_root(out_vh_ao, reference, dataset->comm_h, false);
                }

                SpinKMatrixMap out_exx;
                if (use_inner_hf)
                {
                    dataset->build_exx(opts);
                    {
                        qsgw::ScopedReferenceEigenvectors fixed_proj(dataset->mf, reference);
                        dataset->p_exx->build_KS_kgrid_blacs(dataset->blacs_h,
                                                             opts.use_gpu == LIBRPA_SWITCH_ON);
                    }
                    collective_root_stage(
                        dataset->comm_h, "SCGW inner EXX collection",
                        [&] { out_exx = copy_exx_root(*dataset->p_exx, reference); });
                }

                int inner_accepted = 0;
                collective_root_stage(
                    dataset->comm_h, "SCGW inner static residual and mixing",
                    [&]
                    {
                        if (controls_.scgw_update_hartree && trial_vh_ao.empty())
                        {
                            for (const auto& [k, m] : out_vh_ao)
                                trial_vh_ao.emplace(k, Matz(m.nr(), m.nc(), m.major()));
                        }
                        else if (controls_.scgw_update_hartree)
                        {
                            // Match backend major layout (COL vs ROW) after checkpoint restart.
                            for (const auto& [k, m] : out_vh_ao)
                            {
                                auto& t = trial_vh_ao.at(k);
                                if (t.major() != m.major())
                                {
                                    Matz conv(t.nr(), t.nc(), m.major());
                                    for (int r = 0; r < t.nr(); ++r)
                                        for (int c = 0; c < t.nc(); ++c) conv(r, c) = t(r, c);
                                    t = std::move(conv);
                                }
                            }
                        }
                        if (!use_inner_hf)
                        {
                            const double err_ao_ev =
                                qsgw::hartree_error(trial_vh_ao, out_vh_ao) * HA2EV;
                            const double err_ks_ev = max_active_diff_ev(
                                trial_vh_ks, out_vh_ks, reference_hamiltonian, reference,
                                cut_options);
                            inner_final_res_ev = std::max(err_ao_ev, err_ks_ev);
                            const bool reach_end = (istep == controls_.scgw_hartree_max_iter);
                            if (inner_final_res_ev <= eff_inner_tol_ev || reach_end)
                            {
                                if (inner_final_res_ev > eff_inner_tol_ev)
                                    lib_printf(
                                        LIBRPA_VERBOSE_WARN,
                                        "Warning: SCGW inner Hartree loop reached max_iter=%d with "
                                        "res=%.3e eV > %.3e eV\n",
                                        controls_.scgw_hartree_max_iter, inner_final_res_ev,
                                        eff_inner_tol_ev);
                                hartree_mesh = std::move(out_vh_ao);
                                delta_hartree = std::move(out_vh_ks);
                                trial_h_hf = add_static_with_cut(
                                    target_h_xc, delta_hartree, reference_hamiltonian, reference,
                                    cut_options);
                                accepted_dyson = solve_dyson_step(
                                    trial_h_hf, target_sigma_c, pole_transform,
                                    dataset->pbc.weight_k, capacity_factor, target_electrons,
                                    inner_mu_ha, controls_.scgw_fix_mu, 1.0e-10, has_cut);
                                inner_accepted = 1;
                            }
                            else
                            {
                                trial_vh_ao = inner_vh_mixer.advance(trial_vh_ao, out_vh_ao);
                            }
                        }
                        else
                        {
                            SpinKMatrixMap out_h_xc = assemble_static_hf_hamiltonian(
                                reference_hamiltonian, dft_vxc, out_exx, nullptr, nullptr);
                            if (has_cut)
                                out_h_xc = qsgw::apply_hamiltonian_cut(
                                    out_h_xc, reference_hamiltonian, reference, cut_options);
                            SpinKMatrixMap out_h_hf =
                                controls_.scgw_update_hartree
                                    ? add_static_with_cut(out_h_xc, out_vh_ks,
                                                          reference_hamiltonian, reference,
                                                          cut_options)
                                    : out_h_xc;
                            inner_final_res_ev = max_active_diff_ev(
                                trial_h_hf, out_h_hf, reference_hamiltonian, reference,
                                cut_options);
                            const bool reach_end = (istep == controls_.scgw_hartree_max_iter);
                            if (inner_final_res_ev <= step_tol_ev || reach_end)
                            {
                                if (inner_final_res_ev > step_tol_ev)
                                    lib_printf(
                                        LIBRPA_VERBOSE_WARN,
                                        "Warning: SCGW inner HF loop reached max_iter=%d with "
                                        "res=%.3e eV > %.3e eV\n",
                                        controls_.scgw_hartree_max_iter, inner_final_res_ev,
                                        step_tol_ev);
                                if (controls_.scgw_update_hartree)
                                {
                                    hartree_mesh = std::move(out_vh_ao);
                                    delta_hartree = std::move(out_vh_ks);
                                }
                                target_h_xc = std::move(out_h_xc);
                                trial_h_hf = std::move(out_h_hf);
                                accepted_dyson = solve_dyson_step(
                                    trial_h_hf, target_sigma_c, pole_transform,
                                    dataset->pbc.weight_k, capacity_factor, target_electrons,
                                    inner_mu_ha, controls_.scgw_fix_mu, 1.0e-10, has_cut);
                                inner_accepted = 1;
                            }
                            else
                            {
                                SpinKMatrixMap next_h_hf;
                                SpinKFrequencyMatrixMap empty_in_sc, empty_out_sc;
                                inner_hf_mixer.advance(trial_h_hf, empty_in_sc, out_h_hf,
                                                       empty_in_sc, {}, next_h_hf, empty_out_sc);
                                if (has_cut)
                                    next_h_hf = qsgw::apply_hamiltonian_cut(
                                        next_h_hf, reference_hamiltonian, reference, cut_options);
                                trial_h_hf = std::move(next_h_hf);
                            }
                        }
                    });

                dataset->comm_h.bcast(&inner_accepted, 1, 0);
                if (inner_accepted) break;
                if (!use_inner_hf)
                {
                    trial_vh_ks = qsgw::project_hartree_root(
                        trial_vh_ao, reference, dataset->comm_h, false);
                    collective_root_stage(
                        dataset->comm_h, "SCGW inner Hartree trial Hamiltonian",
                        [&]
                        {
                            trial_h_hf = add_static_with_cut(
                                target_h_xc, trial_vh_ks, reference_hamiltonian, reference,
                                cut_options);
                        });
                }
            }

            if (!converged_flag && controls_.scgw_mixer == "linear_g")
            {
                std::shared_ptr<DysonPropagatorState> mixed_prop;
                collective_root_stage(
                    dataset->comm_h, "SCGW linear_g post-inner mix",
                    [&]
                    {
                        mixed_prop = mix_propagator_linear(
                            *current_prop, *accepted_dyson.propagator, controls_.scgw_mixing_beta);
                    });
                if (controls_.scgw_update_hartree)
                {
                    broadcast_dyson_propagator(mixed_prop, dataset->comm_h, true);
                    dataset->mf.set_interacting_propagator(mixed_prop);
                    hartree_mesh = evaluate_hartree(dataset->build_hartree_density());
                    collective_root_stage(
                        dataset->comm_h, "SCGW linear_g Hartree refresh",
                        [&]
                        {
                            delta_hartree = qsgw::project_hartree(hartree_mesh, reference, false);
                            trial_h_hf = add_static_with_cut(
                                target_h_xc, delta_hartree, reference_hamiltonian, reference,
                                cut_options);
                        });
                }
                collective_root_stage(
                    dataset->comm_h, "SCGW linear_g state commit",
                    [&]
                    {
                        current_h_xc = std::move(target_h_xc);
                        current_h_hf = std::move(trial_h_hf);
                        current_sigma_c = std::move(target_sigma_c);
                        current_prop = std::move(mixed_prop);
                        current_mu_ha = accepted_dyson.diagnostics.chemical_potential_ha;
                    });
            }
            else
            {
                collective_root_stage(
                    dataset->comm_h, "SCGW inner loop state commit",
                    [&]
                    {
                        current_h_xc = std::move(target_h_xc);
                        current_h_hf = std::move(trial_h_hf);
                        current_sigma_c = std::move(target_sigma_c);
                        current_prop = accepted_dyson.propagator;
                        current_mu_ha = accepted_dyson.diagnostics.chemical_potential_ha;
                    });
            }
            inner_elapsed_s = MPI_Wtime() - inner_start;
        }

        collective_root_stage(
            dataset->comm_h, "SCGW outer iteration telemetry",
            [&]
            {
                if (controls_.scgw_update_hartree)
                    grid_dvh_max_ev = max_active_abs_ev(
                        delta_hartree, reference_hamiltonian, reference, cut_options);

                if (controls_.scgw_checkpoint_file != "none")
                {
                    const auto ckpt_path =
                        resolve_scgw_path(opts.output_dir, controls_.scgw_checkpoint_file);
                    write_scgw_checkpoint(
                        ckpt_path, iteration, reference, dataset->pbc, freq_nodes, freq_weights,
                        time_nodes, current_mu_ha, target_electrons, capacity_factor, cut_options,
                        current_h_xc, current_h_hf, current_sigma_c, *current_prop,
                        controls_.scgw_update_hartree, delta_hartree, hartree_mesh);
                }

                if (controls_.scgw_update_hartree || use_inner_hf)
                {
                    std::ostringstream hout;
                    hout << std::scientific << std::setprecision(12)
                         << iteration << ',' << inner_steps_taken << ',' << inner_final_res_ev
                         << ',' << density_delta_frobenius << ',' << grid_dvh_max_ev << ','
                         << band_dvh_max_ev << '\n';
                    output_text(OutputKind::Hartree, hout.str(), iteration, 0, true);
                }

                std::ostringstream line;
                line << std::scientific << std::setprecision(10)
                     << iteration << ' ' << mode_tag << ' '
                     << unmixed_dyson.diagnostics.chemical_potential_ha * HA2EV << ' '
                     << unmixed_dyson.diagnostics.electron_count << ' '
                     << unmixed_dyson.diagnostics.electron_error << ' '
                     << g_res.tau_weighted_l2 << ' ' << g_res.max_abs_g << ' ' << g_res.max_abs_p
                     << ' ' << se_res.max_static_ha * HA2EV << ' ' << se_res.max_dynamic_ha * HA2EV
                     << ' ' << unmixed_dyson.diagnostics.effective_gap_ha * HA2EV << ' '
                     << unmixed_dyson.diagnostics.min_occupation_eig << ' '
                     << unmixed_dyson.diagnostics.max_occupation_eig << ' '
                     << unmixed_dyson.diagnostics.max_p_pole_vs_quad_diff << ' '
                     << grid_dvh_max_ev << ' ' << converged_flag << '\n';
                output_text(OutputKind::Iterations, line.str(), iteration, 0, true);

                if (use_inner_loop)
                {
                    lib_printf(
                        "SCGW (%s) iter %2d inner (%s): steps=%2d res=%.3e eV dVH=%.4e eV "
                        "mu=%.6f eV (%.2fs)\n",
                        mode_tag.c_str(), iteration, use_inner_hf ? "hf" : "hartree",
                        inner_steps_taken, inner_final_res_ev, grid_dvh_max_ev,
                        current_mu_ha * HA2EV, inner_elapsed_s);
                }
                lib_printf(
                    "SCGW (%s) iter %2d: err_G=%.4e max|dSigma|=%.4e eV mu=%.6f eV N=%.8f "
                    "occ=[%.5f,%.5f] eff_gap=%.4f eV dVH=%.4e eV (%.2fs)%s\n",
                    mode_tag.c_str(), iteration, g_res.tau_weighted_l2, max_se_ev,
                    unmixed_dyson.diagnostics.chemical_potential_ha * HA2EV,
                    unmixed_dyson.diagnostics.electron_count,
                    unmixed_dyson.diagnostics.min_occupation_eig,
                    unmixed_dyson.diagnostics.max_occupation_eig,
                    unmixed_dyson.diagnostics.effective_gap_ha * HA2EV, grid_dvh_max_ev,
                    MPI_Wtime() - iter_start, converged_flag ? " [CONVERGED]" : "");
                std::fflush(stdout);
            });

        converged = converged_flag != 0;
        if ((converged || iteration == controls_.scgw_max_iter) && compute_band)
        {
            if (iteration > 1 || starting_iteration > 0 || controls_.scgw_max_iter > 1)
            {
                dataset->p_g0w0->reset_kspace();
                dataset->p_g0w0->build_sigc_matrix_KS_band_blacs(
                    band_reference->get_eigenvectors(), dataset->kfrac_band_list, bvk_remap,
                    dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON, nullptr,
                    SigmaRetention::Full);
                raw_band_sigma_c = collect_sigma_root(*dataset->p_g0w0, *band_reference,
                                                      freq_nodes, dataset->comm_h);
                dataset->p_g0w0->reset_kspace();
            }
            if (iteration > 1 || starting_iteration > 0 || use_inner_hf ||
                controls_.scgw_max_iter > 1)
            {
                dataset->p_exx->reset_kspace();
                dataset->p_exx->build_KS_band_blacs(
                    band_reference->get_eigenvectors(), dataset->kfrac_band_list, bvk_remap,
                    dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON);
                collective_root_stage(
                    dataset->comm_h, "SCGW final band EXX projection",
                    [&] { raw_band_exchange = copy_exx_root(*dataset->p_exx, *band_reference); });
                dataset->p_exx->reset_kspace();
            }
            if (controls_.scgw_update_hartree)
            {
                collective_root_stage(
                    dataset->comm_h, "SCGW final band Hartree projection",
                    [&]
                    {
                        const auto path = interpolate_hartree(
                            dataset->basis_wfc, dataset->pbc, hartree_mesh,
                            dataset->kfrac_band_list, bvk_remap);
                        delta_hartree_band = qsgw::project_hartree(path, *band_reference, false);
                    });
            }
            collective_root_stage(
                dataset->comm_h, "SCGW final band Hamiltonian assembly",
                [&]
                {
                    current_band_h_hf = assemble_static_hf_hamiltonian(
                        band_reference_hamiltonian, dft_vxc_band, raw_band_exchange,
                        controls_.scgw_update_hartree ? &delta_hartree_band : nullptr, nullptr);
                    current_band_sigma_c = std::move(raw_band_sigma_c);
                    if (has_cut)
                    {
                        auto band_cut = cut_options;
                        band_cut.spinor_pt = false;
                        current_band_h_hf = qsgw::apply_hamiltonian_cut(
                            current_band_h_hf, band_reference_hamiltonian, *band_reference,
                            band_cut);
                        apply_sigma_subspace_cut(current_band_sigma_c, band_reference_hamiltonian,
                                                 *band_reference, band_cut);
                    }
                    if (controls_.scgw_checkpoint_file != "none")
                    {
                        const auto band_dump =
                            resolve_scgw_path(opts.output_dir, "scgw_band_dyson.bin");
                        write_scgw_band_dyson(band_dump, iteration, *band_reference,
                                              dataset->kfrac_band_list, freq_nodes, current_mu_ha,
                                              current_band_h_hf, current_band_sigma_c);
                    }
                });
        }
        if (converged) break;
    }

    // Post-convergence real-axis Dyson evaluation (quasiparticle energies, Z factors, and A(k, w))
    collective_root_stage(
        dataset->comm_h, "SCGW real-axis Dyson spectrum and quasiparticle bands",
        [&]
        {
            const double spec_min_ha = controls_.scgw_spec_omega_min_ev / HA2EV;
            const double spec_max_ha = controls_.scgw_spec_omega_max_ev / HA2EV;
            const double spec_step_ha = controls_.scgw_spec_omega_step_ev / HA2EV;
            const double spec_eta_ha = controls_.scgw_spec_eta_ev / HA2EV;

            const RealAxisDysonResult grid_dyson = evaluate_real_axis_dyson(
                reference, current_h_hf, current_sigma_c, dataset->tfg, opts,
                dataset->pbc.weight_k, capacity_factor, current_mu_ha, controls_.i_state_low,
                controls_.i_state_high, controls_.scgw_output_spectrum, spec_min_ha, spec_max_ha,
                spec_step_ha, spec_eta_ha);

            lib_printf(
                "SCGW (%s) final grid QP gap = %.6f eV (H_QP gap = %.6f eV, HF gap = %.6f eV, mu = %.6f eV)\n",
                mode_tag.c_str(), grid_dyson.qp_gap_ha * HA2EV, grid_dyson.hqp_gap_ha * HA2EV,
                grid_dyson.hf_gap_ha * HA2EV, current_mu_ha * HA2EV);

            std::optional<RealAxisDysonResult> band_dyson;
            if (compute_band)
            {
                band_dyson = evaluate_real_axis_dyson(
                    *band_reference, current_band_h_hf, current_band_sigma_c, dataset->tfg, opts,
                    {}, capacity_factor, current_mu_ha, controls_.i_state_low,
                    controls_.i_state_high, controls_.scgw_output_spectrum, spec_min_ha,
                    spec_max_ha, spec_step_ha, spec_eta_ha);
                lib_printf(
                    "SCGW (%s) final band-path QP gap = %.6f eV (H_QP gap = %.6f eV, HF gap = %.6f eV)\n",
                    mode_tag.c_str(), band_dyson->qp_gap_ha * HA2EV,
                    band_dyson->hqp_gap_ha * HA2EV, band_dyson->hf_gap_ha * HA2EV);

                for (int s = 0; s < band_reference->get_n_spins(); ++s)
                {
                    std::ostringstream ks_out, hf_out, scgw_out, hqp_out;
                    write_scgw_band_spin_tables(ks_out, hf_out, scgw_out, *band_reference,
                                                dataset->kfrac_band_list, *band_dyson, s, &hqp_out);
                    output_text(OutputKind::KsBand, ks_out.str(), completed_iterations, s, false);
                    output_text(OutputKind::HfBand, hf_out.str(), completed_iterations, s, false);
                    output_text(OutputKind::ScgwBand, scgw_out.str(), completed_iterations, s,
                                false);
                    output_text(OutputKind::ScgwHqpBand, hqp_out.str(), completed_iterations, s,
                                false);
                }
            }

            if (controls_.scgw_output_qp)
            {
                std::ostringstream csv;
                csv << "channel,spin,kpoint,kx,ky,kz,band,occupation,e_dft_eV,e_hf_eV,"
                       "re_sigc_eV,im_sigc_eV,Z_factor,e_qp_eV,spec_peak_eV,spec_height_per_eV,"
                       "solver_info,e_hqp_eV\n"
                    << std::scientific << std::setprecision(12);
                const auto dump_rows = [&](const char* channel, const RealAxisDysonResult& res,
                                           const std::vector<Vector3_Order<double>>& kpts)
                {
                    for (const auto& r : res.qp_rows)
                    {
                        const auto& kv = kpts.at(static_cast<std::size_t>(r.kpoint));
                        csv << channel << ',' << (r.spin + 1) << ',' << (r.kpoint + 1) << ','
                            << kv.x << ',' << kv.y << ',' << kv.z << ',' << (r.band + 1) << ','
                            << r.occupation << ',' << r.e_dft_ha * HA2EV << ','
                            << r.e_hf_ha * HA2EV << ',' << r.re_sigc_qp_ha * HA2EV << ','
                            << r.im_sigc_qp_ha * HA2EV << ',' << r.z_factor << ','
                            << r.e_qp_ha * HA2EV << ',' << r.spectral_peak_ha * HA2EV << ','
                            << (r.spectral_peak_height / HA2EV) << ',' << r.solver_info << ','
                            << r.e_hqp_ha * HA2EV << '\n';
                    }
                };
                dump_rows("grid", grid_dyson, dataset->pbc.kfrac_list);
                if (band_dyson) dump_rows("band", *band_dyson, dataset->kfrac_band_list);
                output_text(OutputKind::Quasiparticles, csv.str(), completed_iterations, 0, false);
            }

            if (controls_.scgw_output_spectrum && !grid_dyson.omega_grid_ha.empty())
            {
                std::ostringstream spec;
                spec << "# omega_rel_eV energy_abs_eV A_dos_per_eV A_dos_per_Ha\n"
                     << std::scientific << std::setprecision(10);
                for (std::size_t io = 0; io < grid_dyson.omega_grid_ha.size(); ++io)
                {
                    const double om_ha = grid_dyson.omega_grid_ha[io];
                    const double dos_ha = grid_dyson.dos_spectrum[io];
                    spec << om_ha * HA2EV << ' ' << (current_mu_ha + om_ha) * HA2EV << ' '
                         << (dos_ha / HA2EV) << ' ' << dos_ha << '\n';
                }
                output_text(OutputKind::GridSpectrum, spec.str(), completed_iterations, 0, false);

                if (band_dyson && !band_dyson->omega_grid_ha.empty())
                {
                    output_text(
                        OutputKind::BandSpectrum,
                        "# spin ik kx ky kz omega_rel_eV energy_abs_eV A_trace_per_eV\n",
                        completed_iterations, 0, false);
                    for (int s = 0; s < band_reference->get_n_spins(); ++s)
                    {
                        std::ostringstream kspec;
                        kspec << std::scientific << std::setprecision(8);
                        for (int k = 0; k < band_reference->get_n_kpoints(); ++k)
                        {
                            const auto& kv =
                                dataset->kfrac_band_list.at(static_cast<std::size_t>(k));
                            for (std::size_t io = 0; io < band_dyson->omega_grid_ha.size(); ++io)
                            {
                                const double om_ha = band_dyson->omega_grid_ha[io];
                                const double a_ha =
                                    band_dyson->k_trace_spectrum[static_cast<std::size_t>(s)]
                                                                [static_cast<std::size_t>(k)][io];
                                kspec << (s + 1) << ' ' << (k + 1) << ' ' << kv.x << ' ' << kv.y
                                      << ' ' << kv.z << ' ' << om_ha * HA2EV << ' '
                                      << (current_mu_ha + om_ha) * HA2EV << ' ' << (a_ha / HA2EV)
                                      << '\n';
                            }
                            if (kspec.tellp() >= (2 << 20))
                            {
                                output_text(OutputKind::BandSpectrum, kspec.str(),
                                            completed_iterations, s, true);
                                kspec.str("");
                                kspec.clear();
                            }
                        }
                        if (kspec.tellp() > 0)
                            output_text(OutputKind::BandSpectrum, kspec.str(), completed_iterations,
                                        s, true);
                    }
                }
            }
        });

    if (dataset->comm_h.is_root())
    {
        if (!converged)
            lib_printf(LIBRPA_VERBOSE_WARN,
                       "SCGW (%s) reached scgw_max_iter=%d without full convergence\n",
                       mode_tag.c_str(), controls_.scgw_max_iter);
        lib_printf("SCGW (%s) completed iterations: %d\n", mode_tag.c_str(), completed_iterations);
    }
    profiler.stop("scgw");
}

}  // namespace librpa_int::scgw
