// Public API headers
#include "librpa_options.h"
#include <sstream>
#include <array>

// Standard C++ headers
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <ostream>
#include <set>
#include <string>
#include <vector>

// Headers for API
#include "compute_helper.h"
#include "gw_response_helper.h"
#include "dataset_helper.h"
#include "options.h"
#include "../mpi/collective_stage.h"
#include <optional>
#include <utility>

// Internal headers
#include "../core/coulmat.h"
#include "../core/dielecmodel.h"
#include "../core/epsilon.h"
#include "../core/meanfield.h"
#include "../core/timefreq.h"
#if defined(LIBRPA_USE_LIBRI) && defined(LIBRPA_USE_LIBGDLA)
#include "../core/wc_q_batch.h"
#endif
#include "../io/fs.h"
#include "../io/global_io.h"
#include "../math/complexmatrix.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "../utils/profiler.h"
#include "../utils/utils_mem.h"

#ifdef LIBRPA_USE_LIBRI
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#endif

using librpa_int::global::profiler;
using librpa_int::global::ofs_myid;
using librpa_int::global::lib_printf;

namespace
{

using namespace librpa_int;

// QSGW keeps complete, mutable eigenvectors for the iteration. The GW kernels
// share the same MeanField by reference, but expect only their local blocks.
// Extract those blocks directly from each replica, with no all-to-all transfer.
class ScopedGWKBlocks
{
    Dataset& ds;
    std::decay_t<decltype(ds.mf.get_eigenvectors())> saved;

public:
    explicit ScopedGWKBlocks(Dataset& dataset) : ds(dataset)
    {
        const auto& mf = ds.mf;
        const auto& grid = ds.scfk_blacs_ctxt;
        const auto& desc = ds.desc_wfc_kb;
        collective_all_stage(ds.comm_h, "GW local wavefunction blocks", [&]
        {
            if (ds.eigvecs_kpara_ready() || !grid.is_initialized() || !desc.is_initialized() ||
                grid.n_kpoints() != mf.get_n_kpoints() || desc.ictxt() != grid.blacs_h.ictxt ||
                desc.m() != mf.get_n_aos() || desc.n() != mf.get_n_states())
                throw LIBRPA_RUNTIME_ERROR("GW has an inconsistent SCF k-BLACS layout");
            for (int spin = 0; spin < mf.get_n_spins(); ++spin)
                for (int component = 0; component < mf.get_n_spinor(); ++component)
                    for (int k : grid.kpoints_local())
                    {
                        const auto* src = mf.find_wfc(spin, component, k);
                        if (!src || !src->c || src->nr != desc.n() || src->nc != desc.m())
                            throw LIBRPA_RUNTIME_ERROR("GW requires complete live eigenvectors");
                        auto& block = saved[spin][component][k];
                        if (grid.comm_blacs_h.nprocs == 1)
                        {
                            block = *src;
                            continue;
                        }
                        // Row-major [state, AO] is column-major [AO, state] for BLACS.
                        block.create(desc.n_loc(), desc.m_loc(), false);
                        for (int i = 0; i < desc.n_loc(); ++i)
                            for (int j = 0; j < desc.m_loc(); ++j)
                                block(i, j) = (*src)(desc.indx_l2g_c(i), desc.indx_l2g_r(j));
                    }
            global::ofs_myid << "GW temporary k-BLACS blocks: " << grid.kpoints_local().size()
                              << "/" << mf.get_n_kpoints() << " local k points, group size "
                              << grid.comm_blacs_h.nprocs << std::endl;
        });
        ds.mf.get_eigenvectors().swap(saved);
        ds.mark_eigvecs_kpara_2d_ready();
    }

    ScopedGWKBlocks(const ScopedGWKBlocks&) = delete;
    ScopedGWKBlocks& operator=(const ScopedGWKBlocks&) = delete;
    ~ScopedGWKBlocks()
    {
        ds.mf.get_eigenvectors().swap(saved);
        ds.reset_scf_eigvecs_kpara_state();
        ds.p_chi0.reset();
        // Fixed-reference projection and collection use the world BLACS grid.
        if (ds.p_exx) ds.p_exx->use_replicated_eigenvectors();
        if (ds.p_g0w0) ds.p_g0w0->use_replicated_eigenvectors();
    }
};

std::map<double, librpa_int::atom_mapping<std::map<librpa_int::Vector3_Order<double>,
                                                   librpa_int::Matz>>::pair_t_old>
collect_w_blacs_to_atom_pairs(
    librpa_int::WcFreqQResult &wc,
    const librpa_int::AtomicBasis &basis_aux, const librpa_int::ArrayDesc &desc_abf,
    const librpa_int::MpiCommHandler &comm_h, const librpa_int::PeriodicBoundaryData &pbc,
    const librpa_int::SymmetryContext &symmetry, const librpa_int::SymmetryQPointView *restore_view,
    [[maybe_unused]] bool batch_wc)
{
    using namespace librpa_int;

    if (!desc_abf.initialized())
        throw LIBRPA_RUNTIME_ERROR("Cannot collect Wc to atom pairs: ABF descriptor is not initialized");

    const auto atpairs_local = dispatch_upper_triangular_tasks(
        basis_aux.n_atoms, desc_abf.myid(), desc_abf.nprows(), desc_abf.npcols(),
        desc_abf.myprow(), desc_abf.mypcol());

    std::pair<std::set<int>, std::set<int>> target_atoms;
    for (const auto &atom_pair : atpairs_local)
    {
        target_atoms.first.insert(atom_pair.first);
        target_atoms.second.insert(atom_pair.second);
    }

    std::map<int, std::vector<int>> local_rows_by_atom;
    std::map<int, std::vector<int>> local_cols_by_atom;
    int atom = 0;
    int orbital = 0;
    for (int iloc = 0; iloc != desc_abf.m_loc(); ++iloc)
    {
        basis_aux.get_local_index(desc_abf.indx_l2g_r(iloc), atom, orbital);
        local_rows_by_atom[atom].push_back(orbital);
    }
    for (int iloc = 0; iloc != desc_abf.n_loc(); ++iloc)
    {
        basis_aux.get_local_index(desc_abf.indx_l2g_c(iloc), atom, orbital);
        local_cols_by_atom[atom].push_back(orbital);
    }

    std::map<double, atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old>
        Wc_freq_q_atom_pair;
    const auto collect = [&](double freq, auto &q_Wc, auto scalar) {
        using T = decltype(scalar);
        for (auto tile = q_Wc.begin(); tile != q_Wc.end();)
        {
            const auto q = tile->first;
            const std::array<double, 3> qa{q.x, q.y, q.z};
            std::map<int, std::map<int, matrix_m<T>>> Wc_blocks;
            map_block_to_IJ_storage_new(Wc_blocks, basis_aux, local_rows_by_atom,
                                        local_cols_by_atom, tile->second, desc_abf, MAJOR::ROW);
            // The atom-pair blocks own their entries after the local copy.
            tile = q_Wc.erase(tile);

            std::map<int, std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<T>>>
                Wc_tensors;
            for (const auto &[iatom, jatom_Wc] : Wc_blocks)
            {
                const auto ni = basis_aux.get_atom_nb(iatom);
                for (const auto &[jatom, Wc_block] : jatom_Wc)
                {
                    const auto nj = basis_aux.get_atom_nb(jatom);
                    Wc_tensors[iatom][{jatom, qa}] =
                        RI::Tensor<T>({ni, nj}, Wc_block.sptr());
                }
            }

            const auto Wc_collected = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                comm_h.comm, Wc_tensors, target_atoms.first, target_atoms.second);
            for (const auto &[iatom, jatom] : atpairs_local)
            {
                const auto ni = basis_aux.get_atom_nb(iatom);
                const auto nj = basis_aux.get_atom_nb(jatom);
                const auto &data = Wc_collected.at(iatom).at({jatom, qa}).data;
                auto &output = Wc_freq_q_atom_pair[freq][iatom][jatom][q];
                if constexpr (std::is_same_v<T, double>)
                {
                    // The existing ABF unfolding consumes complex atom-pair blocks.
                    output = Matz(ni, nj, MAJOR::ROW);
                    for (std::size_t i = 0; i < output.size(); ++i)
                        output.ptr()[i] = (*data)[i];
                }
                else
                    output = Matz(ni, nj, data, MAJOR::ROW);
            }
        }
    };

#if defined(LIBRPA_USE_LIBRI) && defined(LIBRPA_USE_LIBGDLA)
    WcQCollector batch(basis_aux, desc_abf, comm_h);
    const bool use_batch = batch_wc && !wc.complex_q.empty() &&
        (restore_view || wc.complex_q.begin()->second.size() > 1) && batch.prepare();
#endif
    for (auto &[freq, qs] : wc.complex_q)
    {
        if (restore_view)
        {
            global::profiler.start("g0w0_restore_compressed_full_q", "Restore compressed Wc to full q grid");
            qs = restore_symmetry_dense_wq_map(qs, pbc, *restore_view, symmetry, basis_aux, desc_abf);
            global::profiler.stop("g0w0_restore_compressed_full_q");
        }
#if defined(LIBRPA_USE_LIBRI) && defined(LIBRPA_USE_LIBGDLA)
        if (use_batch)
        {
            const auto count = qs.size();
            const int windows = batch.collect(qs, Wc_freq_q_atom_pair[freq]);
            if (windows)
            {
                ofs_myid << "Wc q collection: points=" << count << " windows=" << windows << "\n";
                continue;
            }
        }
#endif
        collect(freq, qs, cplxdb{});
    }
    for (auto &[freq, qs] : wc.real_q)
        collect(freq, qs, 0.0);
    wc.complex_q.clear();
    wc.real_q.clear();

    return Wc_freq_q_atom_pair;
}

struct GWExecutionPlan
{
    LibrpaParallelRouting routing;
    bool distributed;
    bool temporary_blocks;
};

GWExecutionPlan resolve_gw_plan(const Dataset& ds, const LibrpaOptions& opts,
                                api::GWInputLayout layout, bool shared_response)
{
    const bool distributed = opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON;
    const bool temporary = distributed && layout == api::GWInputLayout::KeepReplicated;
    auto route = opts.parallel_routing;
    if (route == LIBRPA_ROUTING_AUTO)
        route = decide_auto_routing(ds.atoms.size(), opts.nfreq * ds.pbc.get_n_cells_bvk());
    if (shared_response && !uses_libri_layout(route))
        throw LIBRPA_INVALID_ARGUMENT("shared GW/cRPA requires LIBRI response routing");
    if (temporary && (shared_response || !uses_libri_layout(route)))
        throw LIBRPA_INVALID_ARGUMENT(
            "temporary k-BLACS blocks require LibRI or LibGDLA without shared cRPA");
    return {route, distributed, temporary};
}
} // namespace

void librpa_int::api::build_gw_sigma_for_task(
    Dataset& dataset, const LibrpaOptions& input_opts, const qsgw::ResponseObserver& on_response,
    bool export_bare_chi0, GWInputLayout layout)
{
    using namespace librpa_int;
    using librpa_int::global::lib_printf;

    const auto opts = resolve_linear_algebra_options(input_opts);
    auto* pds = &dataset;
    const bool debug = global::should_output(LIBRPA_VERBOSE_DEBUG);
    if (opts.replace_w_head == LIBRPA_SWITCH_ON && opts.option_dielect_func == 53 &&
        opts.use_2d_dielectric == LIBRPA_SWITCH_ON)
        throw LIBRPA_RUNTIME_ERROR(
            "option_dielect_func=53 requires use_2d_dielectric=false");
    const bool need_wing = opts.option_dielect_func == 3 || opts.option_dielect_func == 53;
    // Fail fast, before any expensive chi0/W work: exchange from a
    // symmetry-reduced SCF k-grid with the EXX symmetry restore off is
    // inexact. initialize_ds_exx re-runs the same check when exx is built.
    resolve_use_symmetry_exx(opts, pds->pbc);
    pds->is_band_calc_done = false;
    initialize_ds_global_ddla(*pds, opts);

    profiler.start("api_build_g0w0_sigma");

    // Prepare time-frequency grids
    initialize_ds_tfgrids(*pds, opts);
    // The self-energy needs W(tau). Reject here, before the response is built.
    if (!pds->tfg.has_time_grids())
        throw LIBRPA_RUNTIME_ERROR(
            "GW self-energy requires a grid with time nodes, such as tfgrids_type = minimax");
    if (opts.chi0_method == LIBRPA_METHOD_CONVENTIONAL)
        throw LIBRPA_RUNTIME_ERROR("GW does not support chi0_method = conventional");
    if (opts.replace_w_head == LIBRPA_SWITCH_ON
        && (opts.option_dielect_func == 0 || opts.option_dielect_func == 5)
        && !pds->epsmacs_imagfreq.empty()
        && pds->epsmacs_imagfreq.size() != pds->tfg.get_freq_nodes().size())
    {
        throw LIBRPA_RUNTIME_ERROR(
            "option_dielect_func=0 or 5 requires dielectric function data on the current "
            "frequency grid: got " + std::to_string(pds->epsmacs_imagfreq.size()) +
            " input points for " + std::to_string(pds->tfg.get_freq_nodes().size()) +
            " target points. Regenerate dielecfunc_out for this grid or set "
            "option_dielect_func to an interpolation/fitting mode.");
    }

    // Existing distributed inputs stay distributed. A fixed-basis caller borrows
    // local blocks for this build and gets its complete live state back on exit.
    const auto plan = resolve_gw_plan(dataset, opts, layout, static_cast<bool>(on_response));
    const auto routing = plan.routing;
    std::optional<ScopedGWKBlocks> blocks;
    if (plan.temporary_blocks)
        blocks.emplace(dataset);
    else if (plan.distributed)
    {
        if (uses_libri_layout(routing))
            pds->redistribute_eigvecs_kpara_2d();
        else
            pds->redistribute_eigvecs_kpara();
    }
    printf_comm_root(pds->comm_h, "GW build: wavefunctions=%s route=%d gpu=%d spinor=%d\n",
                     plan.temporary_blocks ? "temporary-kBLACS" :
                     plan.distributed ? "distributed" : "replicated",
                     static_cast<int>(routing), opts.use_gpu == LIBRPA_SWITCH_ON,
                     pds->mf.get_n_spinor());

    auto ensure_exx = [&]()
    {
        if (pds->p_exx) return;

        profiler.start("g0w0_exx", "Build exchange self-energy");
        initialize_ds_exx(*pds, opts);
        const bool use_shrink_abfs = opts.use_shrink_abfs == LIBRPA_SWITCH_ON;
        const auto &basis_aux_exx = use_shrink_abfs ? pds->basis_aux_shrink : pds->basis_aux;
        const auto &cs_data_exx = use_shrink_abfs ? pds->cs_data_shrink : pds->cs_data;
        const auto &coul = opts.use_fullcoul_exx ? pds->vq : pds->vq_cut;
        profiler.start("ft_vq_cut", opts.use_fullcoul_exx ? "Fourier transform full Coulomb"
                                                      : "Fourier transform truncated Coulomb");
        bool coul_mat_is_replicated = false;
        const auto VR = librpa_int::FT_Vq(
            pds->comm_h, basis_aux_exx, pds->symmetry_context, coul, pds->pbc, true,
            opts.use_symmetry_exx == LIBRPA_SWITCH_ON, &coul_mat_is_replicated);
        profiler.stop("ft_vq_cut");

        profiler.start("g0w0_exx_real_work");
        pds->p_exx->build(routing, basis_aux_exx, cs_data_exx, VR, coul_mat_is_replicated,
                          opts.use_gpu == LIBRPA_SWITCH_ON);
        // pds->p_exx->build_KS_kgrid_blacs(pds->blacs_h);
        profiler.stop("g0w0_exx_real_work");
        profiler.stop("g0w0_exx");
        pds->comm_h.barrier();
        release_free_mem();
    };

    // Determine the atom pairs that this process is responsible for
    initialize_ds_atpairs_local(*pds, routing);
    // Redistribute 2D Coulomb matrices to atom-pair blocks if they are parsed
    pds->redistribute_coulomb_blacs2ap();

    initialize_ds_headwing(*pds, opts, need_wing);

    // Initialize response function object
    if (on_response)
        initialize_ds_chi0_qstar(*pds, opts);
    else
        initialize_ds_chi0(*pds, opts);
    auto &chi0 = *(pds->p_chi0);

    const bool chi0_export_requested = opts.output_chi0_rf == LIBRPA_SWITCH_ON ||
                                       opts.output_chi0_static == LIBRPA_SWITCH_ON;
    if (chi0_export_requested && !export_bare_chi0)
        global::lib_printf_root(
            "Warning: output_chi0_rf/output_chi0_static are ignored by this GW build "
            "(QSGW, or G0W0 with crpa_enabled); bare chi0 is exported only by task = rpa "
            "and by task = g0w0 without crpa_enabled\n");
    // Validate the static export grid before the expensive build.
    if (export_bare_chi0) prepare_ds_chi0_export(*pds, opts);

    if (opts.read_sigc_mat_rf == LIBRPA_SWITCH_ON)
    {
        ensure_exx();
        initialize_ds_g0w0(*pds, opts);
        const char *restart_from_dir = opts.restart_from_dir[0] ? opts.restart_from_dir : opts.output_dir;
        pds->p_g0w0->read_sigc(restart_from_dir);
        profiler.stop("api_build_g0w0_sigma");
        return;
    }

    profiler.start("chi0_build", "Build response function chi0");
    const bool use_shrink_abfs = opts.use_shrink_abfs == LIBRPA_SWITCH_ON;
    const bool shrink_chi_from_full_abfs =
        use_shrink_abfs && opts.use_shrink_chi == LIBRPA_SWITCH_ON;
    const auto &cs_data_chi0 =
        use_shrink_abfs && !shrink_chi_from_full_abfs ? pds->cs_data_shrink : pds->cs_data;
    const auto &basis_aux_chi0 =
        use_shrink_abfs && !shrink_chi_from_full_abfs ? pds->basis_aux_shrink : pds->basis_aux;
    std::map<Vector3_Order<double>, ComplexMatrix> empty_sinvS;
    auto &sinvS_chi0 = shrink_chi_from_full_abfs ? pds->sinvS : empty_sinvS;
    chi0.build(routing, LIBRPA_METHOD_SPACE_TIME, cs_data_chi0, pds->atpairs_local,
               basis_aux_chi0, sinvS_chi0, pds->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON,
               !on_response);
    profiler.stop("chi0_build");
    if (export_bare_chi0) export_ds_chi0(*pds, opts, routing, LIBRPA_METHOD_SPACE_TIME);
    pds->comm_h.barrier();
    if (on_response) on_response(chi0.get_chi0_q());

    if (debug)
    { // debug, check chi0
        const auto dump_blocks = [&](double freq, const auto &q, const auto &blocks) {
            const int ifreq = chi0.tfg.get_freq_index(freq);
            const int iq = pds->pbc.get_k_index_full(q);
            for (const auto &[I, rights] : blocks)
                for (const auto &[J, block] : rights)
                {
                    std::stringstream ss;
                    ss << "chi0fq_ifreq_" << ifreq << "_iq_" << iq << "_I_" << I << "_J_" << J
                       << "_id_" << pds->comm_h.myid << ".mtx";
                    const auto path = librpa_int::path_as_directory(opts.output_dir) + ss.str();
                    if constexpr (std::is_same_v<std::decay_t<decltype(block)>, Matd>)
                        print_matrix_mm_file(block, path, "", 1e-15, false, true);
                    else
                        print_complex_matrix_mm(block, path, 1e-15);
                }
        };
        for (const auto &[freq, qs] : chi0.get_chi0_q())
            for (const auto &[q, blocks] : qs)
                dump_blocks(freq, q, blocks);
        for (const auto &[freq, blocks] : chi0.get_real_gamma_chi0())
            dump_blocks(freq, chi0.active_qpoints().front(), blocks);
    }
    pds->comm_h.barrier();

    ensure_exx();

    profiler.start("g0w0_wc", "Build screened interaction");

    std::vector<double> epsmac_LF_imagfreq;
    if (opts.replace_w_head == LIBRPA_SWITCH_ON && pds->epsmacs_imagfreq.size() > 0)
    {
        if (need_wing || opts.option_dielect_func == 4)
        {
            if (pds->epsmacs_imagfreq.size() != chi0.tfg.get_freq_nodes().size())
                throw LIBRPA_RUNTIME_ERROR("analytic head/wing dielectric data must match chi0 frequency grid");
            if (pds->p_headwing)
            {
                const auto &nodes = pds->p_headwing->get_frequency_nodes();
                const auto &body_nodes = chi0.tfg.get_freq_nodes();
                if (nodes.size() != body_nodes.size())
                    throw LIBRPA_RUNTIME_ERROR(
                        "analytic head/wing and body frequency nodes differ");
                for (std::size_t i = 0; i < nodes.size(); ++i)
                    if (std::abs(nodes[i] - body_nodes[i]) >
                        1e-12 * std::max(1.0, std::abs(body_nodes[i])))
                        throw LIBRPA_RUNTIME_ERROR(
                            "analytic head/wing and body frequency nodes differ");
            }
            epsmac_LF_imagfreq = pds->epsmacs_imagfreq;
        }
        else
        {
            epsmac_LF_imagfreq = interpolate_dielec_func(opts.option_dielect_func,
                                                            pds->omegas_imagfreq,
                                                            pds->epsmacs_imagfreq,
                                                            chi0.tfg.get_freq_nodes());
        }
        if (debug)
        {
            if (pds->comm_h.is_root())
            {
                lib_printf("Dielectric function parsed as head correction:\n");
                for (int i = 0; i < opts.nfreq; i++)
                    lib_printf("%d %f %f\n", i+1, chi0.tfg.get_freq_nodes()[i], epsmac_LF_imagfreq[i]);
            }
            pds->comm_h.barrier();
        }
    }

    const bool strict_2d_complete_wc = strict_2d_complete_wc_requested(
        opts.replace_w_head == LIBRPA_SWITCH_ON, opts.option_dielect_func,
        opts.use_2d_dielectric == LIBRPA_SWITCH_ON);
    validate_strict_2d_complete_wc_runtime(strict_2d_complete_wc, !epsmac_LF_imagfreq.empty(),
                                           pds->p_headwing != nullptr &&
                                               pds->p_headwing->strict_2d_coulomb_head_configured());
    validate_strict_2d_gw_coulomb_choices(strict_2d_complete_wc,
                                          opts.use_fullcoul_eps == LIBRPA_SWITCH_ON,
                                          opts.use_fullcoul_wc == LIBRPA_SWITCH_ON);

    const auto &wc_desc_abf = use_shrink_abfs ? pds->desc_abf_shrink : pds->desc_abf;
    const auto &coul_eps = opts.use_fullcoul_eps ? pds->vq : pds->vq_cut;
    auto &coul_wc = opts.use_fullcoul_wc ? pds->vq : pds->vq_cut;
    std::map<double, std::map<Vector3_Order<int>, Matd>> Wc_gamma_freq_R;
    auto Wc = compute_Wc_freq_q(
        chi0, coul_eps, coul_wc, opts.sqrt_coulomb_threshold,
        opts.replace_w_head == LIBRPA_SWITCH_ON, opts.option_dielect_func,
        epsmac_LF_imagfreq, pds->p_headwing.get(), pds->blacs_h, wc_desc_abf,
        debug, opts.output_dir, opts.use_gpu, opts.eigensolver_method,
        opts.linear_algorithm);
    auto &Wc_freq_q = Wc.complex_q;

    std::map<double, atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old>
        Wc_freq_q_atom_pair;
    if (use_shrink_abfs)
    {
        // A full-BZ mean-field input may still use representative q points for
        // screening. The atom-pair CT/unfold/FT path uses pbc.klist_coul and
        // its full-grid fallback does not restore these missing star members.
        // Expand while W remains in the compressed basis, using the existing
        // dense-path rotations; otherwise CT fills the missing q blocks by zero.
        const bool restore_full_grid =
            pds->pbc.klist.size() == static_cast<std::size_t>(pds->pbc.get_n_cells_bvk()) &&
            chi0.qpoint_view().restore_mode == SymmetryQPointRestoreMode::FULL_CRYSTAL &&
            chi0.active_qpoints().size() < pds->pbc.klist.size();
        if (restore_full_grid)
            printf_comm_root(pds->comm_h,
                             "Restoring compressed Wc from %zu representatives to %zu full q points\n",
                             chi0.active_qpoints().size(), pds->pbc.klist.size());
        profiler.start("collect_Wc_blacs_to_atom_pairs",
                       "Collect compressed Wc from BLACS to atom pairs");
        Wc_freq_q_atom_pair = collect_w_blacs_to_atom_pairs(
            Wc, pds->basis_aux_shrink, wc_desc_abf, pds->comm_h, pds->pbc,
            pds->symmetry_context, restore_full_grid ? &chi0.qpoint_view() : nullptr,
            chi0.wc_q_batch());
        profiler.stop("collect_Wc_blacs_to_atom_pairs");
    }
    else if (Wc.complex_q.empty())
    {
        const Vector3_Order<int> origin{0, 0, 0};
        for (auto &[frequency, tiles] : Wc.real_q)
            Wc_gamma_freq_R[frequency].emplace(origin, std::move(tiles.begin()->second));
        Wc.real_q.clear();
    }
    const bool have_real_Wc = !Wc_gamma_freq_R.empty();
    profiler.stop("g0w0_wc");

    if (global::should_output(LIBRPA_VERBOSE_DEBUG))
    { // debug, check Wc
        if (have_real_Wc)
        {
            const auto iq = pds->pbc.get_k_index_full(chi0.active_qpoints().front());
            for (const auto &[freq, R_Wc] : Wc_gamma_freq_R)
            {
                const auto ifreq = chi0.tfg.get_freq_index(freq);
                const auto name = "Wcfq_ifreq_" + std::to_string(ifreq)
                                  + "_iq_" + std::to_string(iq) + ".csc";
                const auto fn = librpa_int::path_as_directory(opts.output_dir) + name;
                write_matrix_elsi_csc_parallel(fn, R_Wc.begin()->second, wc_desc_abf, 1e-15, true);
            }
        }
        for (const auto &[freq, q_Wc]: Wc_freq_q)
        {
            const int ifreq = chi0.tfg.get_freq_index(freq);
            for (const auto &[q, Wc]: q_Wc)
            {
                const int iq = pds->pbc.get_k_index_full(q);
                std::stringstream ss;
                ss << "Wcfq_ifreq_" << ifreq << "_iq_" << iq << ".csc";
                const auto fn = librpa_int::path_as_directory(opts.output_dir) + ss.str();
                write_matrix_elsi_csc_parallel(fn, Wc, pds->desc_abf, 1e-15);
            }
        }
    }

    initialize_ds_g0w0(*pds, opts);
    profiler.start("g0w0_sigc_IJ", "Build real-space correlation self-energy");
    // HACK: choice of space-time is hard-coded. May need to change when more approaches are implemented
    pds->p_g0w0->build_spacetime(
        routing, pds->basis_aux, pds->cs_data, Wc_freq_q, pds->desc_abf,
        use_shrink_abfs ? &Wc_freq_q_atom_pair : nullptr,
        use_shrink_abfs ? &pds->sinvS : nullptr,
        use_shrink_abfs ? &pds->basis_aux_shrink : nullptr,
        use_shrink_abfs ? &pds->basis_aux : nullptr,
        &pds->blacs_h,
        use_shrink_abfs
            ? &(pds->eigvecs_kpara_2d_ready() ? pds->desc_wfc_kb
                                              : pds->desc_wfc_kb_full)
            : nullptr,
        have_real_Wc ? &Wc_gamma_freq_R : nullptr,
        opts.use_gpu == LIBRPA_SWITCH_ON);
    profiler.stop("g0w0_sigc_IJ");
    release_free_mem();

    profiler.stop("api_build_g0w0_sigma");
}
