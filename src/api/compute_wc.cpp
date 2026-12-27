#include "wc_build_helper.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "librpa_compute.h"
#include "librpa_options.h"
#include "../core/dielecmodel.h"
#include "../core/epsilon.h"
#include "../core/wc_export.h"
#include "../io/global_io.h"
#include "../mpi/global_mpi.h"
#include "../utils/error.h"
#include "../utils/gw_options.h"
#include "../utils/profiler.h"
#include "../utils/utils_mem.h"
#include "dataset_helper.h"
#include "instance_manager.h"
#include "options.h"

namespace librpa_int::api
{
namespace
{

bool is_gamma_qpoint(const PeriodicBoundaryData &pbc, const Vector3_Order<double> &q)
{
    if (std::abs(q.x) < 1e-8 && std::abs(q.y) < 1e-8 && std::abs(q.z) < 1e-8) return true;
    const Vector3_Order<double> qf{pbc.latvec * q};
    return same_fractional_kpoint(qf, Vector3_Order<double>{0.0, 0.0, 0.0}, 1e-6);
}

std::unique_ptr<atpair_k_cplx_mat_t> build_gamma_cut_hybrid_coulomb(
    const MpiCommHandler &comm_h,
    const PeriodicBoundaryData &pbc,
    const atpair_k_cplx_mat_t &vq_full,
    const atpair_k_cplx_mat_t &vq_cut)
{
    auto hybrid = std::make_unique<atpair_k_cplx_mat_t>();
    int local_gamma_from_cut = 0;
    int local_gamma_needed = 0;

    for (const auto &[I, j_map] : vq_full)
    {
        for (const auto &[J, q_map] : j_map)
        {
            for (const auto &[q, ptr] : q_map)
            {
                if (is_gamma_qpoint(pbc, q))
                    local_gamma_needed = 1;
                else
                    (*hybrid)[I][J][q] = ptr;
            }
        }
    }

    for (const auto &[I, j_map] : vq_cut)
    {
        for (const auto &[J, q_map] : j_map)
        {
            for (const auto &[q, ptr] : q_map)
            {
                if (is_gamma_qpoint(pbc, q))
                {
                    (*hybrid)[I][J][q] = ptr;
                    local_gamma_from_cut = 1;
                }
            }
        }
    }

    int any_gamma_needed = 0, any_gamma_from_cut = 0;
    MPI_Allreduce(&local_gamma_needed, &any_gamma_needed, 1, MPI_INT, MPI_MAX, comm_h.comm);
    MPI_Allreduce(&local_gamma_from_cut, &any_gamma_from_cut, 1, MPI_INT, MPI_MAX, comm_h.comm);
    if (any_gamma_needed && !any_gamma_from_cut)
    {
        throw LIBRPA_RUNTIME_ERROR(
            "gamma_use_cut_coulomb requested, but truncated Coulomb vq_cut has no Gamma block");
    }
    return hybrid;
}

std::unique_ptr<atpair_k_cplx_mat_t> deduplicate_coulomb_across_ranks(
    const MpiCommHandler &comm_h,
    const PeriodicBoundaryData &pbc,
    const std::size_t n_atoms,
    const atpair_k_cplx_mat_t &source)
{
    auto dedup = std::make_unique<atpair_k_cplx_mat_t>();
    if (comm_h.nprocs <= 1)
    {
        *dedup = source;
        return dedup;
    }

    // Collect every unique (I, J, q_idx) present on any rank and assign sole ownership
    // to the lowest MPI rank holding that block. This prevents MPI_SUM double-counting
    // in compute_Wc_freq_q when the driver read replicated Vq (e.g. parallel_routing = rtau).
    const std::size_t n_q = pbc.klist_full.size();
    const std::size_t total_slots = n_atoms * n_atoms * n_q;
    std::vector<int> owners(total_slots, comm_h.nprocs);
    std::map<std::size_t, std::pair<Vector3_Order<double>, std::shared_ptr<ComplexMatrix>>> local_ptrs;

    auto find_q_index = [&](const Vector3_Order<double> &q) -> int {
        const int direct = pbc.get_k_index_full(q);
        if (direct >= 0) return direct;
        const Vector3_Order<double> qf{pbc.latvec * q};
        for (std::size_t iq = 0; iq < n_q; ++iq)
        {
            if (same_fractional_kpoint(
                    Vector3_Order<double>{pbc.latvec * pbc.klist_full[iq]}, qf, 1e-6))
                return static_cast<int>(iq);
        }
        return -1;
    };

    for (const auto &[I, j_map] : source)
    {
        if (I >= n_atoms) continue;
        for (const auto &[J, q_map] : j_map)
        {
            if (J >= n_atoms) continue;
            for (const auto &[q, ptr] : q_map)
            {
                if (!ptr) continue;
                const int iq = find_q_index(q);
                if (iq < 0) continue;
                const std::size_t slot =
                    (I * n_atoms + J) * n_q + static_cast<std::size_t>(iq);
                owners[slot] = comm_h.myid;
                local_ptrs[slot] = {q, ptr};
            }
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, owners.data(), static_cast<int>(owners.size()),
                  MPI_INT, MPI_MIN, comm_h.comm);

    for (const auto &[slot, qp] : local_ptrs)
    {
        if (owners[slot] != comm_h.myid) continue;
        const std::size_t ij = slot / n_q;
        const std::size_t I = ij / n_atoms;
        const std::size_t J = ij % n_atoms;
        (*dedup)[I][J][qp.first] = qp.second;
    }
    return dedup;
}

DenseWcQMap promote_real_gamma_wc_to_complex(
    const std::map<double, std::map<Vector3_Order<double>, Matd>> &real_q)
{
    DenseWcQMap complex_q;
    for (const auto &[freq, q_map] : real_q)
    {
        for (const auto &[q, mat] : q_map)
        {
            Matz cmat(mat.nr(), mat.nc(), mat.major());
            for (std::size_t i = 0; i < mat.size(); ++i) cmat.ptr()[i] = cplxdb{mat.ptr()[i], 0.0};
            complex_q[freq].emplace(q, std::move(cmat));
        }
    }
    return complex_q;
}

}  // namespace

BuiltWcResult build_wc_for_dataset(
    Dataset &ds,
    const LibrpaOptions &input_opts,
    const int ifreq_start,
    const int ifreq_end,
    const bool restore_full_q,
    const bool gamma_use_cut_coulomb,
    const bool export_bare_chi0)
{
    using librpa_int::global::lib_printf;
    using librpa_int::global::profiler;

    const auto opts = resolve_linear_algebra_options(input_opts);
    Dataset *pds = &ds;

    int thermal_input = opts.tfgrids_type == LIBRPA_TFGRID_FD_MATSUBARA ||
                        pds->mf.get_fermi_dirac_reference().enabled;
    MPI_Allreduce(MPI_IN_PLACE, &thermal_input, 1, MPI_INT, MPI_MAX, pds->comm_h.comm);
    const bool thermal = thermal_input != 0;

    if (thermal)
    {
        std::string preflight_error;
        try
        {
            if (opts.tfgrids_type != LIBRPA_TFGRID_FD_MATSUBARA ||
                !pds->mf.get_fermi_dirac_reference().enabled)
                throw LIBRPA_RUNTIME_ERROR(
                    "Finite-temperature Wc requires tfgrids_type = fd_matsubara and an explicit "
                    "Fermi-Dirac occupation reference");
            if (opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON)
                throw LIBRPA_RUNTIME_ERROR(
                    "Finite-temperature Wc requires replicated SCF eigenvectors");
            if (opts.replace_w_head == LIBRPA_SWITCH_ON && opts.option_dielect_func != 3)
                throw LIBRPA_RUNTIME_ERROR(
                    "Finite-temperature metallic head/wing requires option_dielect_func = 3");
            if (opts.chi0_method != LIBRPA_METHOD_CONVENTIONAL &&
                opts.parallel_routing != LIBRPA_ROUTING_AUTO &&
                opts.parallel_routing != LIBRPA_ROUTING_LIBRI &&
                opts.parallel_routing != LIBRPA_ROUTING_LIBGDLA)
                throw LIBRPA_RUNTIME_ERROR(
                    "Finite-temperature space-time Wc requires LibRI or LibGDLA routing");
        }
        catch (const std::exception &e)
        {
            preflight_error = e.what();
        }
        int failed = preflight_error.empty() ? 0 : 1;
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, pds->comm_h.comm);
        if (failed)
        {
            const std::string msg = preflight_error.empty()
                                        ? std::string("Finite-temperature Wc preflight failed on another rank")
                                        : preflight_error;
            throw LIBRPA_RUNTIME_ERROR(msg);
        }
    }

    if (const char *error = gw_optics_error(opts)) throw LIBRPA_RUNTIME_ERROR(error);
    const auto optical = gw_optics(opts);

    initialize_ds_global_ddla(*pds, opts);
    pds->p_chi0.reset();
    initialize_ds_tfgrids(*pds, opts);

    const int n_freq = static_cast<int>(pds->tfg.get_n_grids());
    const int checked_end = checked_wc_ifreq_end(ifreq_start, ifreq_end, n_freq);

    LibrpaParallelRouting routing = opts.parallel_routing;
    if (routing == LIBRPA_ROUTING_AUTO)
    {
        const int n_atoms = static_cast<int>(pds->atoms.size());
        routing = thermal ? LIBRPA_ROUTING_LIBRI
                          : decide_auto_routing(n_atoms, opts.nfreq * pds->pbc.get_n_cells_bvk());
    }

    if (opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON)
    {
        if (uses_libri_layout(routing))
            pds->redistribute_eigvecs_kpara_2d();
        else
            pds->redistribute_eigvecs_kpara();
    }

    initialize_ds_atpairs_local(*pds, routing);
    pds->redistribute_coulomb_blacs2ap();
    initialize_ds_headwing(*pds, opts, optical.wing);

    initialize_ds_chi0(*pds, opts);
    auto &chi0 = *(pds->p_chi0);

    if (export_bare_chi0) prepare_ds_chi0_export(*pds, opts);

    LibrpaMethod chi0_method = opts.chi0_method;
    if (chi0_method == LIBRPA_METHOD_AUTO || chi0_method == LIBRPA_METHOD_UNSET)
    {
        chi0_method = (thermal || pds->tfg.has_time_grids())
                          ? LIBRPA_METHOD_SPACE_TIME
                          : LIBRPA_METHOD_CONVENTIONAL;
    }

    const bool use_shrink_abfs = opts.use_shrink_abfs == LIBRPA_SWITCH_ON;
    const bool shrink_chi_from_full_abfs =
        use_shrink_abfs && opts.use_shrink_chi == LIBRPA_SWITCH_ON;
    const auto &cs_data_chi0 =
        use_shrink_abfs && !shrink_chi_from_full_abfs ? pds->cs_data_shrink : pds->cs_data;
    const auto &basis_aux_chi0 =
        use_shrink_abfs && !shrink_chi_from_full_abfs ? pds->basis_aux_shrink : pds->basis_aux;
    std::map<Vector3_Order<double>, ComplexMatrix> empty_sinvS;
    auto &sinvS_chi0 = shrink_chi_from_full_abfs ? pds->sinvS : empty_sinvS;

    profiler.start("wc_rf_chi0_build", "Build response function chi0 for Wc");
    chi0.build(routing, chi0_method, cs_data_chi0, pds->atpairs_local,
               basis_aux_chi0, sinvS_chi0, pds->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON, false);
    profiler.stop("wc_rf_chi0_build");

    if (export_bare_chi0) export_ds_chi0(*pds, opts, routing, chi0_method);
    pds->comm_h.barrier();

    profiler.start("wc_rf_compute_wc", "Compute screened interaction Wc(q, iw)");
    std::vector<double> epsmac_LF_imagfreq;
    if (opts.replace_w_head == LIBRPA_SWITCH_ON && !pds->epsmacs_imagfreq.empty())
    {
        if (optical.head)
        {
            if (pds->epsmacs_imagfreq.size() != chi0.tfg.get_freq_nodes().size())
                throw LIBRPA_RUNTIME_ERROR(
                    "analytic head/wing dielectric data must match chi0 frequency grid");
            epsmac_LF_imagfreq = pds->epsmacs_imagfreq;
        }
        else
        {
            epsmac_LF_imagfreq = interpolate_dielec_func(
                opts.option_dielect_func, pds->omegas_imagfreq, pds->epsmacs_imagfreq,
                chi0.tfg.get_freq_nodes());
        }
    }

    const bool strict_2d_complete_wc = strict_2d_complete_wc_requested(
        opts.replace_w_head == LIBRPA_SWITCH_ON, opts.option_dielect_func,
        opts.use_2d_dielectric == LIBRPA_SWITCH_ON);
    validate_strict_2d_complete_wc_runtime(
        strict_2d_complete_wc, !epsmac_LF_imagfreq.empty(),
        pds->p_headwing != nullptr && pds->p_headwing->strict_2d_coulomb_head_configured());
    validate_strict_2d_gw_coulomb_choices(strict_2d_complete_wc,
                                          opts.use_fullcoul_eps == LIBRPA_SWITCH_ON,
                                          opts.use_fullcoul_wc == LIBRPA_SWITCH_ON);

    BuiltWcResult out;
    out.used_shrink_abfs = use_shrink_abfs;
    out.used_crystal_q_symmetry =
        chi0.qpoint_view().restore_mode == SymmetryQPointRestoreMode::FULL_CRYSTAL;
    if (opts.replace_w_head == LIBRPA_SWITCH_ON && opts.option_dielect_func == 3 &&
        pds->p_headwing != nullptr)
    {
        for (int f = ifreq_start; f < checked_end; ++f)
            if (pds->p_headwing->is_metallic_static_frequency(f))
                out.used_metallic_static_gamma = true;
    }

    const atpair_k_cplx_mat_t *coul_eps_ptr = opts.use_fullcoul_eps ? &pds->vq : &pds->vq_cut;
    const atpair_k_cplx_mat_t *coul_wc_ptr = opts.use_fullcoul_wc ? &pds->vq : &pds->vq_cut;
    if (gamma_use_cut_coulomb)
    {
        out.owned_coul_wc =
            build_gamma_cut_hybrid_coulomb(pds->comm_h, pds->pbc, pds->vq, pds->vq_cut);
        coul_wc_ptr = out.owned_coul_wc.get();
        if (opts.replace_w_head != LIBRPA_SWITCH_ON)
            coul_eps_ptr = out.owned_coul_wc.get();
    }

    // Deduplicate Coulomb blocks across MPI ranks (shallow shared_ptr ownership) so replicated
    // driver loads (e.g. parallel_routing = rtau) are never summed nprocs times inside compute_Wc_freq_q.
    std::unique_ptr<atpair_k_cplx_mat_t> dedup_coul_eps;
    const std::size_t n_atoms_coul = pds->basis_aux.n_atoms;
    const bool same_coul_map = (coul_eps_ptr == coul_wc_ptr);
    if (pds->comm_h.nprocs > 1 && n_atoms_coul > 0 && !pds->pbc.klist_full.empty())
    {
        auto dedup_wc = deduplicate_coulomb_across_ranks(
            pds->comm_h, pds->pbc, n_atoms_coul, *coul_wc_ptr);
        out.owned_coul_wc = std::move(dedup_wc);
        coul_wc_ptr = out.owned_coul_wc.get();
        if (same_coul_map)
        {
            coul_eps_ptr = coul_wc_ptr;
        }
        else
        {
            dedup_coul_eps = deduplicate_coulomb_across_ranks(
                pds->comm_h, pds->pbc, n_atoms_coul, *coul_eps_ptr);
            coul_eps_ptr = dedup_coul_eps.get();
        }
    }
    out.coul_wc_used = coul_wc_ptr;

    const auto &wc_desc_abf = use_shrink_abfs ? pds->desc_abf_shrink : pds->desc_abf;
    const bool debug = global::should_output(LIBRPA_VERBOSE_DEBUG);
    auto wc_raw = compute_Wc_freq_q(
        chi0, *coul_eps_ptr, *coul_wc_ptr, opts.sqrt_coulomb_threshold,
        opts.replace_w_head == LIBRPA_SWITCH_ON, opts.option_dielect_func,
        epsmac_LF_imagfreq, pds->p_headwing.get(), pds->blacs_h, wc_desc_abf,
        debug, opts.output_dir, opts.use_gpu == LIBRPA_SWITCH_ON,
        opts.eigensolver_method, opts.linear_algorithm, &pds->wc_coulomb_cache);
    profiler.stop("wc_rf_compute_wc");

    DenseWcQMap promoted_real;
    const DenseWcQMap &source_wc =
        wc_raw.complex_q.empty() ? (promoted_real = promote_real_gamma_wc_to_complex(wc_raw.real_q))
                                 : wc_raw.complex_q;

    profiler.start("wc_rf_prepare_slice", "Unfold and restore requested Wc frequency slice");
    out.slice = prepare_wc_freq_q_slice(
        pds->comm_h, source_wc, pds->pbc, pds->tfg, ifreq_start, checked_end,
        wc_desc_abf, pds->desc_abf, pds->basis_aux, restore_full_q,
        use_shrink_abfs ? &pds->sinvS : nullptr,
        &chi0.qpoint_view(), &pds->symmetry_context);
    profiler.stop("wc_rf_prepare_slice");

    pds->p_chi0.reset();
    release_free_mem();
    return out;
}

}  // namespace librpa_int::api

void librpa_init_wc_export_controls(LibrpaWcExportControls *controls)
{
    if (!controls) return;
    controls->export_rspace_mtx = 1;
    controls->export_qspace_npz = 0;
    controls->export_qspace_ibz_only = 0;
    controls->gamma_use_cut_coulomb = 0;
}

void librpa_compute_wc_rf(LibrpaHandler *h, const LibrpaOptions *p_opts,
                          const LibrpaWcExportControls *controls)
{
    using namespace librpa_int;
    if (!p_opts) throw LIBRPA_INVALID_ARGUMENT("librpa_compute_wc_rf requires non-null options");

    LibrpaWcExportControls eff{};
    if (controls)
        eff = *controls;
    else
        librpa_init_wc_export_controls(&eff);

    if (!eff.export_rspace_mtx && !eff.export_qspace_npz)
    {
        throw LIBRPA_INVALID_ARGUMENT(
            "librpa_compute_wc_rf requires at least one of export_rspace_mtx or export_qspace_npz");
    }

    auto pds = librpa_int::api::get_dataset_instance(h);
    global::ScopedTimer timer("api_compute_wc_rf", "Standalone Wc(R/q, iw) build and export");

    const bool need_full_q = (eff.export_rspace_mtx != 0) || (eff.export_qspace_ibz_only == 0);
    const auto built = librpa_int::api::build_wc_for_dataset(
        *pds, *p_opts, p_opts->ifreq_output_wc_start, p_opts->ifreq_output_wc_end,
        need_full_q, eff.gamma_use_cut_coulomb != 0, true);

    const int ifreq_end = checked_wc_ifreq_end(
        p_opts->ifreq_output_wc_start, p_opts->ifreq_output_wc_end,
        static_cast<int>(pds->tfg.get_n_grids()));

    if (eff.export_rspace_mtx)
    {
        export_dense_wc_rspace_mtx(
            pds->comm_h, built.slice.wc_freq_q, pds->pbc, pds->tfg,
            p_opts->ifreq_output_wc_start, ifreq_end,
            p_opts->output_wc_rf_atom_pair == LIBRPA_SWITCH_ON,
            p_opts->output_dir, pds->desc_abf, pds->basis_aux);
    }

    if (eff.export_qspace_npz)
    {
        export_dense_wc_qspace_npz(
            pds->comm_h, built.slice.wc_freq_q, built.slice.qpoints, built.slice.q_star_weights,
            pds->pbc, pds->tfg, p_opts->ifreq_output_wc_start, ifreq_end,
            !built.slice.is_full_bz, p_opts->output_dir, pds->desc_abf, pds->basis_aux);
    }
}
