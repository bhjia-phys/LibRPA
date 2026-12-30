#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "../io/global_io.h"
#include "../mpi/collective_stage.h"
#include "../utils/gw_options.h"
#include "instance_manager.h"
#include "dataset_helper.h"
#include "hartree_input.h"
#include "gw_response_helper.h"
#include "librpa_compute.h"
#include "options.h"
#include "qsgw_helper.h"

struct LibrpaQsgwTask
{
    std::unique_ptr<librpa_int::qsgw::Task> task;
    std::shared_ptr<librpa_int::Dataset> dataset;
};

namespace
{
using namespace librpa_int;
using namespace librpa_int::qsgw;

// D and exchange use stored weights while G is evaluated from the spectrum.
// Checking the total charge alone cannot detect two exchanged occupations.
void validate_thermal_reference(const Dataset& ds)
{
    const auto& mf = ds.mf;
    const auto& fd = mf.get_fermi_dirac_reference();
    validate_fermi_dirac_chemical_potential(fd, mf.get_efermi());
    if (fd.max_occupation_per_band != 2.0 / (mf.get_n_spins() * mf.get_n_spinor()) ||
        ds.pbc.weight_k.size() != static_cast<std::size_t>(mf.get_n_kpoints()))
        throw LIBRPA_INVALID_ARGUMENT("Thermal QSGW spin capacity or k-point count mismatch");
    for (int k = 0; k < mf.get_n_kpoints(); ++k)
    {
        const double capacity = ds.pbc.weight_k[k] * fd.max_occupation_per_band;
        if (!std::isfinite(capacity) || capacity <= 0)
            throw LIBRPA_INVALID_ARGUMENT("Thermal QSGW requires positive k-point weights");
        for (int s = 0; s < mf.get_n_spins(); ++s)
            for (int n = 0; n < mf.get_n_bands(); ++n)
            {
                const double occupation = mf.get_weight()[s](k, n) / capacity;
                const double expected = fermi_dirac_occupation(
                    mf.get_eigenvals()[s](k, n) - fd.chemical_potential_ha, fd.kbt_ha);
                if (!std::isfinite(occupation) || occupation < 0 ||
                    std::abs(occupation - expected) > fd.occupation_tolerance)
                    throw LIBRPA_INVALID_ARGUMENT("QSGW occupation differs from FD reference");
            }
    }
}

// QSGW keeps complete, mutable eigenvectors for the iteration. The GW kernels
// share the same MeanField by reference, but expect only their local blocks.
// Extract those blocks directly from each replica, with no all-to-all transfer.
class ScopedQsgwKBlocks
{
    Dataset& ds;
    std::decay_t<decltype(ds.mf.get_eigenvectors())> saved;

public:
    explicit ScopedQsgwKBlocks(Dataset& dataset) : ds(dataset)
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
        ds.mark_eigvecs_kpara_2d_ready(/*temporary=*/true);
    }

    ScopedQsgwKBlocks(const ScopedQsgwKBlocks&) = delete;
    ScopedQsgwKBlocks& operator=(const ScopedQsgwKBlocks&) = delete;
    ~ScopedQsgwKBlocks()
    {
        ds.mf.get_eigenvectors().swap(saved);
        ds.reset_scf_eigvecs_kpara_state();
        ds.p_chi0.reset();
        // Fixed-reference projection and collection use the world BLACS grid.
        if (ds.p_exx) ds.p_exx->use_replicated_eigenvectors();
        if (ds.p_g0w0) ds.p_g0w0->use_replicated_eigenvectors();
    }
};

std::string copied(const char* text, const char* fallback) { return text ? text : fallback; }
Matz decode_matrix(const LibrpaQsgwMatrix& source)
{
    if (source.dimension <= 0 || !source.values_ri ||
        (source.row_major != 0 && source.row_major != 1))
        throw LIBRPA_INVALID_ARGUMENT("QSGW matrix dimensions/storage are invalid");
    Matz matrix(source.dimension, source.dimension, source.row_major ? MAJOR::ROW : MAJOR::COL);
    for (std::size_t i = 0; i < matrix.size(); ++i)
        matrix.ptr()[i] = {source.values_ri[2 * i], source.values_ri[2 * i + 1]};
    return matrix;
}
SpinKMatrixMap decode_matrices(int count, const LibrpaQsgwMatrix* source)
{
    if (count < 0 || (count && !source))
        throw LIBRPA_INVALID_ARGUMENT("QSGW matrix list is incomplete");
    SpinKMatrixMap result;
    for (int i = 0; i < count; ++i)
    {
        const auto& block = source[i];
        if (block.spin < 0 || block.kpoint < 0 ||
            !result[block.spin].emplace(block.kpoint, decode_matrix(block)).second)
            throw LIBRPA_INVALID_ARGUMENT("QSGW matrix repeats or has an invalid state index");
    }
    return result;
}
LocalizedMatrix decode_localized(const LibrpaLocalizedOperator& source, int dimension)
{
    if (source.dimension != dimension || source.n_blocks <= 0 || !source.blocks)
        throw LIBRPA_INVALID_ARGUMENT("QSGW native operator dimensions/blocks are incomplete");
    LocalizedMatrix result;
    for (int i = 0; i < source.n_blocks; ++i)
    {
        const auto& block = source.blocks[i];
        const LibrpaQsgwMatrix view{0, 0, dimension, block.row_major, block.values_ri};
        const Vector3_Order<int> r{block.translation[0], block.translation[1],
                                   block.translation[2]};
        if (!result.emplace(r, decode_matrix(view)).second)
            throw LIBRPA_INVALID_ARGUMENT("QSGW native operator repeats a lattice translation");
    }
    return result;
}
Cs_LRI decode_hartree_lri(const LibrpaQsgwInput& source, const AtomicBasis& basis_wfc)
{
#if !defined(LIBRPA_LIBRI_HAS_HARTREE) && !defined(LIBRPA_USE_LIBGDLA)
    (void)source;
    (void)basis_wfc;
    throw LIBRPA_INVALID_ARGUMENT(
        "QSGW Hartree feedback requires LibRI Hartree support");
#else
    if (source.n_hartree_lri_blocks < 0 ||
        (source.n_hartree_lri_blocks && !source.hartree_lri_blocks))
        throw LIBRPA_INVALID_ARGUMENT("QSGW unwrapped Hartree LRI blocks are incomplete");
    Cs_LRI result;
    result.use_libri = true;
    for (int index = 0; index < source.n_hartree_lri_blocks; ++index)
    {
        const auto& block = source.hartree_lri_blocks[index];
        if (block.atom_i < 0 || block.atom_j < 0 ||
            static_cast<std::size_t>(block.atom_i) >= basis_wfc.n_atoms ||
            static_cast<std::size_t>(block.atom_j) >= basis_wfc.n_atoms || block.n_aos_i <= 0 ||
            block.n_aos_j <= 0 || block.n_aux_i <= 0 || !block.values ||
            static_cast<std::size_t>(block.n_aos_i) != basis_wfc[block.atom_i] ||
            static_cast<std::size_t>(block.n_aos_j) != basis_wfc[block.atom_j])
            throw LIBRPA_INVALID_ARGUMENT("QSGW unwrapped Hartree LRI dimensions are invalid");
        const auto ni = static_cast<std::size_t>(block.n_aos_i);
        const auto nj = static_cast<std::size_t>(block.n_aos_j);
        const auto nmu = static_cast<std::size_t>(block.n_aux_i);
        RI::Tensor<double> tensor({nmu, ni, nj});
        for (std::size_t i = 0; i < ni; ++i)
            for (std::size_t j = 0; j < nj; ++j)
                for (std::size_t mu = 0; mu < nmu; ++mu)
                {
                    const double value = block.values[(i * nj + j) * nmu + mu];
                    if (!std::isfinite(value))
                        throw LIBRPA_INVALID_ARGUMENT(
                            "QSGW unwrapped Hartree LRI value is nonfinite");
                    tensor(mu, i, j) = value;
                }
        const std::array<int, 3> r{block.translation[0], block.translation[1],
                                   block.translation[2]};
        if (!result.data_libri[block.atom_i]
                 .emplace(std::make_pair(block.atom_j, r), std::move(tensor))
                 .second)
            throw LIBRPA_INVALID_ARGUMENT("QSGW unwrapped Hartree LRI repeats a physical key");
    }
    return result;
#endif
}
}  // namespace

librpa_int::qsgw::Task& librpa_int::api::qsgw_task_instance(LibrpaQsgwTask* task)
{
    if (!task || !task->task) throw LIBRPA_INVALID_ARGUMENT("Missing QSGW task");
    return *task->task;
}

librpa_int::dataset_ptr_t librpa_int::api::qsgw_task_dataset(LibrpaQsgwTask* task)
{
    qsgw_task_instance(task);
    return task->dataset;
}

void librpa_init_qsgw_controls(LibrpaQsgwControls* controls)
{
    if (!controls) throw LIBRPA_INVALID_ARGUMENT("Missing QSGW controls");
    *controls = {1,
                 10,
                 10,
                 0,
                 0.2,
                 2.0 / 27.211386245988,
                 1.0e-4,
                 "none",
                 "reference",
                 "none",
                 "qsgw_checkpoint.bin",
                 0,
                 1,
                 1,
                 0,
                 2147483647,
                 0,
                 0,
                 1,
                 1,
                 80,
                 1.0e-9};
}
LibrpaQsgwTask* librpa_create_qsgw_task(LibrpaHandler* handler, const LibrpaOptions* options,
                                        const LibrpaQsgwControls* controls)
{
    using namespace librpa_int;
    using namespace librpa_int::qsgw;
    auto ds = api::get_dataset_instance(handler);
    // The native G0W0/cRPA route arms an expanded full-BZ eigenframe on the dataset.
    // That frame belongs to the task that built it: make_analytic_headwing selects it
    // on `headwing_full_bz_ready` alone, so a QSGW task would otherwise differentiate
    // its own live H/S/r on the previous task's mesh and velocity, and would also drop
    // the symmetric wing path. QSGW never arms a frame of its own, so drop any
    // inherited one here; the G0W0/cRPA prepare step arms its frame after this point.
    ds->invalidate_native_headwing_frame();
    TaskControls input;
    collective_all_stage(
        ds->comm_h, "QSGW task controls",
        [&]
        {
            if (!options || !controls)
                throw LIBRPA_INVALID_ARGUMENT("Missing QSGW options/controls");
            if (ds->eigvecs_kpara_ready() || ds->band_eigvecs_kpara_2d_ready())
                throw LIBRPA_INVALID_ARGUMENT("QSGW requires replicated input eigenvectors");
            if (options->tfgrids_type == LIBRPA_TFGRID_FD_MATSUBARA)
            {
                if (!ds->mf.get_fermi_dirac_reference().enabled || !ds->external_thermal_gw_grid)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "Thermal QSGW requires FD occupations and an external GW transform");
                if (options->use_2d_dielectric == LIBRPA_SWITCH_ON ||
                    options->use_kpara_scf_eigvec == LIBRPA_SWITCH_ON ||
                    (ds->mf.get_n_spinor() != 1 &&
                     !(ds->mf.get_n_spinor() == 2 && ds->mf.get_n_spins() == 1)) ||
                    (options->parallel_routing != LIBRPA_ROUTING_AUTO &&
                     !uses_libri_layout(options->parallel_routing)))
                    throw LIBRPA_INVALID_ARGUMENT(
                        "Thermal QSGW requires 3D, scalar or SOC (n_spins=1, n_spinor=2), "
                        "LibRI/LibGDLA and replicated SCF states");
                if (options->parallel_routing == LIBRPA_ROUTING_LIBGDLA)
                {
#ifndef LIBRPA_USE_LIBGDLA
                    throw LIBRPA_INVALID_ARGUMENT(
                        "Thermal QSGW with parallel_routing=libgdla requires LIBRPA_USE_LIBGDLA=ON");
#endif
                }
                if (options->use_gpu == LIBRPA_SWITCH_ON)
                {
                    if (options->parallel_routing == LIBRPA_ROUTING_LIBGDLA)
                    {
#if !(defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)) || !defined(LIBRPA_USE_DDLA) || \
    !defined(LIBRPA_USE_LIBGDLA)
                        throw LIBRPA_INVALID_ARGUMENT(
                            "Thermal LibGDLA GPU QSGW requires CUDA/HIP, DDLA and LibGDLA");
#endif
                    }
                    else
                    {
#if !defined(LIBRPA_USE_HIP) || !defined(LIBRPA_USE_DDLA) || !defined(__GPU_RI)
                        throw LIBRPA_INVALID_ARGUMENT(
                            "Thermal GPU QSGW requires HIP, DDLA and LIBRPA_USE_LIBRI_GPU");
#endif
                    }
                }
                if (tetrahedron_source_g_requested())
                    throw LIBRPA_INVALID_ARGUMENT("Thermal QSGW requires direct mesh summation");
                if (options->read_sigc_mat_rf == LIBRPA_SWITCH_ON)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "Thermal QSGW must rebuild Sigma at each update; use a QSGW checkpoint");
                validate_thermal_reference(*ds);
                if (options->replace_w_head == LIBRPA_SWITCH_ON && options->option_dielect_func != 3)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "Thermal QSGW head and wing require option_dielect_func=3");
            }
            input.qsgw_min_iter = controls->min_iterations;
            input.qsgw_max_iter = controls->max_iterations;
            input.qsgw_unoccupied_keep = controls->unoccupied_keep;
            input.qsgw_cut_mode = controls->cut_mode;
            input.qsgw_mixing_beta = controls->mixing_beta;
            input.qsgw_cut_shift_ha = controls->cut_shift_ha;
            input.qsgw_convergence_tolerance_ev = controls->convergence_tolerance_ev;
            input.qsgw_mixer = copied(controls->mixer, "none");
            input.qsgw_headwing_velocity = copied(controls->velocity_mode, "reference");
            input.qsgw_restart_file = copied(controls->restart_file, "none");
            input.qsgw_checkpoint_file = copied(controls->checkpoint_file, "none");
            input.qsgw_write_iteration_matrices = controls->output_matrices != 0;
            input.qsgw_output_qp = controls->output_qp != 0;
            input.qsgw_export_hamiltonian_for_pyatb = controls->export_hamiltonian != 0;
            input.i_state_low = controls->state_low;
            input.i_state_high = controls->state_high;
            input.interband_velocity = controls->interband_velocity != 0;
            input.expand_ibz = controls->expand_ibz != 0;
            input.qsgw_update_hartree = controls->update_hartree != 0;
            input.qsgw_hartree_inner = controls->hartree_inner != 0;
            input.qsgw_hartree_max_iter = controls->hartree_max_iter;
            input.qsgw_hartree_tol_ev = controls->hartree_tol_ev;
            if (input.qsgw_update_hartree && input.qsgw_hartree_inner &&
                (input.qsgw_hartree_max_iter < 1 || !std::isfinite(input.qsgw_hartree_tol_ev) ||
                 input.qsgw_hartree_tol_ev <= 0))
                throw LIBRPA_INVALID_ARGUMENT("Invalid QSGW Hartree inner loop controls");
#if !defined(LIBRPA_LIBRI_HAS_HARTREE) && !defined(LIBRPA_USE_LIBGDLA)
            if (input.qsgw_update_hartree)
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW Hartree feedback requires LibRI Hartree support");
#endif
            if (input.qsgw_min_iter < 1 || input.qsgw_max_iter < input.qsgw_min_iter ||
                input.qsgw_unoccupied_keep < 0 ||
                (input.qsgw_cut_mode != 0 && input.qsgw_cut_mode != 1) ||
                !std::isfinite(input.qsgw_cut_shift_ha) ||
                !std::isfinite(input.qsgw_convergence_tolerance_ev) ||
                input.qsgw_convergence_tolerance_ev <= 0.0 ||
                (input.qsgw_mixer != "none" && input.qsgw_mixer != "linear" &&
                 input.qsgw_mixer != "pulay") ||
                !(input.qsgw_mixing_beta > 0.0 && input.qsgw_mixing_beta <= 1.0) ||
                (input.qsgw_headwing_velocity != "reference" &&
                 input.qsgw_headwing_velocity != "rotate_reference" &&
                 input.qsgw_headwing_velocity != "current_hr"))
                throw LIBRPA_INVALID_ARGUMENT(
                    "Invalid QSGW iteration, mixing or velocity controls");
        });
    const std::array<int, 3> local_collective_controls{
        input.qsgw_update_hartree ? 1 : 0,
        (input.qsgw_update_hartree && input.qsgw_hartree_inner) ? 1 : 0,
        input.qsgw_cut_mode};
    auto root_collective_controls = local_collective_controls;
    ds->comm_h.bcast(root_collective_controls.data(),
                     static_cast<int>(root_collective_controls.size()), 0);
    collective_all_stage(
        ds->comm_h, "QSGW task control agreement",
        [&]
        {
            if (local_collective_controls != root_collective_controls)
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW Hartree feedback mode and cut mode must match across MPI ranks");
        });
    auto normalized = resolve_linear_algebra_options(*options);
    normalized.parallel_routing =
        fixed_basis_routing(normalized, input.qsgw_update_hartree);
    auto result = std::make_unique<LibrpaQsgwTask>();
    result->dataset = ds;
    auto context = std::make_shared<TaskContext>(TaskContext{
        ds->atoms, ds->basis_wfc, ds->blacs_h, ds->comm_h, ds->is_band_calc_done, ds->kfrac_band_list,
        ds->mf, ds->mf_band, ds->p_exx, ds->p_g0w0, ds->p_headwing, ds->pbc,
        ds->symmetry_context, ds->tfg, ds->velocity_matrix,
        ds->basis_aux, ds->basis_aux_shrink, ds->basis_convention,
        [ds] { return build_hartree_density_k(*ds); },
        [ds](bool keep_symmetry) { ds->invalidate_compute_objects(keep_symmetry); },
        [ds](int spins, int kpoints, int bands, int aos, int spinor)
        {
            ds->mf.set(spins, kpoints, bands, aos, spinor, 0, bands, 0, aos);
            ds->comm_h.barrier();
            KPointBlacsProcessShape shape;
            shape.favor_square_blacs_grid = true;
            auto& context = ds->scfk_blacs_ctxt;
            context.init(shape, ds->comm_h.comm, kpoints);
            ds->comm_h.barrier();
            const int ao_block = get_capped_blacs_block_size(aos, wfc_gemm_block_size_opt,
                                                             context.blacs_h);
            const int band_block = get_capped_blacs_block_size(bands, wfc_gemm_block_size_opt,
                                                               context.blacs_h);
            ds->desc_wfc_kb = context.create_array_desc(aos, bands, ao_block, band_block);
            ds->desc_wfc_kb_full = context.create_array_desc(aos, bands, aos, bands);
        },
        [ds](const LibrpaOptions& opts) { initialize_ds_tfgrids(*ds, opts); },
        [ds](const LibrpaOptions& opts, bool wing)
        {
            std::optional<ScopedQsgwKBlocks> local;
            if (wing && opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON &&
                uses_libri_layout(opts.parallel_routing))
            {
                local.emplace(*ds);
                global::ofs_myid << "QSGW wing: temporary-kBLACS" << std::endl;
            }
            auto optical = opts;
            if (!local) optical.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
            initialize_ds_headwing(*ds, optical, wing);
        },
        [ds](const LibrpaOptions& opts, std::vector<Matz> head_tensors,
             std::vector<Matz> wing_mu_tensors, bool need_wing)
        {
            const auto& headwing_basis_aux =
                opts.use_shrink_abfs == LIBRPA_SWITCH_ON ? ds->basis_aux_shrink : ds->basis_aux;
            const auto& freqs = ds->tfg.get_freq_nodes();
            auto optical = std::make_unique<diele_func>(
                ds->mf, ds->velocity_matrix, ds->pbc.kfrac_list, ds->basis_wfc, headwing_basis_aux,
                freqs, ds->mf.get_n_aos(), ds->mf.get_n_states(), ds->mf.get_n_spins(),
                headwing_basis_aux.nb_total, ds->pbc, ds->comm_h, ds->blacs_h, false, nullptr,
                nullptr);
            optical->use_2d_dielectric = opts.use_2d_dielectric == LIBRPA_SWITCH_ON;
            if (opts.use_2d_dielectric == LIBRPA_SWITCH_ON &&
                ds->strict_2d_auxiliary_monopole_norm_squared > 0.0)
            {
                optical->configure_strict_2d_coulomb_head(
                    true, ds->strict_2d_auxiliary_monopole_norm_squared);
            }
            else
            {
                optical->configure_strict_2d_coulomb_head(
                    opts.use_2d_dielectric == LIBRPA_SWITCH_ON);
            }
            for (const auto &[atom, c] : ds->atoms.coords_frac)
                optical->coord_frac[atom] = {c.x, c.y, c.z};
            optical->set_gamma_cell_quad(opts.gamma_cell_quad);
            optical->use_soc = ds->mf.get_n_spinor() > 1;
            optical->debug = global::should_output(LIBRPA_VERBOSE_DEBUG);
            optical->set_precomputed_headwing(std::move(head_tensors), std::move(wing_mu_tensors),
                                              need_wing);
            ds->p_headwing = std::move(optical);
            ds->epsmacs_imagfreq = ds->p_headwing->get_head_vec();
            ds->omegas_imagfreq = freqs;
        },
        [ds](bool rotations)
        {
            reject_spinor_symmetry_speedup(*ds, "QSGW state");
            initialize_symmetry_context(*ds, rotations);
        },
        [ds](const LibrpaOptions& opts, const ResponseObserver& response)
        {
            std::optional<ScopedQsgwKBlocks> local;
            if (opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON)
            {
                if (response || !uses_libri_layout(opts.parallel_routing))
                    throw LIBRPA_INVALID_ARGUMENT(
                        "temporary k-BLACS blocks require LibRI or LibGDLA without shared cRPA");
                // The common build skips redistribution for ready k-BLACS blocks.
                local.emplace(*ds);
            }
            api::build_gw_sigma_for_task(*ds, opts, response);
        },
        [ds]() -> const ThermalGWTransform& {
            if (!ds->external_thermal_gw_grid)
                throw LIBRPA_INVALID_ARGUMENT("Missing thermal QSGW transform");
            return ds->external_thermal_gw_grid->transform;
        }});
    result->task = std::make_unique<Task>(std::move(context), normalized, std::move(input));
    return result.release();
}
void librpa_set_qsgw_hr_atom_pair_images(LibrpaQsgwTask* task, int enabled)
{
    librpa_int::api::qsgw_task_instance(task).set_hr_atom_pair_images(enabled != 0);
}
void librpa_set_qsgw_static_basis(LibrpaQsgwTask* task, const char* basis)
{
    librpa_int::api::qsgw_task_instance(task).set_static_basis(
        basis ? std::string(basis) : std::string("live_eigenbasis"));
}
void librpa_set_qsgw_smooth_degeneracy_ev(LibrpaQsgwTask* task, double width_ev)
{
    librpa_int::api::qsgw_task_instance(task).set_smooth_degeneracy_ev(width_ev);
}
void librpa_set_qsgw_offdiag_zero_mode(LibrpaQsgwTask* task, const char* mode)
{
    librpa_int::api::qsgw_task_instance(task).set_offdiag_zero_mode(
        mode ? std::string(mode) : std::string("pade"));
}
void librpa_set_qsgw_optics_k_refinement(LibrpaQsgwTask* task, int base_factor, int refine_depth,
                                         double refine_tol)
{
    librpa_int::api::qsgw_task_instance(task).set_optics_k_refinement(base_factor, refine_depth,
                                                                      refine_tol);
}
void librpa_set_qsgw_symmetrize_hamiltonian(LibrpaQsgwTask* task, int enabled)
{
    librpa_int::api::qsgw_task_instance(task).set_symmetrize_hamiltonian(enabled != 0);
}
void librpa_prepare_qsgw_task(LibrpaQsgwTask* task)
{
    librpa_int::api::qsgw_task_instance(task).prepare();
}
void librpa_set_qsgw_input(LibrpaQsgwTask* task, const LibrpaQsgwInput* root_input)
{
    using namespace librpa_int;
    using namespace librpa_int::qsgw;
    auto& engine = api::qsgw_task_instance(task);
    TaskInput input;
    collective_all_stage(
        task->dataset->comm_h, "QSGW numeric input",
        [&]
        {
            if (!task->dataset->comm_h.is_root()) return;
            if (!root_input) throw LIBRPA_INVALID_ARGUMENT("Missing QSGW numeric input on root");
            input.vxc = decode_matrices(root_input->n_vxc, root_input->vxc);
            input.vxc_band = decode_matrices(root_input->n_vxc_band, root_input->vxc_band);
            input.vxc_basis = root_input->vxc_in_ao_basis ? VxcBasis::Nao : VxcBasis::State;
            input.inplane_area_bohr2 = root_input->inplane_area_bohr2;
            input.auxiliary_monopole_norm_squared = root_input->auxiliary_monopole_norm_squared;
            if (root_input->hartree_n_aux < 0 ||
                (root_input->hartree_n_aux > 0 && !root_input->hartree_coulomb_q0_ri) ||
                (root_input->hartree_n_aux == 0 && root_input->hartree_coulomb_q0_ri))
                throw LIBRPA_INVALID_ARGUMENT("QSGW Hartree auxiliary metric is incomplete");
            if (root_input->hartree_n_aux > 0)
                input.hartree_coulomb_q0 = decode_matrix(
                    {0, 0, root_input->hartree_n_aux, 1, root_input->hartree_coulomb_q0_ri});
            if (root_input->n_hartree_lri_blocks != 0 || root_input->hartree_lri_blocks)
                input.hartree_cs_raw = decode_hartree_lri(*root_input, task->dataset->basis_wfc);
            if (const auto* source = root_input->native_operators)
            {
                auto& operators = input.ao_operators.emplace();
                operators.dimension = source->overlap.dimension;
                operators.overlap = decode_localized(source->overlap, operators.dimension);
                for (int axis = 0; axis < 3; ++axis)
                    operators.position[axis] =
                        decode_localized(source->position[axis], operators.dimension);
                if (source->n_spins <= 0 || !source->hamiltonian)
                    throw LIBRPA_INVALID_ARGUMENT("QSGW native Hamiltonians are incomplete");
                for (int spin = 0; spin < source->n_spins; ++spin)
                    operators.native_dft_hamiltonian.push_back(decode_localized(
                        source->hamiltonian[spin],
                        task->dataset->mf.get_n_aos() * task->dataset->mf.get_n_spinor()));
            }
        });
    engine.set_input(std::move(input));
}
void librpa_set_qsgw_output_sink(LibrpaQsgwTask* task, LibrpaQsgwOutputSink sink, void* user_data)
{
    using namespace librpa_int;
    api::qsgw_task_instance(task).set_output(
        [sink, user_data](const qsgw::TaskOutput& event)
        {
            if (!sink) return;
            std::vector<LibrpaLocalizedBlock> blocks;
            LibrpaLocalizedOperator op{};
            if (event.hamiltonian)
            {
                for (const auto& [r, matrix] : *event.hamiltonian)
                    blocks.push_back({{r.x, r.y, r.z},
                                      reinterpret_cast<const double*>(matrix.ptr()),
                                      matrix.major() == MAJOR::ROW});
                op.dimension =
                    event.hamiltonian->empty() ? 0 : event.hamiltonian->begin()->second.nr();
                op.n_blocks = blocks.size();
                op.blocks = blocks.data();
            }
            const LibrpaQsgwOutput output{static_cast<LibrpaQsgwOutputKind>(event.kind),
                                          event.iteration,
                                          event.spin,
                                          event.append,
                                          event.text.c_str(),
                                          event.text.size(),
                                          event.hamiltonian ? &op : nullptr};
            if (sink(&output, user_data) != 0)
                throw LIBRPA_RUNTIME_ERROR("QSGW output sink failed");
        });
}
void librpa_run_qsgw_task(LibrpaQsgwTask* task) { librpa_int::api::qsgw_task_instance(task).run(); }
void librpa_delete_qsgw_task(LibrpaQsgwTask* task) { delete task; }
