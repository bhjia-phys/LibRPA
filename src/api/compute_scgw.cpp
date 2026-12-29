#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/scgw/task.h"
#include "../io/global_io.h"
#include "../mpi/collective_stage.h"
#include "../utils/gw_options.h"
#include "../utils/utils_mem.h"
#include "dataset_helper.h"
#include "gw_response_helper.h"
#include "hartree_input.h"
#include "instance_manager.h"
#include "librpa_compute.h"
#include "options.h"

struct LibrpaScgwTask
{
    std::unique_ptr<librpa_int::scgw::Task> task;
    std::shared_ptr<librpa_int::Dataset> dataset;
    std::shared_ptr<librpa_int::api::CachedScreenedCoulomb> wc_cache;
};

namespace
{
using namespace librpa_int;

std::string copied_str(const char* text, const char* fallback)
{
    return text ? text : fallback;
}

Matz decode_matrix(const LibrpaQsgwMatrix& source)
{
    if (source.dimension <= 0 || !source.values_ri ||
        (source.row_major != 0 && source.row_major != 1))
        throw LIBRPA_INVALID_ARGUMENT("SCGW matrix dimensions/storage are invalid");
    Matz matrix(source.dimension, source.dimension, source.row_major ? MAJOR::ROW : MAJOR::COL);
    for (std::size_t i = 0; i < matrix.size(); ++i)
        matrix.ptr()[i] = {source.values_ri[2 * i], source.values_ri[2 * i + 1]};
    return matrix;
}

qsgw::SpinKMatrixMap decode_matrices(int count, const LibrpaQsgwMatrix* source)
{
    if (count < 0 || (count && !source))
        throw LIBRPA_INVALID_ARGUMENT("SCGW matrix list is incomplete");
    qsgw::SpinKMatrixMap result;
    for (int i = 0; i < count; ++i)
    {
        const auto& block = source[i];
        if (block.spin < 0 || block.kpoint < 0 ||
            !result[block.spin].emplace(block.kpoint, decode_matrix(block)).second)
            throw LIBRPA_INVALID_ARGUMENT("SCGW matrix repeats or has an invalid state index");
    }
    return result;
}

Cs_LRI decode_hartree_lri(const LibrpaScgwInput& source, const AtomicBasis& basis_wfc)
{
#if !defined(LIBRPA_LIBRI_HAS_HARTREE) && !defined(LIBRPA_USE_LIBGDLA)
    (void)source;
    (void)basis_wfc;
    throw LIBRPA_INVALID_ARGUMENT("SCGW Hartree feedback requires LibRI or LibGDLA Hartree support");
#else
    if (source.n_hartree_lri_blocks < 0 ||
        (source.n_hartree_lri_blocks && !source.hartree_lri_blocks))
        throw LIBRPA_INVALID_ARGUMENT("SCGW unwrapped Hartree LRI blocks are incomplete");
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
            throw LIBRPA_INVALID_ARGUMENT("SCGW unwrapped Hartree LRI dimensions are invalid");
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
                        throw LIBRPA_INVALID_ARGUMENT("SCGW unwrapped Hartree LRI value is nonfinite");
                    tensor(mu, i, j) = value;
                }
        const std::array<int, 3> r{block.translation[0], block.translation[1],
                                   block.translation[2]};
        if (!result.data_libri[block.atom_i]
                 .emplace(std::make_pair(block.atom_j, r), std::move(tensor))
                 .second)
            throw LIBRPA_INVALID_ARGUMENT("SCGW unwrapped Hartree LRI repeats a physical key");
    }
    return result;
#endif
}

scgw::Task& scgw_task_instance(LibrpaScgwTask* task)
{
    if (!task || !task->task) throw LIBRPA_INVALID_ARGUMENT("Missing SCGW task");
    return *task->task;
}

}  // namespace

void librpa_init_scgw_controls(LibrpaScgwControls* controls)
{
    if (!controls) throw LIBRPA_INVALID_ARGUMENT("Missing SCGW controls");
    *controls = {
        1,              /* min_iterations */
        25,             /* max_iterations */
        -1,             /* n_poles */
        0.35,           /* mixing_beta */
        1.0e-5,         /* convergence_tolerance_g */
        1.0e-3,         /* convergence_tolerance_ev */
        "diis_sigma",   /* mixer */
        1,              /* update_w */
        1,              /* update_hartree */
        0,              /* fix_mu */
        1,              /* output_qp */
        1,              /* output_spectrum */
        -25.0,          /* spec_omega_min_ev */
        20.0,           /* spec_omega_max_ev */
        0.05,           /* spec_omega_step_ev */
        0.15,           /* spec_eta_ev */
        0,              /* state_low */
        2147483647,     /* state_high */
        0,              /* expand_ibz */
        10,             /* unoccupied_keep */
        0,              /* cut_mode */
        2.0 / 27.211386245988, /* cut_shift_ha */
        1,              /* hartree_inner */
        0,              /* hf_inner */
        50,             /* hartree_max_iter */
        1.0e-6,         /* hartree_tol_ev */
        "none",         /* restart_file */
        "scgw_checkpoint.bin" /* checkpoint_file */
    };
}

LibrpaScgwTask* librpa_create_scgw_task(LibrpaHandler* handler, const LibrpaOptions* options,
                                        const LibrpaScgwControls* controls)
{
    using namespace librpa_int;
    auto ds = api::get_dataset_instance(handler);
    ds->invalidate_native_headwing_frame();

    scgw::TaskControls input;
    collective_all_stage(
        ds->comm_h, "SCGW task controls",
        [&]
        {
            if (!options || !controls)
                throw LIBRPA_INVALID_ARGUMENT("Missing SCGW options/controls");
            if (ds->eigvecs_kpara_ready() || ds->band_eigvecs_kpara_2d_ready())
                throw LIBRPA_INVALID_ARGUMENT("SCGW requires replicated input eigenvectors");

            input.scgw_min_iter = controls->min_iterations;
            input.scgw_max_iter = controls->max_iterations;
            input.scgw_n_poles = controls->n_poles;
            input.scgw_mixing_beta = controls->mixing_beta;
            input.scgw_convergence_tolerance_g = controls->convergence_tolerance_g;
            input.scgw_convergence_tolerance_ev = controls->convergence_tolerance_ev;
            input.scgw_mixer = copied_str(controls->mixer, "diis_sigma");
            input.scgw_update_w = controls->update_w != 0;
            input.scgw_update_hartree = controls->update_hartree != 0;
            input.scgw_fix_mu = controls->fix_mu != 0;
            input.scgw_output_qp = controls->output_qp != 0;
            input.scgw_output_spectrum = controls->output_spectrum != 0;
            input.scgw_spec_omega_min_ev = controls->spec_omega_min_ev;
            input.scgw_spec_omega_max_ev = controls->spec_omega_max_ev;
            input.scgw_spec_omega_step_ev = controls->spec_omega_step_ev;
            input.scgw_spec_eta_ev = controls->spec_eta_ev;
            input.i_state_low = controls->state_low;
            input.i_state_high = controls->state_high;
            input.expand_ibz = controls->expand_ibz != 0;
            input.scgw_unoccupied_keep = controls->unoccupied_keep;
            input.scgw_cut_mode = controls->cut_mode;
            input.scgw_cut_shift_ha = controls->cut_shift_ha;
            input.scgw_hartree_inner = controls->hartree_inner != 0;
            input.scgw_hf_inner = controls->hf_inner != 0;
            input.scgw_hartree_max_iter = controls->hartree_max_iter;
            input.scgw_hartree_tol_ev = controls->hartree_tol_ev;
            input.scgw_restart_file = copied_str(controls->restart_file, "none");
            input.scgw_checkpoint_file = copied_str(controls->checkpoint_file, "none");

            if (input.scgw_unoccupied_keep < 0 ||
                (input.scgw_cut_mode != 0 && input.scgw_cut_mode != 1) ||
                !std::isfinite(input.scgw_cut_shift_ha))
            {
                throw LIBRPA_INVALID_ARGUMENT("Invalid SCGW active-subspace cut controls");
            }
            if (input.scgw_hartree_max_iter < 1 || !std::isfinite(input.scgw_hartree_tol_ev) ||
                input.scgw_hartree_tol_ev <= 0.0)
            {
                throw LIBRPA_INVALID_ARGUMENT("Invalid SCGW inner static-loop controls");
            }

            if (input.scgw_min_iter < 1 || input.scgw_max_iter < input.scgw_min_iter ||
                (input.scgw_n_poles != -1 && input.scgw_n_poles < 8) ||
                !(input.scgw_mixing_beta > 0.0 && input.scgw_mixing_beta <= 1.0) ||
                !std::isfinite(input.scgw_convergence_tolerance_g) ||
                input.scgw_convergence_tolerance_g <= 0.0 ||
                !std::isfinite(input.scgw_convergence_tolerance_ev) ||
                input.scgw_convergence_tolerance_ev <= 0.0 ||
                (input.scgw_mixer != "diis_sigma" && input.scgw_mixer != "linear_sigma" &&
                 input.scgw_mixer != "linear_g"))
            {
                throw LIBRPA_INVALID_ARGUMENT("Invalid SCGW iteration or mixing controls");
            }
            if (input.scgw_output_spectrum &&
                (!std::isfinite(input.scgw_spec_omega_min_ev) ||
                 !std::isfinite(input.scgw_spec_omega_max_ev) ||
                 !std::isfinite(input.scgw_spec_omega_step_ev) ||
                 !std::isfinite(input.scgw_spec_eta_ev) ||
                 input.scgw_spec_omega_step_ev <= 0.0 ||
                 input.scgw_spec_eta_ev <= 0.0 ||
                 input.scgw_spec_omega_max_ev < input.scgw_spec_omega_min_ev))
            {
                throw LIBRPA_INVALID_ARGUMENT("Invalid SCGW real-axis spectral grid parameters");
            }
#if !defined(LIBRPA_LIBRI_HAS_HARTREE) && !defined(LIBRPA_USE_LIBGDLA)
            if (input.scgw_update_hartree)
                throw LIBRPA_INVALID_ARGUMENT(
                    "SCGW Hartree feedback requires LibRI or LibGDLA Hartree support");
#endif
        });

    auto normalized = resolve_linear_algebra_options(*options);
    normalized.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
    normalized.parallel_routing = fixed_basis_routing(normalized, input.scgw_update_hartree);
    if (normalized.parallel_routing == LIBRPA_ROUTING_AUTO)
        normalized.parallel_routing = LIBRPA_ROUTING_LIBRI;

    auto result = std::make_unique<LibrpaScgwTask>();
    result->dataset = ds;
    result->wc_cache = std::make_shared<api::CachedScreenedCoulomb>();
    auto wc_cache = result->wc_cache;

    auto context = std::make_shared<scgw::TaskContext>(scgw::TaskContext{
        ds->atoms, ds->basis_wfc, ds->blacs_h, ds->comm_h, ds->is_band_calc_done,
        ds->kfrac_band_list, ds->mf, ds->mf_band, ds->p_exx, ds->p_g0w0, ds->p_headwing,
        ds->pbc, ds->symmetry_context, ds->tfg,
        ds->basis_aux, ds->basis_aux_shrink, ds->basis_convention,
        [ds] { return build_hartree_density_k(*ds); },
        [ds](bool keep_symmetry)
        {
            if (keep_symmetry)
            {
                ds->p_exx.reset();
                ds->p_chi0.reset();
                ds->p_g0w0.reset();
                ds->is_band_calc_done = false;
            }
            else
            {
                ds->invalidate_compute_objects(false);
            }
        },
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
        [ds](const LibrpaOptions& opts, bool wing) { initialize_ds_headwing(*ds, opts, wing); },
        [ds](bool rotations)
        {
            reject_spinor_symmetry_speedup(*ds, "SCGW state");
            initialize_symmetry_context(*ds, rotations);
        },
        [ds, wc_cache](const LibrpaOptions& opts, bool cache_w0, bool reuse_w0)
        {
            api::build_gw_sigma_for_task(*ds, opts, {}, false,
                                         (cache_w0 || reuse_w0) ? wc_cache.get() : nullptr,
                                         reuse_w0);
        },
        [ds, routing = normalized.parallel_routing](const LibrpaOptions& opts)
        {
            resolve_use_symmetry_exx(opts, ds->pbc);
            initialize_ds_global_ddla(*ds, opts);
            initialize_ds_atpairs_local(*ds, routing);
            ds->redistribute_coulomb_blacs2ap();
            ds->p_exx.reset();
            build_ds_exx(*ds, opts, routing, "scgw_inner_exx");
            ds->comm_h.barrier();
            release_free_mem();
        }});
    result->task = std::make_unique<scgw::Task>(std::move(context), normalized, std::move(input));
    return result.release();
}

void librpa_prepare_scgw_task(LibrpaScgwTask* task)
{
    scgw_task_instance(task).prepare();
}

void librpa_set_scgw_input(LibrpaScgwTask* task, const LibrpaScgwInput* root_input)
{
    using namespace librpa_int;
    auto& engine = scgw_task_instance(task);
    scgw::TaskInput input;
    collective_all_stage(
        task->dataset->comm_h, "SCGW numeric input",
        [&]
        {
            if (!task->dataset->comm_h.is_root()) return;
            if (!root_input) throw LIBRPA_INVALID_ARGUMENT("Missing SCGW numeric input on root");
            input.vxc = decode_matrices(root_input->n_vxc, root_input->vxc);
            input.vxc_band = decode_matrices(root_input->n_vxc_band, root_input->vxc_band);
            input.vxc_basis =
                root_input->vxc_in_ao_basis ? qsgw::VxcBasis::Nao : qsgw::VxcBasis::State;
            input.inplane_area_bohr2 = root_input->inplane_area_bohr2;
            input.auxiliary_monopole_norm_squared = root_input->auxiliary_monopole_norm_squared;
            if (root_input->hartree_n_aux < 0 ||
                (root_input->hartree_n_aux > 0 && !root_input->hartree_coulomb_q0_ri) ||
                (root_input->hartree_n_aux == 0 && root_input->hartree_coulomb_q0_ri))
                throw LIBRPA_INVALID_ARGUMENT("SCGW Hartree auxiliary metric is incomplete");
            if (root_input->hartree_n_aux > 0)
                input.hartree_coulomb_q0 = decode_matrix(
                    {0, 0, root_input->hartree_n_aux, 1, root_input->hartree_coulomb_q0_ri});
            if (root_input->n_hartree_lri_blocks != 0 || root_input->hartree_lri_blocks)
                input.hartree_cs_raw = decode_hartree_lri(*root_input, task->dataset->basis_wfc);
        });
    engine.set_input(std::move(input));
}

void librpa_set_scgw_output_sink(LibrpaScgwTask* task, LibrpaScgwOutputSink sink, void* user_data)
{
    using namespace librpa_int;
    static_assert(static_cast<int>(scgw::OutputKind::Hartree) ==
                      static_cast<int>(LIBRPA_SCGW_HARTREE),
                  "scgw::OutputKind enum order must match LibrpaScgwOutputKind");
    static_assert(static_cast<int>(scgw::OutputKind::ScgwHqpBand) ==
                      static_cast<int>(LIBRPA_SCGW_HQP_BAND),
                  "scgw::OutputKind::ScgwHqpBand must match LIBRPA_SCGW_HQP_BAND");
    scgw_task_instance(task).set_output(
        [sink, user_data](const scgw::TaskOutput& event)
        {
            if (!sink) return;
            const LibrpaScgwOutput output{static_cast<LibrpaScgwOutputKind>(event.kind),
                                          event.iteration,
                                          event.spin,
                                          event.append ? 1 : 0,
                                          event.text.c_str(),
                                          event.text.size()};
            if (sink(&output, user_data) != 0)
                throw LIBRPA_RUNTIME_ERROR("SCGW output sink failed");
        });
}

void librpa_run_scgw_task(LibrpaScgwTask* task)
{
    scgw_task_instance(task).run();
}

void librpa_delete_scgw_task(LibrpaScgwTask* task)
{
    delete task;
}
