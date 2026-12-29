#include <exception>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "../../src/io/fs.h"
#include "../../src/io/global_io.h"
#include "../../src/mpi/collective_stage.h"
#include "../../src/utils/constants.h"
#include "../../src/utils/gw_options.h"
#include "../../src/utils/utils_mem.h"
#include "../driver.h"
#include "../qsgw/vxc_io.h"
#include "../read_data.h"
#include "../reader/localized_operator_io.h"
#include "../reader_2d_coulomb_head.h"
#include "../task.h"
#include "librpa_compute.h"
#include "librpa_input.h"

namespace
{
using namespace librpa_int;

std::string input_path(const std::string& base, const std::string& filename)
{
    return is_absolute_path(filename) ? filename : join_path(base, filename);
}

template <class Function>
void root_stage(const std::string& label, Function&& operation)
{
    const auto& comm = global::mpi_comm_global_h;
    collective_all_stage(comm, label,
                         [&]
                         {
                             if (comm.is_root()) operation();
                         });
}

struct LocalizedOperatorView
{
    std::vector<LibrpaLocalizedBlock> blocks;
    LibrpaLocalizedOperator view{};

    explicit LocalizedOperatorView(const librpa_int::LocalizedMatrix& matrix)
    {
        for (const auto& [translation, values] : matrix)
        {
            if (!view.dimension) view.dimension = values.nr();
            if (values.nr() != view.dimension || values.nc() != view.dimension)
                throw LIBRPA_RUNTIME_ERROR("Native operator contains inconsistent block shapes");
            blocks.push_back({{translation.x, translation.y, translation.z},
                              reinterpret_cast<const double*>(values.ptr()),
                              values.is_row_major() ? 1 : 0});
        }
        view.n_blocks = static_cast<int>(blocks.size());
        view.blocks = blocks.data();
    }
};

void prepare_scgw_native_velocity()
{
    const auto& comm = global::mpi_comm_global_h;
    const auto& params = driver::driver_params;
    LocalizedAoOperators operators;
    std::vector<LocalizedMatrix> hamiltonians;
    std::vector<LocalizedOperatorView> storage;
    std::vector<LibrpaLocalizedOperator> h_views;
    LibrpaNativeVelocityInput input{};
    collective_all_stage(
        comm, "SCGW native operator input",
        [&]
        {
            if (!comm.is_root()) return;
            const double energy_scale = params.g0w0_hr_unit == "Ry"   ? 0.5
                                        : params.g0w0_hr_unit == "eV" ? 1.0 / HA2EV
                                                                      : 1.0;
            const double length_scale = params.g0w0_rr_unit == "Angstrom" ? ANG2BOHR : 1.0;
            operators = librpa::reader::read_headwing_ao_operators(
                input_path(params.input_dir, params.g0w0_fn_sr),
                input_path(params.input_dir, params.g0w0_fn_rr), length_scale);
            hamiltonians.push_back(librpa::reader::read_headwing_hamiltonian_csr(
                input_path(params.input_dir, params.g0w0_fn_hr), energy_scale));
            if (!params.g0w0_fn_hr_spin1.empty())
                hamiltonians.push_back(librpa::reader::read_headwing_hamiltonian_csr(
                    input_path(params.input_dir, params.g0w0_fn_hr_spin1), energy_scale));
            storage.reserve(4 + hamiltonians.size());
            storage.emplace_back(operators.overlap);
            input.overlap = storage.back().view;
            for (int axis = 0; axis < 3; ++axis)
            {
                storage.emplace_back(operators.position[axis]);
                input.position[axis] = storage.back().view;
            }
            for (const auto& hamiltonian : hamiltonians)
            {
                storage.emplace_back(hamiltonian);
                h_views.push_back(storage.back().view);
            }
            input.n_spins = static_cast<int>(h_views.size());
            input.hamiltonian = h_views.data();
            if (driver::get_bool(driver::opts.use_2d_dielectric))
            {
                const auto metadata = read_strict_2d_coulomb_head_metadata(
                    join_path(params.input_dir, "librpa_2d_coulomb_head.txt"));
                input.inplane_area_bohr2 = metadata.inplane_area_bohr2;
                input.auxiliary_monopole_norm_squared = metadata.auxiliary_monopole_norm_squared;
            }
        });
    driver::h.prepare_native_velocity(driver::opts, comm.is_root() ? &input : nullptr, true);
}

std::vector<LibrpaQsgwMatrix> matrix_views(const librpa::reader::VxcMatrices& matrices)
{
    std::vector<LibrpaQsgwMatrix> result;
    for (const auto& [spin, ks] : matrices)
        for (const auto& [k, matrix] : ks)
        {
            if (matrix.nr() != matrix.nc()) throw std::runtime_error("SCGW Vxc must be square");
            result.push_back({spin, k, matrix.nr(), matrix.major() == MAJOR::ROW,
                              reinterpret_cast<const double*>(matrix.ptr())});
        }
    return result;
}

struct ScgwOutputFiles
{
    std::string directory;
    std::exception_ptr error;

    int write(const LibrpaScgwOutput& event)
    {
        try
        {
            std::string filename;
            std::ostringstream name;
            switch (event.kind)
            {
                case LIBRPA_SCGW_ITERATIONS:
                    filename = "scgw_iterations.dat";
                    break;
                case LIBRPA_SCGW_QUASIPARTICLES:
                    filename = "scgw_qp.csv";
                    break;
                case LIBRPA_SCGW_GRID_SPECTRUM:
                    filename = "spectrum_sc.dat";
                    break;
                case LIBRPA_SCGW_BAND_SPECTRUM:
                    filename = "scgw_spectrum_kpath.dat";
                    break;
                case LIBRPA_SCGW_HARTREE:
                    filename = "scgw_hartree.csv";
                    break;
                case LIBRPA_SCGW_GW_BAND_ITER1:
                    name << "GW_band_spin_" << (event.spin + 1) << "_iter1.dat";
                    filename = name.str();
                    break;
                case LIBRPA_SCGW_KS_BAND:
                    name << "KS_band_spin_" << (event.spin + 1) << ".dat";
                    filename = name.str();
                    break;
                case LIBRPA_SCGW_HF_BAND:
                    name << "HF_band_spin_" << (event.spin + 1) << ".dat";
                    filename = name.str();
                    break;
                case LIBRPA_SCGW_SCGW_BAND:
                    name << "SCGW_band_spin_" << (event.spin + 1) << ".dat";
                    filename = name.str();
                    break;
                case LIBRPA_SCGW_HQP_BAND:
                    name << "SCGW_Hqp_band_spin_" << (event.spin + 1) << ".dat";
                    filename = name.str();
                    break;
            }
            std::ofstream file(join_path(directory, filename),
                               event.append ? std::ios::app : std::ios::trunc);
            file.write(event.text, static_cast<std::streamsize>(event.text_size));
            if (!file) throw std::runtime_error("Cannot write SCGW output " + filename);

            // Also mirror final SCGW_band_spin_S.dat to GW_band_spin_S.dat for compatibility
            // with existing LibRPA band-structure postprocessing tools.
            if (event.kind == LIBRPA_SCGW_SCGW_BAND && !event.append)
            {
                std::ostringstream alias;
                alias << "GW_band_spin_" << (event.spin + 1) << ".dat";
                std::ofstream alias_file(join_path(directory, alias.str()), std::ios::trunc);
                alias_file.write(event.text, static_cast<std::streamsize>(event.text_size));
            }
            return 0;
        }
        catch (...)
        {
            error = std::current_exception();
            return 1;
        }
    }
};

}  // namespace

void driver::task_scgw()
{
    using namespace librpa_int;
    using namespace global;

    if (driver_params.constants_choice == "aims" && driver_params.scgw_vxc_basis != "state")
        throw LIBRPA_RUNTIME_ERROR("FHI-aims SCGW Vxc requires the KS-state basis");

    const auto* handler = h.get_c_handler();
    int ns, nk, nstates, naos, nspinor;
    librpa_get_meanfield_dimensions(handler, 0, &ns, &nk, &nstates, &naos, &nspinor);
    const int source_nk = nk;

    LibrpaScgwControls controls;
    librpa_init_scgw_controls(&controls);
    controls.min_iterations = driver_params.scgw_min_iter;
    controls.max_iterations = driver_params.scgw_max_iter;
    controls.n_poles = driver_params.scgw_n_poles;
    controls.mixing_beta = driver_params.scgw_mixing_beta;
    controls.convergence_tolerance_g = driver_params.scgw_convergence_tolerance_g;
    controls.convergence_tolerance_ev = driver_params.scgw_convergence_tolerance_ev;
    controls.mixer = driver_params.scgw_mixer.c_str();
    controls.update_w = driver_params.scgw_update_w ? 1 : 0;
    controls.update_hartree = driver_params.scgw_update_hartree ? 1 : 0;
    controls.fix_mu = driver_params.scgw_fix_mu ? 1 : 0;
    controls.output_qp = driver_params.scgw_output_qp ? 1 : 0;
    controls.output_spectrum = driver_params.scgw_output_spectrum ? 1 : 0;
    controls.spec_omega_min_ev = driver_params.scgw_spec_omega_min_ev;
    controls.spec_omega_max_ev = driver_params.scgw_spec_omega_max_ev;
    controls.spec_omega_step_ev = driver_params.scgw_spec_omega_step_ev;
    controls.spec_eta_ev = driver_params.scgw_spec_eta_ev;
    controls.state_low = driver_params.i_state_low;
    controls.state_high = driver_params.i_state_high;
    controls.expand_ibz = driver_params.scgw_expand_ibz ? 1 : 0;
    controls.unoccupied_keep = driver_params.scgw_unoccupied_keep;
    controls.cut_mode = driver_params.scgw_cut_mode;
    controls.cut_shift_ha = driver_params.scgw_cut_shift_ha;
    controls.hartree_inner = driver_params.scgw_hartree_inner ? 1 : 0;
    controls.hf_inner = driver_params.scgw_hf_inner ? 1 : 0;
    controls.hartree_max_iter = driver_params.scgw_hartree_max_iter;
    controls.hartree_tol_ev = driver_params.scgw_hartree_tol_ev;
    controls.restart_file = driver_params.scgw_restart_file.c_str();
    controls.checkpoint_file = driver_params.scgw_checkpoint_file.c_str();

    std::optional<librpa::reader::HartreeCoulombQ0> hartree_metric;
    std::vector<librpa::reader::HartreeLriBlock> hartree_lri;
    if (controls.update_hartree)
    {
        root_stage(
            "SCGW dedicated Hartree metric input",
            [&]
            {
                hartree_metric = read_hartree_coulomb_q0(
                    driver_params.input_dir, driver_params.prefix_coul_hartree,
                    driver_params.version_coul_reader, get_bool(opts.use_shrink_abfs));
                hartree_lri = read_hartree_lri_blocks(
                    driver_params.input_dir, driver_params.prefix_lri_coeff_hartree,
                    get_bool(opts.use_shrink_abfs));
            });
    }

    auto task = h.create_scgw_task(opts, controls);
    librpa_prepare_scgw_task(task.get());
    librpa_get_meanfield_dimensions(handler, 0, &ns, &nk, &nstates, &naos, &nspinor);

    const auto band_path = input_path(driver_params.input_dir, driver_params.fn_band_kpath_info);
    int has_band = 0;
    root_stage(
        "SCGW band-path discovery",
        [&]
        {
            has_band = !driver_params.fn_band_kpath_info.empty() && path_exists(band_path.c_str());
            lib_printf("SCGW band k-path file %s %s; %s\n", band_path.c_str(),
                       has_band ? "found" : "not found",
                       has_band ? "include band-path updates" : "use SCF-grid updates only");
        });
    mpi_comm_global_h.bcast(&has_band, 1, 0);
    if (has_band)
    {
        collective_all_stage(mpi_comm_global_h, "SCGW band k-path input",
                             [&] { read_band_kpath_info(band_path); });
        mpi_comm_global_h.barrier();
        collective_all_stage(mpi_comm_global_h, "SCGW band mean-field input",
                             [&] { read_band_meanfield_data(driver_params.input_dir); });
        mpi_comm_global_h.barrier();
    }

    read_Vq_row(driver_params.input_dir, driver_params.prefix_coul_cut, opts.vq_threshold,
                local_atpair, true, driver_params.version_coul_reader,
                get_bool(opts.use_shrink_abfs));

    const auto optical = librpa_int::gw_optics(opts);
    const bool use_head = optical.head;
    const auto file_df = input_path(driver_params.input_dir, driver_params.fn_dielfunc);
    if (use_head)
    {
        if (driver_params.option_velocity == "native")
            prepare_scgw_native_velocity();
        else
            read_headwing_input(driver_params.input_dir, optical.wing);
    }
    else if (get_bool(opts.replace_w_head) && path_exists(file_df.c_str()))
    {
        std::vector<double> omegas_dielect;
        std::vector<double> dielect_func;
        read_dielec_func(file_df, omegas_dielect, dielect_func);
        h.set_dielect_func_imagfreq(omegas_dielect, dielect_func);
    }
    else if (get_bool(opts.replace_w_head))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "replace_w_head = true needs an optical input: options 3, 4, and 53 build the "
            "head/wing from a velocity source, while options 0, 1, 2, and 5 read " +
            file_df + "; none is available");
    }

    librpa::reader::VxcMatrices vxc, vxc_band;
    std::vector<LibrpaQsgwMatrix> vxc_views, band_views;
    std::vector<LibrpaQsgwLriBlock> hartree_lri_views;
    LibrpaScgwInput input{};
    root_stage(
        "SCGW host numerical input",
        [&]
        {
            const bool aims = driver_params.constants_choice == "aims";
            vxc = librpa::reader::read_qsgw_vxc(
                driver_params.input_dir, driver_params.prefix_vxc_scf, ns, source_nk, nspinor,
                aims, false);
            if (has_band)
            {
                int bs, bk, bn, ba, bc;
                librpa_get_meanfield_dimensions(handler, 1, &bs, &bk, &bn, &ba, &bc);
                vxc_band = librpa::reader::read_qsgw_vxc(
                    driver_params.input_dir, driver_params.prefix_vxc_band, bs, bk, bc, aims, true);
            }
            vxc_views = matrix_views(vxc);
            band_views = matrix_views(vxc_band);
            input.n_vxc = static_cast<int>(vxc_views.size());
            input.vxc = vxc_views.data();
            input.n_vxc_band = static_cast<int>(band_views.size());
            input.vxc_band = band_views.data();
            input.vxc_in_ao_basis = driver_params.scgw_vxc_basis == "nao";
            if (hartree_metric)
            {
                input.hartree_n_aux = hartree_metric->dimension;
                input.hartree_coulomb_q0_ri =
                    reinterpret_cast<const double*>(hartree_metric->values.data());
                for (const auto& block : hartree_lri)
                    hartree_lri_views.push_back(
                        {block.atom_i,
                         block.atom_j,
                         {block.translation[0], block.translation[1], block.translation[2]},
                         block.n_aos_i,
                         block.n_aos_j,
                         block.n_aux_i,
                         block.values.data()});
                input.n_hartree_lri_blocks = static_cast<int>(hartree_lri_views.size());
                input.hartree_lri_blocks = hartree_lri_views.data();
            }
            if (use_head && get_bool(opts.use_2d_dielectric))
            {
                const auto metadata = read_strict_2d_coulomb_head_metadata(
                    join_path(driver_params.input_dir, "librpa_2d_coulomb_head.txt"));
                input.inplane_area_bohr2 = metadata.inplane_area_bohr2;
                input.auxiliary_monopole_norm_squared = metadata.auxiliary_monopole_norm_squared;
            }
        });

    librpa_set_scgw_input(task.get(), mpi_comm_global_h.is_root() ? &input : nullptr);
    std::vector<librpa::reader::HartreeLriBlock>().swap(hartree_lri);
    std::vector<LibrpaQsgwLriBlock>().swap(hartree_lri_views);
    hartree_metric.reset();
    vxc.clear();
    vxc_band.clear();
    std::vector<LibrpaQsgwMatrix>().swap(vxc_views);
    std::vector<LibrpaQsgwMatrix>().swap(band_views);
    release_free_mem();

    ScgwOutputFiles outputs{opts.output_dir, {}};
    librpa_set_scgw_output_sink(
        task.get(),
        [](const LibrpaScgwOutput* event, void* context)
        { return static_cast<ScgwOutputFiles*>(context)->write(*event); },
        &outputs);

    try
    {
        librpa_run_scgw_task(task.get());
    }
    catch (...)
    {
        if (outputs.error) std::rethrow_exception(outputs.error);
        throw;
    }
}
