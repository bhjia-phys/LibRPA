#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../../src/io/fs.h"
#include "../../src/io/global_io.h"
#include "../../src/mpi/global_mpi.h"
#include "../../src/utils/profiler.h"
#include "../driver.h"
#include "../read_data.h"
#include "../task.h"
#include "librpa_options.h"
#include "task_helper.h"

void driver::task_pairing_w()
{
    using namespace librpa_int;
    using namespace librpa_int::global;

    profiler.start("pairing_w", "Cooper-channel screened interaction W(E, E') for IsoME");

    const bool need_vq_cut =
        !driver::get_bool(opts.use_fullcoul_eps) ||
        !driver::get_bool(opts.use_fullcoul_wc) ||
        driver_params.pairing_gamma_use_cut_coulomb;

    if (need_vq_cut)
    {
        profiler.start("read_vq_cut", "Load truncated Coulomb");
        auto routing = opts.parallel_routing;
        if (routing == LIBRPA_ROUTING_AUTO)
            routing = decide_auto_routing(n_atoms, n_kpoints * opts.nfreq);

        if (routing == LIBRPA_ROUTING_RTAU)
        {
            read_Vq_full(driver_params.input_dir, driver_params.prefix_coul_cut, true,
                         driver_params.version_coul_reader,
                         driver::get_bool(opts.use_shrink_abfs));
        }
        else
        {
            read_Vq_row(driver_params.input_dir, driver_params.prefix_coul_cut, opts.vq_threshold,
                        local_atpair, true, driver_params.version_coul_reader,
                        driver::get_bool(opts.use_shrink_abfs));
        }
        profiler.stop("read_vq_cut");
    }

    driver::prepare_driver_gw_optics();

    LibrpaPairingControls controls{};
    librpa_init_pairing_controls(&controls);
    controls.energy_min_ev = driver_params.pairing_energy_min_ev;
    controls.energy_max_ev = driver_params.pairing_energy_max_ev;
    controls.energy_step_ev = driver_params.pairing_energy_step_ev;
    controls.energy_broadening_ev = driver_params.pairing_energy_broadening_ev;
    controls.dos_floor_per_ev = driver_params.pairing_dos_floor_per_ev;
    controls.bare_mode_floor_ha = driver_params.pairing_bare_mode_floor_ha;
    controls.ifreq = driver_params.pairing_ifreq;
    controls.use_q_symmetry = driver_params.pairing_use_q_symmetry ? 1 : 0;
    controls.gamma_use_cut_coulomb = driver_params.pairing_gamma_use_cut_coulomb ? 1 : 0;
    controls.export_wc_rf = driver_params.pairing_export_wc_rf ? 1 : 0;
    controls.export_qspace_npz = driver_params.pairing_export_qspace_npz ? 1 : 0;
    controls.check_reciprocity = driver_params.pairing_check_reciprocity ? 1 : 0;

    const auto result = h.compute_pairing_w(opts, &controls);

    std::string io_error;
    if (mpi_comm_global_h.is_root())
    {
        try
        {
            const std::filesystem::path outdir(opts.output_dir);
            std::filesystem::create_directories(outdir);
            const int n_e = result.summary.n_energies;

            {
                std::ofstream dos_file(outdir / "dos_ev.dat");
                dos_file << "# efermi = 0.0 eV | energy (eV), DOS (states/eV/cell/spin)\n";
                dos_file << std::scientific << std::setprecision(16);
                for (int i = 0; i < n_e; ++i)
                {
                    dos_file << result.energy_grid_ev[static_cast<std::size_t>(i)] << ' '
                             << result.dos_per_ev[static_cast<std::size_t>(i)] << '\n';
                }
                dos_file.close();
                if (!dos_file) throw std::runtime_error("failed writing dos_ev.dat");
            }

            {
                std::ofstream weep_file(outdir / "weep_ev.dat");
                weep_file << "# efermi = 0.0 eV | energy 1 (eV), energy 2 (eV), W (eV)\n";
                weep_file << std::scientific << std::setprecision(16);
                for (int i = 0; i < n_e; ++i)
                {
                    const double ei = result.energy_grid_ev[static_cast<std::size_t>(i)];
                    for (int j = 0; j < n_e; ++j)
                    {
                        const double ej = result.energy_grid_ev[static_cast<std::size_t>(j)];
                        const double wij =
                            result.weep_ev[static_cast<std::size_t>(i) * n_e + j];
                        weep_file << ei << ' ' << ej << ' ' << wij << '\n';
                    }
                }
                weep_file.close();
                if (!weep_file) throw std::runtime_error("failed writing weep_ev.dat");
            }

            {
                std::ofstream meta(outdir / "pairing_w_summary.json");
                meta << std::setprecision(17)
                     << "{\n"
                     << "  \"n_energies\": " << result.summary.n_energies << ",\n"
                     << "  \"fermi_ha\": " << result.summary.fermi_ha << ",\n"
                     << "  \"omega_ha\": " << result.summary.omega_ha << ",\n"
                     << "  \"fermi_dos_per_ev\": " << result.summary.fermi_dos_per_ev << ",\n"
                     << "  \"fermi_weep_ev\": " << result.summary.fermi_weep_ev << ",\n"
                     << "  \"fermi_mu\": " << result.summary.fermi_mu << ",\n"
                     << "  \"gamma_fermi_weep_ev\": " << result.summary.gamma_fermi_weep_ev << ",\n"
                     << "  \"max_reciprocity_error_ev\": " << result.summary.max_reciprocity_error_ev << ",\n"
                     << "  \"n_q_evaluated\": " << result.summary.n_q_evaluated << ",\n"
                     << "  \"n_q_full\": " << result.summary.n_q_full << ",\n"
                     << "  \"used_metallic_static_gamma\": "
                     << (result.summary.used_metallic_static_gamma ? "true" : "false") << ",\n"
                     << "  \"gamma_use_cut_coulomb\": "
                     << (driver_params.pairing_gamma_use_cut_coulomb ? "true" : "false") << ",\n"
                     << "  \"energy_min_ev\": " << driver_params.pairing_energy_min_ev << ",\n"
                     << "  \"energy_max_ev\": " << driver_params.pairing_energy_max_ev << ",\n"
                     << "  \"energy_step_ev\": " << driver_params.pairing_energy_step_ev << ",\n"
                     << "  \"energy_broadening_ev\": " << driver_params.pairing_energy_broadening_ev << ",\n"
                     << "  \"isome_input\": {\n"
                     << "    \"cDOS_flag\": 0,\n"
                     << "    \"include_Weep\": 1,\n"
                     << "    \"spinDos\": 1,\n"
                     << "    \"ef\": 0.0,\n"
                     << "    \"efW\": 0.0,\n"
                     << "    \"dos_unit\": \"eV\",\n"
                     << "    \"Weep_unit\": \"eV\"\n"
                     << "  }\n"
                     << "}\n";
                meta.close();
                if (!meta) throw std::runtime_error("failed writing pairing_w_summary.json");
            }

            lib_printf(LIBRPA_VERBOSE_CRITICAL,
                       "IsoME Cooper-pairing output written to %s:\n"
                       "| N_sigma(E_F)         (eV^-1): %.12f\n"
                       "| W(E_F, E_F)             (eV): %.12f\n"
                       "| Gamma share W_0(E_F)    (eV): %.12f\n"
                       "| mu = N_sigma * W            : %.12f\n"
                       "| max |W(E,E') - W(E',E)| (eV): %.6e\n",
                       opts.output_dir,
                       result.summary.fermi_dos_per_ev,
                       result.summary.fermi_weep_ev,
                       result.summary.gamma_fermi_weep_ev,
                       result.summary.fermi_mu,
                       result.summary.max_reciprocity_error_ev);
        }
        catch (const std::exception &e)
        {
            io_error = std::string("task_pairing_w output write failed: ") + e.what();
        }
    }

    int local_failed = io_error.empty() ? 0 : 1;
    int any_failed = 0;
    mpi_comm_global_h.allreduce(&local_failed, &any_failed, 1, MPI_MAX);
    if (any_failed)
    {
        const std::string msg =
            io_error.empty() ? std::string("task_pairing_w failed on root rank") : io_error;
        throw LIBRPA_RUNTIME_ERROR(msg);
    }

    mpi_comm_global_h.barrier();
    profiler.stop("pairing_w");
}
