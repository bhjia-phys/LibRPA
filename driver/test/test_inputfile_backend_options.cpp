#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../driver.h"
#include "../inputfile.h"
#include "../../src/utils/dev_options.h"

namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

void parse(const std::string &path, const std::string &settings, bool set_cpu_default = true,
           const char *task = "print_minimax")
{
    driver::driver_params = driver::DriverParams{};
    librpa_init_options(&driver::opts);
    librpa_int::global::dev_opts = librpa_int::DevOptions{};
    {
        std::ofstream input(path);
        input << "task = " << task << "\n";
        if (set_cpu_default) input << "use_gpu_replace_scalapack = false\n";
        input << settings;
        require(bool(input), "failed to write backend input fixture");
    }
    parse_inputfile_to_params(path);
}

void check_symmetry(LibrpaSwitch exx, LibrpaSwitch gw, LibrpaSwitch rpa)
{
    require(driver::opts.use_symmetry_exx == exx && driver::opts.use_symmetry_gw == gw &&
            driver::opts.use_symmetry_rpa == rpa, "unexpected symmetry switches");
}

void check_selected(const char *linear, const char *eigen)
{
    require(std::strcmp(driver::opts.linear_algorithm, linear) == 0,
            "linear backend changed because of input whitespace/comments");
    require(std::strcmp(driver::opts.eigensolver_method, eigen) == 0,
            "eigensolver changed because of input whitespace/comments");
}
}

int main(int argc, char **argv)
{
    try
    {
        require(argc == 2, "backend input test requires a fixture path");
        const std::string path(argv[1]);
        parse(path, "");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "the legacy GPU switch spelling was not accepted");
        constexpr auto on = LIBRPA_SWITCH_ON;
        constexpr auto off = LIBRPA_SWITCH_OFF;
        check_symmetry(off, off, off);
        parse(path, "use_symmetry = t # all stages\nuse_symmetry_exx = f\n");
        check_symmetry(on, on, on);
        parse(path, "use_symmetry_gw = t\nuse_symmetry_rpa = t\nuse_symmetry = f\n");
        check_symmetry(off, off, off);
        parse(path, "use_symmetry = false\nuse_symmetry = TRUE ! last value\n");
        check_symmetry(on, on, on);
        parse(path, "use_symmetry_gw = t\n");
        check_symmetry(off, on, on);
        parse(path, "use_symmetry_exx = t\nuse_symmetry_gw = t\nuse_symmetry_rpa = f\n");
        check_symmetry(on, on, off);
        parse(path, "use_gpu_replace_scalapack = true\nuse_gpu = false\n");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "use_gpu must take precedence over the legacy alias");
        parse(path, "use_gpu_replace_scalapack = true\nuse_gpu = Flase # corrected\n");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "the corrected use_gpu value must take precedence over the legacy alias");
        parse(path, "use_gpu = true extra text\n");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "invalid use_gpu values must use a valid legacy alias");
        parse(path, "use_gpu_replace_scalapack = flase\n");
        require(driver::opts.use_gpu == LIBRPA_SWITCH_OFF,
                "misspelled values must be corrected for the legacy alias");
        LibrpaOptions defaults;
        librpa_init_options(&defaults);
        parse(path, "use_gpu = ture\n", false);
        require(driver::opts.use_gpu == defaults.use_gpu,
                "recovering an affirmative typo must respect device availability");
        parse(path, "use_gpu =\n", false);
        require(driver::opts.use_gpu == defaults.use_gpu,
                "an empty use_gpu value must use the detected default");
#ifdef LIBRPA_USE_DDLA
        const char *ddla = "ddla";
#else
        const char *ddla = "scalapack";
#endif
#ifdef LIBRPA_USE_ELPA
        const char *elpa = "elpa";
#else
        const char *elpa = "scalapack";
#endif
        for (const std::string suffix : {"\n", "   \t\n", " # CPU backend\n", " ! CPU backend\r\n"})
        {
            parse(path, "linear_algorithm = ddla" + suffix + "eigensolver_method = ddla" + suffix);
            check_selected(ddla, ddla);
            parse(path, "linear_algorithm = scalapack" + suffix + "eigensolver_method = elpa" + suffix);
            check_selected("scalapack", elpa);
        }
        parse(path, "linear_algorithm = invalid\nlinear_algorithm = ddla # last assignment\n"
                    "eigensolver_method = invalid\neigensolver_method = ddla ! last assignment");
        check_selected(ddla, ddla);
#ifdef LIBRPA_USE_DDLA
        parse(path, "linear_algorithm = ddla # CPU backend\neigensolver_method = ddla \t\n"
                    "use_mixed_type_ddla = true\n");
        check_selected("ddla", "ddla");
        require(librpa_int::global::dev_opts.use_mixed_type_ddla,
                "valid mixed DDLA input was not preserved");
#endif
        for (const std::string name : {"linear_algorithm", "eigensolver_method", "use_symmetry"})
            for (const std::string &value : std::vector<std::string>{"unknown", "dd la", "", "DDLA", std::string(300, 'x')})
            {
                bool rejected = false;
                try { parse(path, name + " = " + value + " # invalid selection\n"); }
                catch (const std::runtime_error &error)
                {
                    rejected = std::string(error.what()).find(name) != std::string::npos;
                }
                require(rejected, "invalid backend input must be rejected explicitly");
            }
        bool rejected = false;
        try { parse(path, "linear_algorithm = elpa\n"); }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "ELPA is an eigensolver, not a dense linear backend");
        const std::string live = "qsgw_update_hartree = false\nreplace_w_head = true\n"
                                 "option_dielect_func = 53\n";
        for (const auto *velocity : {"rotate_reference", "current_hr"})
        {
            parse(path, live + "qsgw_headwing_velocity = " + velocity + "\n", true, "qsgw");
            require(driver::opts.option_dielect_func == 53, "lost QSGW s-projected head");
        }
        auto reject_optics = [&](const std::string &settings, const char *reason)
        {
            try { parse(path, live + settings, true, "qsgw"); }
            catch (const std::runtime_error &error)
            {
                require(std::string(error.what()).find(reason) != std::string::npos,
                        "unexpected QSGW optics rejection");
                return;
            }
            throw std::runtime_error("invalid QSGW optics accepted");
        };
        reject_optics("qsgw_headwing_velocity = reference\n", "QSGW wings");
        reject_optics("qsgw_headwing_velocity = current_hr\nuse_2d_dielectric = true\n",
                      "requires use_2d_dielectric=false");
        parse(path, "qsgw_update_hartree = false\nqsgw_mixer = pulay\nqsgw_mixing_beta = 0.75\n",
              true, "qsgw");
        require(driver::driver_params.qsgw_mixer == "pulay" &&
                    driver::driver_params.qsgw_mixing_beta == 0.75,
                "valid qsgw_mixer = pulay was not preserved");
        parse(path,
              "use_2d_dielectric = true\n"
              "prefix_coul_hartree = v1_coulomb_hartree_iq_\n"
              "prefix_lri_coeff_hartree = v1_Cs_hartree_data_\n"
              "qsgw_mixer = pulay\n",
              true, "qsgw");
        require(driver::driver_params.qsgw_update_hartree &&
                    driver::driver_params.qsgw_static_basis == "live_eigenbasis" &&
                    driver::driver_params.qsgw_smooth_degeneracy_ev == 0.3 &&
                    driver::driver_params.qsgw_offdiag_zero_mode == "pade" &&
                    !driver::driver_params.qsgw_symmetrize_hamiltonian &&
                    driver::get_bool(driver::opts.use_2d_dielectric) &&
                    driver::driver_params.prefix_coul_hartree == "v1_coulomb_hartree_iq_" &&
                    driver::driver_params.prefix_lri_coeff_hartree == "v1_Cs_hartree_data_",
                "default-on QSGW Hartree and live_eigenbasis with use_2d_dielectric=true did not parse cleanly");
        parse(path,
              "qsgw_update_hartree = false\n"
              "qsgw_static_basis = fixed_reference\n"
              "qsgw_smooth_degeneracy_ev = 0\n"
              "qsgw_offdiag_zero_mode = minimax_tau\n"
              "qsgw_symmetrize_hamiltonian = true\n",
              true, "qsgw");
        require(driver::driver_params.qsgw_static_basis == "fixed_reference" &&
                    driver::driver_params.qsgw_smooth_degeneracy_ev == 0.0 &&
                    driver::driver_params.qsgw_offdiag_zero_mode == "minimax_tau" &&
                    driver::driver_params.qsgw_symmetrize_hamiltonian,
                "explicit qsgw_static_basis, qsgw_smooth_degeneracy_ev, qsgw_offdiag_zero_mode, and qsgw_symmetrize_hamiltonian were not preserved");
        parse(path, "qsgw_update_hartree = false\nqsgw_offdiag_zero_mode = DEFAULT\n", true, "qsgw");
        require(driver::driver_params.qsgw_offdiag_zero_mode == "pade",
                "qsgw_offdiag_zero_mode = default should normalize to pade");
        parse(path, "qsgw_update_hartree = false\nqsgw_smooth_degeneracy_ev = 0.45\n", true, "qsgw");
        require(driver::driver_params.qsgw_smooth_degeneracy_ev == 0.45,
                "custom positive qsgw_smooth_degeneracy_ev was not preserved");
        bool rejected_smooth = false;
        try
        {
            parse(path, "qsgw_update_hartree = false\nqsgw_smooth_degeneracy_ev = -0.1\n", true,
                  "qsgw");
        }
        catch (const std::runtime_error &error)
        {
            rejected_smooth =
                std::string(error.what()).find("qsgw_smooth_degeneracy_ev") != std::string::npos;
        }
        require(rejected_smooth, "negative qsgw_smooth_degeneracy_ev must be rejected explicitly");
        bool rejected_static_basis = false;
        try
        {
            parse(path, "qsgw_update_hartree = false\nqsgw_static_basis = bogus\n", true, "qsgw");
        }
        catch (const std::runtime_error &error)
        {
            rejected_static_basis =
                std::string(error.what()).find("qsgw_static_basis") != std::string::npos;
        }
        require(rejected_static_basis, "invalid qsgw_static_basis must be rejected explicitly");
        bool rejected_offdiag_zero = false;
        try
        {
            parse(path, "qsgw_update_hartree = false\nqsgw_offdiag_zero_mode = bogus\n", true,
                  "qsgw");
        }
        catch (const std::runtime_error &error)
        {
            rejected_offdiag_zero =
                std::string(error.what()).find("qsgw_offdiag_zero_mode") != std::string::npos;
        }
        require(rejected_offdiag_zero,
                "invalid qsgw_offdiag_zero_mode must be rejected explicitly");
        bool rejected_mixer = false;
        try { parse(path, "qsgw_update_hartree = false\nqsgw_mixer = bogus\n", true, "qsgw"); }
        catch (const std::runtime_error &error)
        {
            rejected_mixer = std::string(error.what()).find("qsgw_mixer") != std::string::npos;
        }
        require(rejected_mixer, "invalid qsgw_mixer must be rejected explicitly");

        // gamma_cell_quad parsing & validation
        parse(path, "gamma_cell_quad = voronoi\n", true, "g0w0");
        require(driver::opts.gamma_cell_quad == LIBRPA_GAMMA_QUAD_VORONOI,
                "gamma_cell_quad = voronoi was not preserved");
        parse(path, "gamma_cell_quad = lebedev_raw\n", true, "g0w0");
        require(driver::opts.gamma_cell_quad == LIBRPA_GAMMA_QUAD_LEBEDEV_RAW,
                "gamma_cell_quad = lebedev_raw was not preserved");
        bool rejected_quad = false;
        try { parse(path, "gamma_cell_quad = bogus\n", true, "g0w0"); }
        catch (const std::runtime_error &error)
        {
            rejected_quad =
                std::string(error.what()).find("gamma_cell_quad") != std::string::npos;
        }
        require(rejected_quad, "invalid gamma_cell_quad must be rejected explicitly");

        // qsgw_optics_k_* parsing & validation
        parse(path,
              "qsgw_update_hartree = false\n"
              "replace_w_head = true\n"
              "option_dielect_func = 3\n"
              "qsgw_headwing_velocity = current_hr\n"
              "prefix_lri_coeff_hartree = v1_Cs_hartree_data_\n"
              "qsgw_optics_k_base_factor = 2\n"
              "qsgw_optics_k_refine_depth = 3\n"
              "qsgw_optics_k_refine_tol = 5e-4\n",
              true, "qsgw");
        require(driver::driver_params.qsgw_optics_k_base_factor == 2 &&
                    driver::driver_params.qsgw_optics_k_refine_depth == 3 &&
                    driver::driver_params.qsgw_optics_k_refine_tol == 5.0e-4,
                "valid qsgw_optics_k_* parameters were not preserved");
        // Head-only option 4 does not require unwrapped LRI coefficients.
        parse(path,
              "qsgw_update_hartree = false\n"
              "replace_w_head = true\n"
              "option_dielect_func = 4\n"
              "qsgw_headwing_velocity = current_hr\n"
              "qsgw_optics_k_base_factor = 2\n",
              true, "qsgw");
        require(driver::driver_params.qsgw_optics_k_base_factor == 2,
                "head-only fine-k optics should not require prefix_lri_coeff_hartree");
        bool rejected_missing_unwrapped = false;
        try
        {
            parse(path,
                  "qsgw_update_hartree = false\n"
                  "replace_w_head = true\n"
                  "option_dielect_func = 3\n"
                  "qsgw_headwing_velocity = current_hr\n"
                  "qsgw_optics_k_base_factor = 2\n",
                  true, "qsgw");
        }
        catch (const std::runtime_error &error)
        {
            rejected_missing_unwrapped =
                std::string(error.what()).find("prefix_lri_coeff_hartree") != std::string::npos;
        }
        require(rejected_missing_unwrapped,
                "fine-k optical wing must require prefix_lri_coeff_hartree");
        bool rejected_optics_k_vel = false;
        try
        {
            parse(path,
                  "qsgw_update_hartree = false\n"
                  "replace_w_head = true\n"
                  "option_dielect_func = 3\n"
                  "qsgw_headwing_velocity = rotate_reference\n"
                  "qsgw_optics_k_base_factor = 2\n",
                  true, "qsgw");
        }
        catch (const std::runtime_error &error)
        {
            rejected_optics_k_vel =
                std::string(error.what()).find("current_hr") != std::string::npos;
        }
        require(rejected_optics_k_vel,
                "qsgw_optics_k_base_factor > 1 must require qsgw_headwing_velocity = current_hr");
        bool rejected_optics_k_range = false;
        try
        {
            parse(path, "qsgw_update_hartree = false\nqsgw_optics_k_refine_depth = 6\n", true,
                  "qsgw");
        }
        catch (const std::runtime_error &error)
        {
            rejected_optics_k_range =
                std::string(error.what()).find("qsgw_optics_k_refine_depth") != std::string::npos;
        }
        require(rejected_optics_k_range,
                "out-of-range qsgw_optics_k_refine_depth must be rejected explicitly");

        for (const auto *scgw_task : {"scgw", "scgw0"})
        {
            parse(path,
                  "prefix_coul_hartree = v1_coulomb_hartree_iq_\n"
                  "prefix_lri_coeff_hartree = v1_Cs_hartree_data_\n",
                  true, scgw_task);
            require(driver::driver_params.scgw_update_hartree &&
                        driver::driver_params.scgw_hartree_inner &&
                        !driver::driver_params.scgw_hf_inner &&
                        driver::driver_params.scgw_update_w ==
                            (std::string(scgw_task) == "scgw"),
                    "default-on SCGW Hartree and inner Hartree loop must be enabled when omitted");
        }
        parse(path,
              "prefix_coul_hartree = v1_coulomb_hartree_iq_\n"
              "prefix_lri_coeff_hartree = v1_Cs_hartree_data_\n"
              "scgw_hartree_inner = false\n"
              "scgw_restart_file = prev.bin\n"
              "scgw_checkpoint_file = next.bin\n",
              true, "scgw");
        require(driver::driver_params.scgw_update_hartree &&
                    !driver::driver_params.scgw_hartree_inner &&
                    driver::driver_params.scgw_restart_file == "prev.bin" &&
                    driver::driver_params.scgw_checkpoint_file == "next.bin",
                "explicit scgw_hartree_inner/restart/checkpoint overrides were not preserved");

        parse(path, "");
        require(librpa_int::global::dev_opts.sigc_ks_fast &&
                    librpa_int::global::dev_opts.chi0_q_batch_auto &&
                    librpa_int::global::dev_opts.chi0_q_batch_auto_gpu &&
                    librpa_int::global::dev_opts.wc_q_pool,
                "default-on acceleration fast-path DevOptions must default to true");
        parse(path,
              "sigc_ks_fast = false\n"
              "chi0_q_batch_auto = false\n"
              "chi0_q_batch_auto_gpu = false\n"
              "wc_q_pool = false\n");
        require(!librpa_int::global::dev_opts.sigc_ks_fast &&
                    !librpa_int::global::dev_opts.chi0_q_batch_auto &&
                    !librpa_int::global::dev_opts.chi0_q_batch_auto_gpu &&
                    !librpa_int::global::dev_opts.wc_q_pool,
                "acceleration fast-path DevOptions were not read from the input file");
        std::cout << "BACKEND_INPUT_TEST_PASS\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
