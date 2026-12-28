#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../api/dataset_helper.h"
#include "../api/instance_manager.h"
#include "../core/meanfield_mpi.h"
#include "../io/global_io.h"
#include "../utils/dev_options.h"
#include "../utils/profiler.h"
#include "librpa.hpp"

namespace
{
using namespace librpa_int;
using Z = std::complex<double>;

struct ScopedEnvVar
{
    std::string key;
    bool had_prev = false;
    std::string prev;
    ScopedEnvVar(const char *k, const char *v) : key(k)
    {
        if (const char *old = std::getenv(k))
        {
            had_prev = true;
            prev = old;
        }
        setenv(k, v, 1);
    }
    ~ScopedEnvVar()
    {
        if (had_prev) setenv(key.c_str(), prev.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

std::vector<Z> run(bool device, int symmetry_flags, int nk, bool ibz_input = false,
                  bool irreducible_outputs = false,
                  LibrpaParallelRouting routing = LIBRPA_ROUTING_LIBRI,
                  bool break_tr_complex = false)
{
    librpa::Handler h(MPI_COMM_WORLD);
    const auto ds = api::get_dataset_instance(h);
    const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
    const double pi = std::acos(-1.0);
    const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
    h.set_latvec_and_G(lattice, reciprocal);
    h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
    h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
    h.set_ao_basis_aux({1, 1}, {{0}, {0}});
    h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                           LIBRPA_RSH_COEFF_1_M);
    const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
    const double translations[]{0, 0, 0, 1, 0, 0};
    h.set_symmetry_operations(2, 1, rotations, translations);
    std::vector<int> loaded_full_indices;
    if (ibz_input)
    {
        if (nk != 3)
            throw std::runtime_error("IBZ thermal GW test requires the three-point mesh");
        loaded_full_indices = {0, 1};
    }
    else
    {
        for (int ik = 0; ik < nk; ++ik) loaded_full_indices.push_back(ik);
    }
    const int n_loaded_kpoints = static_cast<int>(loaded_full_indices.size());
    std::vector<double> kpoints, energies, occupations, kweights;
    constexpr double BETA = 8, MU = 0.1;
    for (const int ik_full : loaded_full_indices)
    {
        kpoints.insert(kpoints.end(), {2 * pi * ik_full / (4 * nk), 0, 0});
        const double weight = 1.0 / nk;
        kweights.push_back(ibz_input && ik_full == 1 ? 2 * weight : weight);
        // librpa_set_wg_ekb_efermi divides wg by nkpts; for IBZ supply N_IBZ * weight_k * f_i.
        const double occ_scale = ibz_input ? n_loaded_kpoints * kweights.back() : 1.0;
        for (double e : {-0.2, 0.4})
        {
            energies.push_back(e + 0.03 * std::cos(2 * pi * ik_full / nk));
            occupations.push_back(occ_scale * 2.0 / (1 + std::exp(BETA * (energies.back() - MU))));
        }
    }
    if (ibz_input)
        h.set_kgrids_kvec(nk, 1, 1, kpoints, kweights);
    else
        h.set_kgrids_kvec(nk, 1, 1, kpoints);
    if (ibz_input && (ds->pbc.klist.size() != 2 || ds->pbc.klist_full.size() != 3))
        throw std::runtime_error("IBZ k-grid input did not retain the complete BvK mesh");
    h.set_scf_dimension(1, n_loaded_kpoints, 2, 2);
    h.set_wg_ekb_efermi(1, n_loaded_kpoints, 2, occupations.data(), energies.data(), MU);
    h.set_fermi_dirac_reference(1 / BETA, MU, 2, 1e-12);
    const double a = 1 / std::sqrt(2.0);
    const Z orbitals_real[]{a, a, -a, a};
    const Z phase = std::polar(1.0, 0.43);
    const Z orbitals_cplx[]{a, a * phase, -a * std::conj(phase), a};
    for (int ik = 0; ik < n_loaded_kpoints; ++ik)
        h.set_wfc_packed(0, ik, 2, 2, break_tr_complex ? orbitals_cplx : orbitals_real);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
    {
        const int r[]{0, 0, 0};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
            {
                const double c = i == j ? 0.2 : 0.035;
                h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                if (j < i) continue;
                const Z full = i == j ? 0.7 : 0.08;
                const Z cut = i == j ? 0.5 : 0.04;
                for (int ik = 0; ik < n_loaded_kpoints; ++ik)
                {
                    const double scale =
                        1 + 0.2 * std::cos(2 * pi * loaded_full_indices[ik] / nk);
                    const Z v = full * scale, vc = cut * scale;
                    h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                    h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                }
            }
    }
    const std::vector<double> times{1, 3, 5, 7}, weights(4, 2);
    const std::vector<int> bosons{0, 1, -1, 2, -2}, fermions{0, -1, 1, -2, 2, -3, 3, -4};
    const auto transform =
        ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
    const auto b = transform.copy_bosonic_frequency_to_time();
    const auto f = transform.copy_fermionic_time_to_frequency();
    std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
    for (int i = 0; i < b.size; ++i)
    {
        br[i] = b.c[i].real();
        bi[i] = b.c[i].imag();
    }
    for (int i = 0; i < f.size; ++i)
    {
        fr[i] = f.c[i].real();
        fi[i] = f.c[i].imag();
    }
    h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10, 4, 5, 8, times.data(), bosons.data(),
                                   fermions.data(), br.data(), bi.data(), fr.data(), fi.data());
    librpa::Options opts;
    opts.set_output_dir(".");
    opts.output_gw_sigc_mat_kf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rt = LIBRPA_SWITCH_OFF;
    opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.parallel_routing = routing;
    opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
    opts.nfreq = 3;
    opts.ntau = 4;
    opts.use_symmetry_exx = symmetry_flags & 1 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_rpa = symmetry_flags & 2 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_gw = symmetry_flags & 4 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
    opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
    opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
    opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
    opts.libri_exx_threshold_C = opts.libri_exx_threshold_D = opts.libri_exx_threshold_V = 0;
    h.build_g0w0_sigma(opts);
    if (nk == 3 && (symmetry_flags & 2) && ds->p_chi0->qpoint_view().representatives.size() != 2)
        throw std::runtime_error("q symmetry test did not reduce three q points to two");
    ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
    std::vector<int> iks;
    if (irreducible_outputs && nk == 3)
        iks = {0, 1};
    else
        for (int ik = 0; ik < n_loaded_kpoints; ++ik) iks.push_back(ik);
    std::vector<Z> result;
    if (rank == 0)
        for (const int ik : iks)
            for (const auto &[frequency, diagonal] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                result.insert(result.end(), diagonal.begin(), diagonal.end());
    opts.n_params_anacon = 4;
    opts.option_qpe_solver = 2;
    const auto exx = h.get_exx_pot_kgrid(opts, 1, iks, 0, 2);
    const auto qp = h.get_g0w0_qpe_kgrid(
        opts, 1, iks, 0, 2, std::vector<double>(2 * iks.size(), 0), exx);
    if (rank == 0)
    {
        for (double energy : exx) result.push_back(energy);
        for (double energy : qp.eqp) result.push_back(energy);
    }
    return result;
}

std::vector<double> run_qsgw(bool device, int symmetry_flags, bool ibz_input,
                             const char* static_basis = "fixed_reference",
                             bool symmetrize_hamiltonian = false,
                             const char* mixer = "none",
                             double mixing_beta = 1.0,
                             int iterations = 2,
                             LibrpaParallelRouting routing = LIBRPA_ROUTING_LIBRI)
{
    librpa::Handler h(MPI_COMM_WORLD);
    const auto ds = api::get_dataset_instance(h);
    const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
    const double pi = std::acos(-1.0);
    const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
    h.set_latvec_and_G(lattice, reciprocal);
    h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
    h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
    h.set_ao_basis_aux({1, 1}, {{0}, {0}});
    h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                           LIBRPA_RSH_COEFF_1_M);
    const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
    const double translations[]{0, 0, 0, 1, 0, 0};
    h.set_symmetry_operations(2, 1, rotations, translations);
    constexpr int nk = 3;
    const std::vector<int> loaded_full_indices = ibz_input ? std::vector<int>{0, 1}
                                                           : std::vector<int>{0, 1, 2};
    const int n_loaded_kpoints = static_cast<int>(loaded_full_indices.size());
    std::vector<double> kpoints, energies, occupations, kweights;
    constexpr double BETA = 8, MU = 0.1;
    for (const int ik_full : loaded_full_indices)
    {
        kpoints.insert(kpoints.end(), {2 * pi * ik_full / (4 * nk), 0, 0});
        const double weight = 1.0 / nk;
        kweights.push_back(ibz_input && ik_full == 1 ? 2 * weight : weight);
        const double occ_scale = ibz_input ? n_loaded_kpoints * kweights.back() : 1.0;
        for (double e : {-0.2, 0.4})
        {
            energies.push_back(e + 0.03 * std::cos(2 * pi * ik_full / nk));
            occupations.push_back(occ_scale * 2.0 / (1 + std::exp(BETA * (energies.back() - MU))));
        }
    }
    if (ibz_input)
        h.set_kgrids_kvec(nk, 1, 1, kpoints, kweights);
    else
        h.set_kgrids_kvec(nk, 1, 1, kpoints);
    h.set_scf_dimension(1, n_loaded_kpoints, 2, 2);
    h.set_wg_ekb_efermi(1, n_loaded_kpoints, 2, occupations.data(), energies.data(), MU);
    h.set_fermi_dirac_reference(1 / BETA, MU, 2, 1e-12);
    const double a = 1 / std::sqrt(2.0);
    const Z orbitals[]{a, a, -a, a};
    for (int ik = 0; ik < n_loaded_kpoints; ++ik) h.set_wfc_packed(0, ik, 2, 2, orbitals);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
    {
        const int r[]{0, 0, 0};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
            {
                const double c = i == j ? 0.2 : 0.035;
                h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                if (j < i) continue;
                const Z full = i == j ? 0.7 : 0.08;
                const Z cut = i == j ? 0.5 : 0.04;
                for (int ik = 0; ik < n_loaded_kpoints; ++ik)
                {
                    const double scale =
                        1 + 0.2 * std::cos(2 * pi * loaded_full_indices[ik] / nk);
                    const Z v = full * scale, vc = cut * scale;
                    h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                    h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                }
            }
    }
    const std::vector<double> times{1, 3, 5, 7}, weights(4, 2);
    const std::vector<int> bosons{0, 1, -1, 2, -2}, fermions{0, -1, 1, -2, 2, -3, 3, -4};
    const auto transform =
        ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
    const auto b = transform.copy_bosonic_frequency_to_time();
    const auto f = transform.copy_fermionic_time_to_frequency();
    std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
    for (int i = 0; i < b.size; ++i)
    {
        br[i] = b.c[i].real();
        bi[i] = b.c[i].imag();
    }
    for (int i = 0; i < f.size; ++i)
    {
        fr[i] = f.c[i].real();
        fi[i] = f.c[i].imag();
    }
    h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10, 4, 5, 8, times.data(), bosons.data(),
                                   fermions.data(), br.data(), bi.data(), fr.data(), fi.data());
    librpa::Options opts;
    opts.set_output_dir(".");
    opts.output_gw_sigc_mat_kf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rt = LIBRPA_SWITCH_OFF;
    opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.parallel_routing = routing;
    opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
    opts.nfreq = 3;
    opts.ntau = 4;
    opts.use_symmetry_exx = symmetry_flags & 1 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_rpa = symmetry_flags & 2 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_gw = symmetry_flags & 4 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
    opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
    opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
    opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
    opts.libri_exx_threshold_C = opts.libri_exx_threshold_D = opts.libri_exx_threshold_V = 0;
    opts.n_params_anacon = -1;
    opts.option_qpe_solver = 2;

    LibrpaQsgwControls controls{};
    librpa_init_qsgw_controls(&controls);
    controls.min_iterations = controls.max_iterations = iterations;
    controls.mixer = mixer;
    controls.mixing_beta = mixing_beta;
    controls.checkpoint_file = "none";
    controls.restart_file = "none";
    controls.export_hamiltonian = 0;
    controls.update_hartree = 0;
    controls.output_qp = 1;
    controls.state_high = 2;
    controls.expand_ibz = ibz_input ? 1 : 0;
    controls.cut_mode = 1;
    controls.unoccupied_keep = 1;
    controls.cut_shift_ha = 0.0;

    std::vector<double> vxc_buf(n_loaded_kpoints * 8, 0.0);
    std::vector<LibrpaQsgwMatrix> vxc_views;
    for (int ik = 0; ik < n_loaded_kpoints; ++ik)
    {
        vxc_buf[ik * 8 + 0] = -0.02;
        vxc_buf[ik * 8 + 6] = 0.015;
        vxc_views.push_back({0, ik, 2, 1, vxc_buf.data() + ik * 8});
    }
    LibrpaQsgwInput input{};
    input.n_vxc = static_cast<int>(vxc_views.size());
    input.vxc = vxc_views.data();

    auto task = h.create_qsgw_task(opts, controls);
    librpa_set_qsgw_static_basis(task.get(), static_basis);
    librpa_set_qsgw_symmetrize_hamiltonian(task.get(), symmetrize_hamiltonian ? 1 : 0);
    librpa_prepare_qsgw_task(task.get());
    librpa_set_qsgw_input(task.get(), rank ? nullptr : &input);
    librpa_run_qsgw_task(task.get());
    if (ds->mf.get_n_kpoints() != nk)
        throw std::runtime_error("IBZ thermal QSGW did not expand to the full BvK grid");
    std::vector<double> state{ds->mf.get_efermi()};
    for (int ik = 0; ik < nk; ++ik)
        for (int b_idx = 0; b_idx < 2; ++b_idx)
        {
            state.push_back(ds->mf.get_eigenvals()[0](ik, b_idx));
            state.push_back(ds->mf.get_weight()[0](ik, b_idx));
        }
    return state;
}

// Genuine complex spin-mixing SOC crystal (n_spins=1, n_spinor=2, 2 s-atoms, nk=3)
// with exact inversion I (tau_x (x) I_2) and antiunitary time-reversal T (I_2 (x) i sigma_y K):
//   H(k) = e0(k) I_4 + t(k) tau_x (x) I_2 + s(k) tau_z (x) (n_hat . sigma)
// Verifies full-vs-reduced spinor real-space symmetry restore and magnetic-group QSGW.
std::vector<Z> run_soc_g0w0(bool device, int symmetry_flags, bool ibz_input = false,
                            bool irreducible_outputs = false,
                            LibrpaParallelRouting routing = LIBRPA_ROUTING_LIBRI,
                            bool break_trs_magnetic = false,
                            bool identity_shrink = false)
{
    librpa::Handler h(MPI_COMM_WORLD);
    const auto ds = api::get_dataset_instance(h);
    const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
    const double pi = std::acos(-1.0);
    const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
    h.set_latvec_and_G(lattice, reciprocal);
    h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
    h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
    h.set_ao_basis_aux({1, 1}, {{0}, {0}});
    h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                           LIBRPA_RSH_COEFF_1_M);
    // Grey magnetic group: unitary {E, I} with DerivedFromSpatialSOC (source=2, grey_group=1),
    // which derives U_s = I_2 for E, I and appends antiunitary {T, T*I} with Theta = i sigma_y K.
    if (!break_trs_magnetic)
    {
        const int rotations[]{
            1, 0, 0, 0, 1, 0, 0, 0, 1,
           -1, 0, 0, 0,-1, 0, 0, 0,-1};
        const double translations[]{0, 0, 0, 1, 0, 0};
        h.set_symmetry_spin_operations(2, 1, rotations, translations, nullptr, nullptr, 2, 1);
    }

    constexpr int nk = 3;
    const std::vector<int> loaded_full_indices =
        ibz_input ? std::vector<int>{0, 1} : std::vector<int>{0, 1, 2};
    const int n_loaded_kpoints = static_cast<int>(loaded_full_indices.size());
    std::vector<double> kpoints, energies, occupations, kweights;
    constexpr double BETA = 8, MU = 0.1;
    const double theta = 0.9, phi = 0.7;
    const double ct = std::cos(0.5 * theta), st = std::sin(0.5 * theta);
    const Z eip = std::polar(1.0, phi), eim = std::conj(eip);

    std::vector<std::array<Z, 8>> wfc_ups(n_loaded_kpoints), wfc_dns(n_loaded_kpoints);
    for (int idx = 0; idx < n_loaded_kpoints; ++idx)
    {
        const int ik_full = loaded_full_indices[idx];
        const double kf = static_cast<double>(ik_full) / nk;
        kpoints.insert(kpoints.end(), {2 * pi * kf / 4.0, 0, 0});
        const double weight = 1.0 / nk;
        kweights.push_back(ibz_input && ik_full == 1 ? 2 * weight : weight);
        const double occ_scale = ibz_input ? n_loaded_kpoints * kweights.back() : 1.0;

        const double e0 = 0.1 + 0.03 * std::cos(2 * pi * kf);
        const double t = -0.30 - 0.04 * std::cos(2 * pi * kf);
        const double s = 0.14 * std::sin(2 * pi * kf);
        const double r = std::hypot(t, s);
        const double gp = std::atan2(t, s), gm = std::atan2(t, -s);
        // Optional Zeeman exchange splitting breaks time-reversal symmetry along n_hat.
        const double bz = break_trs_magnetic ? (0.09 + 0.02 * std::sin(2 * pi * kf)) : 0.0;
        const double evals[4]{e0 - r + bz, e0 - r - bz, e0 + r + bz, e0 + r - bz};
        for (double e : evals)
        {
            energies.push_back(e);
            occupations.push_back(occ_scale * 1.0 / (1.0 + std::exp(BETA * (e - MU))));
        }
        const double orb[4][2]{
            {-std::sin(0.5 * gp), std::cos(0.5 * gp)},
            {-std::sin(0.5 * gm), std::cos(0.5 * gm)},
            {std::cos(0.5 * gp), std::sin(0.5 * gp)},
            {std::cos(0.5 * gm), std::sin(0.5 * gm)}};
        const Z sp_up[4]{ct, -eim * st, ct, -eim * st};
        const Z sp_dn[4]{eip * st, ct, eip * st, ct};
        for (int b = 0; b < 4; ++b)
            for (int ao = 0; ao < 2; ++ao)
            {
                wfc_ups[idx][b * 2 + ao] = orb[b][ao] * sp_up[b];
                wfc_dns[idx][b * 2 + ao] = orb[b][ao] * sp_dn[b];
            }
    }
    if (ibz_input)
        h.set_kgrids_kvec(nk, 1, 1, kpoints, kweights);
    else
        h.set_kgrids_kvec(nk, 1, 1, kpoints);
    h.set_scf_dimension(1, n_loaded_kpoints, 4, 2, 2);
    h.set_wg_ekb_efermi(1, n_loaded_kpoints, 4, occupations.data(), energies.data(), MU);
    h.set_fermi_dirac_reference(1 / BETA, MU, 1.0, 1e-12);
    for (int ik = 0; ik < n_loaded_kpoints; ++ik)
        h.set_wfc_spinor_packed(ik, 4, 2, wfc_ups[ik].data(), wfc_dns[ik].data());

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
    {
        const int r[]{0, 0, 0};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
            {
                const double c = i == j ? 0.2 : 0.035;
                h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                if (j < i) continue;
                const Z full = i == j ? 0.7 : 0.08;
                const Z cut = i == j ? 0.5 : 0.04;
                for (int ik = 0; ik < n_loaded_kpoints; ++ik)
                {
                    const double scale =
                        1 + 0.2 * std::cos(2 * pi * loaded_full_indices[ik] / nk);
                    const Z v = full * scale, vc = cut * scale;
                    h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                    h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                }
            }
    }
    const std::vector<double> times{1, 3, 5, 7}, weights(4, 2);
    const std::vector<int> bosons{0, 1, -1, 2, -2}, fermions{0, -1, 1, -2, 2, -3, 3, -4};
    const auto transform =
        ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
    const auto b = transform.copy_bosonic_frequency_to_time();
    const auto f = transform.copy_fermionic_time_to_frequency();
    std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
    for (int i = 0; i < b.size; ++i)
    {
        br[i] = b.c[i].real();
        bi[i] = b.c[i].imag();
    }
    for (int i = 0; i < f.size; ++i)
    {
        fr[i] = f.c[i].real();
        fi[i] = f.c[i].imag();
    }
    h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10, 4, 5, 8, times.data(), bosons.data(),
                                   fermions.data(), br.data(), bi.data(), fr.data(), fi.data());
    librpa::Options opts;
    opts.set_output_dir(".");
    opts.output_gw_sigc_mat_kf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rt = LIBRPA_SWITCH_OFF;
    opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.parallel_routing = routing;
    opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
    opts.nfreq = 3;
    opts.ntau = 4;
    opts.use_symmetry_exx = symmetry_flags & 1 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_rpa = symmetry_flags & 2 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_gw = symmetry_flags & 4 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
    opts.use_shrink_abfs = opts.use_shrink_chi =
        identity_shrink ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    if (identity_shrink)
    {
        h.set_ao_basis_aux_shrink({1, 1}, {{0}, {0}});
        ds->cs_data_shrink = ds->cs_data;
        for (const auto &q : ds->pbc.klist_full)
        {
            ComplexMatrix eye(2, 2);
            eye.zero_out();
            eye(0, 0) = Z(1.0, 0.0);
            eye(1, 1) = Z(1.0, 0.0);
            ds->sinvS[q] = eye;
        }
    }
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
    opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
    opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
    opts.libri_exx_threshold_C = opts.libri_exx_threshold_D = opts.libri_exx_threshold_V = 0;
    h.build_g0w0_sigma(opts);
    ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
    const std::vector<int> iks = irreducible_outputs ? std::vector<int>{0, 1}
                                                     : std::vector<int>{0, 1, 2};
    std::vector<Z> result;
    if (rank == 0)
    {
        double max_sig = 0.0;
        for (const int ik : iks)
            for (const auto &[frequency, diagonal] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
            {
                for (const Z val : diagonal) max_sig = std::max(max_sig, std::abs(val));
                result.insert(result.end(), diagonal.begin(), diagonal.end());
            }
        if (max_sig < 1e-8)
            throw std::runtime_error("SOC symmetry test returned zero thermal self-energy");
    }
    opts.n_params_anacon = 4;
    opts.option_qpe_solver = 2;
    const auto exx = h.get_exx_pot_kgrid(opts, 1, iks, 0, 4);
    const auto qp =
        h.get_g0w0_qpe_kgrid(opts, 1, iks, 0, 4, std::vector<double>(4 * iks.size(), 0), exx);
    if (rank == 0)
    {
        for (double energy : exx) result.push_back(energy);
        for (double energy : qp.eqp) result.push_back(energy);
    }
    return result;
}
}  // namespace

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    int rank, status = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try
    {
        const bool device = argc == 2 && std::string(argv[1]) == "--device";
        for (int nk : {1, 3})
        {
            const auto full = run(device, 0, nk);
            for (int flags : {1, 2, 4, 3, 7})
            {
                const auto reduced = run(device, flags, nk);
                double error = 0, qp_error = 0, exx_error = 0, magnitude = 0;
                if (rank == 0)
                {
                    if (full.size() != 12 * nk || reduced.size() != full.size()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < full.size(); ++i)
                        {
                            if (!std::isfinite(reduced[i].real()) ||
                                !std::isfinite(reduced[i].imag()))
                                status = 1;
                            if (i < 8 * nk)
                            {
                                error = std::max(error, std::abs(full[i] - reduced[i]));
                                magnitude = std::max(magnitude, std::abs(full[i]));
                            }
                            else if (i < 10 * nk)
                                exx_error = std::max(exx_error, std::abs(full[i] - reduced[i]));
                            else
                                qp_error = std::max(qp_error, std::abs(full[i] - reduced[i]));
                        }
                    if (error > 2e-12 || exx_error > 2e-12 || qp_error > 1e-10 || magnitude < 1e-8)
                        status = 1;
                    std::cout << "THERMAL_SIGC_SYMMETRY_API nk=" << nk << " flags=" << flags
                              << " max_sigma_error=" << error << " max_exx_error=" << exx_error
                              << " max_qp_error=" << qp_error << " max_sigma=" << magnitude << '\n';
                }
            }
        }
        const auto full = run(device, 0, 3, false, true);
        const auto ibz = run(device, 7, 3, true, true);
        double sigma_error = 0, exx_error = 0, qp_error = 0;
        if (rank == 0)
        {
            if (full.size() != 24 || ibz.size() != full.size()) status = 1;
            if (!status)
                for (std::size_t i = 0; i < full.size(); ++i)
                {
                    if (!std::isfinite(ibz[i].real()) || !std::isfinite(ibz[i].imag()))
                        status = 1;
                    if (i < 16)
                        sigma_error = std::max(sigma_error, std::abs(full[i] - ibz[i]));
                    else if (i < 20)
                        exx_error = std::max(exx_error, std::abs(full[i] - ibz[i]));
                    else
                        qp_error = std::max(qp_error, std::abs(full[i] - ibz[i]));
                }
            if (sigma_error > 2e-12 || exx_error > 2e-12 || qp_error > 1e-10) status = 1;
            std::cout << "THERMAL_SIGC_IBZ_API max_sigma_error=" << sigma_error
                      << " max_exx_error=" << exx_error << " max_qp_error=" << qp_error << '\n';
            if (status)
                for (std::size_t i = 16; i < full.size(); ++i)
                    std::cout << "THERMAL_SIGC_IBZ_VALUE i=" << i << " full=" << full[i]
                              << " ibz=" << ibz[i] << '\n';
        }
        for (const char* static_basis : {"fixed_reference", "live_eigenbasis"})
        {
            const auto qsgw_full = run_qsgw(device, 0, false, static_basis);
            const auto qsgw_ibz = run_qsgw(device, 7, true, static_basis);
            if (rank == 0)
            {
                double qsgw_error = 0.0;
                if (qsgw_full.size() != qsgw_ibz.size() || qsgw_full.size() != 13) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < qsgw_full.size(); ++i)
                    {
                        if (!std::isfinite(qsgw_ibz[i])) status = 1;
                        qsgw_error = std::max(qsgw_error, std::abs(qsgw_full[i] - qsgw_ibz[i]));
                    }
                if (qsgw_error > 1e-10) status = 1;
                std::cout << (std::string(static_basis) == "live_eigenbasis"
                                  ? "THERMAL_QSGW_IBZ_LIVE_API device="
                                  : "THERMAL_QSGW_IBZ_API device=")
                          << device << " max_state_error=" << qsgw_error << " mu=" << qsgw_ibz[0]
                          << '\n';
            }
        }
        // Combined live_eigenbasis + audit-then-symmetrize Reynolds projection + Pulay mixing.
        {
            const auto qsgw_pulay_full =
                run_qsgw(device, 0, false, "live_eigenbasis", false, "pulay", 0.5, 3);
            const auto qsgw_pulay_sym =
                run_qsgw(device, 7, true, "live_eigenbasis", true, "pulay", 0.5, 3);
            if (rank == 0)
            {
                double sym_error = 0.0;
                if (qsgw_pulay_full.size() != qsgw_pulay_sym.size() ||
                    qsgw_pulay_full.size() != 13)
                    status = 1;
                if (!status)
                    for (std::size_t i = 0; i < qsgw_pulay_full.size(); ++i)
                    {
                        if (!std::isfinite(qsgw_pulay_sym[i])) status = 1;
                        sym_error = std::max(
                            sym_error, std::abs(qsgw_pulay_full[i] - qsgw_pulay_sym[i]));
                    }
                if (sym_error > 1e-10) status = 1;
                std::cout << "THERMAL_QSGW_IBZ_LIVE_SYM_PULAY_API device=" << device
                          << " max_state_error=" << sym_error << " mu=" << qsgw_pulay_sym[0]
                          << '\n';
            }
#ifdef LIBRPA_USE_LIBGDLA
            const auto qsgw_pulay_gdla = run_qsgw(device, 7, true, "live_eigenbasis", true,
                                                  "pulay", 0.5, 3, LIBRPA_ROUTING_LIBGDLA);
            if (rank == 0)
            {
                double gdla_err = 0.0;
                if (qsgw_pulay_gdla.size() != qsgw_pulay_sym.size()) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < qsgw_pulay_sym.size(); ++i)
                    {
                        if (!std::isfinite(qsgw_pulay_gdla[i])) status = 1;
                        gdla_err = std::max(gdla_err,
                                            std::abs(qsgw_pulay_gdla[i] - qsgw_pulay_sym[i]));
                    }
                if (gdla_err > 1e-10) status = 1;
                std::cout << "THERMAL_QSGW_IBZ_LIVE_SYM_PULAY_LIBGDLA device=" << device
                          << " max_state_error=" << gdla_err << " mu=" << qsgw_pulay_gdla[0]
                          << '\n';
            }
#endif
        }
        // SOC (n_spins=1, n_spinor=2) magnetic-group symmetry (I + antiunitary T) parity.
        {
            const auto soc_full = run_soc_g0w0(device, 0, false, false);
            for (int flags : {4, 7})
            {
                const auto soc_red = run_soc_g0w0(device, flags, false, false);
                if (rank == 0)
                {
                    double sig_err = 0.0, exx_err = 0.0, qp_err = 0.0;
                    // 3 kpts * (4 freqs * 4 bands = 16) = 48 sigma, + 12 exx + 12 qp = 72
                    if (soc_full.size() != 72 || soc_red.size() != 72) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < soc_full.size(); ++i)
                        {
                            if (!std::isfinite(soc_red[i].real()) ||
                                !std::isfinite(soc_red[i].imag()))
                                status = 1;
                            if (i < 48)
                                sig_err = std::max(sig_err, std::abs(soc_full[i] - soc_red[i]));
                            else if (i < 60)
                                exx_err = std::max(exx_err, std::abs(soc_full[i] - soc_red[i]));
                            else
                                qp_err = std::max(qp_err, std::abs(soc_full[i] - soc_red[i]));
                        }
                    if (sig_err > 2e-12 || exx_err > 2e-12 || qp_err > 1e-10) status = 1;
                    std::cout << "THERMAL_SOC_SIGC_SYMMETRY_API device=" << device
                              << " flags=" << flags << " max_sigma_error=" << sig_err
                              << " max_exx_error=" << exx_err << " max_qp_error=" << qp_err << '\n';
                }
            }
            const auto soc_full_ibz = run_soc_g0w0(device, 0, false, true);
            const auto soc_ibz = run_soc_g0w0(device, 7, true, true);
            if (rank == 0)
            {
                double sig_err = 0.0, exx_err = 0.0, qp_err = 0.0;
                // 2 kpts * (16 sigma + 4 exx + 4 qp) = 48
                if (soc_full_ibz.size() != 48 || soc_ibz.size() != 48) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < soc_full_ibz.size(); ++i)
                    {
                        if (!std::isfinite(soc_ibz[i].real()) || !std::isfinite(soc_ibz[i].imag()))
                            status = 1;
                        if (i < 32)
                            sig_err = std::max(sig_err, std::abs(soc_full_ibz[i] - soc_ibz[i]));
                        else if (i < 40)
                            exx_err = std::max(exx_err, std::abs(soc_full_ibz[i] - soc_ibz[i]));
                        else
                            qp_err = std::max(qp_err, std::abs(soc_full_ibz[i] - soc_ibz[i]));
                    }
                if (sig_err > 2e-12 || exx_err > 2e-12 || qp_err > 1e-10) status = 1;
                std::cout << "THERMAL_SOC_SIGC_IBZ_API device=" << device
                          << " max_sigma_error=" << sig_err << " max_exx_error=" << exx_err
                          << " max_qp_error=" << qp_err << '\n';
            }
#ifdef LIBRPA_USE_LIBGDLA
            const auto soc_ibz_gdla = run_soc_g0w0(device, 7, true, true, LIBRPA_ROUTING_LIBGDLA);
            if (rank == 0)
            {
                double sig_err = 0.0, exx_err = 0.0, qp_err = 0.0;
                if (soc_ibz_gdla.size() != soc_ibz.size()) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < soc_ibz.size(); ++i)
                    {
                        if (!std::isfinite(soc_ibz_gdla[i].real()) ||
                            !std::isfinite(soc_ibz_gdla[i].imag()))
                            status = 1;
                        if (i < 32)
                            sig_err = std::max(sig_err, std::abs(soc_ibz_gdla[i] - soc_ibz[i]));
                        else if (i < 40)
                            exx_err = std::max(exx_err, std::abs(soc_ibz_gdla[i] - soc_ibz[i]));
                        else
                            qp_err = std::max(qp_err, std::abs(soc_ibz_gdla[i] - soc_ibz[i]));
                    }
                if (sig_err > 2e-12 || exx_err > 2e-12 || qp_err > 1e-10) status = 1;
                std::cout << "THERMAL_SOC_SIGC_IBZ_LIBGDLA device=" << device
                          << " max_sigma_error=" << sig_err << " max_exx_error=" << exx_err
                          << " max_qp_error=" << qp_err << '\n';
            }
            // Exercise paired-tau compact LibGDLA complex contraction for full 4-channel SOC.
            {
                ScopedEnvVar g_compact("LIBGDLA_PERIODIC_GW_COMPACT", "1");
                const auto soc_ibz_gdla_compact =
                    run_soc_g0w0(device, 7, true, true, LIBRPA_ROUTING_LIBGDLA);
                if (rank == 0)
                {
                    double sig_err = 0.0;
                    if (soc_ibz_gdla_compact.size() != soc_ibz.size()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < soc_ibz.size(); ++i)
                            sig_err = std::max(sig_err,
                                               std::abs(soc_ibz_gdla_compact[i] - soc_ibz[i]));
                    if (sig_err > 1e-10) status = 1;
                    std::cout << "THERMAL_SOC_SIGC_IBZ_LIBGDLA_COMPACT device=" << device
                              << " max_diff=" << sig_err << '\n';
                }
            }
#endif
            // Exact bosonic KMS folding parity for SOC (both grey magnetic group and broken-TRS
            // ferromagnetic/Zeeman SOC without time-reversal symmetry), plus identity-sinvS shrink.
            for (bool broken_trs : {false, true})
            {
                const int flags = broken_trs ? 0 : 7;
                const bool ibz_mode = !broken_trs;
                const auto soc_kms_on = run_soc_g0w0(device, flags, ibz_mode, ibz_mode,
                                                     LIBRPA_ROUTING_LIBRI, broken_trs, false);
                std::vector<Z> soc_kms_off;
                {
                    ScopedEnvVar g_kms("LIBRPA_THERMAL_KMS_FOLD", "0");
                    soc_kms_off = run_soc_g0w0(device, flags, ibz_mode, ibz_mode,
                                               LIBRPA_ROUTING_LIBRI, broken_trs, false);
                }
                if (rank == 0)
                {
                    double diff = 0.0;
                    if (soc_kms_on.size() != soc_kms_off.size() || soc_kms_on.empty()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < soc_kms_on.size(); ++i)
                            diff = std::max(diff, std::abs(soc_kms_on[i] - soc_kms_off[i]));
                    if (diff > 1e-10) status = 1;
                    std::cout << "THERMAL_SOC_KMS_FOLD_PARITY broken_trs=" << broken_trs
                              << " device=" << device << " max_diff=" << diff << '\n';
                }
            }
            {
                const auto soc_id_shrink = run_soc_g0w0(device, 0, false, false,
                                                        LIBRPA_ROUTING_LIBRI, false, true);
                if (rank == 0)
                {
                    double sig_err = 0.0, exx_err = 0.0, qp_err = 0.0;
                    if (soc_id_shrink.size() != soc_full.size() || soc_id_shrink.empty()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < soc_full.size(); ++i)
                        {
                            const double d = std::abs(soc_id_shrink[i] - soc_full[i]);
                            if (i < 48) sig_err = std::max(sig_err, d);
                            else if (i < 60) exx_err = std::max(exx_err, d);
                            else qp_err = std::max(qp_err, d);
                        }
                    if (sig_err > 1e-12 || exx_err > 1e-12 || qp_err > 1e-10) status = 1;
                    std::cout << "THERMAL_SOC_IDENTITY_SHRINK_PARITY device=" << device
                              << " max_sigma_error=" << sig_err << " max_exx_error=" << exx_err
                              << " max_qp_error=" << qp_err << '\n';
                }
            }
        }
        // Differential parity: real/KMS fast paths vs explicit complex/unfolded baseline
        // on both real TR-symmetric and broken-TR complex wavefunctions.
        for (bool broken_tr : {false, true})
        {
            const int flags = broken_tr ? 0 : 7;
            const auto opt_res =
                run(device, flags, 3, false, false, LIBRPA_ROUTING_LIBRI, broken_tr);
            std::vector<Z> ref_res;
            {
                ScopedEnvVar g1("LIBRPA_THERMAL_REAL_TENSOR", "0");
                ScopedEnvVar g2("LIBRPA_THERMAL_KMS_FOLD", "0");
                ref_res = run(device, flags, 3, false, false, LIBRPA_ROUTING_LIBRI, broken_tr);
            }
            if (rank == 0)
            {
                double diff = 0.0;
                if (opt_res.size() != ref_res.size() || opt_res.empty()) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < opt_res.size(); ++i)
                        diff = std::max(diff, std::abs(opt_res[i] - ref_res[i]));
                if (diff > 1e-10) status = 1;
                std::cout << "THERMAL_OPT_PARITY broken_tr=" << broken_tr
                          << " device=" << device << " max_diff=" << diff << '\n';
            }
        }
        // Counterexample 1: 3-orbital Gamma-point unitary-Fourier complex scalar Hamiltonian.
        // Sampled endpoint/midpoint probes see max|Im G| = 2.89e-13, while tau=1 has max|Im G| = 0.067
        // and imaginary bubble 0.0183. Exact spectral-projector certification must reject real tensors
        // and match explicit complex/unfolded evaluation to machine precision.
        {
            auto run_three_orbital = [&](bool force_complex_unfolded, bool *certified_real_out)
            {
                std::optional<ScopedEnvVar> g1, g2;
                if (force_complex_unfolded)
                {
                    g1.emplace("LIBRPA_THERMAL_REAL_TENSOR", "0");
                    g2.emplace("LIBRPA_THERMAL_KMS_FOLD", "0");
                }
                librpa::Handler h(MPI_COMM_WORLD);
                const auto ds = api::get_dataset_instance(h);
                const double lattice[]{5, 0, 0, 0, 6, 0, 0, 0, 7};
                const double pi = std::acos(-1.0);
                const double reciprocal[]{2 * pi / 5, 0, 0, 0, 2 * pi / 6, 0, 0, 0, 2 * pi / 7};
                h.set_latvec_and_G(lattice, reciprocal);
                h.set_atoms({0}, {0, 0, 0});
                h.set_ao_basis_wfc({3}, {{0, 0, 0}});
                h.set_ao_basis_aux({3}, {{0, 0, 0}});
                h.set_kgrids_kvec(1, 1, 1, {0, 0, 0});
                constexpr double BETA = 100.0, MU = 0.0;
                const double energies[]{-0.2, 1.0, 2.0};
                double occupations[3];
                for (int i = 0; i < 3; ++i)
                    occupations[i] = 2.0 / (1.0 + std::exp(BETA * (energies[i] - MU)));
                h.set_scf_dimension(1, 1, 3, 3);
                h.set_wg_ekb_efermi(1, 1, 3, occupations, energies, MU);
                h.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
                const double inv_s3 = 1.0 / std::sqrt(3.0);
                Z wfc[9];
                for (int b = 0; b < 3; ++b)
                    for (int a = 0; a < 3; ++a)
                        wfc[b * 3 + a] = inv_s3 * std::polar(1.0, 2.0 * pi * a * b / 3.0);
                h.set_wfc_packed(0, 0, 3, 3, wfc);
                if (rank == 0)
                {
                    const int r[]{0, 0, 0};
                    double cs[27]{};
                    for (int mu = 0; mu < 3; ++mu)
                        for (int i = 0; i < 3; ++i)
                            for (int j = 0; j < 3; ++j)
                                cs[(mu * 3 + i) * 3 + j] =
                                    (mu == i && i == j) ? 0.35
                                                        : (i == j ? 0.04 : 0.07 * (1 + ((mu + i + j) % 2)));
                    h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, 3, 3, 3, r, cs);
                    Z vfull[9]{}, vcut[9]{};
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b)
                        {
                            vfull[a * 3 + b] = a == b ? 0.8 : 0.06;
                            vcut[a * 3 + b] = a == b ? 0.55 : 0.03;
                        }
                    h.set_aux_bare_coulomb_k_atom_pair_packed(0, 0, 0, 3, 3, vfull, 0);
                    h.set_aux_cut_coulomb_k_atom_pair_packed(0, 0, 0, 3, 3, vcut, 0);
                }
                const std::vector<double> times{1.0e-12, 1.0, 50.0, 99.0, 100.0 - 1.0e-12};
                const std::vector<double> weights{0.5, 25.0, 49.0, 25.0, 0.5};
                const std::vector<int> bosons{0, 1, -1, 2, -2};
                const std::vector<int> fermions{0, -1, 1, -2, 2, -3};
                const auto transform =
                    ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
                if (certified_real_out)
                {
                    std::vector<double> all_taus;
                    for (double t : times)
                    {
                        all_taus.push_back(t);
                        all_taus.push_back(-t);
                    }
                    *certified_real_out = thermal_gf_all_times_are_real(
                        ds->comm_h, ds->mf, ds->pbc, ds->symmetry_context, false,
                        ds->basis_wfc, ds->pbc.kfrac_list, all_taus);
                }
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(BETA, 3.0, 4.0, 7.0, 1e-10, 5, 5, 6, times.data(),
                                               bosons.data(), fermions.data(), br.data(), bi.data(),
                                               fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 3;
                opts.ntau = 5;
                opts.use_symmetry_exx = opts.use_symmetry_rpa = opts.use_symmetry_gw = LIBRPA_SWITCH_OFF;
                opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
                opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
                opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
                opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
                h.build_g0w0_sigma(opts);
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
                std::vector<Z> out;
                if (rank == 0)
                    for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(0))
                        out.insert(out.end(), diag.begin(), diag.end());
                return out;
            };
            bool certified_real = true;
            const auto opt_res = run_three_orbital(false, &certified_real);
            const auto ref_res = run_three_orbital(true, nullptr);
            if (certified_real) status = 1;
            if (rank == 0)
            {
                double diff = 0.0;
                if (opt_res.size() != ref_res.size() || opt_res.empty()) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < opt_res.size(); ++i)
                        diff = std::max(diff, std::abs(opt_res[i] - ref_res[i]));
                if (diff > 1e-11) status = 1;
                std::cout << "THERMAL_THREE_ORBITAL_FOURIER_COUNTEREXAMPLE device=" << device
                          << " certified_real=" << certified_real << " max_diff=" << diff << '\n';
            }
        }
        // Coverage Gap 1 + A5: custom response RPA grid + GW grid KMS parity, including
        // near-midpoint symmetric pair, asymmetric grid, and A5 energy-scaled shifted mirror
        // (beta=1000, E=+/-10 Ha, t=(0.01, 999.99 + 5e-10)).
        {
            auto run_custom_times = [&](double beta, double mu, const std::vector<double> &band_e,
                                        const std::vector<double> &times,
                                        const std::vector<double> &weights, bool kms_on)
            {
                ScopedEnvVar g1("LIBRPA_THERMAL_REAL_TENSOR", "0");
                ScopedEnvVar g2("LIBRPA_THERMAL_KMS_FOLD", kms_on ? "1" : "0");
                librpa::Handler h(MPI_COMM_WORLD);
                const auto ds = api::get_dataset_instance(h);
                const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
                const double pi = std::acos(-1.0);
                const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
                h.set_latvec_and_G(lattice, reciprocal);
                h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
                h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
                h.set_ao_basis_aux({1, 1}, {{0}, {0}});
                constexpr int nk = 3;
                std::vector<double> kpoints, energies, occupations;
                for (int ik = 0; ik < nk; ++ik)
                {
                    kpoints.insert(kpoints.end(), {2 * pi * ik / (4 * nk), 0, 0});
                    for (double e : band_e)
                    {
                        energies.push_back(e + 0.03 * std::cos(2 * pi * ik / nk));
                        const double x = beta * (energies.back() - mu);
                        occupations.push_back(x > 500.0 ? 0.0
                                              : (x < -500.0 ? 2.0 : 2.0 / (1.0 + std::exp(x))));
                    }
                }
                h.set_kgrids_kvec(nk, 1, 1, kpoints);
                h.set_scf_dimension(1, nk, 2, 2);
                h.set_wg_ekb_efermi(1, nk, 2, occupations.data(), energies.data(), mu);
                h.set_fermi_dirac_reference(1.0 / beta, mu, 2.0, 1e-12);
                const double a = 1.0 / std::sqrt(2.0);
                const Z phase = std::polar(1.0, 0.43);
                const Z orbitals[]{a, a * phase, -a * std::conj(phase), a};
                for (int ik = 0; ik < nk; ++ik) h.set_wfc_packed(0, ik, 2, 2, orbitals);
                if (rank == 0)
                {
                    const int r[]{0, 0, 0};
                    for (int i = 0; i < 2; ++i)
                        for (int j = 0; j < 2; ++j)
                        {
                            const double c = i == j ? 0.2 : 0.035;
                            h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                            if (j < i) continue;
                            for (int ik = 0; ik < nk; ++ik)
                            {
                                const double scale = 1.0 + 0.2 * std::cos(2 * pi * ik / nk);
                                const Z v = (i == j ? 0.7 : 0.08) * scale;
                                const Z vc = (i == j ? 0.5 : 0.04) * scale;
                                h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                                h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                            }
                        }
                }
                // Explicitly install the custom RPA response grid so chi0 actually runs on `times`!
                const std::vector<int> rpa_fidx{0, 1};
                const std::vector<double> rpa_cw{0.5 / beta, 1.0 / beta};
                const int ntau_i = static_cast<int>(times.size());
                std::vector<double> rpa_tr(2 * times.size(), 0.0), rpa_ti(2 * times.size(), 0.0);
                double wsum = 0.0;
                for (double w : weights) wsum += w;
                const double wscale = beta / wsum;
                Z mean1{0.0, 0.0};
                std::vector<Z> row1(times.size());
                for (std::size_t it = 0; it < times.size(); ++it)
                {
                    rpa_tr[it] = weights[it] * wscale;
                    rpa_ti[it] = 0.0;
                    const double ang = 2.0 * pi * times[it] / beta;
                    row1[it] = (weights[it] * wscale) * Z(std::cos(ang), std::sin(ang));
                    mean1 += row1[it];
                }
                mean1 /= static_cast<double>(times.size());
                for (std::size_t it = 0; it < times.size(); ++it)
                {
                    const Z v = row1[it] - mean1;
                    rpa_tr[times.size() + it] = v.real();
                    rpa_ti[times.size() + it] = v.imag();
                }
                const double wmax_g = std::max(2.0, 12.0 * std::abs(band_e.back()));
                h.set_external_thermal_rpa_grid(beta, wmax_g, wmax_g, 1e-10, 2, ntau_i,
                                                times.data(), rpa_fidx.data(), rpa_cw.data(),
                                                rpa_tr.data(), rpa_ti.data());

                const std::vector<int> bosons{0, 1, -1}, fermions{0, -1, 1, -2};
                const auto transform =
                    ThermalGWTransform::from_quadrature(beta, times, weights, bosons, fermions);
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(beta, wmax_g, wmax_g, 2.0 * wmax_g, 1e-10, ntau_i, 3,
                                               4, times.data(), bosons.data(), fermions.data(),
                                               br.data(), bi.data(), fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 2;
                opts.ntau = ntau_i;
                opts.use_symmetry_exx = opts.use_symmetry_rpa = opts.use_symmetry_gw = LIBRPA_SWITCH_OFF;
                opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
                opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
                opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
                opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
                h.build_g0w0_sigma(opts);
                // Verify chi0 actually ran on the installed custom RPA time nodes!
                const auto &actual_times = ds->tfg.get_time_nodes();
                if (actual_times.size() != times.size())
                    throw std::runtime_error("custom thermal RPA grid node count was ignored");
                for (std::size_t it = 0; it < times.size(); ++it)
                    if (std::abs(actual_times[it] - times[it]) > 1e-15 * std::max(1.0, beta))
                        throw std::runtime_error("custom thermal RPA grid nodes were not installed");
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
                std::vector<Z> out;
                if (rank == 0)
                    for (int ik = 0; ik < nk; ++ik)
                        for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                            out.insert(out.end(), diag.begin(), diag.end());
                return out;
            };
            struct CustomGridCase
            {
                double beta;
                double mu;
                std::vector<double> band_e;
                std::vector<double> times;
                std::vector<double> weights;
            };
            const std::vector<CustomGridCase> cases{
                {8.0, 0.1, {-0.2, 0.4}, {1.0, 4.0 - 1.0e-12, 4.0 + 1.0e-12, 7.0}, {2.0, 2.0, 2.0, 2.0}},
                {8.0, 0.1, {-0.2, 0.4}, {0.5, 2.0, 5.5}, {2.0, 3.0, 3.0}},
                // A5 counterexample: beta=1000, E=+/-10 Ha, shifted mirror 999.99 + 5e-10.
                {1000.0, 0.0, {-10.0, 10.0}, {0.01, 999.99 + 5.0e-10}, {500.0, 500.0}}};
            for (std::size_t ig = 0; ig < cases.size(); ++ig)
            {
                const auto &c = cases[ig];
                const auto on_res = run_custom_times(c.beta, c.mu, c.band_e, c.times, c.weights, true);
                const auto off_res = run_custom_times(c.beta, c.mu, c.band_e, c.times, c.weights, false);
                if (rank == 0)
                {
                    double diff = 0.0;
                    if (on_res.size() != off_res.size() || on_res.empty()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < on_res.size(); ++i)
                            diff = std::max(diff, std::abs(on_res[i] - off_res[i]));
                    if (diff > 1e-12) status = 1;
                    std::cout << "THERMAL_KMS_EDGE_GRID_PARITY case=" << ig
                              << " device=" << device << " max_diff=" << diff << '\n';
                }
            }
        }
        // Coverage Gap 2: reduced-q (qlist < Rlist) complex scalar nspin=1 with shrink AND
        // active q-batching so chi0_q_batch::transform_spinor actually executes under LibGDLA
        // (including device panels when device=1) and preserves spin_scale = 2.0.
        {
            auto run_reduced_q_shrink = [&](LibrpaParallelRouting routing)
            {
                ScopedEnvVar g1("LIBRPA_THERMAL_REAL_TENSOR", "0");
                const bool prev_chi0_batch = global::dev_opts.use_chi0_q_batch;
                const auto prev_gpu_batch = global::dev_opts.use_gpu_q_batch;
                struct DevOptsRestore
                {
                    bool prev_chi0;
                    std::optional<bool> prev_gpu;
                    ~DevOptsRestore()
                    {
                        global::dev_opts.use_chi0_q_batch = prev_chi0;
                        global::dev_opts.use_gpu_q_batch = prev_gpu;
                    }
                } restore_opts{prev_chi0_batch, prev_gpu_batch};
                if (routing == LIBRPA_ROUTING_LIBGDLA)
                {
                    global::dev_opts.use_chi0_q_batch = true;
                    global::dev_opts.use_gpu_q_batch = device;
                }
                librpa::Handler h(MPI_COMM_WORLD);
                const auto ds = api::get_dataset_instance(h);
                const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
                const double pi = std::acos(-1.0);
                const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
                h.set_latvec_and_G(lattice, reciprocal);
                h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
                h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
                h.set_ao_basis_aux({2, 2}, {{0, 0}, {0, 0}});
                h.set_ao_basis_aux_shrink({1, 1}, {{0}, {0}});
                h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                       LIBRPA_RSH_COEFF_1_M);
                const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
                const double translations[]{0, 0, 0, 1, 0, 0};
                h.set_symmetry_operations(2, 1, rotations, translations);
                constexpr int nk = 3;
                constexpr double BETA = 8.0, MU = 0.1;
                std::vector<double> kpoints, energies, occupations;
                for (int ik = 0; ik < nk; ++ik)
                {
                    kpoints.insert(kpoints.end(), {2 * pi * ik / (4 * nk), 0, 0});
                    for (double e : {-0.2, 0.4})
                    {
                        energies.push_back(e + 0.03 * std::cos(2 * pi * ik / nk));
                        occupations.push_back(2.0 / (1.0 + std::exp(BETA * (energies.back() - MU))));
                    }
                }
                h.set_kgrids_kvec(nk, 1, 1, kpoints);
                h.set_scf_dimension(1, nk, 2, 2);
                h.set_wg_ekb_efermi(1, nk, 2, occupations.data(), energies.data(), MU);
                h.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
                const double a = 1.0 / std::sqrt(2.0);
                const Z orbitals[]{a, a, -a, a};
                for (int ik = 0; ik < nk; ++ik) h.set_wfc_packed(0, ik, 2, 2, orbitals);
                if (rank == 0)
                {
                    const int r[]{0, 0, 0};
                    for (int i = 0; i < 2; ++i)
                        for (int j = 0; j < 2; ++j)
                        {
                            const double c[2]{i == j ? 0.22 : 0.04, i == j ? 0.07 : 0.015};
                            h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 2, r, c);
                            if (j < i) continue;
                            for (int ik = 0; ik < nk; ++ik)
                            {
                                const double scale = 1.0 + 0.2 * std::cos(2 * pi * ik / nk);
                                const Z v_s = (i == j ? 0.72 : 0.09) * scale;
                                const Z vc_s = (i == j ? 0.50 : 0.04) * scale;
                                h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v_s, 0.0);
                                h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc_s, 0.0);
                            }
                        }
                }
                const double s_a = 1.0 / std::sqrt(2.0);
                for (int ik = 0; ik < nk; ++ik)
                {
                    ComplexMatrix mat(2, 4);
                    mat.zero_out();
                    mat(0, 0) = s_a;
                    mat(0, 1) = s_a;
                    mat(1, 2) = s_a;
                    mat(1, 3) = s_a;
                    ds->sinvS[ds->pbc.klist_full.at(ik)] = std::move(mat);
                }
                const std::vector<double> times{1, 3, 5, 7}, weights(4, 2);
                const std::vector<int> bosons{0, 1, -1, 2, -2}, fermions{0, -1, 1, -2, 2, -3, 3, -4};
                const auto transform =
                    ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10, 4, 5, 8, times.data(),
                                               bosons.data(), fermions.data(), br.data(), bi.data(),
                                               fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = routing;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 3;
                opts.ntau = 4;
                opts.use_symmetry_exx = LIBRPA_SWITCH_OFF;
                opts.use_symmetry_rpa = LIBRPA_SWITCH_ON;
                opts.use_symmetry_gw = LIBRPA_SWITCH_OFF;
                opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
                opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_ON;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
                opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
                opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
                std::ostringstream ofs_capture;
                struct ScopedOfsCapture
                {
                    std::streambuf *prev = nullptr;
                    std::ios_base::iostate prev_state = std::ios_base::goodbit;
                    explicit ScopedOfsCapture(std::ostringstream &oss)
                        : prev(global::ofs_myid.rdbuf()), prev_state(global::ofs_myid.rdstate())
                    {
                        global::ofs_myid.std::basic_ios<char>::rdbuf(oss.rdbuf());
                        global::ofs_myid.clear();
                    }
                    ~ScopedOfsCapture()
                    {
                        global::ofs_myid.std::basic_ios<char>::rdbuf(prev);
                        global::ofs_myid.clear(prev_state);
                    }
                };
                {
                    ScopedOfsCapture cap(ofs_capture);
                    h.build_g0w0_sigma(opts);
                }
                if (ds->p_chi0->qpoint_view().representatives.size() != 2)
                    throw std::runtime_error("reduced-q shrink test did not reduce 3 q to 2");
                if (routing == LIBRPA_ROUTING_LIBGDLA)
                {
                    const std::string captured = ofs_capture.str();
                    const bool timer_hit =
                        global::profiler.get_cpu_time_last("chi0_q_batch") >= 0.0 &&
                        global::profiler.get_profile_string(LIBRPA_VERBOSE_DEBUG)
                                .find("Batched Fourier transform and ABF shrink") !=
                            std::string::npos;
                    const std::size_t pos =
                        captured.find("chi0 q batch: spinor Fourier and shrink");
                    if (!timer_hit || pos == std::string::npos)
                        throw std::runtime_error(
                            "reduced-q complex scalar test did not exercise chi0_q_batch::transform_spinor");
                    int local_dev_panels = 0;
                    int local_gpu_flag = 0;
                    const std::size_t dp = captured.find("device panels=", pos);
                    if (dp != std::string::npos)
                        local_dev_panels = std::atoi(captured.c_str() + dp + 14);
                    const std::size_t gp = captured.find("GPU=", pos);
                    if (gp != std::string::npos)
                        local_gpu_flag = std::atoi(captured.c_str() + gp + 4);
                    int total_dev_panels = 0, total_gpu_ranks = 0;
                    MPI_Allreduce(&local_dev_panels, &total_dev_panels, 1, MPI_INT, MPI_SUM,
                                  MPI_COMM_WORLD);
                    MPI_Allreduce(&local_gpu_flag, &total_gpu_ranks, 1, MPI_INT, MPI_SUM,
                                  MPI_COMM_WORLD);
                    if (device && (total_dev_panels <= 0 || total_gpu_ranks <= 0))
                        throw std::runtime_error(
                            "reduced-q complex scalar GPU test did not execute device panels in chi0_q_batch::transform_spinor");
                    if (rank == 0)
                    {
                        const std::size_t eol = captured.find('\n', pos);
                        const std::string line = captured.substr(
                            pos, eol == std::string::npos ? std::string::npos : eol - pos);
                        std::cout << line << " total_device_panels=" << total_dev_panels
                                  << " gpu_ranks=" << total_gpu_ranks << '\n';
                    }
                }
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
                std::vector<Z> out;
                if (rank == 0)
                    for (int ik = 0; ik < nk; ++ik)
                        for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                            out.insert(out.end(), diag.begin(), diag.end());
                return out;
            };
            const auto libri_res = run_reduced_q_shrink(LIBRPA_ROUTING_LIBRI);
#ifdef LIBRPA_USE_LIBGDLA
            const auto gdla_res = run_reduced_q_shrink(LIBRPA_ROUTING_LIBGDLA);
            if (rank == 0)
            {
                double diff = 0.0;
                if (libri_res.size() != gdla_res.size() || libri_res.empty()) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < libri_res.size(); ++i)
                        diff = std::max(diff, std::abs(libri_res[i] - gdla_res[i]));
                if (diff > 1e-10) status = 1;
                std::cout << "THERMAL_REDUCED_Q_COMPLEX_SCALAR_BATCH_PARITY device=" << device
                          << " max_diff=" << diff << '\n';
            }
#else
            if (rank == 0)
            {
                if (libri_res.empty()) status = 1;
                std::cout << "THERMAL_REDUCED_Q_COMPLEX_SCALAR_LIBRI_OK size=" << libri_res.size()
                          << '\n';
            }
#endif
        }
        // Real-tensor certification controls: (i) rounded reciprocal lattice a*G_x/(2*pi) = 1 + 1e-9
        // in IBZ k-star restore must NOT certify real; (ii) tau == 0.0 must NOT certify real;
        // (iii) undistorted IBZ non-orthogonal NAO basis with quasi-degenerate complex doublet
        // (dE = 2e-11 Ha) must certify real, while genuine TR-breaking splitting must reject.
        {
            librpa::Handler h(MPI_COMM_WORLD);
            const auto ds = api::get_dataset_instance(h);
            const double pi = std::acos(-1.0);
            const double lattice[]{4.0, 0, 0, 0, 5.0, 0, 0, 0, 6.0};
            const double g_scale = 1.0 + 1.0e-9;
            const double reciprocal[]{g_scale * 2.0 * pi / 4.0, 0, 0, 0, 2.0 * pi / 5.0, 0, 0, 0,
                                      2.0 * pi / 6.0};
            h.set_latvec_and_G(lattice, reciprocal);
            h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
            h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
            h.set_ao_basis_aux({1, 1}, {{0}, {0}});
            h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                   LIBRPA_RSH_COEFF_1_M);
            const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
            const double translations[]{0, 0, 0, 1, 0, 0};
            h.set_symmetry_operations(2, 1, rotations, translations);
            constexpr int nk_full = 4, nk_ibz = 3;
            constexpr double BETA = 8.0, MU = 0.0;
            std::vector<double> kpoints_ibz, kweights_ibz, energies, occupations;
            const int ibz_idx[nk_ibz]{0, 1, 2};
            const double ibz_w[nk_ibz]{0.25, 0.5, 0.25};
            for (int ii = 0; ii < nk_ibz; ++ii)
            {
                const int ik = ibz_idx[ii];
                kpoints_ibz.insert(kpoints_ibz.end(),
                                   {g_scale * 2.0 * pi * ik / (4.0 * nk_full), 0, 0});
                kweights_ibz.push_back(ibz_w[ii]);
                const double occ_scale = nk_ibz * ibz_w[ii];
                for (double e : {-0.2, 0.4})
                {
                    energies.push_back(e);
                    occupations.push_back(occ_scale * 2.0 / (1.0 + std::exp(BETA * (e - MU))));
                }
            }
            h.set_kgrids_kvec(nk_full, 1, 1, kpoints_ibz, kweights_ibz);
            h.set_scf_dimension(1, nk_ibz, 2, 2);
            h.set_wg_ekb_efermi(1, nk_ibz, 2, occupations.data(), energies.data(), MU);
            h.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
            const double a = 1.0 / std::sqrt(2.0);
            const Z orbitals[]{a, a, -a, a};
            for (int ii = 0; ii < nk_ibz; ++ii) h.set_wfc_packed(0, ii, 2, 2, orbitals);
            initialize_symmetry_context(*ds, true);
            const bool cert_distorted = thermal_gf_all_times_are_real(
                ds->comm_h, ds->mf, ds->pbc, ds->symmetry_context, true, ds->basis_wfc,
                ds->pbc.kfrac_list, {1.0, -1.0});
            if (cert_distorted) status = 1;
            // Discriminating control for tau == 0.0 on an exact Gamma-only real setup:
            // {1.0, -1.0} must certify true while {0.0} must certify false.
            librpa::Handler h0(MPI_COMM_WORLD);
            const auto ds0 = api::get_dataset_instance(h0);
            const double rec0[]{2.0 * pi / 4.0, 0, 0, 0, 2.0 * pi / 5.0, 0, 0, 0, 2.0 * pi / 6.0};
            h0.set_latvec_and_G(lattice, rec0);
            h0.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
            h0.set_ao_basis_wfc({1, 1}, {{0}, {0}});
            h0.set_ao_basis_aux({1, 1}, {{0}, {0}});
            h0.set_kgrids_kvec(1, 1, 1, {0, 0, 0});
            const double e0[]{-0.2, 0.4};
            const double o0[]{2.0 / (1.0 + std::exp(BETA * (e0[0] - MU))),
                              2.0 / (1.0 + std::exp(BETA * (e0[1] - MU)))};
            h0.set_scf_dimension(1, 1, 2, 2);
            h0.set_wg_ekb_efermi(1, 1, 2, o0, e0, MU);
            h0.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
            h0.set_wfc_packed(0, 0, 2, 2, orbitals);
            const bool cert_gamma_nonzero = thermal_gf_all_times_are_real(
                ds0->comm_h, ds0->mf, ds0->pbc, ds0->symmetry_context, false, ds0->basis_wfc,
                ds0->pbc.kfrac_list, {1.0, -1.0});
            const bool cert_zero_tau = thermal_gf_all_times_are_real(
                ds0->comm_h, ds0->mf, ds0->pbc, ds0->symmetry_context, false, ds0->basis_wfc,
                ds0->pbc.kfrac_list, {0.0});
            if (!cert_gamma_nonzero || cert_zero_tau) status = 1;
            auto check_nao_ibz_doublet = [&](double split_ha)
            {
                librpa::Handler hn(MPI_COMM_WORLD);
                const auto dsn = api::get_dataset_instance(hn);
                hn.set_latvec_and_G(lattice, rec0);
                hn.set_atoms({0}, {0, 0, 0});
                hn.set_ao_basis_wfc({4}, {{0, 0, 0, 0}});
                hn.set_ao_basis_aux({4}, {{0, 0, 0, 0}});
                hn.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                        LIBRPA_RSH_COEFF_1_M);
                hn.set_symmetry_operations(1, 1, rotations);
                constexpr double BETA_NAO = 1000.0;
                std::vector<double> kp_n, kw_n, en_n, oc_n;
                for (int ii = 0; ii < nk_ibz; ++ii)
                {
                    const int ik = ibz_idx[ii];
                    kp_n.insert(kp_n.end(), {2.0 * pi * ik / (4.0 * nk_full), 0, 0});
                    kw_n.push_back(ibz_w[ii]);
                    const double occ_scale = nk_ibz * ibz_w[ii];
                    for (double e : {-0.2, 0.2, 6.0, 6.0 + split_ha})
                    {
                        en_n.push_back(e);
                        const double x = BETA_NAO * (e - MU);
                        oc_n.push_back(x > 500.0 ? 0.0
                                       : (x < -500.0 ? occ_scale * 2.0
                                                     : occ_scale * 2.0 / (1.0 + std::exp(x))));
                    }
                }
                hn.set_kgrids_kvec(nk_full, 1, 1, kp_n, kw_n);
                hn.set_scf_dimension(1, nk_ibz, 4, 4);
                hn.set_wg_ekb_efermi(1, nk_ibz, 4, oc_n.data(), en_n.data(), MU);
                hn.set_fermi_dirac_reference(1.0 / BETA_NAO, MU, 2.0, 1e-12);
                const double d_amp = 50.0 / std::sqrt(2.0);
                const Z nao_orbs[]{
                    Z{1.0, 0.0},   Z{0.0, 1.0e-12},    Z{0.0, 0.0},        Z{0.0, 0.0},
                    Z{0.0, 0.0},   Z{1.0, 0.0},        Z{0.0, 0.0},        Z{0.0, 0.0},
                    Z{0.0, 0.0},   Z{0.0, 0.0},        Z{d_amp, -0.5e-12}, Z{0.0, d_amp},
                    Z{0.0, 0.0},   Z{0.0, 0.0},        Z{d_amp, -0.5e-12}, Z{0.0, -d_amp},
                };
                for (int ii = 0; ii < nk_ibz; ++ii) hn.set_wfc_packed(0, ii, 4, 4, nao_orbs);
                initialize_symmetry_context(*dsn, true);
                return thermal_gf_all_times_are_real(
                    dsn->comm_h, dsn->mf, dsn->pbc, dsn->symmetry_context, true, dsn->basis_wfc,
                    dsn->pbc.kfrac_list, {1.0e-3, -1.0e-3, 1.0, -1.0});
            };
            const bool cert_nao_ibz = check_nao_ibz_doublet(2.0e-11);
            const bool cert_nao_broken_tr = check_nao_ibz_doublet(0.5);
            if (!cert_nao_ibz || cert_nao_broken_tr) status = 1;
            if (rank == 0)
                std::cout << "THERMAL_IBZ_DISTORTED_AND_ZERO_TAU cert_distorted="
                          << cert_distorted << " cert_gamma_nonzero=" << cert_gamma_nonzero
                          << " cert_zero_tau=" << cert_zero_tau
                          << " cert_nao_ibz=" << cert_nao_ibz
                          << " cert_nao_broken_tr=" << cert_nao_broken_tr << '\n';
        }
        // Rank-skewed LIBRPA_TETRA_SOURCE_G must fail collectively without
        // hanging on MPI_Allreduce (tested whenever nprocs > 1).
        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        if (nprocs > 1)
        {
            std::optional<ScopedEnvVar> skew_env;
            if (rank == 0) skew_env.emplace("LIBRPA_TETRA_SOURCE_G", "enabled");
            else skew_env.emplace("LIBRPA_TETRA_SOURCE_G", "");
            MpiCommHandler world_h(MPI_COMM_WORLD, true);
            int caught = 0;
            try
            {
                (void)collective_tetrahedron_source_g_requested(world_h);
            }
            catch (const std::invalid_argument &)
            {
                caught = 1;
            }
            MPI_Allreduce(MPI_IN_PLACE, &caught, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            if (caught != nprocs) status = 1;
            if (rank == 0)
                std::cout << "THERMAL_RANK_SKEWED_TETRA_REJECTED caught=" << caught << "/"
                          << nprocs << '\n';
        }
        // 3-point full mesh with broken star energy symmetry (xi=-1.0 vs -1.1)
        // at beta=100 and paired symmetric times {1.0, 99.0} must detect the mismatch at tau1=99.0
        // and match symmetry-off direct evaluation to machine precision.
        {
            auto run_paired_restore = [&](bool use_sym, LibrpaParallelRouting routing)
            {
                ScopedEnvVar g1("LIBRPA_THERMAL_REAL_TENSOR", "0");
                librpa::Handler h(MPI_COMM_WORLD);
                const auto ds = api::get_dataset_instance(h);
                const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
                const double pi = std::acos(-1.0);
                const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
                h.set_latvec_and_G(lattice, reciprocal);
                h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
                h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
                h.set_ao_basis_aux({1, 1}, {{0}, {0}});
                h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                       LIBRPA_RSH_COEFF_1_M);
                if (use_sym)
                {
                    const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
                    const double translations[]{0, 0, 0, 1, 0, 0};
                    h.set_symmetry_operations(2, 1, rotations, translations);
                }
                constexpr int nk = 3;
                constexpr double BETA = 100.0, MU = 0.0;
                // Break star energy symmetry between k=1 (+1/3) and k=2 (-1/3):
                // at tau0=1.0, exp(-100*1) ~ 1e-44 (passes single-tau probe),
                // while at tau1=99.0, exp(-1*(100-99)) vs exp(-1.1*(100-99)) differs by 1.17e-2!
                const double e_k[nk][2]{{-1.0, 1.0}, {-1.0, 1.0}, {-1.1, 1.0}};
                std::vector<double> kpoints, energies, occupations;
                for (int ik = 0; ik < nk; ++ik)
                {
                    kpoints.insert(kpoints.end(), {2 * pi * ik / (4 * nk), 0, 0});
                    for (int ib = 0; ib < 2; ++ib)
                    {
                        energies.push_back(e_k[ik][ib]);
                        const double x = BETA * (e_k[ik][ib] - MU);
                        occupations.push_back(x > 500.0 ? 0.0
                                              : (x < -500.0 ? 2.0 : 2.0 / (1.0 + std::exp(x))));
                    }
                }
                h.set_kgrids_kvec(nk, 1, 1, kpoints);
                h.set_scf_dimension(1, nk, 2, 2);
                h.set_wg_ekb_efermi(1, nk, 2, occupations.data(), energies.data(), MU);
                h.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
                const double a = 1.0 / std::sqrt(2.0);
                const Z orbitals[]{a, a, -a, a};
                for (int ik = 0; ik < nk; ++ik) h.set_wfc_packed(0, ik, 2, 2, orbitals);
                if (rank == 0)
                {
                    const int r[]{0, 0, 0};
                    for (int i = 0; i < 2; ++i)
                        for (int j = 0; j < 2; ++j)
                        {
                            const double c = i == j ? 0.2 : 0.035;
                            h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                            if (j < i) continue;
                            for (int ik = 0; ik < nk; ++ik)
                            {
                                const Z v = i == j ? 0.7 : 0.08;
                                const Z vc = i == j ? 0.5 : 0.04;
                                h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                                h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                            }
                        }
                }
                const std::vector<double> times{1.0, 99.0}, weights{50.0, 50.0};
                const std::vector<int> bosons{0, 1, -1}, fermions{0, -1, 1, -2};
                const auto transform =
                    ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(BETA, 2.0, 2.0, 4.0, 1e-10, 2, 3, 4, times.data(),
                                               bosons.data(), fermions.data(), br.data(), bi.data(),
                                               fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = routing;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 2;
                opts.ntau = 2;
                opts.use_symmetry_exx = opts.use_symmetry_rpa = LIBRPA_SWITCH_OFF;
                opts.use_symmetry_gw = use_sym ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
                opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
                opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
                opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
                h.build_g0w0_sigma(opts);
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
                std::vector<Z> out;
                if (rank == 0)
                    for (int ik = 0; ik < nk; ++ik)
                        for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                            out.insert(out.end(), diag.begin(), diag.end());
                return out;
            };
#ifdef LIBRPA_USE_LIBGDLA
            const auto paired_routing = LIBRPA_ROUTING_LIBGDLA;
#else
            const auto paired_routing = LIBRPA_ROUTING_LIBRI;
#endif
            const auto paired_sym = run_paired_restore(true, paired_routing);
            const auto paired_ref = run_paired_restore(false, LIBRPA_ROUTING_LIBRI);
            if (rank == 0)
            {
                double diff = 0.0;
                if (paired_sym.size() != paired_ref.size() || paired_sym.empty()) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < paired_sym.size(); ++i)
                        diff = std::max(diff, std::abs(paired_sym[i] - paired_ref[i]));
                if (diff > 1e-10) status = 1;
                std::cout << "THERMAL_PAIRED_FULLGRID_RESTORE device=" << device
                          << " max_diff=" << diff << '\n';
            }
        }
#ifdef LIBRPA_USE_LIBGDLA
        // Parity between LibGDLA and LibRI thermal GW and QSGW (real + complex + IBZ + symmetry).
        {
            for (bool broken_tr : {false, true})
            {
                const int flags = broken_tr ? 0 : 7;
                const bool ibz_mode = !broken_tr;
                const auto libri_res = run(device, flags, 3, ibz_mode, ibz_mode,
                                           LIBRPA_ROUTING_LIBRI, broken_tr);
                const auto gdla_res = run(device, flags, 3, ibz_mode, ibz_mode,
                                          LIBRPA_ROUTING_LIBGDLA, broken_tr);
                if (rank == 0)
                {
                    double diff = 0.0;
                    if (libri_res.size() != gdla_res.size() || libri_res.empty()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < libri_res.size(); ++i)
                            diff = std::max(diff, std::abs(libri_res[i] - gdla_res[i]));
                    if (diff > 1e-10) status = 1;
                    std::cout << "THERMAL_GDLA_GW_PARITY broken_tr=" << broken_tr
                              << " device=" << device << " max_diff=" << diff << '\n';
                }
            }
            const auto qsgw_libri = run_qsgw(device, 7, true, "live_eigenbasis", true, "pulay",
                                             0.5, 3, LIBRPA_ROUTING_LIBRI);
            const auto qsgw_gdla = run_qsgw(device, 7, true, "live_eigenbasis", true, "pulay",
                                            0.5, 3, LIBRPA_ROUTING_LIBGDLA);
            if (rank == 0)
            {
                double diff = 0.0;
                if (qsgw_libri.size() != qsgw_gdla.size() || qsgw_libri.size() != 13) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < qsgw_libri.size(); ++i)
                        diff = std::max(diff, std::abs(qsgw_libri[i] - qsgw_gdla[i]));
                if (diff > 1e-10) status = 1;
                std::cout << "THERMAL_GDLA_QSGW_PARITY device=" << device
                          << " max_state_diff=" << diff << '\n';
            }
        }
#endif
        // Universal fast-path differential parity (sigc_ks_fast + wc_q_pool +
        // chi0_q_batch_auto + batched sparse symmetry restore) vs false reference paths.
        {
            struct ScopedDevOptBool
            {
                bool &field;
                bool prev;
                ScopedDevOptBool(bool &f, bool val) : field(f), prev(f) { field = val; }
                ~ScopedDevOptBool() { field = prev; }
            };
            for (bool broken_tr : {false, true})
            {
                const int flags = broken_tr ? 0 : 7;
                const bool ibz_mode = !broken_tr;
                std::vector<Z> ref_gw, fast_gw;
                {
                    ScopedDevOptBool e1(global::dev_opts.sigc_ks_fast, false);
                    ScopedDevOptBool e2(global::dev_opts.wc_q_pool, false);
                    ScopedDevOptBool e3(global::dev_opts.chi0_q_batch_auto, false);
                    ref_gw = run(device, flags, 3, ibz_mode, ibz_mode, LIBRPA_ROUTING_LIBRI,
                                 broken_tr);
                }
                {
                    ScopedDevOptBool e1(global::dev_opts.sigc_ks_fast, true);
                    ScopedDevOptBool e2(global::dev_opts.wc_q_pool, true);
                    ScopedDevOptBool e3(global::dev_opts.chi0_q_batch_auto, true);
                    fast_gw = run(device, flags, 3, ibz_mode, ibz_mode, LIBRPA_ROUTING_LIBRI,
                                  broken_tr);
                }
                if (rank == 0)
                {
                    double diff = 0.0;
                    if (ref_gw.size() != fast_gw.size() || ref_gw.empty()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < ref_gw.size(); ++i)
                            diff = std::max(diff, std::abs(ref_gw[i] - fast_gw[i]));
                    if (diff > 1e-12) status = 1;
                    std::cout << "FAST_PATH_PARITY broken_tr=" << broken_tr
                              << " device=" << device << " max_diff=" << diff << '\n';
                }
            }
            // Full KS matrix fast-path parity (QSGW SigmaRetention::Full + output_sigc_ks_mat_kf).
            auto run_full_ks = [&](bool fast_val)
            {
                ScopedDevOptBool e_fast(global::dev_opts.sigc_ks_fast, fast_val);
                librpa::Handler h(MPI_COMM_WORLD);
                const auto ds = api::get_dataset_instance(h);
                const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
                const double pi = std::acos(-1.0);
                const double rec[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
                const double coords[]{0, 0, 0, 1.5, 0, 0};
                const int types[]{1, 1};
                const std::vector<int> nk_grid{3, 1, 1};
                const int nk = 3;
                std::vector<double> kvecs;
                for (int ix = 0; ix < nk; ++ix)
                {
                    kvecs.push_back(ix * rec[0] / nk);
                    kvecs.push_back(0.0);
                    kvecs.push_back(0.0);
                }
                constexpr double BETA = 8.0;
                h.set_latvec_and_G(lattice, rec);
                h.set_atoms(std::vector<int>(types, types + 2),
                            std::vector<double>(coords, coords + 6));
                h.set_kgrids_kvec(nk_grid[0], nk_grid[1], nk_grid[2], kvecs);
                h.set_ao_basis_wfc({1, 1});
                h.set_ao_basis_aux({1, 1});
                h.set_scf_dimension(1, nk, 2, 2);
                std::vector<double> evals(nk * 2), occs(nk * 2);
                for (int ik = 0; ik < nk; ++ik)
                {
                    const double e0 = -0.35 + 0.08 * std::cos(2 * pi * ik / nk);
                    const double e1 = 0.25 - 0.07 * std::cos(2 * pi * ik / nk);
                    evals[ik * 2 + 0] = e0;
                    evals[ik * 2 + 1] = e1;
                    occs[ik * 2 + 0] = 2.0 / (1.0 + std::exp(BETA * e0));
                    occs[ik * 2 + 1] = 2.0 / (1.0 + std::exp(BETA * e1));
                }
                h.set_wg_ekb_efermi(1, nk, 2, occs.data(), evals.data(), 0.0);
                h.set_fermi_dirac_reference(1.0 / BETA, 0.0, 2.0, 1e-12);
                const Z orbs[]{0.8, 0.6, -0.6, 0.8};
                for (int ik = 0; ik < nk; ++ik) h.set_wfc_packed(0, ik, 2, 2, orbs);
                if (rank == 0)
                {
                    const int r[]{0, 0, 0};
                    for (int i = 0; i < 2; ++i)
                        for (int j = 0; j < 2; ++j)
                        {
                            const double c = i == j ? 0.2 : 0.035;
                            h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                            if (j < i) continue;
                            for (int ik = 0; ik < nk; ++ik)
                            {
                                const double sc = 1.0 + 0.2 * std::cos(2 * pi * ik / nk);
                                const Z v = (i == j ? 0.7 : 0.08) * sc;
                                const Z vc = (i == j ? 0.5 : 0.04) * sc;
                                h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                                h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                            }
                        }
                }
                const std::vector<double> times{1, 3, 5, 7}, weights(4, 2);
                const std::vector<int> bosons{0, 1, -1, 2, -2}, fermions{0, -1, 1, -2, 2, -3, 3, -4};
                const auto transform =
                    ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10, 4, 5, 8, times.data(),
                                               bosons.data(), fermions.data(), br.data(), bi.data(),
                                               fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 3;
                opts.ntau = 4;
                opts.use_symmetry_exx = opts.use_symmetry_rpa = opts.use_symmetry_gw = LIBRPA_SWITCH_OFF;
                opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
                opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
                opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                opts.set_output_dir(".");
                opts.output_gw_sigc_mat_kf = LIBRPA_SWITCH_OFF;
                opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
                opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G =
                    opts.libri_g0w0_threshold_Wc = 0;
                h.build_g0w0_sigma(opts);
                ds->p_g0w0->output_sigc_ks_mat_kf = true;
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
                std::vector<Z> local_vals;
                for (int ik = 0; ik < nk; ++ik)
                    for (const auto &[freq, mat] : ds->p_g0w0->sigc_is_ik_f_KS.at(0).at(ik))
                        local_vals.insert(local_vals.end(), mat.ptr(), mat.ptr() + mat.size());
                if (rank == 0)
                    for (int ik = 0; ik < nk; ++ik)
                        for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                            local_vals.insert(local_vals.end(), diag.begin(), diag.end());
                return local_vals;
            };
            const auto ks_ref = run_full_ks(false);
            const auto ks_fast = run_full_ks(true);
            double local_diff = 0.0;
            int local_bad = (ks_ref.size() != ks_fast.size()) ? 1 : 0;
            if (!local_bad)
                for (std::size_t i = 0; i < ks_ref.size(); ++i)
                    local_diff = std::max(local_diff, std::abs(ks_ref[i] - ks_fast[i]));
            if (local_diff > 1e-12) local_bad = 1;
            double global_diff = 0.0;
            int global_bad = 0;
            MPI_Allreduce(&local_diff, &global_diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(&local_bad, &global_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if (global_bad) status = 1;
            if (rank == 0)
                std::cout << "SIGC_KS_FULLMAT_PARITY device=" << device
                          << " max_diff=" << global_diff << '\n';
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
