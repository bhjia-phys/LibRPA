#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../api/instance_manager.h"
#include "librpa.hpp"

namespace
{
using namespace librpa_int;
using Z = std::complex<double>;

std::vector<Z> run(bool device, int symmetry_flags, int nk, bool ibz_input = false,
                  bool irreducible_outputs = false,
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
    // Grey magnetic group: unitary {E, I} with DerivedFromSpatialSOC (source=2, grey_group=1),
    // which derives U_s = I_2 for E, I and appends antiunitary {T, T*I} with Theta = i sigma_y K.
    const int rotations[]{
        1, 0, 0, 0, 1, 0, 0, 0, 1,
       -1, 0, 0, 0,-1, 0, 0, 0,-1};
    const double translations[]{0, 0, 0, 1, 0, 0};
    h.set_symmetry_spin_operations(2, 1, rotations, translations, nullptr, nullptr, 2, 1);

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
        const double evals[4]{e0 - r, e0 - r, e0 + r, e0 + r};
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
#endif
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
