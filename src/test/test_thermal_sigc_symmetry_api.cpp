#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../api/instance_manager.h"
#include "../core/meanfield_mpi.h"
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
        // Codex counterexample 1: 3-orbital Gamma-point unitary-Fourier complex scalar Hamiltonian.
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
        // Near-midpoint symmetric KMS pair (beta/2 - eps, beta/2 + eps) and asymmetric grid parity.
        {
            auto run_custom_times = [&](const std::vector<double> &times,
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
                const std::vector<int> bosons{0, 1, -1}, fermions{0, -1, 1, -2};
                const auto transform =
                    ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10,
                                               static_cast<int>(times.size()), 3, 4, times.data(),
                                               bosons.data(), fermions.data(), br.data(), bi.data(),
                                               fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 2;
                opts.ntau = static_cast<int>(times.size());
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
                    for (int ik = 0; ik < nk; ++ik)
                        for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                            out.insert(out.end(), diag.begin(), diag.end());
                return out;
            };
            const std::vector<std::pair<std::vector<double>, std::vector<double>>> grids{
                {{1.0, 4.0 - 1.0e-12, 4.0 + 1.0e-12, 7.0}, {2.0, 2.0, 2.0, 2.0}},
                {{0.5, 2.0, 5.5}, {2.0, 3.0, 3.0}}};
            for (std::size_t ig = 0; ig < grids.size(); ++ig)
            {
                const auto on_res = run_custom_times(grids[ig].first, grids[ig].second, true);
                const auto off_res = run_custom_times(grids[ig].first, grids[ig].second, false);
                if (rank == 0)
                {
                    double diff = 0.0;
                    if (on_res.size() != off_res.size() || on_res.empty()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < on_res.size(); ++i)
                            diff = std::max(diff, std::abs(on_res[i] - off_res[i]));
                    if (diff > 1e-11) status = 1;
                    std::cout << "THERMAL_KMS_EDGE_GRID_PARITY grid=" << ig
                              << " device=" << device << " max_diff=" << diff << '\n';
                }
            }
        }
        // Codex counterexample 2: reduced-q (qlist < Rlist) complex scalar nspin=1 with shrink
        // exercises chi0_q_batch::transform_spinor under LibGDLA, which must preserve spin_scale = 2.0.
        // Run the shrink + reduced-q setup unconditionally so both LibRI and LibGDLA builds compile
        // and validate it.
        {
            auto run_reduced_q_shrink = [&](LibrpaParallelRouting routing)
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
                h.build_g0w0_sigma(opts);
                if (ds->p_chi0->qpoint_view().representatives.size() != 2)
                    throw std::runtime_error("reduced-q shrink test did not reduce 3 q to 2");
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
