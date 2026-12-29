#ifdef NDEBUG
#undef NDEBUG
#endif

#include <mpi.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "../core/scgw/dyson_solver.h"
#include "../core/timefreq.h"
#include "../utils/constants.h"
#include "librpa.hpp"

using namespace librpa_int;
using namespace librpa_int::scgw;

namespace
{

void require(bool cond, const std::string& msg)
{
    if (!cond) throw std::runtime_error("test_scgw_dyson failed: " + msg);
}

// Build a non-trivial 3x3 complex unitary matrix U = exp(i * A) via exact 3x3 rotation products
ComplexMatrix make_complex_unitary_3x3()
{
    ComplexMatrix u1(3, 3), u2(3, 3);
    u1.zero_out();
    u2.zero_out();
    const double th1 = 0.43;
    const cplxdb ph1 = std::polar(1.0, 0.71);
    u1(0, 0) = std::cos(th1);
    u1(0, 1) = std::sin(th1) * ph1;
    u1(1, 0) = -std::sin(th1) * std::conj(ph1);
    u1(1, 1) = std::cos(th1);
    u1(2, 2) = cplxdb(1.0, 0.0);

    const double th2 = -0.58;
    const cplxdb ph2 = std::polar(1.0, -1.13);
    u2(0, 0) = cplxdb(1.0, 0.0);
    u2(1, 1) = std::cos(th2);
    u2(1, 2) = std::sin(th2) * ph2;
    u2(2, 1) = -std::sin(th2) * std::conj(ph2);
    u2(2, 2) = std::cos(th2);

    return u1 * u2;
}

// Test 1: Complex non-Gamma 3-band multi-pole interacting Green's function
//   Sigma^c_alpha(z) = g_alpha^2 / (z - Omega_alpha)
// Exact 2-pole Lehmann decomposition per eigenchannel:
//   z - eps_alpha - g_alpha^2 / (z - Omega_alpha) = 0
//   => E_+/- = 0.5*(eps + Omega +/- sqrt((eps - Omega)^2 + 4 g^2)),
//      Z_+   = (E_+ - Omega) / (E_+ - E_-),  Z_- = 1 - Z_+.
void test_complex_multipole_dyson_and_spectrum()
{
    TFGrids tfg(16);
    tfg.generate_minimax(0.10, 4.0);
    const auto freqs = tfg.get_freq_nodes();
    const auto times = tfg.get_time_nodes();

    PoleFitTransform transform(tfg);

    // Also verify sintrans_f2t was populated and finite in TFGrids::generate_minimax
    const auto& sin_f2t = tfg.get_sintrans_f2t();
    require(sin_f2t.nr == 16 && sin_f2t.nc == 16, "sintrans_f2t dimensions");
    double sin_norm = 0.0;
    for (int i = 0; i < sin_f2t.size; ++i)
    {
        require(std::isfinite(sin_f2t.c[i]), "sintrans_f2t finite");
        sin_norm = std::max(sin_norm, std::abs(sin_f2t.c[i]));
    }
    require(sin_norm > 0.0, "sintrans_f2t non-zero");

    const ComplexMatrix u = make_complex_unitary_3x3();
    const ComplexMatrix u_dag = transpose(u, true);

    // Two occupied valence-like channels and one unoccupied conduction-like channel (target N_e = 4.0)
    const double eps_hf[3] = {-0.42, -0.16, 0.24};
    const double g_coup[3] = {0.14, 0.11, 0.13};
    const double omega_boson[3] = {-1.15, -0.85, 0.95};

    double e_plus[3], e_minus[3], w_plus[3], w_minus[3];
    for (int a = 0; a < 3; ++a)
    {
        const double disc = std::sqrt((eps_hf[a] - omega_boson[a]) * (eps_hf[a] - omega_boson[a]) +
                                      4.0 * g_coup[a] * g_coup[a]);
        e_plus[a] = 0.5 * (eps_hf[a] + omega_boson[a] + disc);
        e_minus[a] = 0.5 * (eps_hf[a] + omega_boson[a] - disc);
        w_plus[a] = (e_plus[a] - omega_boson[a]) / (e_plus[a] - e_minus[a]);
        w_minus[a] = 1.0 - w_plus[a];
    }

    // Build H_HF = U diag(eps_hf) U^H and Sigma^c(iw_l) = U diag(g^2 / (iw_l + mu_true - Omega)) U^H
    // Note: in Dyson equation, G^{-1}(iw) = (iw + mu) I - H_HF - Sigma^c(iw), where Sigma^c(iw) is
    // evaluated at Matsubara frequency iw relative to mu (so pole is at z_rel = Omega - mu).
    const double mu_true = 0.02;
    ComplexMatrix h_diag(3, 3);
    h_diag.zero_out();
    for (int a = 0; a < 3; ++a) h_diag(a, a) = eps_hf[a];
    const ComplexMatrix h_hf_cm = u * h_diag * u_dag;

    SpinKMatrixMap h_hf;
    h_hf[0][0] = Matz(3, 3, MAJOR::ROW);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) h_hf[0][0](r, c) = h_hf_cm(r, c);

    SpinKFrequencyMatrixMap sigma_c;
    for (double w : freqs)
    {
        ComplexMatrix sc_diag(3, 3);
        sc_diag.zero_out();
        for (int a = 0; a < 3; ++a)
        {
            const cplxdb z_abs(mu_true, w);
            sc_diag(a, a) = (g_coup[a] * g_coup[a]) / (z_abs - omega_boson[a]);
        }
        const ComplexMatrix sc_cm = u * sc_diag * u_dag;
        Matz mat(3, 3, MAJOR::ROW);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) mat(r, c) = sc_cm(r, c);
        sigma_c[0][0].emplace(w, std::move(mat));
    }

    // Exact analytical P and G(+/-tau) from the 6 Lehmann poles (all E_plus/E_minus for a=0,1 are < mu_true,
    // wait: check signs of E_plus[a] - mu_true and E_minus[a] - mu_true!)
    ComplexMatrix p_exact_diag(3, 3);
    p_exact_diag.zero_out();
    double exact_ne = 0.0;
    for (int a = 0; a < 3; ++a)
    {
        double occ_a = 0.0;
        if (e_plus[a] < mu_true) occ_a += w_plus[a];
        if (e_minus[a] < mu_true) occ_a += w_minus[a];
        p_exact_diag(a, a) = occ_a;
        exact_ne += 2.0 * occ_a;
    }
    require(std::abs(exact_ne - 4.0) < 1.0e-14, "Model exact electron count should be 4.0");
    const ComplexMatrix p_exact = u * p_exact_diag * u_dag;

    // 1a. Fixed-mu Dyson solve at mu_true
    const DysonStepResult step_fixed =
        solve_dyson_step(h_hf, sigma_c, transform, {1.0}, 2.0, 4.0, mu_true, true);
    require(std::abs(step_fixed.diagnostics.electron_count - 4.0) < 1.0e-5,
            "Fixed-mu electron count conservation: got " +
                std::to_string(step_fixed.diagnostics.electron_count));
    require(step_fixed.diagnostics.max_dmat_hermiticity_error < 1.0e-13,
            "Complex Bloch P Hermiticity");

    const ComplexMatrix& p_num = step_fixed.propagator->dmat_ks[0][0];
    double max_p_err = 0.0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            max_p_err = std::max(max_p_err, std::abs(p_num(r, c) - p_exact(r, c)));
    require(max_p_err < 2.0e-5,
            "Complex multi-pole P accuracy failed: max_err=" + std::to_string(max_p_err));

    double max_g_tau_err = 0.0;
    for (std::size_t j = 0; j < times.size(); ++j)
    {
        const double tau = times[j];
        ComplexMatrix gp_diag(3, 3), gn_diag(3, 3);
        gp_diag.zero_out();
        gn_diag.zero_out();
        for (int a = 0; a < 3; ++a)
        {
            for (auto [ep, wp] : {std::make_pair(e_plus[a], w_plus[a]),
                                  std::make_pair(e_minus[a], w_minus[a])})
            {
                const double xi = ep - mu_true;
                if (xi > 0.0)
                    gp_diag(a, a) += -wp * std::exp(-tau * xi);
                else
                    gn_diag(a, a) += wp * std::exp(tau * xi);
            }
        }
        const ComplexMatrix gp_ex = u * gp_diag * u_dag;
        const ComplexMatrix gn_ex = u * gn_diag * u_dag;
        const ComplexMatrix gp_num = step_fixed.propagator->get_gf_ks_imagtime(0, 0, 0, 0, tau);
        const ComplexMatrix gn_num = step_fixed.propagator->get_gf_ks_imagtime(0, 0, 0, 0, -tau);
        for (int idx = 0; idx < 9; ++idx)
        {
            max_g_tau_err = std::max(max_g_tau_err, std::abs(gp_num.c[idx] - gp_ex.c[idx]));
            max_g_tau_err = std::max(max_g_tau_err, std::abs(gn_num.c[idx] - gn_ex.c[idx]));
        }
    }
    require(max_g_tau_err < 5.0e-5,
            "Complex multi-pole G(+/-tau) accuracy failed: max_err=" +
                std::to_string(max_g_tau_err));

    // 1b. Variable-mu search on insulating plateau from two distinct initial guesses (-0.09, +0.15)
    //     should pin canonically and deterministically inside the quasiparticle gap (e_plus[1], e_minus[2]),
    //     plus fractional-filling metallic root-finding at target N_e = 3.0 should converge to < 1e-10.
    const DysonStepResult step_var_mu_a =
        solve_dyson_step(h_hf, sigma_c, transform, {1.0}, 2.0, 4.0, -0.09, false, 1.0e-11);
    const DysonStepResult step_var_mu_b =
        solve_dyson_step(h_hf, sigma_c, transform, {1.0}, 2.0, 4.0, +0.15, false, 1.0e-11);
    require(std::abs(step_var_mu_a.diagnostics.electron_count - 4.0) < 1.0e-5,
            "Variable-mu insulating plateau failed to conserve N_e=4.0: got " +
                std::to_string(step_var_mu_a.diagnostics.electron_count));
    require(step_var_mu_a.diagnostics.chemical_potential_ha > e_plus[1] + 0.05 &&
                step_var_mu_a.diagnostics.chemical_potential_ha < e_minus[2] - 0.05,
            "Variable-mu insulating plateau drifted near band edge: mu=" +
                std::to_string(step_var_mu_a.diagnostics.chemical_potential_ha));
    require(std::abs(step_var_mu_a.diagnostics.chemical_potential_ha -
                     step_var_mu_b.diagnostics.chemical_potential_ha) < 1.0e-14,
            "Variable-mu insulating plateau depends on initial guess");

    const DysonStepResult step_metal_mu =
        solve_dyson_step(h_hf, sigma_c, transform, {1.0}, 2.0, 3.0, 0.0, false, 1.0e-11);
    require(std::abs(step_metal_mu.diagnostics.electron_count - 3.0) < 1.0e-10,
            "Metallic variable-mu root finder failed to conserve N_e=3.0: got " +
                std::to_string(step_metal_mu.diagnostics.electron_count));

    // Verify fast density-only Dyson path (compute_tau = false) matches full path (compute_tau = true)
    // to machine precision on mu, N_e, pole-vs-quadrature diagnostic, and full complex dmat_ks.
    const DysonStepResult step_dmat_only = solve_dyson_step(
        h_hf, sigma_c, transform, {1.0}, 2.0, 4.0, -0.09, false, 1.0e-11, false, false);
    require(std::abs(step_dmat_only.diagnostics.chemical_potential_ha -
                     step_var_mu_a.diagnostics.chemical_potential_ha) < 1.0e-14,
            "compute_tau=false chemical potential mismatch vs compute_tau=true");
    require(std::abs(step_dmat_only.diagnostics.max_p_pole_vs_quad_diff -
                     step_var_mu_a.diagnostics.max_p_pole_vs_quad_diff) < 1.0e-13,
            "compute_tau=false pole-vs-quad diagnostic mismatch");
    double max_fast_p_diff = 0.0;
    for (int idx = 0; idx < 9; ++idx)
    {
        max_fast_p_diff =
            std::max(max_fast_p_diff, std::abs(step_dmat_only.propagator->dmat_ks[0][0].c[idx] -
                                               step_var_mu_a.propagator->dmat_ks[0][0].c[idx]));
    }
    require(max_fast_p_diff < 1.0e-13,
            "compute_tau=false dmat_ks differs from compute_tau=true: max_diff=" +
                std::to_string(max_fast_p_diff));

    // 1b-cut. Subspace-truncated Sigma^c (conduction hole-satellite zeroed while occupied states
    //         retain particle-satellite depletion ~ 2.5% of N_e) must stay pinned inside the
    //         insulating gap without doping the conduction band, while restoring exact N_e = 4.0
    //         and keeping occupation eigenvalues in [0, 1].
    {
        SpinKFrequencyMatrixMap sigma_cut;
        for (double w : freqs)
        {
            ComplexMatrix sc_diag(3, 3);
            sc_diag.zero_out();
            const cplxdb z_abs(mu_true, w);
            // Occupied channels keep particle-satellite depletion (Omega_part = +0.95 > mu),
            // while conduction channel has Sigma^c truncated to 0 (no compensating hole satellite).
            sc_diag(0, 0) = (0.14 * 0.14) / (z_abs - 0.95);
            sc_diag(1, 1) = (0.14 * 0.14) / (z_abs - 0.95);
            sc_diag(2, 2) = cplxdb(0.0, 0.0);
            const ComplexMatrix sc_cm = u * sc_diag * u_dag;
            Matz mat(3, 3, MAJOR::ROW);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) mat(r, c) = sc_cm(r, c);
            sigma_cut[0][0].emplace(w, std::move(mat));
        }
        const DysonStepResult step_subspace =
            solve_dyson_step(h_hf, sigma_cut, transform, {1.0}, 2.0, 4.0, 0.0, false, 1.0e-11, true);
        require(std::abs(step_subspace.diagnostics.electron_count - 4.0) < 1.0e-12,
                "Subspace-cut insulating plateau failed to conserve N_e=4.0: got " +
                    std::to_string(step_subspace.diagnostics.electron_count));
        require(step_subspace.diagnostics.chemical_potential_ha > -0.10 &&
                    step_subspace.diagnostics.chemical_potential_ha < 0.18,
                "Subspace-cut insulating plateau pushed mu into conduction band: mu=" +
                    std::to_string(step_subspace.diagnostics.chemical_potential_ha));
        require(step_subspace.diagnostics.min_occupation_eig >= -1.0e-14 &&
                    step_subspace.diagnostics.max_occupation_eig <= 1.0 + 1.0e-14,
                "Subspace-cut occupation eigenvalues outside [0, 1]");
    }

    // 1c. Real-axis Dyson QP energies, Z factors, and full-matrix spectral function A(w)
    MeanField ref_mf(1, 1, 3, 3, 1);
    ref_mf.get_efermi() = mu_true;
    ref_mf.get_eigenvals()[0](0, 0) = -0.40;
    ref_mf.get_eigenvals()[0](0, 1) = -0.15;
    ref_mf.get_eigenvals()[0](0, 2) = 0.22;
    ref_mf.get_weight()[0](0, 0) = 2.0;
    ref_mf.get_weight()[0](0, 1) = 2.0;
    ref_mf.get_weight()[0](0, 2) = 0.0;

    LibrpaOptions opts;
    librpa_init_options(&opts);
    const RealAxisDysonResult real_res = evaluate_real_axis_dyson(
        ref_mf, h_hf, sigma_c, tfg, opts, {1.0}, 2.0, mu_true, 0, 3, true, -1.5, 1.5, 0.005, 0.015);
    require(real_res.qp_rows.size() == 3, "Expected 3 QP rows");

    // Quasiparticle poles are e_plus[0], e_plus[1] (valence QPs) and e_minus[2] (conduction QP)
    const double expected_qp[3] = {e_plus[0], e_plus[1], e_minus[2]};
    const double expected_z[3] = {w_plus[0], w_plus[1], w_minus[2]};
    for (int b = 0; b < 3; ++b)
    {
        const double eqp_err = std::abs(real_res.qp_rows[b].e_qp_ha - expected_qp[b]);
        const double z_err = std::abs(real_res.qp_rows[b].z_factor - expected_z[b]);
        require(eqp_err < 1.0e-4,
                "Real-axis QP root mismatch for band " + std::to_string(b) + ": err=" +
                    std::to_string(eqp_err));
        require(z_err < 1.0e-3,
                "Real-axis Z factor mismatch for band " + std::to_string(b) + ": err=" +
                    std::to_string(z_err));
    }

    // Integrated spectral weight (1/2) * integral_{-1.5}^{1.5} A_dos(w) dw ~ 3 bands (within Lorentzian tails)
    double integrated_states = 0.0;
    for (double dos : real_res.dos_spectrum)
    {
        require(dos >= 0.0, "Spectral DOS must be strictly non-negative");
        integrated_states += 0.5 * dos * 0.005;
    }
    require(std::abs(integrated_states - 3.0) < 0.08,
            "Spectral sum rule violated: got " + std::to_string(integrated_states) + " vs 3.0");
}

// Test 2: Complex non-Gamma MeanField::InteractingPropagator basis-rotation invariance
void test_meanfield_complex_propagator_projection()
{
    const int ns = 1, nk = 2, nb = 3, nao = 3;
    MeanField mf_ref(ns, nk, nb, nao, 1);
    MeanField mf_rot(ns, nk, nb, nao, 1);
    mf_ref.get_efermi() = 0.0;
    mf_rot.get_efermi() = 0.0;

    const double rot_eigs[2][3] = {{-0.35, -0.12, 0.28}, {-0.31, -0.09, 0.34}};
    const double rot_occs[2][3] = {{1.0, 1.0, 0.0}, {1.0, 1.0, 0.0}};
    const std::vector<double> taus = {0.15, 0.85};

    auto prop = std::make_shared<DysonPropagatorState>();
    prop->n_spins = ns;
    prop->n_spinor = 1;
    prop->n_kpoints = nk;
    prop->n_states = nb;
    prop->chemical_potential_ha = 0.0;
    prop->kpoint_weights = {0.5, 0.5};
    prop->time_nodes = taus;
    prop->dmat_ks.assign(1, std::vector<ComplexMatrix>(nk, ComplexMatrix(nb, nb)));
    prop->gf_pos_tau_ks.assign(
        1, std::vector<std::vector<ComplexMatrix>>(nk, std::vector<ComplexMatrix>(2, ComplexMatrix(nb, nb))));
    prop->gf_neg_tau_ks.assign(
        1, std::vector<std::vector<ComplexMatrix>>(nk, std::vector<ComplexMatrix>(2, ComplexMatrix(nb, nb))));

    for (int k = 0; k < nk; ++k)
    {
        // Build complex reference wfc C_0(b, a) = P_0(a, b)
        ComplexMatrix c0(nb, nao);
        for (int b = 0; b < nb; ++b)
            for (int a = 0; a < nao; ++a)
                c0(b, a) = std::polar(0.35 + 0.17 * (b + 1) + 0.09 * a,
                                      0.61 * (k + 1) * (b - a) + 0.29 * a);
        mf_ref.get_eigenvectors()[0][0][k] = c0;

        // Complex unitary rotation U(k): rotated column-major AO x band is P_1 = P_0 * U,
        // which in row-major band x AO is C_1 = U^T * C_0!
        const ComplexMatrix u = (k == 0) ? make_complex_unitary_3x3()
                                         : transpose(make_complex_unitary_3x3(), false);
        const ComplexMatrix u_dag = transpose(u, true);
        const ComplexMatrix c1 = transpose(u, false) * c0;
        mf_rot.get_eigenvectors()[0][0][k] = c1;

        ComplexMatrix d_diag(nb, nb);
        d_diag.zero_out();
        for (int b = 0; b < nb; ++b)
        {
            mf_ref.get_eigenvals()[0](k, b) = -0.2 + 0.2 * b;
            mf_ref.get_weight()[0](k, b) = (b < 2) ? 1.0 : 0.0;
            mf_rot.get_eigenvals()[0](k, b) = rot_eigs[k][b];
            mf_rot.get_weight()[0](k, b) = rot_occs[k][b];  // 2.0 * 0.5 * f_b
            d_diag(b, b) = rot_occs[k][b];
        }
        prop->dmat_ks[0][k] = u * d_diag * u_dag;

        for (std::size_t j = 0; j < taus.size(); ++j)
        {
            ComplexMatrix gp_d(nb, nb), gn_d(nb, nb);
            gp_d.zero_out();
            gn_d.zero_out();
            for (int b = 0; b < nb; ++b)
            {
                const double xi = rot_eigs[k][b];
                if (rot_occs[k][b] < 0.5)
                    gp_d(b, b) = -std::exp(-taus[j] * xi);
                else
                    gn_d(b, b) = std::exp(taus[j] * xi);
            }
            prop->gf_pos_tau_ks[0][k][j] = u * gp_d * u_dag;
            prop->gf_neg_tau_ks[0][k][j] = u * gn_d * u_dag;
        }
    }

    mf_ref.set_interacting_propagator(prop);
    const std::vector<Vector3_Order<double>> kfrac = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}};
    const std::vector<Vector3_Order<int>> cells = {{0, 0, 0}, {1, 0, 0}};

    const auto d_ref = mf_ref.get_dmat_cplx_Rs(0, 0, 0, kfrac, cells);
    const auto d_rot = mf_rot.get_dmat_cplx_Rs(0, 0, 0, kfrac, cells);
    for (const auto& r : cells)
    {
        const auto diff = d_ref.at(r) - d_rot.at(r);
        require(diff.get_max_abs() < 1.0e-14,
                "Complex rotated density matrix mismatch in R-space: " +
                    std::to_string(diff.get_max_abs()));
    }

    const std::vector<double> signed_taus = {0.15, -0.15, 0.85, -0.85};
    const auto g_ref = mf_ref.get_gf_cplx_imagtimes_Rs(0, 0, 0, kfrac, signed_taus, cells);
    const auto g_rot = mf_rot.get_gf_cplx_imagtimes_Rs(0, 0, 0, kfrac, signed_taus, cells);
    for (double t : signed_taus)
        for (const auto& r : cells)
        {
            const auto diff = g_ref.at(t).at(r) - g_rot.at(t).at(r);
            require(diff.get_max_abs() < 1.0e-14,
                    "Complex rotated Green's function mismatch in (R, tau): " +
                        std::to_string(diff.get_max_abs()));
        }
}

// Test 3: Fixed-point equivalence across linear_g, linear_sigma, and diis_sigma
void test_mixer_fixed_point_equivalence()
{
    TFGrids tfg(16);
    tfg.generate_minimax(0.10, 4.0);
    const auto freqs = tfg.get_freq_nodes();
    const auto times = tfg.get_time_nodes();
    const auto tweights = tfg.get_time_weights();
    PoleFitTransform transform(tfg);

    // Self-consistent 2-band complex model with gauge-invariant polarizability feedback
    // chi_0(tau_0) ~ G(+tau_0) * G(-tau_0):
    Matz h0(2, 2, MAJOR::ROW);
    h0(0, 0) = -0.22;
    h0(1, 1) = 0.25;
    h0(0, 1) = cplxdb(0.05, -0.03);
    h0(1, 0) = std::conj(h0(0, 1));

    auto evaluate_functional = [&](const DysonPropagatorState& prop,
                                   SpinKMatrixMap& raw_h,
                                   SpinKFrequencyMatrixMap& raw_sc)
    {
        const ComplexMatrix& p = prop.dmat_ks[0][0];
        const ComplexMatrix gp0 = prop.get_gf_ks_imagtime(0, 0, 0, 0, prop.time_nodes[0]);
        const ComplexMatrix gn0 = prop.get_gf_ks_imagtime(0, 0, 0, 0, -prop.time_nodes[0]);
        Matz h(2, 2, MAJOR::ROW);
        const double tr_p = (p(0, 0) + p(1, 1)).real();
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c)
            {
                const cplxdb fock = -0.28 * p(r, c) + (r == c ? 0.15 * (tr_p - 1.0) : 0.0);
                h(r, c) = h0(r, c) + 0.5 * (fock + std::conj(-0.28 * p(c, r) +
                                                            (r == c ? 0.15 * (tr_p - 1.0) : 0.0)));
            }
        raw_h.clear();
        raw_h[0][0] = std::move(h);

        // Gauge-invariant polarizability strength |G_{cc}(+tau_0) * G_{vv}(-tau_0)|
        const double screen = 1.0 / (1.0 + 0.6 * std::abs(gp0(1, 1) * gn0(0, 0)));
        raw_sc.clear();
        for (double w : freqs)
        {
            Matz sc(2, 2, MAJOR::ROW);
            sc(0, 0) = (0.045 * screen) / (cplxdb(0.0, w) + 0.75);
            sc(1, 1) = (0.045 * screen) / (cplxdb(0.0, w) - 0.80);
            sc(0, 1) = cplxdb(0.008 * screen, -0.005 * screen) / (cplxdb(0.0, w) - 0.80) +
                       cplxdb(0.008 * screen, -0.005 * screen) / (cplxdb(0.0, w) + 0.75);
            sc(1, 0) = cplxdb(0.008 * screen, 0.005 * screen) / (cplxdb(0.0, w) - 0.80) +
                       cplxdb(0.008 * screen, 0.005 * screen) / (cplxdb(0.0, w) + 0.75);
            raw_sc[0][0].emplace(w, std::move(sc));
        }
    };

    auto run_mode = [&](const std::string& mode, int& iters_taken) -> std::shared_ptr<DysonPropagatorState>
    {
        MeanField mf0(1, 1, 2, 2, 1);
        mf0.get_efermi() = 0.0;
        mf0.get_eigenvals()[0](0, 0) = -0.22;
        mf0.get_eigenvals()[0](0, 1) = 0.25;
        mf0.get_weight()[0](0, 0) = 2.0;
        mf0.get_weight()[0](0, 1) = 0.0;

        auto prop = build_noninteracting_propagator(mf0, {1.0}, times);
        SpinKMatrixMap cur_h;
        cur_h[0][0] = h0.copy();
        SpinKFrequencyMatrixMap cur_sc;
        for (double w : freqs) cur_sc[0][0].emplace(w, Matz(2, 2, MAJOR::ROW));

        const double beta = 0.50;
        const int max_iter = 140;
        ScgwSelfEnergyPulayMixer diis(beta, 6);
        double mu = 0.0;
        iters_taken = 0;
        for (int it = 1; it <= max_iter; ++it)
        {
            iters_taken = it;
            SpinKMatrixMap raw_h;
            SpinKFrequencyMatrixMap raw_sc;
            evaluate_functional(*prop, raw_h, raw_sc);
            DysonStepResult unmixed =
                solve_dyson_step(raw_h, raw_sc, transform, {1.0}, 2.0, 2.0, mu, false, 1.0e-12);
            const auto g_res = measure_propagator_residual(*prop, *unmixed.propagator, tweights);
            const auto se_res = measure_self_energy_residual(cur_h, cur_sc, raw_h, raw_sc);
            if (g_res.tau_weighted_l2 < 1.0e-11 && se_res.max_total_ha < 1.0e-11)
            {
                prop = unmixed.propagator;
                break;
            }
            if (mode == "linear_g")
            {
                prop = mix_propagator_linear(*prop, *unmixed.propagator, beta);
                cur_h = std::move(raw_h);
                cur_sc = std::move(raw_sc);
                mu = unmixed.diagnostics.chemical_potential_ha;
            }
            else if (mode == "linear_sigma")
            {
                SpinKMatrixMap mh;
                SpinKFrequencyMatrixMap msc;
                mix_self_energy_linear(cur_h, cur_sc, raw_h, raw_sc, beta, mh, msc);
                auto mstep = solve_dyson_step(mh, msc, transform, {1.0}, 2.0, 2.0,
                                              unmixed.diagnostics.chemical_potential_ha, false,
                                              1.0e-12);
                cur_h = std::move(mh);
                cur_sc = std::move(msc);
                prop = mstep.propagator;
                mu = mstep.diagnostics.chemical_potential_ha;
            }
            else
            {
                SpinKMatrixMap mh;
                SpinKFrequencyMatrixMap msc;
                diis.advance(cur_h, cur_sc, raw_h, raw_sc, freqs, mh, msc);
                auto mstep = solve_dyson_step(mh, msc, transform, {1.0}, 2.0, 2.0,
                                              unmixed.diagnostics.chemical_potential_ha, false,
                                              1.0e-12);
                cur_h = std::move(mh);
                cur_sc = std::move(msc);
                prop = mstep.propagator;
                mu = mstep.diagnostics.chemical_potential_ha;
            }
        }
        require(iters_taken < max_iter,
                "Mixer " + mode + " did not converge within " + std::to_string(max_iter) +
                    " iterations");
        return prop;
    };

    int it_lg = 0, it_ls = 0, it_diis = 0;
    const auto p_lg = run_mode("linear_g", it_lg);
    const auto p_ls = run_mode("linear_sigma", it_ls);
    const auto p_diis = run_mode("diis_sigma", it_diis);

    const auto diff_lg_diis = measure_propagator_residual(*p_lg, *p_diis, tweights);
    const auto diff_ls_diis = measure_propagator_residual(*p_ls, *p_diis, tweights);
    require(diff_lg_diis.max_abs_p < 1.0e-9 && diff_lg_diis.max_abs_g < 1.0e-9,
            "linear_g and diis_sigma converged to different fixed points: max_dP=" +
                std::to_string(diff_lg_diis.max_abs_p));
    require(diff_ls_diis.max_abs_p < 1.0e-9 && diff_ls_diis.max_abs_g < 1.0e-9,
            "linear_sigma and diis_sigma converged to different fixed points: max_dP=" +
                std::to_string(diff_ls_diis.max_abs_p));
    require(it_diis < it_lg, "diis_sigma should converge faster than linear_g");
}

#ifdef LIBRPA_USE_LIBRI
// Test 4: Public API end-to-end periodic 2-k crystal G0W0 vs scGW0 vs scGW parity & convergence
void test_public_api_scgw_and_scgw0(int myid)
{
    librpa::Handler h(MPI_COMM_WORLD);
    librpa::Options opts;
    opts.nfreq = 8;
    opts.minimax_regulation = 1.0e-12;
    opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
    opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_wc = LIBRPA_SWITCH_OFF;
    opts.use_gpu = LIBRPA_SWITCH_OFF;

    const int ns = 1, nk = 2, nb = 2, nao = 2, naux = 2;
    const double lat[9] = {5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0};
    const double rec[9] = {TWO_PI / 5.0, 0.0, 0.0, 0.0, TWO_PI / 5.0, 0.0, 0.0, 0.0, TWO_PI / 5.0};
    h.set_latvec_and_G(lat, rec);
    h.set_atoms({0}, {0.0, 0.0, 0.0});
    h.set_ao_basis_wfc({static_cast<std::size_t>(nao)}, {{0, 0}});
    h.set_ao_basis_aux({static_cast<std::size_t>(naux)}, {{0, 0}});
    h.set_basis_convention(1, 0, LIBRPA_ANGULAR_ORDER_ABS_PM, LIBRPA_RSH_COEFF_1_M,
                           LIBRPA_RSH_COEFF_M_1);

    const std::vector<double> kvecs = {0.0, 0.0, 0.0, 0.5 * TWO_PI / 5.0, 0.0, 0.0};
    const std::vector<double> kweights = {0.5, 0.5};
    h.set_kgrids_kvec(2, 1, 1, kvecs, kweights);
    h.set_scf_dimension(ns, nk, nb, nao, 1);

    // Note: librpa_set_wg_ekb_efermi divides input wg by nkpts! Pass physical occ (2.0, 0.0).
    // Choose realistic valence/conduction bandwidth [emin=0.15 Ha, emax=4.00 Ha] (ratio R=26.7)
    // so the fixed minimax grid comfortably spans self-consistent gap opening across scGW iterations.
    const double wg[4] = {2.0, 0.0, 2.0, 0.0};
    const double ekb[4] = {-0.85, 0.10, -0.05, 3.15};
    h.set_wg_ekb_efermi(ns, nk, nb, wg, ekb, 0.025);

    for (int ik = 0; ik < nk; ++ik)
    {
        // Both k=(0,0,0) and k=(0.5,0,0) are TRIM points (-k == k mod G), so TRS-symmetric
        // periodic crystals have real Bloch wavefunctions and real symmetric V(q) at these points.
        const double th = 0.25 + 0.15 * ik;
        const std::vector<cplxdb> wfc = {
            std::cos(th), std::sin(th),
            -std::sin(th), std::cos(th)};
        h.set_wfc_packed(0, ik, nb, nao, wfc.data());
    }

    // Band path at 2 k-points matching the SCF k-points for exact G0W0 vs Iter-1 parity check
    const double kfrac_band[6] = {0.0, 0.0, 0.0, 0.5, 0.0, 0.0};
    const double band_occ[4] = {2.0, 0.0, 2.0, 0.0};
    h.set_band_kvec(2, kfrac_band);
    h.set_band_occ_eigval(ns, 2, nb, band_occ, ekb);
    for (int ik = 0; ik < 2; ++ik)
    {
        const double th = 0.25 + 0.15 * ik;
        const std::vector<cplxdb> wfc = {
            std::cos(th), std::sin(th),
            -std::sin(th), std::cos(th)};
        h.set_wfc_band_packed(0, ik, nb, nao, wfc.data());
    }

    // Set real-space Hermitian LRI coefficients at R = (0,0,0), (1,0,0), and (-1,0,0)
    const int r0[3] = {0, 0, 0};
    const int r1[3] = {1, 0, 0};
    const int rm1[3] = {-1, 0, 0};
    // Packed ((i * nao + j) * naux + mu)
    const double cs_r0[8] = {0.32, 0.06,  0.07, 0.12,  0.07, 0.12,  0.05, 0.30};
    const double cs_r1[8] = {0.03, 0.01,  0.015, 0.02,  0.01, 0.015,  0.005, 0.025};
    const double cs_rm1[8] = {0.03, 0.01,  0.01, 0.015,  0.015, 0.02,  0.005, 0.025};
    if (myid == 0)
    {
        h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nao, nao, naux, r0, cs_r0, 0);
        h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nao, nao, naux, r1, cs_r1, 0);
        h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nao, nao, naux, rm1, cs_rm1, 0);

        for (int ik = 0; ik < nk; ++ik)
        {
            const std::vector<cplxdb> vfull = {
                cplxdb(1.1 - 0.15 * ik, 0.0), cplxdb(0.10, 0.0),
                cplxdb(0.10, 0.0), cplxdb(0.95 - 0.10 * ik, 0.0)};
            const std::vector<cplxdb> vcut = {
                cplxdb(0.9 - 0.10 * ik, 0.0), cplxdb(0.08, 0.0),
                cplxdb(0.08, 0.0), cplxdb(0.80 - 0.08 * ik, 0.0)};
            h.set_aux_bare_coulomb_k_atom_pair_packed(ik, 0, 0, naux, naux, vfull.data(), 0.0);
            h.set_aux_cut_coulomb_k_atom_pair_packed(ik, 0, 0, naux, naux, vcut.data(), 0.0);
        }
    }

    // 1. Standalone G0W0 reference on the same handler
    h.build_g0w0_sigma(opts);
    const std::vector<int> iks = {0, 1};
    const std::vector<double> vexx_band = h.get_exx_pot_band_k(opts, ns, iks, 0, nb);
    const std::vector<double> vxc_diag = {-0.22, -0.08, -0.20, -0.07};
    const auto g0w0_band = h.get_g0w0_qpe_band_k(opts, ns, iks, 0, nb, vxc_diag, vexx_band);

    // Prepare Vxc and dedicated Hartree inputs on root
    std::vector<std::vector<double>> vxc_bufs(4, std::vector<double>(8, 0.0));
    vxc_bufs[0][0] = -0.22; vxc_bufs[0][6] = -0.08;
    vxc_bufs[1][0] = -0.20; vxc_bufs[1][6] = -0.07;
    vxc_bufs[2] = vxc_bufs[0];
    vxc_bufs[3] = vxc_bufs[1];
    std::vector<LibrpaQsgwMatrix> vxc_grid_views = {
        {0, 0, 2, 1, vxc_bufs[0].data()},
        {0, 1, 2, 1, vxc_bufs[1].data()}};
    std::vector<LibrpaQsgwMatrix> vxc_band_views = {
        {0, 0, 2, 1, vxc_bufs[2].data()},
        {0, 1, 2, 1, vxc_bufs[3].data()}};
    const double hartree_q0_ri[8] = {0.75, 0.0, 0.04, 0.0, 0.04, 0.0, 0.65, 0.0};
    std::vector<LibrpaQsgwLriBlock> hlri = {
        {0, 0, {r0[0], r0[1], r0[2]}, nao, nao, naux, cs_r0},
        {0, 0, {r1[0], r1[1], r1[2]}, nao, nao, naux, cs_r1},
        {0, 0, {rm1[0], rm1[1], rm1[2]}, nao, nao, naux, cs_rm1}};

    LibrpaScgwInput scgw_input{};
    scgw_input.n_vxc = 2;
    scgw_input.vxc = vxc_grid_views.data();
    scgw_input.n_vxc_band = 2;
    scgw_input.vxc_band = vxc_band_views.data();
    scgw_input.vxc_in_ao_basis = 0;
    scgw_input.hartree_n_aux = naux;
    scgw_input.hartree_coulomb_q0_ri = hartree_q0_ri;
    scgw_input.n_hartree_lri_blocks = static_cast<int>(hlri.size());
    scgw_input.hartree_lri_blocks = hlri.data();

    // 2. Run full Dyson scGW and capture outputs (using default-on update_hartree=1 and hartree_inner=1)
    for (int update_w : {0, 1})
    {
        LibrpaScgwControls ctrls;
        librpa_init_scgw_controls(&ctrls);
        require(ctrls.update_hartree == 1 && ctrls.hartree_inner == 1 && ctrls.hf_inner == 0,
                "librpa_init_scgw_controls must enable update_hartree=1 and hartree_inner=1 by default");
        ctrls.max_iterations = 35;
        ctrls.mixing_beta = 0.50;
        ctrls.convergence_tolerance_g = 1.0e-6;
        ctrls.convergence_tolerance_ev = 1.0e-4;
        ctrls.update_w = update_w;
        ctrls.output_spectrum = 1;
        ctrls.spec_omega_min_ev = -15.0;
        ctrls.spec_omega_max_ev = 15.0;
        ctrls.spec_omega_step_ev = 0.25;

        struct SinkCapture
        {
            std::string iter_log;
            std::string iter1_gw_band;
            std::string final_scgw_band;
            std::string final_hqp_band;
            std::string qp_csv;
            std::string grid_spectrum;
            std::string hartree_csv;
        } cap;

        auto task = h.create_scgw_task(opts, ctrls);
        librpa_prepare_scgw_task(task.get());
        librpa_set_scgw_input(task.get(), myid == 0 ? &scgw_input : nullptr);
        librpa_set_scgw_output_sink(
            task.get(),
            [](const LibrpaScgwOutput* out, void* ctx) -> int
            {
                auto& c = *static_cast<SinkCapture*>(ctx);
                const std::string s(out->text, out->text_size);
                if (out->kind == LIBRPA_SCGW_ITERATIONS) c.iter_log += s;
                if (out->kind == LIBRPA_SCGW_GW_BAND_ITER1) c.iter1_gw_band = s;
                if (out->kind == LIBRPA_SCGW_SCGW_BAND) c.final_scgw_band = s;
                if (out->kind == LIBRPA_SCGW_HQP_BAND) c.final_hqp_band = s;
                if (out->kind == LIBRPA_SCGW_QUASIPARTICLES) c.qp_csv += s;
                if (out->kind == LIBRPA_SCGW_GRID_SPECTRUM) c.grid_spectrum = s;
                if (out->kind == LIBRPA_SCGW_HARTREE) c.hartree_csv += s;
                return 0;
            },
            &cap);
        librpa_run_scgw_task(task.get());

        if (myid == 0)
        {
            require(!cap.iter1_gw_band.empty(), "Missing SCGW iter-1 G0W0 band output");
            require(!cap.final_scgw_band.empty(), "Missing converged SCGW band output");
            require(!cap.final_hqp_band.empty(), "Missing converged SCGW H_QP band output");
            require(cap.qp_csv.find("solver_info,e_hqp_eV\n") != std::string::npos,
                    "Missing e_hqp_eV column in scgw_qp.csv");
            require(!cap.grid_spectrum.empty(), "Missing converged SCGW spectrum_sc.dat output");
            require(!cap.hartree_csv.empty(), "Missing default-on SCGW Hartree CSV output");
            {
                std::istringstream hss(cap.hartree_csv);
                std::string hrow;
                int hrows = 0;
                while (std::getline(hss, hrow))
                {
                    if (hrow.empty() || hrow[0] == 'i') continue;
                    std::replace(hrow.begin(), hrow.end(), ',', ' ');
                    std::istringstream rss(hrow);
                    int iter = 0, isteps = 0;
                    rss >> iter >> isteps;
                    require(isteps >= 1,
                            "Default SCGW controls did not execute inner Hartree self-consistency");
                    ++hrows;
                }
                require(hrows >= 2, "Default SCGW controls produced too few Hartree rows");
            }

            // Parse iter-1 GW_band table and verify exact parity with standalone G0W0!
            std::istringstream iss(cap.iter1_gw_band);
            for (int ik = 0; ik < 2; ++ik)
            {
                int kidx = 0;
                double kx = 0, ky = 0, kz = 0, occ0 = 0, e0 = 0, occ1 = 0, e1 = 0;
                iss >> kidx >> kx >> ky >> kz >> occ0 >> e0 >> occ1 >> e1;
                require(kidx == ik + 1, "Band k-index");
                const double ref_e0 = g0w0_band.eqp[ik * 2 + 0] * HA2EV;
                const double ref_e1 = g0w0_band.eqp[ik * 2 + 1] * HA2EV;
                require(std::abs(e0 - ref_e0) < 1.0e-5 && std::abs(e1 - ref_e1) < 1.0e-5,
                        "Iter-1 G0W0 band mismatch vs standalone G0W0: got (" +
                            std::to_string(e0) + ", " + std::to_string(e1) + ") vs (" +
                            std::to_string(ref_e0) + ", " + std::to_string(ref_e1) + ")");
            }

            // Verify final iteration in iter_log converged (last token == 1)
            std::istringstream log_ss(cap.iter_log);
            std::string line, last_data_line;
            while (std::getline(log_ss, line))
                if (!line.empty() && line[0] != '#') last_data_line = line;
            require(!last_data_line.empty(), "Empty scgw_iterations.dat");
            require(last_data_line.back() == '1',
                    std::string(update_w ? "scgw" : "scgw0") +
                        " did not reach converged=1: " + last_data_line);
        }
    }

    // 3. Verify scgw_cut_mode = 1 with unoccupied_keep = 0 freezes the unoccupied state to
    //    shifted KS energy (e_ks + cut_shift_ha) while keeping occupied Dyson state active
    {
        LibrpaScgwControls ctrls;
        librpa_init_scgw_controls(&ctrls);
        ctrls.max_iterations = 20;
        ctrls.mixing_beta = 0.50;
        ctrls.convergence_tolerance_g = 1.0e-6;
        ctrls.convergence_tolerance_ev = 1.0e-4;
        ctrls.update_w = 1;
        ctrls.update_hartree = 1;
        ctrls.output_spectrum = 0;
        ctrls.cut_mode = 1;
        ctrls.unoccupied_keep = 0;
        ctrls.cut_shift_ha = 0.05;

        std::string cut_scgw_band;
        auto task = h.create_scgw_task(opts, ctrls);
        librpa_prepare_scgw_task(task.get());
        librpa_set_scgw_input(task.get(), myid == 0 ? &scgw_input : nullptr);
        librpa_set_scgw_output_sink(
            task.get(),
            [](const LibrpaScgwOutput* out, void* ctx) -> int
            {
                auto& s = *static_cast<std::string*>(ctx);
                if (out->kind == LIBRPA_SCGW_SCGW_BAND)
                    s.assign(out->text, out->text_size);
                return 0;
            },
            &cut_scgw_band);
        librpa_run_scgw_task(task.get());

        if (myid == 0)
        {
            require(!cut_scgw_band.empty(), "Missing cut_mode=1 SCGW band output");
            std::istringstream iss(cut_scgw_band);
            for (int ik = 0; ik < 2; ++ik)
            {
                int kidx = 0;
                double kx = 0, ky = 0, kz = 0, occ0 = 0, e0 = 0, occ1 = 0, e1 = 0;
                iss >> kidx >> kx >> ky >> kz >> occ0 >> e0 >> occ1 >> e1;
                const double expected_e1_ev = (ekb[ik * 2 + 1] + ctrls.cut_shift_ha) * HA2EV;
                require(std::abs(e1 - expected_e1_ev) < 1.0e-5,
                        "cut_mode=1 excluded virtual state not pinned to shifted KS energy: got " +
                            std::to_string(e1) + " vs " + std::to_string(expected_e1_ev));
            }
        }
    }

    // 4. Verify fixed-point equivalence and inner-residual convergence across
    //    (a) outer-only Hartree (hartree_inner=0, hf_inner=0),
    //    (b) inner Hartree-Dyson loop (hartree_inner=1, hf_inner=0), and
    //    (c) inner Hartree-Fock-Dyson loop (hartree_inner=1, hf_inner=1).
    {
        auto run_inner_variant = [&](int hartree_inner, int hf_inner,
                                     std::vector<double>& out_bands_ev,
                                     std::string& out_hartree_csv)
        {
            LibrpaScgwControls ctrls;
            librpa_init_scgw_controls(&ctrls);
            ctrls.max_iterations = 40;
            ctrls.mixing_beta = 0.50;
            ctrls.convergence_tolerance_g = 1.0e-8;
            ctrls.convergence_tolerance_ev = 1.0e-6;
            ctrls.update_w = 1;
            ctrls.update_hartree = 1;
            ctrls.hartree_inner = hartree_inner;
            ctrls.hf_inner = hf_inner;
            ctrls.hartree_max_iter = 40;
            ctrls.hartree_tol_ev = 1.0e-7;
            ctrls.output_spectrum = 0;

            struct Cap
            {
                std::string iter_log;
                std::string band_txt;
                std::string hartree_csv;
            } cap;

            auto task = h.create_scgw_task(opts, ctrls);
            librpa_prepare_scgw_task(task.get());
            librpa_set_scgw_input(task.get(), myid == 0 ? &scgw_input : nullptr);
            librpa_set_scgw_output_sink(
                task.get(),
                [](const LibrpaScgwOutput* out, void* ctx) -> int
                {
                    auto& c = *static_cast<Cap*>(ctx);
                    const std::string s(out->text, out->text_size);
                    if (out->kind == LIBRPA_SCGW_ITERATIONS) c.iter_log += s;
                    if (out->kind == LIBRPA_SCGW_SCGW_BAND) c.band_txt = s;
                    if (out->kind == LIBRPA_SCGW_HARTREE) c.hartree_csv += s;
                    return 0;
                },
                &cap);
            librpa_run_scgw_task(task.get());

            if (myid == 0)
            {
                std::istringstream log_ss(cap.iter_log);
                std::string line, last_line;
                while (std::getline(log_ss, line))
                    if (!line.empty() && line[0] != '#') last_line = line;
                require(!last_line.empty() && last_line.back() == '1',
                        "Inner-loop variant did not converge: " + last_line);

                out_bands_ev.clear();
                std::istringstream bss(cap.band_txt);
                for (int ik = 0; ik < 2; ++ik)
                {
                    int kidx = 0;
                    double kx = 0, ky = 0, kz = 0, occ0 = 0, e0 = 0, occ1 = 0, e1 = 0;
                    bss >> kidx >> kx >> ky >> kz >> occ0 >> e0 >> occ1 >> e1;
                    out_bands_ev.push_back(e0);
                    out_bands_ev.push_back(e1);
                }
                out_hartree_csv = std::move(cap.hartree_csv);
            }
        };

        std::vector<double> bands_outer, bands_vh_in, bands_hf_in;
        std::string csv_outer, csv_vh_in, csv_hf_in;
        run_inner_variant(0, 0, bands_outer, csv_outer);
        run_inner_variant(1, 0, bands_vh_in, csv_vh_in);
        run_inner_variant(1, 1, bands_hf_in, csv_hf_in);

        if (myid == 0)
        {
            require(bands_outer.size() == 4 && bands_vh_in.size() == 4 && bands_hf_in.size() == 4,
                    "Unexpected band count in inner-loop test");
            for (std::size_t i = 0; i < 4; ++i)
            {
                const double diff_vh = std::abs(bands_vh_in[i] - bands_outer[i]);
                const double diff_hf = std::abs(bands_hf_in[i] - bands_outer[i]);
                require(diff_vh < 5.0e-5,
                        "hartree_inner fixed point differs from outer_only: diff_eV=" +
                            std::to_string(diff_vh));
                require(diff_hf < 5.0e-5,
                        "hf_inner fixed point differs from outer_only: diff_eV=" +
                            std::to_string(diff_hf));
            }

            // Verify inner_residual_eV convergence:
            // - hartree_inner polishes every outer iteration to <= 1e-7 eV;
            // - hf_inner uses Eisenstat-Walker adaptive tolerance (<= 5e-3 eV on early outer steps)
            //   and polishes the final converged outer iteration to <= 1e-7 eV.
            for (const auto& [label, csv] :
                 {std::make_pair(std::string("hartree_inner"), csv_vh_in),
                  std::make_pair(std::string("hf_inner"), csv_hf_in)})
            {
                std::istringstream css(csv);
                std::string row;
                int checked_rows = 0;
                double last_ires = 1.0;
                while (std::getline(css, row))
                {
                    if (row.empty() || row[0] == 'i') continue;
                    std::replace(row.begin(), row.end(), ',', ' ');
                    std::istringstream rss(row);
                    int iter = 0, isteps = 0;
                    double ires = 0.0;
                    rss >> iter >> isteps >> ires;
                    require(isteps >= 1, label + " recorded inner_steps < 1");
                    const double row_limit = (label == "hartree_inner") ? 1.0e-7 : 5.0e-3;
                    require(ires <= row_limit,
                            label + " exceeded row inner_tol_ev: " + std::to_string(ires));
                    last_ires = ires;
                    ++checked_rows;
                }
                require(checked_rows >= 2, label + " missing scgw_hartree.csv rows");
                require(last_ires <= 1.0e-7,
                        label + " final converged row exceeded inner_tol_ev: " +
                            std::to_string(last_ires));
            }
        }
    }

    // 5. Verify binary checkpoint save + restart through a symlinked directory produces identical
    //    converged scGW bands (also guarding GCC 9 create_directories on directory symlinks).
    {
        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        long long root_pid = 0;
#ifndef _WIN32
        if (myid == 0) root_pid = static_cast<long long>(::getpid());
#endif
        MPI_Bcast(&root_pid, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
        const std::string tag =
            "np" + std::to_string(nprocs) + "_" + std::to_string(root_pid);
        const std::filesystem::path real_dir =
            std::filesystem::path("/tmp") / ("librpa_scgw_unit_real_" + tag);
        const std::filesystem::path link_dir =
            std::filesystem::path("/tmp") / ("librpa_scgw_unit_link_" + tag);
        std::string ckpt_dir_str = real_dir.string();
        if (myid == 0)
        {
            std::error_code ec;
            std::filesystem::remove_all(link_dir, ec);
            std::filesystem::remove_all(real_dir, ec);
            std::filesystem::create_directories(real_dir);
#ifndef _WIN32
            std::filesystem::create_directory_symlink(real_dir, link_dir, ec);
            if (!ec) ckpt_dir_str = link_dir.string();
#endif
        }
        int dir_len = static_cast<int>(ckpt_dir_str.size());
        MPI_Bcast(&dir_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
        ckpt_dir_str.resize(static_cast<std::size_t>(dir_len));
        MPI_Bcast(ckpt_dir_str.data(), dir_len, MPI_CHAR, 0, MPI_COMM_WORLD);
        MPI_Barrier(MPI_COMM_WORLD);

        const std::string ckpt_path = ckpt_dir_str + "/librpa_scgw_unit_ckpt.bin";
        const std::string band_dump_path = ckpt_dir_str + "/scgw_band_dyson.bin";
        librpa::Options opts_ckpt = opts;
        opts_ckpt.set_output_dir(ckpt_dir_str.c_str());

        auto run_scgw_bands = [&](int max_iter, const std::string& restart,
                                  const std::string& checkpoint) -> std::string
        {
            LibrpaScgwControls ctrls;
            librpa_init_scgw_controls(&ctrls);
            ctrls.max_iterations = max_iter;
            ctrls.mixing_beta = 0.50;
            ctrls.convergence_tolerance_g = 1.0e-6;
            ctrls.convergence_tolerance_ev = 1.0e-4;
            ctrls.update_w = 1;
            ctrls.update_hartree = 1;
            ctrls.hartree_inner = 1;
            ctrls.output_spectrum = 0;
            ctrls.restart_file = restart.c_str();
            ctrls.checkpoint_file = checkpoint.c_str();

            std::string band_out;
            auto task = h.create_scgw_task(opts_ckpt, ctrls);
            librpa_prepare_scgw_task(task.get());
            librpa_set_scgw_input(task.get(), myid == 0 ? &scgw_input : nullptr);
            librpa_set_scgw_output_sink(
                task.get(),
                [](const LibrpaScgwOutput* out, void* ctx) -> int
                {
                    if (out->kind == LIBRPA_SCGW_SCGW_BAND)
                        static_cast<std::string*>(ctx)->assign(out->text, out->text_size);
                    return 0;
                },
                &band_out);
            librpa_run_scgw_task(task.get());
            return band_out;
        };

        const std::string ref_band = run_scgw_bands(25, "none", "none");
        (void)run_scgw_bands(2, "none", ckpt_path);
        const std::string resumed_band = run_scgw_bands(25, ckpt_path, ckpt_path);
        if (myid == 0)
        {
            std::ifstream check_band_bin(band_dump_path, std::ios::binary);
            char magic[4]{};
            check_band_bin.read(magic, 4);
            require(check_band_bin && std::string(magic, 4) == "LRSB",
                    "Missing or invalid scgw_band_dyson.bin header");
            std::istringstream ss_ref(ref_band), ss_res(resumed_band);
            for (int ik = 0; ik < 2; ++ik)
            {
                int k1 = 0, k2 = 0;
                double x1, y1, z1, o10, e10, o11, e11;
                double x2, y2, z2, o20, e20, o21, e21;
                ss_ref >> k1 >> x1 >> y1 >> z1 >> o10 >> e10 >> o11 >> e11;
                ss_res >> k2 >> x2 >> y2 >> z2 >> o20 >> e20 >> o21 >> e21;
                require(std::abs(e10 - e20) < 1.0e-5 && std::abs(e11 - e21) < 1.0e-5,
                        "Restarted scGW band differs from uninterrupted run: (" +
                            std::to_string(e10) + "," + std::to_string(e11) + ") vs (" +
                            std::to_string(e20) + "," + std::to_string(e21) + ")");
            }
            std::error_code ec;
            std::filesystem::remove_all(link_dir, ec);
            std::filesystem::remove_all(real_dir, ec);
        }
    }
    h.free();
}

// Test 5: Multi-rank asymmetric-rank serial-eigenvector SOC (n_spins=1, n_spinor=2) GW + scGW.
// With 1 atom and 2 k-points across 4 MPI ranks (use_symmetry_rpa=OFF, use_kpara_scf_eigvec=OFF),
// some ranks hold empty local IJRs while non-empty ranks build serial spinor blocks and exercise
// default CPU eigensolver (ELPA when enabled) and LibGDLA SOC TR pairing without MPI deadlock.
void test_public_api_soc_asymmetric_ranks(int myid)
{
    librpa::Handler h(MPI_COMM_WORLD);
    librpa::Options opts;
    opts.nfreq = 8;
    opts.minimax_regulation = 1.0e-12;
    opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
#ifdef LIBRPA_USE_LIBGDLA
    opts.parallel_routing = LIBRPA_ROUTING_LIBGDLA;
#else
    opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
#endif
    opts.use_symmetry_rpa = LIBRPA_SWITCH_OFF;
    opts.use_symmetry_gw = LIBRPA_SWITCH_OFF;
    opts.use_symmetry_exx = LIBRPA_SWITCH_OFF;
    opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_wc = LIBRPA_SWITCH_OFF;
    opts.use_gpu = LIBRPA_SWITCH_OFF;

    const int ns = 1, nk = 2, nb = 2, nao = 1, naux = 2, nspinor = 2;
    const double lat[9] = {5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0};
    const double rec[9] = {TWO_PI / 5.0, 0.0, 0.0, 0.0, TWO_PI / 5.0, 0.0, 0.0, 0.0, TWO_PI / 5.0};
    h.set_latvec_and_G(lat, rec);
    h.set_atoms({0}, {0.0, 0.0, 0.0});
    h.set_ao_basis_wfc({static_cast<std::size_t>(nao)}, {{0}});
    h.set_ao_basis_aux({static_cast<std::size_t>(naux)}, {{0, 0}});
    h.set_basis_convention(1, 0, LIBRPA_ANGULAR_ORDER_ABS_PM, LIBRPA_RSH_COEFF_1_M,
                           LIBRPA_RSH_COEFF_M_1);

    const std::vector<double> kvecs = {0.0, 0.0, 0.0, 0.5 * TWO_PI / 5.0, 0.0, 0.0};
    const std::vector<double> kweights = {0.5, 0.5};
    h.set_kgrids_kvec(2, 1, 1, kvecs, kweights);
    h.set_scf_dimension(ns, nk, nb, nao, nspinor);

    // 2 spinor bands (1 occupied, 1 virtual) with capacity=1 per spinor band (N_e = 1.0).
    // Pass 1.0 occupied weight per k-point (librpa_set_wg_ekb_efermi divides by nkpts).
    const double wg[4] = {1.0, 0.0, 1.0, 0.0};
    const double ekb[4] = {-0.35, 0.45, -0.30, 0.50};
    h.set_wg_ekb_efermi(ns, nk, nb, wg, ekb, 0.05);

    for (int ik = 0; ik < nk; ++ik)
    {
        // Spinor-mixed orthonormal 2-band wavefunctions (nb x nao per spinor channel)
        const double th = 0.30 + 0.15 * ik;
        const cplxdb ph = std::polar(1.0, 0.4 * (ik + 1));
        const std::vector<cplxdb> wfc_up = {std::cos(th), -std::sin(th) * std::conj(ph)};
        const std::vector<cplxdb> wfc_dn = {std::sin(th) * ph, std::cos(th)};
        h.set_wfc_spinor_packed(ik, nb, nao, wfc_up.data(), wfc_dn.data());
    }

    const int r0[3] = {0, 0, 0};
    const int r1[3] = {1, 0, 0};
    const int rm1[3] = {-1, 0, 0};
    const double cs_r0[2] = {0.42, 0.12};
    const double cs_r1[2] = {0.05, 0.02};
    const double cs_rm1[2] = {0.05, 0.02};
    if (myid == 0)
    {
        h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nao, nao, naux, r0, cs_r0, 0);
        h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nao, nao, naux, r1, cs_r1, 0);
        h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nao, nao, naux, rm1, cs_rm1, 0);
        for (int ik = 0; ik < nk; ++ik)
        {
            const std::vector<cplxdb> vfull = {
                cplxdb(1.0 - 0.1 * ik, 0.0), cplxdb(0.08, 0.0),
                cplxdb(0.08, 0.0), cplxdb(0.85 - 0.05 * ik, 0.0)};
            const std::vector<cplxdb> vcut = {
                cplxdb(0.85 - 0.08 * ik, 0.0), cplxdb(0.06, 0.0),
                cplxdb(0.06, 0.0), cplxdb(0.75 - 0.04 * ik, 0.0)};
            h.set_aux_bare_coulomb_k_atom_pair_packed(ik, 0, 0, naux, naux, vfull.data(), 0.0);
            h.set_aux_cut_coulomb_k_atom_pair_packed(ik, 0, 0, naux, naux, vcut.data(), 0.0);
        }
    }

    h.build_g0w0_sigma(opts);
    const std::vector<int> iks = {0, 1};
    const std::vector<double> vexx = h.get_exx_pot_kgrid(opts, ns, iks, 0, nb);
    const std::vector<double> vxc = {-0.15, -0.05, -0.14, -0.04};
    const auto g0w0 = h.get_g0w0_qpe_kgrid(opts, ns, iks, 0, nb, vxc, vexx);
    if (myid == 0)
    {
        require(g0w0.eqp.size() == 4, "SOC asymmetric-rank G0W0 eqp size mismatch");
        for (double e : g0w0.eqp)
            require(std::isfinite(e), "SOC asymmetric-rank G0W0 produced non-finite QP energy");
        require(g0w0.eqp[1] > g0w0.eqp[0] && g0w0.eqp[3] > g0w0.eqp[2],
                "SOC asymmetric-rank G0W0 gap ordering invalid");
    }
    h.free();
}
#endif

// Test 6: Causal PSD spectral safeguard (A(k,w) >= 0 under non-causal Pade artifact) and
//         full-matrix Z_0-renormalized H_QP(k) band dispersion under band inversion.
void test_causal_spectrum_and_band_inverted_hqp()
{
    TFGrids tfg(16);
    tfg.generate_minimax(0.05, 4.0);
    const auto freqs = tfg.get_freq_nodes();

    // 6a. Band-inverted 2-band k.p model:
    //   H_HF(k) = -m_HF * sigma_z + v_k * sigma_x  (trivial/un-inverted, m_HF = +0.02 Ha)
    //   Sigma^c(iw) = diag(g^2/(iw + Omega_0), g^2/(iw - Omega_0)) with g^2/Omega_0 = 0.05 Ha
    //   => H_0(0) = +0.03 * sigma_z (INVERTED!) and H_0(1) = +0.03 * sigma_z + 0.04 * sigma_x
    //   Full-matrix H_QP widens smoothly from k=0 to k=1 (gap(1) > gap(0)), while diagonal-in-H_HF
    //   omits off-diagonal Sigma^c mixing at k=1 and artificially dips below gap(0).
    const double m_hf = 0.02;
    const double v_k[2] = {0.0, 0.04};
    const double omega0 = 0.50;
    const double g2 = 0.025;  // g^2 / omega0 = 0.05 > m_hf = 0.02 -> inverts gap!

    SpinKMatrixMap h_hf;
    SpinKFrequencyMatrixMap sigma_c;
    MeanField mf(1, 2, 2, 2, 1);
    mf.get_efermi() = 0.0;
    for (int k = 0; k < 2; ++k)
    {
        Matz hm(2, 2, MAJOR::ROW);
        hm(0, 0) = -m_hf;
        hm(1, 1) = +m_hf;
        hm(0, 1) = v_k[k];
        hm(1, 0) = v_k[k];
        h_hf[0].emplace(k, std::move(hm));

        mf.get_eigenvals()[0](k, 0) = -0.02;
        mf.get_eigenvals()[0](k, 1) = +0.02;
        mf.get_weight()[0](k, 0) = 1.0;
        mf.get_weight()[0](k, 1) = 0.0;

        for (double w : freqs)
        {
            Matz sc(2, 2, MAJOR::ROW);
            sc(0, 0) = g2 / (cplxdb(0.0, w) + omega0);
            sc(1, 1) = g2 / (cplxdb(0.0, w) - omega0);
            sigma_c[0][k].emplace(w, std::move(sc));
        }
    }

    LibrpaOptions opts;
    librpa_init_options(&opts);
    const RealAxisDysonResult inv_res = evaluate_real_axis_dyson(
        mf, h_hf, sigma_c, tfg, opts, {0.5, 0.5}, 2.0, 0.0, 0, 2, true, -0.4, 0.4, 0.01, 0.01);
    require(inv_res.qp_rows.size() == 4, "Expected 4 rows in 2-k band-inverted model");
    const double hqp_gap_k0 = inv_res.qp_rows[1].e_hqp_ha - inv_res.qp_rows[0].e_hqp_ha;
    const double hqp_gap_k1 = inv_res.qp_rows[3].e_hqp_ha - inv_res.qp_rows[2].e_hqp_ha;
    const double diag_gap_k0 = inv_res.qp_rows[1].e_qp_ha - inv_res.qp_rows[0].e_qp_ha;
    const double diag_gap_k1 = inv_res.qp_rows[3].e_qp_ha - inv_res.qp_rows[2].e_qp_ha;
    require(hqp_gap_k0 > 0.05 && hqp_gap_k1 > hqp_gap_k0 + 0.03,
            "Full-matrix H_QP must smoothly widen inverted gap away from Gamma: gap0=" +
                std::to_string(hqp_gap_k0) + " gap1=" + std::to_string(hqp_gap_k1));
    require(diag_gap_k0 < 0.0 && std::abs(diag_gap_k1) < std::abs(diag_gap_k0),
            "Test fixture sanity: diagonal-in-H_HF root should invert sign at k=0 and dip at k=1: gap0=" +
                std::to_string(diag_gap_k0) + " gap1=" + std::to_string(diag_gap_k1));
    require(std::abs(inv_res.hqp_gap_ha - hqp_gap_k0) < 1.0e-12,
            "RealAxisDysonResult::hqp_gap_ha mismatch");

    // Verify write_scgw_band_spin_tables writes SCGW_Hqp_band_spin_1.dat accurately
    std::ostringstream ks_s, hf_s, qp_s, hqp_s;
    const std::vector<Vector3_Order<double>> kpts = {{0.0, 0.0, 0.0}, {0.25, 0.0, 0.0}};
    write_scgw_band_spin_tables(ks_s, hf_s, qp_s, mf, kpts, inv_res, 0, &hqp_s);
    std::istringstream hqp_in(hqp_s.str());
    for (int k = 0; k < 2; ++k)
    {
        int kidx = 0;
        double kx = 0, ky = 0, kz = 0, o0 = 0, e0 = 0, o1 = 0, e1 = 0;
        hqp_in >> kidx >> kx >> ky >> kz >> o0 >> e0 >> o1 >> e1;
        require(kidx == k + 1, "H_QP band table k index");
        require(std::abs(e0 - inv_res.qp_rows[k * 2 + 0].e_hqp_ha * HA2EV) < 1.0e-5 &&
                    std::abs(e1 - inv_res.qp_rows[k * 2 + 1].e_hqp_ha * HA2EV) < 1.0e-5,
                "H_QP band table energy mismatch");
    }

    // 6b. Deliberate non-causal pole artifact (wrong-sign residue -0.06 / (iw - 0.10))
    //     would push Im Sigma^c(w) > +eta near w = 0.10 Ha and yield negative A(k, w) < 0
    //     without the causal PSD anti-Hermitian safeguard.
    SpinKMatrixMap h_nc;
    Matz h_nc_mat(2, 2, MAJOR::ROW);
    h_nc_mat(0, 0) = -0.15;
    h_nc_mat(1, 1) = +0.10;
    h_nc[0].emplace(0, std::move(h_nc_mat));

    SpinKFrequencyMatrixMap sc_nc;
    for (double w : freqs)
    {
        Matz sc(2, 2, MAJOR::ROW);
        sc(0, 0) = cplxdb(-0.06, 0.0) / (cplxdb(0.0, w) - 0.10);
        sc(0, 1) = cplxdb(-0.02, 0.01) / (cplxdb(0.0, w) - 0.10);
        sc(1, 0) = cplxdb(-0.02, -0.01) / (cplxdb(0.0, w) - 0.10);
        sc(1, 1) = cplxdb(-0.05, 0.0) / (cplxdb(0.0, w) - 0.10);
        sc_nc[0][0].emplace(w, std::move(sc));
    }
    MeanField mf_nc(1, 1, 2, 2, 1);
    mf_nc.get_efermi() = 0.0;
    mf_nc.get_eigenvals()[0](0, 0) = -0.15;
    mf_nc.get_eigenvals()[0](0, 1) = +0.10;
    mf_nc.get_weight()[0](0, 0) = 2.0;
    mf_nc.get_weight()[0](0, 1) = 0.0;

    const RealAxisDysonResult nc_res = evaluate_real_axis_dyson(
        mf_nc, h_nc, sc_nc, tfg, opts, {1.0}, 2.0, 0.0, 0, 2, true, -0.3, 0.3, 0.005, 0.01);
    require(!nc_res.dos_spectrum.empty(), "Non-causal safeguard test produced empty spectrum");
    for (std::size_t io = 0; io < nc_res.dos_spectrum.size(); ++io)
    {
        const double dos = nc_res.dos_spectrum[io];
        const double tr_a = nc_res.k_trace_spectrum[0][0][io];
        require(std::isfinite(dos) && dos >= 0.0 && std::isfinite(tr_a) && tr_a >= 0.0,
                "Causal PSD safeguard failed: got negative/non-finite A(k, w)=" +
                    std::to_string(tr_a));
    }
}

void test_soc_kramers_narrow_gap_and_active_block_dyson()
{
    TFGrids tfg(16);
    tfg.generate(LIBRPA_TFGRID_MINIMAX, 0.001, 0.0, 20.0, 0.0, 0.0, 0.0);
    PoleFitTransform xform(tfg, -1);

    // 8-band SOC (n_spins=1, n_spinor=2, capacity=1.0) Kramers-degenerate model with 4 occupied
    // bands, a narrow 25 meV topological-insulator-like gap, 2 active virtual bands, and 2 frozen
    // decoupled high virtual bands (active_dim = 6 < nb = 8).
    const int nb = 8;
    const double gap_ha = 0.025 / HA2EV;  // 25 meV
    const std::vector<double> diag_e = {-0.80, -0.80, -0.5 * gap_ha, -0.5 * gap_ha,
                                        +0.5 * gap_ha, +0.5 * gap_ha, 1.40, 1.40};
    SpinKMatrixMap h_cut, h_full;
    Matz mh_cut(nb, nb, MAJOR::ROW);
    for (int i = 0; i < nb; ++i) mh_cut(i, i) = cplxdb(diag_e[static_cast<std::size_t>(i)], 0.0);
    // Complex SOC off-diagonal coupling inside the 6x6 active block only
    mh_cut(2, 4) = cplxdb(0.0, 0.002);
    mh_cut(4, 2) = cplxdb(0.0, -0.002);
    mh_cut(3, 5) = cplxdb(0.0, -0.002);
    mh_cut(5, 3) = cplxdb(0.0, 0.002);
    h_cut[0].emplace(0, mh_cut.copy());
    // Tiny 1e-18 coupling on band 7 disables block shortcut so we compare active-block vs full zgesv
    Matz mh_full = mh_cut.copy();
    mh_full(0, 7) = cplxdb(1.0e-18, 0.0);
    mh_full(7, 0) = cplxdb(1.0e-18, 0.0);
    h_full[0].emplace(0, std::move(mh_full));

    SpinKFrequencyMatrixMap sc_cut;
    for (double w : tfg.get_freq_nodes())
    {
        Matz s(nb, nb, MAJOR::ROW);
        for (int b = 0; b < 6; ++b)
        {
            const double p = (b < 4) ? -0.35 : +0.35;
            s(b, b) = cplxdb(0.015, 0.0) / (cplxdb(0.0, w) - p);
        }
        sc_cut[0][0].emplace(w, std::move(s));
    }

    const std::vector<double> kw{1.0};
    const auto r_cut = solve_dyson_step(h_cut, sc_cut, xform, kw, /*capacity=*/1.0,
                                        /*target_ne=*/4.0, /*init_mu=*/0.1, false, 1.0e-10, false,
                                        true);
    const auto r_cut_fast = solve_dyson_step(h_cut, sc_cut, xform, kw, /*capacity=*/1.0,
                                             /*target_ne=*/4.0, /*init_mu=*/0.1, false, 1.0e-10,
                                             false, false);
    const auto r_full = solve_dyson_step(h_full, sc_cut, xform, kw, /*capacity=*/1.0,
                                         /*target_ne=*/4.0, /*init_mu=*/0.1, false, 1.0e-10, false,
                                         true);
    require(r_cut.propagator->n_spinor == 2, "SOC capacity=1.0 must infer n_spinor=2");
    require(std::abs(r_cut.diagnostics.electron_error) < 1.0e-4,
            "SOC narrow-gap electron count error: " +
                std::to_string(r_cut.diagnostics.electron_error));
    require(std::abs(r_cut.diagnostics.chemical_potential_ha) < 1.0e-10,
            "SOC band-inverted mid-gap mu should center at 0.0: got " +
                std::to_string(r_cut.diagnostics.chemical_potential_ha));
    require(std::abs(r_cut.diagnostics.chemical_potential_ha -
                     r_full.diagnostics.chemical_potential_ha) < 1.0e-13,
            "Active-block Dyson mu differs from full Dyson");
    const auto& p_cut = r_cut.propagator->dmat_ks[0][0];
    const auto& p_fast = r_cut_fast.propagator->dmat_ks[0][0];
    const auto& p_full = r_full.propagator->dmat_ks[0][0];
    double max_dp = 0.0;
    double max_dp_fast = 0.0;
    for (int i = 0; i < p_cut.size; ++i)
    {
        max_dp = std::max(max_dp, std::abs(p_cut.c[i] - p_full.c[i]));
        max_dp_fast = std::max(max_dp_fast, std::abs(p_cut.c[i] - p_fast.c[i]));
    }
    require(max_dp < 1.0e-13,
            "Active-block Dyson dmat differs from full inversion: " + std::to_string(max_dp));
    require(max_dp_fast < 1.0e-12,
            "Density-only fast Dyson dmat differs from full compute_tau: " +
                std::to_string(max_dp_fast));
    require(r_cut.propagator->gf_pos_tau_ks[0][0][0].nr == 6,
            "Expected compact 6x6 active-block G(+tau) storage");
    double max_dg_tau = 0.0;
    for (double tau : tfg.get_time_nodes())
    {
        const ComplexMatrix gp_c = r_cut.propagator->get_gf_ks_imagtime(0, 0, 0, 0, tau);
        const ComplexMatrix gp_f = r_full.propagator->get_gf_ks_imagtime(0, 0, 0, 0, tau);
        const ComplexMatrix gn_c = r_cut.propagator->get_gf_ks_imagtime(0, 0, 0, 0, -tau);
        const ComplexMatrix gn_f = r_full.propagator->get_gf_ks_imagtime(0, 0, 0, 0, -tau);
        for (int i = 0; i < gp_c.size; ++i)
        {
            max_dg_tau = std::max(max_dg_tau, std::abs(gp_c.c[i] - gp_f.c[i]));
            max_dg_tau = std::max(max_dg_tau, std::abs(gn_c.c[i] - gn_f.c[i]));
        }
    }
    require(max_dg_tau < 1.0e-12,
            "Compact active-block G(+/-tau) differs from full Dyson: " +
                std::to_string(max_dg_tau));
}

}  // namespace

int main(int argc, char** argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    int myid = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &myid);

    librpa::init_global(LIBRPA_SWITCH_OFF, "stdout", LIBRPA_SWITCH_OFF);
    librpa::set_output_level(LIBRPA_VERBOSE_WARN);

    if (myid == 0)
    {
        test_complex_multipole_dyson_and_spectrum();
        test_meanfield_complex_propagator_projection();
        test_mixer_fixed_point_equivalence();
        test_soc_kramers_narrow_gap_and_active_block_dyson();
        test_causal_spectrum_and_band_inverted_hqp();
        std::cout << "[PASS] Dyson core tests (complex multipole, basis rotation, mixer fixed point, SOC active block, causal spectrum & H_QP)"
                  << std::endl;
    }
    MPI_Barrier(MPI_COMM_WORLD);

#ifdef LIBRPA_USE_LIBRI
    test_public_api_scgw_and_scgw0(myid);
    MPI_Barrier(MPI_COMM_WORLD);
    test_public_api_soc_asymmetric_ranks(myid);
    MPI_Barrier(MPI_COMM_WORLD);
    if (myid == 0)
        std::cout << "[PASS] Public API end-to-end periodic G0W0 / scGW0 / scGW & SOC asymmetric-rank parity & convergence"
                  << std::endl;
#endif

    librpa::finalize_global();
    MPI_Finalize();
    return 0;
}
