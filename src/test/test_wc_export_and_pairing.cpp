#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../api/instance_manager.h"
#include "../core/thermal_gw_transform.h"
#include "../math/lapack_connector.h"
#include "../math/matrix_m.h"
#include "../utils/constants.h"
#include "librpa.hpp"

namespace
{

using namespace librpa_int;
using Complex = std::complex<double>;
constexpr double PI_VAL = 3.14159265358979323846;

void require(const bool cond, const std::string &msg)
{
    if (!cond) throw std::runtime_error(msg);
}

// 16-point Gauss-Legendre nodes and weights on [-1, 1] for machine-precision thermal quadrature.
void gauss_legendre_16(std::vector<double> &nodes, std::vector<double> &weights)
{
    static constexpr double x_pos[8] = {
        0.0950125098376374401853193, 0.2816035507792589132304605,
        0.4580167776572273863424194, 0.6178762444026437484466718,
        0.7554044083550030338951012, 0.8656312023878317438804679,
        0.9445750230732325760779884, 0.9894009349916499325961542};
    static constexpr double w_pos[8] = {
        0.1894506104550684962853967, 0.1826034150449235888667637,
        0.1691565193950025381893121, 0.1495959888165767320815017,
        0.1246289712555338720524763, 0.0951585116824927848099251,
        0.0622535239386478928628438, 0.0271524594117540948517806};
    nodes.resize(16);
    weights.resize(16);
    for (int i = 0; i < 8; ++i)
    {
        nodes[7 - i] = -x_pos[i];
        weights[7 - i] = w_pos[i];
        nodes[8 + i] = x_pos[i];
        weights[8 + i] = w_pos[i];
    }
}

struct ComplexMetallicModel
{
    static constexpr int n_atoms = 2;
    static constexpr int n_ao_atom = 2;
    static constexpr int n_aux_atom = 2;
    static constexpr int n_ao = 4;
    static constexpr int n_states = 4;
    static constexpr int n_aux = 4;
    static constexpr int nk = 3;
    static constexpr double beta = 10.0;
    static constexpr double mu = 0.02;
    static constexpr double bare_floor = 1e-4;

    double lattice[9]{4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0};
    double reciprocal[9]{2.0 * PI_VAL / 4.0, 0.0, 0.0,
                         0.0, 2.0 * PI_VAL / 5.0, 0.0,
                         0.0, 0.0, 2.0 * PI_VAL / 6.0};

    std::vector<std::array<double, 3>> kfrac;
    std::vector<double> kcart_flat;
    std::vector<std::vector<double>> evals;      // [nk][n_states]
    std::vector<std::vector<Complex>> wfc_row;   // [nk][n_states * n_ao], row = state, col = AO

    struct CsEntry
    {
        int I, J;
        std::array<int, 3> R;
        std::vector<double> data_ij_mu;  // [i * n_ao_atom * n_aux_atom + j * n_aux_atom + mu]
    };
    std::vector<CsEntry> cs_entries;

    std::vector<std::vector<Complex>> v_full;  // [nk][n_aux * n_aux], row-major
    std::vector<std::vector<Complex>> v_cut;   // [nk][n_aux * n_aux], row-major

    ComplexMetallicModel()
    {
        kfrac = {{0.0, 0.0, 0.0}, {1.0 / 3.0, 0.0, 0.0}, {2.0 / 3.0, 0.0, 0.0}};
        for (int ik = 0; ik < nk; ++ik)
            kcart_flat.insert(kcart_flat.end(), {2.0 * PI_VAL * kfrac[ik][0] / 4.0, 0.0, 0.0});

        // Inversion-covariant complex Bloch Hamiltonian (atoms at x = 0.8 and x = 3.2 Bohr).
        const double h00[2][2] = {{-0.12, 0.05}, {0.05, 0.16}};
        const double t0[2][2] = {{0.11, 0.04}, {0.04, -0.09}};
        const double t1[2][2] = {{0.04, -0.06}, {-0.06, 0.07}};

        evals.resize(nk);
        wfc_row.resize(nk, std::vector<Complex>(n_states * n_ao));
        for (int ik = 0; ik < nk; ++ik)
        {
            const Complex phase = std::polar(1.0, -2.0 * PI_VAL * kfrac[ik][0]);
            Matz H(n_ao, n_ao, MAJOR::COL);
            H.zero_out();
            for (int a = 0; a < 2; ++a)
            {
                for (int b = 0; b < 2; ++b)
                {
                    H(a, b) = h00[a][b];
                    H(2 + a, 2 + b) = h00[a][b];
                    const Complex h01 = t0[a][b] + t1[a][b] * phase;
                    H(a, 2 + b) = h01;
                    H(2 + b, a) = std::conj(h01);
                }
            }
            Matz evecs;
            eigsh(H, evals[ik], evecs);
            for (int n = 0; n < n_states; ++n)
                for (int ao = 0; ao < n_ao; ++ao)
                    wfc_row[ik][n * n_ao + ao] = evecs(ao, n);
        }

        // Inversion-covariant, non-symmetric, multi-cell LRI coefficients:
        // C(1, 1, -R) = C(0, 0, R),  C(1, 0, -R) = C(0, 1, R).
        auto add_cs = [&](int I, int J, std::array<int, 3> R, const std::vector<double> &vals) {
            cs_entries.push_back({I, J, R, vals});
        };
        const std::vector<double> c_onsite = {
            // (i=0,j=0): mu=0,1; (0,1); (1,0); (1,1)
            0.28, -0.06,  0.07, 0.11,
            0.07,  0.11, -0.05, 0.24
        };
        const std::vector<double> c_same_r1 = {
            0.05, 0.02, -0.03, 0.04,
            0.01, -0.02, 0.06, -0.03
        };
        const std::vector<double> c_pair_r0 = {
            0.09, -0.04,  0.08, 0.02,
           -0.02,  0.06,  0.05, -0.07
        };
        const std::vector<double> c_pair_rm1 = {
            0.04, 0.07, -0.05, 0.03,
            0.06, -0.01, -0.04, 0.05
        };
        add_cs(0, 0, {0, 0, 0}, c_onsite);
        add_cs(1, 1, {0, 0, 0}, c_onsite);
        add_cs(0, 0, {1, 0, 0}, c_same_r1);
        add_cs(1, 1, {-1, 0, 0}, c_same_r1);
        add_cs(0, 1, {0, 0, 0}, c_pair_r0);
        add_cs(1, 0, {0, 0, 0}, c_pair_r0);
        add_cs(0, 1, {-1, 0, 0}, c_pair_rm1);
        add_cs(1, 0, {1, 0, 0}, c_pair_rm1);

        // Inversion-covariant complex Hermitian bare Coulomb V_full(q) and V_cut(q).
        // V_cut(Gamma) deliberately carries one negative eigenvalue (-0.03 Ha) to verify
        // positive-eigenspace projection consistency between Wc and bare V_{wc,+}.
        v_full.resize(nk, std::vector<Complex>(n_aux * n_aux, Complex{0.0, 0.0}));
        v_cut.resize(nk, std::vector<Complex>(n_aux * n_aux, Complex{0.0, 0.0}));
        const double v01_a[2][2] = {{0.22, 0.07}, {0.07, 0.16}};
        const double v01_b[2][2] = {{0.14, -0.05}, {-0.05, 0.11}};
        for (int iq = 0; iq < nk; ++iq)
        {
            const double qx = kfrac[iq][0];
            const double c = std::cos(2.0 * PI_VAL * qx);
            const Complex ph = std::polar(1.0, -2.0 * PI_VAL * qx);
            auto set_v = [](std::vector<Complex> &M, int r, int col, Complex val) {
                M[r * n_aux + col] = val;
            };
            const double d00[2][2] = {{1.40 + 0.15 * c, 0.12}, {0.12, 1.05 + 0.10 * c}};
            for (int a = 0; a < 2; ++a)
            {
                for (int b = 0; b < 2; ++b)
                {
                    set_v(v_full[iq], a, b, d00[a][b]);
                    set_v(v_full[iq], 2 + a, 2 + b, d00[a][b]);
                    const Complex v01 = v01_a[a][b] + v01_b[a][b] * ph;
                    set_v(v_full[iq], a, 2 + b, v01);
                    set_v(v_full[iq], 2 + b, a, std::conj(v01));
                }
            }
            if (iq == 0)
            {
                // Construct inversion-invariant real symmetric V_cut(0) with eigenvalues
                // {-0.03, 0.55, 0.90, 1.45}. Basis: symmetric (+)/antisymmetric (-) atom combos.
                const double inv_s2 = 1.0 / std::sqrt(2.0);
                // Columns are orthonormal eigenvectors invariant (up to sign) under 0 <-> 1.
                const double U[4][4] = {
                    { inv_s2,  0.0,     inv_s2,  0.0   },
                    { 0.0,     inv_s2,  0.0,     inv_s2},
                    {-inv_s2,  0.0,     inv_s2,  0.0   },
                    { 0.0,    -inv_s2,  0.0,     inv_s2}
                };
                const double lam[4] = {-0.03, 0.55, 0.90, 1.45};
                for (int r = 0; r < 4; ++r)
                    for (int col = 0; col < 4; ++col)
                    {
                        double val = 0.0;
                        for (int m = 0; m < 4; ++m) val += U[r][m] * lam[m] * U[col][m];
                        v_cut[0][r * n_aux + col] = val;
                    }
            }
            else
            {
                for (int idx = 0; idx < n_aux * n_aux; ++idx)
                    v_cut[iq][idx] = 0.72 * v_full[iq][idx];
            }
        }
    }

    // Populate a fresh Handler with optional MPI-distributed Cs (split across ranks) to test deduplication.
    void populate(librpa::Handler &h, const bool use_gl_tau_grid, const bool distribute_cs) const
    {
        int rank = 0, nprocs = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

        h.set_latvec_and_G(lattice, reciprocal);
        h.set_atoms({0, 0}, {0.8, 0.0, 0.0, 3.2, 0.0, 0.0});
        h.set_ao_basis_wfc({2, 2}, {{0, 0}, {0, 0}});
        h.set_ao_basis_aux({2, 2}, {{0, 0}, {0, 0}});
        h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL,
                               LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M);
        const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
        const double translations[]{0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
        h.set_symmetry_operations(2, 1, rotations, translations);
        h.set_kgrids_kvec(nk, 1, 1, kcart_flat);

        std::vector<double> energies_flat, occ_flat;
        for (int ik = 0; ik < nk; ++ik)
        {
            for (int n = 0; n < n_states; ++n)
            {
                const double e = evals[ik][n];
                energies_flat.push_back(e);
                occ_flat.push_back(2.0 / (1.0 + std::exp(beta * (e - mu))));
            }
        }
        h.set_scf_dimension(1, nk, n_states, n_ao);
        h.set_wg_ekb_efermi(1, nk, n_states, occ_flat.data(), energies_flat.data(), mu);
        h.set_fermi_dirac_reference(1.0 / beta, mu, 2.0, 1e-12);
        for (int ik = 0; ik < nk; ++ik)
            h.set_wfc_packed(0, ik, n_states, n_ao, wfc_row[ik].data());

        // Distribute Cs across ranks if requested (also keep one overlapping entry on all ranks to
        // test MPI Cs deduplication in compute_cooper_pairing_w!).
        for (std::size_t idx = 0; idx < cs_entries.size(); ++idx)
        {
            const auto &e = cs_entries[idx];
            const bool send_here = !distribute_cs
                                       ? (rank == 0)
                                       : (static_cast<int>(idx) % nprocs == rank);
            if (send_here)
            {
                h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, e.I, e.J, n_ao_atom, n_ao_atom,
                                n_aux_atom, e.R.data(), e.data_ij_mu.data());
            }
        }

        if (rank == 0)
        {
            for (int iq = 0; iq < nk; ++iq)
            {
                for (int I = 0; I < n_atoms; ++I)
                {
                    for (int J = I; J < n_atoms; ++J)
                    {
                        std::vector<Complex> bf(n_aux_atom * n_aux_atom);
                        std::vector<Complex> bc(n_aux_atom * n_aux_atom);
                        for (int r = 0; r < n_aux_atom; ++r)
                            for (int c = 0; c < n_aux_atom; ++c)
                            {
                                bf[r * n_aux_atom + c] =
                                    v_full[iq][(2 * I + r) * n_aux + (2 * J + c)];
                                bc[r * n_aux_atom + c] =
                                    v_cut[iq][(2 * I + r) * n_aux + (2 * J + c)];
                            }
                        h.set_aux_bare_coulomb_k_atom_pair_packed(
                            iq, I, J, n_aux_atom, n_aux_atom, bf.data(), 0.0);
                        h.set_aux_cut_coulomb_k_atom_pair_packed(
                            iq, I, J, n_aux_atom, n_aux_atom, bc.data(), 0.0);
                    }
                }
            }
        }

        if (use_gl_tau_grid)
        {
            std::vector<double> x, w;
            gauss_legendre_16(x, w);
            std::vector<double> tau(16), tr(16), ti(16, 0.0);
            for (int i = 0; i < 16; ++i)
            {
                tau[i] = 0.5 * beta * (x[i] + 1.0);
                tr[i] = 0.5 * beta * w[i];  // nu_0 = 0: exp(i * 0 * tau) = 1
            }
            h.set_external_thermal_time_grid(beta, 2.0, 1e-12, 1, 16,
                                             tau.data(), tr.data(), ti.data());
        }
    }

    // Independent analytical static Lindhard + RPA + Cooper-channel pairing oracle (zero LibRPA kernels).
    struct OracleResult
    {
        std::vector<std::vector<Complex>> wc_q;  // [nk][n_aux * n_aux], row-major
        std::vector<double> dos_ev;
        std::vector<double> weep_ev;             // row-major [nE * nE]
        double fermi_dos_ev = 0.0;
        double fermi_weep_ev = 0.0;
        double gamma_fermi_weep_ev = 0.0;
    };

    std::vector<Complex> vertex(const int ik, const int n, const int ikp, const int m) const
    {
        std::vector<Complex> D(n_aux, Complex{0.0, 0.0});
        for (const auto &e : cs_entries)
        {
            const Complex ph_kp = std::polar(1.0, 2.0 * PI_VAL * kfrac[ikp][0] * e.R[0]);
            const Complex ph_k_conj = std::polar(1.0, -2.0 * PI_VAL * kfrac[ik][0] * e.R[0]);
            for (int mu_l = 0; mu_l < n_aux_atom; ++mu_l)
            {
                Complex acc{0.0, 0.0};
                for (int i = 0; i < n_ao_atom; ++i)
                {
                    for (int j = 0; j < n_ao_atom; ++j)
                    {
                        const double cval = e.data_ij_mu[(i * n_ao_atom + j) * n_aux_atom + mu_l];
                        const Complex c_n_Ii = wfc_row[ik][n * n_ao + 2 * e.I + i];
                        const Complex c_m_Jj = wfc_row[ikp][m * n_ao + 2 * e.J + j];
                        const Complex c_n_Jj = wfc_row[ik][n * n_ao + 2 * e.J + j];
                        const Complex c_m_Ii = wfc_row[ikp][m * n_ao + 2 * e.I + i];
                        acc += cval * (std::conj(c_n_Ii) * c_m_Jj * ph_kp +
                                       std::conj(c_n_Jj) * c_m_Ii * ph_k_conj);
                    }
                }
                D[2 * e.I + mu_l] += acc;
            }
        }
        return D;
    }

    static Matz positive_power(const std::vector<Complex> &M_row, const double power, const double floor_ha)
    {
        Matz H(n_aux, n_aux, MAJOR::COL);
        for (int r = 0; r < n_aux; ++r)
            for (int c = 0; c < n_aux; ++c) H(r, c) = M_row[r * n_aux + c];
        std::vector<double> w;
        Matz U;
        eigsh(H, w, U);
        Matz out(n_aux, n_aux, MAJOR::COL);
        out.zero_out();
        for (int m = 0; m < n_aux; ++m)
        {
            if (w[m] <= floor_ha) continue;
            const double val = std::pow(w[m], power);
            for (int r = 0; r < n_aux; ++r)
                for (int c = 0; c < n_aux; ++c)
                    out(r, c) += U(r, m) * val * std::conj(U(c, m));
        }
        return out;
    }

    OracleResult solve_oracle(const bool use_fullcoul_wc,
                              const bool gamma_use_cut_coulomb,
                              const std::vector<double> &energy_grid_ev,
                              const double sigma_ev,
                              const double dos_floor_ev) const
    {
        OracleResult out;
        out.wc_q.resize(nk, std::vector<Complex>(n_aux * n_aux, Complex{0.0, 0.0}));
        std::vector<Matz> w_total(nk);

        for (int iq = 0; iq < nk; ++iq)
        {
            // Exact analytical Lindhard polarizability chi0(q, i*nu_0 = 0).
            Matz chi0(n_aux, n_aux, MAJOR::COL);
            chi0.zero_out();
            for (int ik = 0; ik < nk; ++ik)
            {
                const int ikp = (ik + iq) % nk;
                for (int n = 0; n < n_states; ++n)
                {
                    const double en = evals[ik][n];
                    const double fn = 1.0 / (1.0 + std::exp(beta * (en - mu)));
                    for (int m = 0; m < n_states; ++m)
                    {
                        const double em = evals[ikp][m];
                        const double fm = 1.0 / (1.0 + std::exp(beta * (em - mu)));
                        const double de = en - em;
                        const double factor = std::abs(de) < 1e-12
                                                  ? -beta * fn * (1.0 - fn)
                                                  : (fn - fm) / de;
                        const double weight = 2.0 * factor / static_cast<double>(nk);
                        const auto D = vertex(ik, n, ikp, m);
                        for (int a = 0; a < n_aux; ++a)
                            for (int b = 0; b < n_aux; ++b)
                                chi0(a, b) += weight * D[a] * std::conj(D[b]);
                    }
                }
            }

            const bool cut_here = (!use_fullcoul_wc) || (gamma_use_cut_coulomb && iq == 0);
            const auto &v_eps_q = (gamma_use_cut_coulomb && iq == 0) ? v_cut[0] : v_full[iq];
            const auto &v_wc_q = cut_here ? v_cut[iq] : v_full[iq];
            const Matz s_eps = positive_power(v_eps_q, 0.5, bare_floor);
            const Matz s_wc = positive_power(v_wc_q, 0.5, bare_floor);
            const Matz v_wc_pos = positive_power(v_wc_q, 1.0, bare_floor);

            Matz eps = s_eps * chi0 * s_eps;
            for (int r = 0; r < n_aux; ++r)
                for (int c = 0; c < n_aux; ++c)
                    eps(r, c) = (r == c ? Complex{1.0, 0.0} : Complex{0.0, 0.0}) - eps(r, c);

            int piv[n_aux], info = 0;
            Complex work[n_aux * n_aux];
            Matz eps_inv = eps.copy();
            LapackConnector::getrf_f(n_aux, n_aux, eps_inv.ptr(), n_aux, piv, info);
            require(info == 0, "oracle getrf failed");
            LapackConnector::getri_f(n_aux, eps_inv.ptr(), n_aux, piv, work, n_aux * n_aux, info);
            require(info == 0, "oracle getri failed");
            for (int r = 0; r < n_aux; ++r) eps_inv(r, r) -= Complex{1.0, 0.0};

            Matz wc = s_wc * eps_inv * s_wc;
            w_total[iq] = v_wc_pos.copy();
            for (int r = 0; r < n_aux; ++r)
                for (int c = 0; c < n_aux; ++c)
                {
                    out.wc_q[iq][r * n_aux + c] = wc(r, c);
                    w_total[iq](r, c) += wc(r, c);
                }
        }

        const int nE = static_cast<int>(energy_grid_ev.size());
        const double sigma_ha = sigma_ev / HA2EV;
        const double dos_floor_ha = dos_floor_ev * HA2EV;
        const double inv_sqrtpi_s = 1.0 / (std::sqrt(PI_VAL) * sigma_ha);
        auto gauss = [&](double e_ha, double target_ha) {
            const double x = (target_ha - e_ha) / sigma_ha;
            return inv_sqrtpi_s * std::exp(-x * x);
        };

        std::vector<double> dos_ha(nE, 0.0);
        for (int ik = 0; ik < nk; ++ik)
            for (int n = 0; n < n_states; ++n)
                for (int ie = 0; ie < nE; ++ie)
                    dos_ha[ie] += gauss(evals[ik][n] - mu, energy_grid_ev[ie] / HA2EV) / nk;

        double ef_dos_ha = 0.0;
        for (int ik = 0; ik < nk; ++ik)
            for (int n = 0; n < n_states; ++n)
                ef_dos_ha += gauss(evals[ik][n] - mu, 0.0) / nk;

        std::vector<double> num(nE * nE, 0.0);
        double ef_num = 0.0, ef_gamma_num = 0.0;
        for (int iq = 0; iq < nk; ++iq)
        {
            for (int ik = 0; ik < nk; ++ik)
            {
                const int ikp = (ik + iq) % nk;
                for (int n = 0; n < n_states; ++n)
                {
                    const double gn0 = gauss(evals[ik][n] - mu, 0.0);
                    for (int m = 0; m < n_states; ++m)
                    {
                        const auto D = vertex(ik, n, ikp, m);
                        Complex val{0.0, 0.0};
                        for (int a = 0; a < n_aux; ++a)
                            for (int b = 0; b < n_aux; ++b)
                                val += std::conj(D[a]) * w_total[iq](a, b) * D[b];
                        const double wpair = val.real();
                        const double gm0 = gauss(evals[ikp][m] - mu, 0.0);
                        ef_num += gn0 * gm0 * wpair;
                        if (iq == 0) ef_gamma_num += gn0 * gm0 * wpair;
                        for (int ie = 0; ie < nE; ++ie)
                        {
                            const double g1 = gauss(evals[ik][n] - mu, energy_grid_ev[ie] / HA2EV);
                            for (int je = 0; je < nE; ++je)
                            {
                                const double g2 =
                                    gauss(evals[ikp][m] - mu, energy_grid_ev[je] / HA2EV);
                                num[ie * nE + je] += g1 * g2 * wpair;
                            }
                        }
                    }
                }
            }
        }

        const double nk2 = static_cast<double>(nk) * nk;
        out.dos_ev.resize(nE);
        out.weep_ev.resize(nE * nE);
        for (int ie = 0; ie < nE; ++ie)
        {
            out.dos_ev[ie] = dos_ha[ie] / HA2EV;
            const double di = std::max(dos_ha[ie], dos_floor_ha);
            for (int je = 0; je < nE; ++je)
            {
                const double dj = std::max(dos_ha[je], dos_floor_ha);
                out.weep_ev[ie * nE + je] = (num[ie * nE + je] / nk2) / (di * dj) * HA2EV;
            }
        }
        const double def = std::max(ef_dos_ha, dos_floor_ha);
        out.fermi_dos_ev = ef_dos_ha / HA2EV;
        out.fermi_weep_ev = (ef_num / nk2) / (def * def) * HA2EV;
        out.gamma_fermi_weep_ev = (ef_gamma_num / nk2) / (def * def) * HA2EV;
        return out;
    }
};

// Parse a real or complex MatrixMarket coordinate file written by LibRPA.
std::vector<Complex> read_mtx_dense(const std::filesystem::path &path, int &rows, int &cols)
{
    std::ifstream ifs(path);
    require(ifs.is_open(), "failed to open MatrixMarket file: " + path.string());
    std::string header;
    std::getline(ifs, header);
    const bool is_complex = header.find("complex") != std::string::npos;
    std::string line;
    while (std::getline(ifs, line))
    {
        if (line.empty() || line[0] == '%') continue;
        std::istringstream iss(line);
        std::size_t nnz = 0;
        iss >> rows >> cols >> nnz;
        std::vector<Complex> mat(static_cast<std::size_t>(rows) * cols, Complex{0.0, 0.0});
        for (std::size_t k = 0; k < nnz; ++k)
        {
            int r = 0, c = 0;
            double re = 0.0, im = 0.0;
            ifs >> r >> c >> re;
            if (is_complex) ifs >> im;
            mat[static_cast<std::size_t>(r - 1) * cols + (c - 1)] = Complex{re, im};
        }
        return mat;
    }
    throw std::runtime_error("unexpected EOF reading MatrixMarket file: " + path.string());
}

// Parse an uncompressed STORE ZIP/NPZ archive written by NpzWriter into entry name -> raw bytes.
std::map<std::string, std::vector<std::uint8_t>> read_store_zip(const std::filesystem::path &path)
{
    std::ifstream ifs(path, std::ios::binary);
    require(ifs.is_open(), "failed to open NPZ file: " + path.string());
    std::vector<std::uint8_t> buf((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());
    auto u16 = [&](std::size_t pos) -> std::uint16_t {
        return static_cast<std::uint16_t>(buf[pos] | (buf[pos + 1] << 8));
    };
    auto u32 = [&](std::size_t pos) -> std::uint32_t {
        return static_cast<std::uint32_t>(buf[pos]) |
               (static_cast<std::uint32_t>(buf[pos + 1]) << 8) |
               (static_cast<std::uint32_t>(buf[pos + 2]) << 16) |
               (static_cast<std::uint32_t>(buf[pos + 3]) << 24);
    };
    auto u64 = [&](std::size_t pos) -> std::uint64_t {
        return static_cast<std::uint64_t>(u32(pos)) |
               (static_cast<std::uint64_t>(u32(pos + 4)) << 32);
    };
    std::map<std::string, std::vector<std::uint8_t>> entries;
    std::size_t pos = 0;
    while (pos + 30 <= buf.size() && u32(pos) == 0x04034b50u)
    {
        const std::uint16_t method = u16(pos + 8);
        require(method == 0, "expected uncompressed STORE entry in NpzWriter archive");
        std::uint64_t comp_size = u32(pos + 18);
        const std::uint16_t name_len = u16(pos + 26);
        const std::uint16_t extra_len = u16(pos + 28);
        const std::string name(reinterpret_cast<const char *>(buf.data() + pos + 30), name_len);
        const std::size_t extra_pos = pos + 30 + name_len;
        if (comp_size == 0xffffffffu && extra_len >= 20)
        {
            std::size_t ep = extra_pos;
            while (ep + 4 <= extra_pos + extra_len)
            {
                const std::uint16_t eid = u16(ep);
                const std::uint16_t esz = u16(ep + 2);
                if (eid == 0x0001u && esz >= 16)
                {
                    comp_size = u64(ep + 12);
                    break;
                }
                ep += 4 + esz;
            }
        }
        const std::size_t data_pos = extra_pos + extra_len;
        require(data_pos + comp_size <= buf.size(), "truncated ZIP entry payload");
        entries.emplace(name, std::vector<std::uint8_t>(buf.begin() + data_pos,
                                                        buf.begin() + data_pos + comp_size));
        pos = data_pos + static_cast<std::size_t>(comp_size);
    }
    return entries;
}

std::vector<Complex> parse_npy_c16(const std::vector<std::uint8_t> &raw, const std::size_t expected_count)
{
    require(raw.size() >= 10 && raw[0] == 0x93 && raw[1] == 'N' && raw[2] == 'U' &&
                raw[3] == 'M' && raw[4] == 'P' && raw[5] == 'Y',
            "invalid NPY magic");
    const std::uint8_t major = raw[6];
    std::size_t hdr_len = 0, data_off = 0;
    if (major == 1)
    {
        hdr_len = raw[8] | (static_cast<std::size_t>(raw[9]) << 8);
        data_off = 10 + hdr_len;
    }
    else
    {
        hdr_len = raw[8] | (static_cast<std::size_t>(raw[9]) << 8) |
                  (static_cast<std::size_t>(raw[10]) << 16) |
                  (static_cast<std::size_t>(raw[11]) << 24);
        data_off = 12 + hdr_len;
    }
    require(raw.size() == data_off + expected_count * sizeof(Complex),
            "unexpected NPY payload byte size");
    std::vector<Complex> out(expected_count);
    std::memcpy(out.data(), raw.data() + data_off, expected_count * sizeof(Complex));
    return out;
}

void verify_rspace_mtx_matches_wc_q(const std::filesystem::path &dir,
                                    const ComplexMetallicModel &model,
                                    const std::vector<std::vector<Complex>> &expected_wc_q,
                                    const double tol)
{
    const std::array<int, 3> R_x = {-1, 0, 1};  // BvK period = (3, 1, 1) -> Rlist = {-1, 0, 1}
    std::vector<std::vector<Complex>> wc_r(3, std::vector<Complex>(16, Complex{0.0, 0.0}));
    for (int ir = 0; ir < 3; ++ir)
    {
        for (int I = 0; I < 2; ++I)
        {
            for (int J = 0; J < 2; ++J)
            {
                std::ostringstream fn;
                fn << "Wc_Mu_" << I << "_Nu_" << J << "_iR_" << ir << "_ifreq_0.mtx";
                int nr = 0, nc = 0;
                const auto blk = read_mtx_dense(dir / fn.str(), nr, nc);
                require(nr == 2 && nc == 2, "unexpected Wc_Mu block dimensions");
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 2; ++c)
                        wc_r[ir][(2 * I + r) * 4 + (2 * J + c)] = blk[r * 2 + c];
            }
        }
    }

    double max_err = 0.0;
    std::array<double, 3> per_q_err{0.0, 0.0, 0.0};
    for (int iq = 0; iq < 3; ++iq)
    {
        for (int idx = 0; idx < 16; ++idx)
        {
            Complex val{0.0, 0.0};
            for (int ir = 0; ir < 3; ++ir)
            {
                const Complex ph = std::polar(1.0, 2.0 * PI_VAL * model.kfrac[iq][0] * R_x[ir]);
                val += wc_r[ir][idx] * ph;
            }
            const double err = std::abs(val - expected_wc_q[iq][idx]);
            per_q_err[iq] = std::max(per_q_err[iq], err);
            max_err = std::max(max_err, err);
        }
    }
    require(max_err < tol, "R-space MatrixMarket round-trip FT mismatch: max_err=" +
                               std::to_string(max_err) + " (q0=" + std::to_string(per_q_err[0]) +
                               ", q1=" + std::to_string(per_q_err[1]) +
                               ", q2=" + std::to_string(per_q_err[2]) + ")");
}

void verify_npz_matches_wc_q(const std::filesystem::path &npz_path,
                             const std::vector<std::vector<Complex>> &expected_wc_q,
                             const int expected_nq,
                             const double tol)
{
    const auto entries = read_store_zip(npz_path);
    require(entries.count("metadata.json.npy") == 1, "NPZ missing metadata.json.npy");
    require(entries.count("q_frac.npy") == 1, "NPZ missing q_frac.npy");
    require(entries.count("q_star_weights.npy") == 1, "NPZ missing q_star_weights.npy");
    double max_err = 0.0;
    for (int iq = 0; iq < expected_nq; ++iq)
    {
        const std::string key = "wc_q_" + std::to_string(iq) + ".npy";
        require(entries.count(key) == 1, "NPZ missing " + key);
        const auto mat = parse_npy_c16(entries.at(key), 16);
        for (int idx = 0; idx < 16; ++idx)
            max_err = std::max(max_err, std::abs(mat[idx] - expected_wc_q[iq][idx]));
    }
    require(max_err < tol, "NPZ Wc(q, 0) mismatch: max_err=" + std::to_string(max_err));
}

void run_tests()
{
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    const ComplexMetallicModel model;
    const auto base_dir = std::filesystem::temp_directory_path() /
                          ("librpa_test_wc_export_pairing_np" + std::to_string(nprocs));
    if (rank == 0)
    {
        std::filesystem::remove_all(base_dir);
        std::filesystem::create_directories(base_dir);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    const double emin_ev = -2.0, emax_ev = 2.0, estep_ev = 0.5;
    const double sigma_ev = 0.80, dos_floor_ev = 1e-7;
    std::vector<double> egrid_ev;
    for (int i = 0; i <= 8; ++i) egrid_ev.push_back(emin_ev + i * estep_ev);

    // -------------------------------------------------------------------------
    // Test 1: Exact analytical oracle check (16-pt Gauss-Legendre tau grid,
    // nfreq = 1 static nu_0 = 0, hybrid cut-Gamma Coulomb with negative mode
    // projected out, MPI-distributed Cs with overlap deduplication).
    // Verifies BOTH Layer 1 (R-space MTX + Q-space NPZ) and Layer 2 (pairing_w).
    // -------------------------------------------------------------------------
    const auto oracle_hybrid = model.solve_oracle(true, true, egrid_ev, sigma_ev, dos_floor_ev);
    const auto oracle_full = model.solve_oracle(true, false, egrid_ev, sigma_ev, dos_floor_ev);
    require(std::abs(oracle_hybrid.fermi_weep_ev - oracle_full.fermi_weep_ev) > 0.05,
            "hybrid cut-Gamma control must differ visibly from full-Gamma Coulomb");

    const auto dir1 = base_dir / "case1_hybrid_gl";
    if (rank == 0) std::filesystem::create_directories(dir1);
    MPI_Barrier(MPI_COMM_WORLD);

    {
        librpa::Handler h(MPI_COMM_WORLD);
        model.populate(h, /*use_gl_tau_grid=*/true, /*distribute_cs=*/true);

        librpa::Options opts;
        opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
        opts.nfreq = 1;
        opts.ntau = 16;
        opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
        opts.use_symmetry_rpa = LIBRPA_SWITCH_OFF;
        opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
        opts.use_shrink_abfs = LIBRPA_SWITCH_OFF;
        opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
        opts.replace_w_head = LIBRPA_SWITCH_OFF;
        opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
        opts.use_fullcoul_wc = LIBRPA_SWITCH_ON;
        opts.sqrt_coulomb_threshold = ComplexMetallicModel::bare_floor;
        opts.libri_chi0_threshold_C = 0.0;
        opts.libri_chi0_threshold_G = 0.0;
        opts.output_wc_rf_atom_pair = LIBRPA_SWITCH_ON;
        opts.set_output_dir(dir1.string().c_str());

        LibrpaWcExportControls wc_ctrl{};
        librpa_init_wc_export_controls(&wc_ctrl);
        wc_ctrl.export_rspace_mtx = 1;
        wc_ctrl.export_qspace_npz = 1;
        wc_ctrl.export_qspace_ibz_only = 0;
        wc_ctrl.gamma_use_cut_coulomb = 1;
        h.compute_wc_rf(opts, &wc_ctrl);
        MPI_Barrier(MPI_COMM_WORLD);

        if (rank == 0)
        {
            verify_rspace_mtx_matches_wc_q(dir1, model, oracle_hybrid.wc_q, 1e-10);
            verify_npz_matches_wc_q(dir1 / "wc_q_ifreq_0.npz", oracle_hybrid.wc_q, 3, 1e-10);
        }

        // Layer 2: full BZ vs reduced q-star must both match the exact oracle!
        LibrpaPairingControls p_ctrl{};
        librpa_init_pairing_controls(&p_ctrl);
        p_ctrl.energy_min_ev = emin_ev;
        p_ctrl.energy_max_ev = emax_ev;
        p_ctrl.energy_step_ev = estep_ev;
        p_ctrl.energy_broadening_ev = sigma_ev;
        p_ctrl.dos_floor_per_ev = dos_floor_ev;
        p_ctrl.bare_mode_floor_ha = ComplexMetallicModel::bare_floor;
        p_ctrl.use_q_symmetry = 0;
        p_ctrl.gamma_use_cut_coulomb = 1;
        p_ctrl.check_reciprocity = 1;

        const auto res_full_q = h.compute_pairing_w(opts, &p_ctrl);
        require(res_full_q.summary.n_q_evaluated == 3 && res_full_q.summary.n_q_full == 3,
                "expected 3 full q-points when use_q_symmetry=0");
        require(res_full_q.summary.max_reciprocity_error_ev < 1e-11,
                "reciprocity violation in full-q pairing_w");
        require(std::abs(res_full_q.summary.fermi_dos_per_ev - oracle_hybrid.fermi_dos_ev) < 1e-11,
                "Fermi DOS mismatch vs oracle");
        require(std::abs(res_full_q.summary.fermi_weep_ev - oracle_hybrid.fermi_weep_ev) < 1e-10,
                "Fermi W(EF, EF) mismatch vs oracle: got " +
                    std::to_string(res_full_q.summary.fermi_weep_ev) + " expected " +
                    std::to_string(oracle_hybrid.fermi_weep_ev));
        require(std::abs(res_full_q.summary.gamma_fermi_weep_ev -
                         oracle_hybrid.gamma_fermi_weep_ev) < 1e-10,
                "Gamma Fermi W(EF, EF) mismatch vs oracle");

        double max_dos_err = 0.0, max_w_err = 0.0;
        for (std::size_t i = 0; i < egrid_ev.size(); ++i)
        {
            max_dos_err = std::max(max_dos_err, std::abs(res_full_q.dos_per_ev[i] - oracle_hybrid.dos_ev[i]));
            for (std::size_t j = 0; j < egrid_ev.size(); ++j)
            {
                const std::size_t idx = i * egrid_ev.size() + j;
                max_w_err = std::max(max_w_err, std::abs(res_full_q.weep_ev[idx] - oracle_hybrid.weep_ev[idx]));
            }
        }
        require(max_dos_err < 1e-11, "DOS(E) mismatch vs oracle: " + std::to_string(max_dos_err));
        require(max_w_err < 1e-10, "W(E, E') mismatch vs oracle: " + std::to_string(max_w_err));

        // Now enable crystal q-symmetry (use_symmetry_rpa = ON -> 2 IBZ q-points!)
        // and verify pairing_w with use_q_symmetry = 1 AND IBZ-only NPZ export match!
        const auto dir1_ibz = base_dir / "case1_ibz";
        if (rank == 0) std::filesystem::create_directories(dir1_ibz);
        MPI_Barrier(MPI_COMM_WORLD);
        opts.use_symmetry_rpa = LIBRPA_SWITCH_ON;
        opts.set_output_dir(dir1_ibz.string().c_str());
        p_ctrl.use_q_symmetry = 1;
        p_ctrl.export_wc_rf = 1;
        p_ctrl.export_qspace_npz = 1;

        const auto res_ibz_q = h.compute_pairing_w(opts, &p_ctrl);
        require(res_ibz_q.summary.n_q_evaluated == 2 && res_ibz_q.summary.n_q_full == 3,
                "expected 2 IBZ q-points under inversion symmetry, got " +
                    std::to_string(res_ibz_q.summary.n_q_evaluated));
        require(std::abs(res_ibz_q.summary.fermi_weep_ev - res_full_q.summary.fermi_weep_ev) < 1e-11,
                "IBZ q-star pairing W(EF, EF) differs from full-q");
        for (std::size_t idx = 0; idx < res_ibz_q.weep_ev.size(); ++idx)
        {
            require(std::abs(res_ibz_q.weep_ev[idx] - res_full_q.weep_ev[idx]) < 1e-11,
                    "IBZ q-star W(E, E') differs from full-q");
        }
        if (rank == 0)
            verify_npz_matches_wc_q(dir1_ibz / "wc_q_ifreq_0.npz", oracle_hybrid.wc_q, 2, 1e-10);

        // Also test full-Gamma Coulomb (gamma_use_cut_coulomb = 0) matches oracle_full!
        p_ctrl.gamma_use_cut_coulomb = 0;
        p_ctrl.export_wc_rf = 0;
        const auto res_full_coul = h.compute_pairing_w(opts, &p_ctrl);
        require(std::abs(res_full_coul.summary.fermi_weep_ev - oracle_full.fermi_weep_ev) < 1e-10,
                "full-Gamma Coulomb pairing W(EF, EF) mismatch vs oracle");

        // Verify analytical finite-T FD Lindhard via chi0_method = conventional (no tau quadrature!)
        // matches the exact analytical oracle to < 1e-12 eV for BOTH LibRI and RTAU (with
        // replicated Coulomb across all MPI ranks, guarding against nprocs*V summation bugs!).
        for (const LibrpaParallelRouting test_routing : {LIBRPA_ROUTING_LIBRI, LIBRPA_ROUTING_RTAU})
        {
            librpa::Handler h_conv(MPI_COMM_WORLD);
            model.populate(h_conv, /*use_gl_tau_grid=*/false,
                           /*distribute_cs=*/(test_routing == LIBRPA_ROUTING_LIBRI));
            if (test_routing == LIBRPA_ROUTING_RTAU)
            {
                // Populate Cs (data_IJR) AND replicated V_full/V_cut on EVERY rank just like
                // the driver's read_Vq_full path for parallel_routing = rtau!
                librpa::Handler h_rtau(MPI_COMM_WORLD);
                h_rtau.set_latvec_and_G(model.lattice, model.reciprocal);
                h_rtau.set_atoms({0, 0}, {0.8, 0.0, 0.0, 3.2, 0.0, 0.0});
                h_rtau.set_ao_basis_wfc({2, 2}, {{0, 0}, {0, 0}});
                h_rtau.set_ao_basis_aux({2, 2}, {{0, 0}, {0, 0}});
                h_rtau.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL,
                                            LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M);
                h_rtau.set_kgrids_kvec(ComplexMetallicModel::nk, 1, 1, model.kcart_flat);
                std::vector<double> ef, of;
                for (int ik = 0; ik < ComplexMetallicModel::nk; ++ik)
                    for (int n = 0; n < ComplexMetallicModel::n_states; ++n)
                    {
                        const double e = model.evals[ik][n];
                        ef.push_back(e);
                        of.push_back(2.0 / (1.0 + std::exp(ComplexMetallicModel::beta *
                                                           (e - ComplexMetallicModel::mu))));
                    }
                h_rtau.set_scf_dimension(1, ComplexMetallicModel::nk,
                                         ComplexMetallicModel::n_states, ComplexMetallicModel::n_ao);
                h_rtau.set_wg_ekb_efermi(1, ComplexMetallicModel::nk,
                                         ComplexMetallicModel::n_states, of.data(), ef.data(),
                                         ComplexMetallicModel::mu);
                h_rtau.set_fermi_dirac_reference(1.0 / ComplexMetallicModel::beta,
                                                 ComplexMetallicModel::mu, 2.0, 1e-12);
                for (int ik = 0; ik < ComplexMetallicModel::nk; ++ik)
                    h_rtau.set_wfc_packed(0, ik, ComplexMetallicModel::n_states,
                                          ComplexMetallicModel::n_ao, model.wfc_row[ik].data());
                for (const auto &e : model.cs_entries)
                    h_rtau.set_lri_coeff(LIBRPA_ROUTING_RTAU, e.I, e.J,
                                         ComplexMetallicModel::n_ao_atom,
                                         ComplexMetallicModel::n_ao_atom,
                                         ComplexMetallicModel::n_aux_atom,
                                         e.R.data(), e.data_ij_mu.data());
                for (int iq = 0; iq < ComplexMetallicModel::nk; ++iq)
                    for (int I = 0; I < ComplexMetallicModel::n_atoms; ++I)
                        for (int J = I; J < ComplexMetallicModel::n_atoms; ++J)
                        {
                            std::vector<Complex> bf(4), bc(4);
                            for (int r = 0; r < 2; ++r)
                                for (int c = 0; c < 2; ++c)
                                {
                                    bf[r * 2 + c] = model.v_full[iq][(2 * I + r) * 4 + (2 * J + c)];
                                    bc[r * 2 + c] = model.v_cut[iq][(2 * I + r) * 4 + (2 * J + c)];
                                }
                            h_rtau.set_aux_bare_coulomb_k_atom_pair_packed(iq, I, J, 2, 2, bf.data(), 0.0);
                            h_rtau.set_aux_cut_coulomb_k_atom_pair_packed(iq, I, J, 2, 2, bc.data(), 0.0);
                        }
                librpa::Options copts = opts;
                copts.parallel_routing = LIBRPA_ROUTING_RTAU;
                copts.use_symmetry_rpa = LIBRPA_SWITCH_OFF;
                copts.chi0_method = LIBRPA_METHOD_CONVENTIONAL;
                copts.nfreq = 1;
                copts.ntau = 2;
                LibrpaPairingControls pc_conv = p_ctrl;
                pc_conv.use_q_symmetry = 0;
                pc_conv.gamma_use_cut_coulomb = 1;
                const auto res_rtau = h_rtau.compute_pairing_w(copts, &pc_conv);
                require(std::abs(res_rtau.summary.fermi_weep_ev - oracle_hybrid.fermi_weep_ev) < 1e-12,
                        "RTAU conventional FD Lindhard Fermi W(EF, EF) mismatch vs oracle: got " +
                            std::to_string(res_rtau.summary.fermi_weep_ev) + " expected " +
                            std::to_string(oracle_hybrid.fermi_weep_ev));
                continue;
            }
            librpa::Options copts = opts;
            copts.use_symmetry_rpa = LIBRPA_SWITCH_OFF;
            copts.chi0_method = LIBRPA_METHOD_CONVENTIONAL;
            copts.nfreq = 1;
            copts.ntau = 2;  // unused by conventional, only satisfies midpoint Nyquist >= 1
            LibrpaPairingControls pc_conv = p_ctrl;
            pc_conv.use_q_symmetry = 0;
            pc_conv.gamma_use_cut_coulomb = 1;
            const auto res_conv = h_conv.compute_pairing_w(copts, &pc_conv);
            require(std::abs(res_conv.summary.fermi_weep_ev - oracle_hybrid.fermi_weep_ev) < 1e-12,
                    "conventional FD Lindhard Fermi W(EF, EF) mismatch vs oracle: got " +
                        std::to_string(res_conv.summary.fermi_weep_ev) + " expected " +
                        std::to_string(oracle_hybrid.fermi_weep_ev));
            for (std::size_t idx = 0; idx < res_conv.weep_ev.size(); ++idx)
                require(std::abs(res_conv.weep_ev[idx] - oracle_hybrid.weep_ev[idx]) < 1e-11,
                        "conventional FD Lindhard W(E, E') mismatch vs oracle");
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Built-in default fd_matsubara (nfreq = 1, ntau = 64, NO external
    // thermal grid file!) and thermal output_wc_rf = ON inside build_g0w0_sigma
    // (confirming identical Wc_Mu_*_ifreq_0.mtx and unchanged thermal G0W0 sigc).
    // -------------------------------------------------------------------------
    const auto dir2_standalone = base_dir / "case2_standalone_default";
    const auto dir2_g0w0_on = base_dir / "case2_g0w0_wc_on";
    if (rank == 0)
    {
        std::filesystem::create_directories(dir2_standalone);
        std::filesystem::create_directories(dir2_g0w0_on);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    {
        librpa::Handler h_wc(MPI_COMM_WORLD);
        model.populate(h_wc, /*use_gl_tau_grid=*/false, /*distribute_cs=*/false);

        librpa::Options opts;
        opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
        opts.nfreq = 1;
        opts.ntau = 64;
        opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
        opts.use_symmetry_rpa = LIBRPA_SWITCH_OFF;
        opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
        opts.use_shrink_abfs = LIBRPA_SWITCH_OFF;
        opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
        opts.replace_w_head = LIBRPA_SWITCH_OFF;
        opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
        opts.use_fullcoul_wc = LIBRPA_SWITCH_OFF;
        opts.sqrt_coulomb_threshold = ComplexMetallicModel::bare_floor;
        opts.libri_chi0_threshold_C = 0.0;
        opts.libri_chi0_threshold_G = 0.0;
        opts.output_wc_rf_atom_pair = LIBRPA_SWITCH_ON;
        opts.set_output_dir(dir2_standalone.string().c_str());

        LibrpaWcExportControls wc_ctrl{};
        librpa_init_wc_export_controls(&wc_ctrl);
        wc_ctrl.export_rspace_mtx = 1;
        wc_ctrl.export_qspace_npz = 0;
        wc_ctrl.gamma_use_cut_coulomb = 0;
        h_wc.compute_wc_rf(opts, &wc_ctrl);
        MPI_Barrier(MPI_COMM_WORLD);

        // Compare default built-in midpoint (ntau=64) against analytical oracle (< 5e-4 Ha).
        const auto oracle_cut = model.solve_oracle(false, false, egrid_ev, sigma_ev, dos_floor_ev);
        if (rank == 0)
            verify_rspace_mtx_matches_wc_q(dir2_standalone, model, oracle_cut.wc_q, 5e-4);

        // Now verify thermal G0W0 with output_wc_rf = ON vs OFF on a matched nfreq=3, ntau=8 grid
        // (thermal G0W0 prepare_thermal_wc requires square BLACS block factors mb == nb, e.g. np=1, 4).
        const auto ds_check = api::get_dataset_instance(h_wc);
        if (ds_check->desc_abf.mb() == ds_check->desc_abf.nb())
        {
            auto run_thermal_g0w0 = [&](const bool export_wc, const std::filesystem::path &out_dir) {
                librpa::Handler hg(MPI_COMM_WORLD);
                model.populate(hg, /*use_gl_tau_grid=*/false, /*distribute_cs=*/false);

                const std::vector<double> times{1.25, 3.75, 6.25, 8.75};
                const std::vector<double> weights(4, 2.5);
                const std::vector<int> bosons{0, 1, -1, 2, -2};
                const std::vector<int> fermions{0, -1, 1, -2, 2, -3, 3, -4};
                const auto xform = ThermalGWTransform::from_quadrature(
                    ComplexMetallicModel::beta, times, weights, bosons, fermions);
                const auto b = xform.copy_bosonic_frequency_to_time();
                const auto f = xform.copy_fermionic_time_to_frequency();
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
                hg.set_external_thermal_gw_grid(ComplexMetallicModel::beta, 1.0, 2.0, 3.0, 1e-10,
                                                4, 5, 8, times.data(), bosons.data(), fermions.data(),
                                                br.data(), bi.data(), fr.data(), fi.data());
                librpa::Options gopts = opts;
                gopts.nfreq = 3;
                gopts.ntau = 8;
                gopts.use_symmetry_exx = LIBRPA_SWITCH_OFF;
                gopts.use_symmetry_gw = LIBRPA_SWITCH_OFF;
                gopts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                gopts.libri_g0w0_threshold_C = 0.0;
                gopts.libri_g0w0_threshold_G = 0.0;
                gopts.libri_g0w0_threshold_Wc = 0.0;
                gopts.libri_exx_threshold_C = 0.0;
                gopts.libri_exx_threshold_D = 0.0;
                gopts.libri_exx_threshold_V = 0.0;
                gopts.output_wc_rf = export_wc ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                gopts.ifreq_output_wc_start = 0;
                gopts.ifreq_output_wc_end = 1;
                gopts.set_output_dir(out_dir.string().c_str());

                hg.build_g0w0_sigma(gopts);
                const auto ds = api::get_dataset_instance(hg);
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, false);
                std::vector<Complex> sigc;
                if (rank == 0)
                {
                    for (int ik = 0; ik < ComplexMetallicModel::nk; ++ik)
                        for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                            sigc.insert(sigc.end(), diag.begin(), diag.end());
                }
                return sigc;
            };

            const auto sigc_off = run_thermal_g0w0(false, dir2_g0w0_on);
            const auto sigc_on = run_thermal_g0w0(true, dir2_g0w0_on);
            MPI_Barrier(MPI_COMM_WORLD);

            // Also run standalone wc_rf with the exact same nfreq=3, ntau=8 grid to verify exact match!
            const auto dir2_wc38 = base_dir / "case2_standalone_38";
            if (rank == 0) std::filesystem::create_directories(dir2_wc38);
            MPI_Barrier(MPI_COMM_WORLD);
            {
                librpa::Handler h38(MPI_COMM_WORLD);
                model.populate(h38, /*use_gl_tau_grid=*/false, /*distribute_cs=*/false);
                librpa::Options o38 = opts;
                o38.nfreq = 3;
                o38.ntau = 8;
                o38.set_output_dir(dir2_wc38.string().c_str());
                o38.ifreq_output_wc_start = 0;
                o38.ifreq_output_wc_end = 1;
                h38.compute_wc_rf(o38, &wc_ctrl);
            }
            MPI_Barrier(MPI_COMM_WORLD);

            if (rank == 0)
            {
                require(sigc_off.size() == sigc_on.size() && !sigc_off.empty(),
                        "thermal G0W0 sigc size changed when output_wc_rf=ON");
                for (std::size_t i = 0; i < sigc_off.size(); ++i)
                    require(std::abs(sigc_off[i] - sigc_on[i]) < 1e-13,
                            "output_wc_rf=ON perturbed thermal G0W0 self-energy");

                // Compare exported Wc_Mu_*_ifreq_0.mtx from thermal G0W0 vs standalone wc_rf!
                double max_diff = 0.0;
                for (int ir = 0; ir < 3; ++ir)
                    for (int I = 0; I < 2; ++I)
                        for (int J = 0; J < 2; ++J)
                        {
                            std::ostringstream fn;
                            fn << "Wc_Mu_" << I << "_Nu_" << J << "_iR_" << ir << "_ifreq_0.mtx";
                            int r1 = 0, c1 = 0, r2 = 0, c2 = 0;
                            const auto a = read_mtx_dense(dir2_g0w0_on / fn.str(), r1, c1);
                            const auto b = read_mtx_dense(dir2_wc38 / fn.str(), r2, c2);
                            require(r1 == r2 && c1 == c2, "block size mismatch between G0W0 and wc_rf");
                            for (std::size_t k = 0; k < a.size(); ++k)
                                max_diff = std::max(max_diff, std::abs(a[k] - b[k]));
                        }
                require(max_diff < 1e-12,
                        "thermal G0W0 output_wc_rf mismatch vs standalone wc_rf: " +
                            std::to_string(max_diff));
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
    {
        std::filesystem::remove_all(base_dir);
        std::cout << "test_wc_export_and_pairing (np=" << nprocs << "): ALL PASSED\n";
    }
}

}  // namespace

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    try
    {
        run_tests();
    }
    catch (const std::exception &e)
    {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        std::cerr << "[rank " << rank << "] test_wc_export_and_pairing FAILED: " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}
