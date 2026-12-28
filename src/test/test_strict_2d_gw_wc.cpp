#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <valarray>
#include <vector>

#include "../core/epsilon.h"
#include "../io/global_io.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/constants.h"
#include "mpi_test_config.h"

using namespace librpa_int;

namespace
{
Matz inverse(const Matz &input)
{
    auto matrix = input.copy();
    const int n = matrix.nr();
    std::vector<int> pivots(n);
    std::vector<std::complex<double>> work(n * n);
    int info = 0;
    LapackConnector::getrf_f(n, n, matrix.ptr(), n, pivots.data(), info);
    assert(info == 0);
    LapackConnector::getri_f(n, matrix.ptr(), n, pivots.data(), work.data(), n * n, info);
    assert(info == 0);
    return matrix;
}

Matz collect_matrix(const Matz &local, const ArrayDesc &desc)
{
    Matz result(desc.m(), desc.n(), MAJOR::COL);
    for (int i = 0; i != local.nr(); ++i)
        for (int j = 0; j != local.nc(); ++j)
            result(desc.indx_l2g_r(i), desc.indx_l2g_c(j)) = local(i, j);
    MPI_Allreduce(MPI_IN_PLACE, result.ptr(), result.size(), MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                  desc.comm());
    return result;
}

Matz collect_response(const Chi0 &response, double frequency, const Vector3_Order<double> &q,
                      int naux)
{
    Matz result(naux, naux, MAJOR::COL);
    int owners = 0;
    const auto &blocks = response.get_chi0_q();
    if (blocks.count(frequency) && blocks.at(frequency).count(q))
    {
        const auto &pairs = blocks.at(frequency).at(q);
        if (pairs.count(0) && pairs.at(0).count(0))
        {
            owners = 1;
            for (int i = 0; i != naux; ++i)
                for (int j = 0; j != naux; ++j) result(i, j) = pairs.at(0).at(0)(i, j);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &owners, 1, MPI_INT, MPI_SUM, response.comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, result.ptr(), result.size(), MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                  response.comm_h.comm);
    assert(owners == 1);
    return result;
}

double check_matrix(const Matz &actual, const Matz &expected)
{
    double error = 0.0;
    for (std::size_t i = 0; i != actual.size(); ++i)
    {
        assert(std::isfinite(actual.ptr()[i].real()));
        assert(std::isfinite(actual.ptr()[i].imag()));
        error = std::max(error, std::abs(actual.ptr()[i] - expected.ptr()[i]));
    }
    if (error > 1e-10)
    {
        std::cerr << "strict-2D production Wc error: " << error << '\n';
        for (int i = 0; i != actual.nr(); ++i)
            for (int j = 0; j != actual.nc(); ++j)
                std::cerr << i << ',' << j << " actual=" << actual(i, j)
                          << " expected=" << expected(i, j) << '\n';
    }
    assert(error < 1e-10);
    return error;
}

void test_complete_wc(const BlacsCtxtHandler &blacs_h, const Matz &rotation,
                       bool gpu = false, bool filtered = false, bool kpara = false)
{
    const int naux = rotation.nr();
    const int retained = filtered ? naux - 1 : naux;
    const int nbody = retained - 1;
    const double threshold = filtered ? 0.5 : 0.;
    PeriodicBoundaryData pbc;
    pbc.set_latvec({4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 12.0});
    pbc.set_kgrids_kvec(2, 1, 1, {0.0, 0.0, 0.0, PI / 4.0, 0.0, 0.0});
    pbc.set_kq_mapping({0, 1});
    AtomicBasis basis_wfc({2});
    AtomicBasis basis_abf({static_cast<std::size_t>(naux)});
    MeanField mf(1, 2, 2, 2);
    for (int k = 0; k != 2; ++k)
    {
        mf.get_eigenvals()[0](k, 0) = -0.5;
        mf.get_eigenvals()[0](k, 1) = 0.5;
        mf.get_weight()[0](k, 0) = 1.0;
        mf.get_weight()[0](k, 1) = 0.0;
        auto &wfc = mf.get_eigenvectors()[0][0][k];
        wfc.create(2, 2);
        wfc.zero_out();
        wfc(0, 0) = wfc(1, 1) = 1.0;
    }
    TFGrids grids(6);
    grids.generate_minimax(1.0, 8.0);
    const auto frequencies = grids.get_freq_nodes();
    velocity_matrix_t velocity;
    initialize_velocity_matrix(velocity, 1, 2, 2);
    for (int k = 0; k != 2; ++k)
        for (int alpha = 0; alpha != 2; ++alpha)
            velocity[0][k][alpha](0, 1) = velocity[0][k][alpha](1, 0) = 0.2 + 0.1 * alpha;

    // Distinct regular eigenvalues and a mixed head eigenvector expose basis errors.
    Matz root(naux, naux, MAJOR::COL);
    for (int i = 0; i != naux; ++i) root(i, i) = 4.0 * std::pow(0.5, i);
    const auto scaled_eigenvectors = rotation * root;
    const auto full_root = scaled_eigenvectors * rotation.get_transpose(true);
    const auto coulomb = full_root * full_root;
    auto retained_root = root.copy();
    if (filtered) retained_root(naux - 1, naux - 1) = 0.;
    const auto sqrt_coulomb = filtered ? rotation * retained_root * rotation.get_transpose(true) : full_root;
    atpair_k_cplx_mat_t coulomb_blocks;
    // LibRI collects unique owner blocks; replicated inputs would be summed.
    for (const auto &q : pbc.klist_coul)
    {
        if (blacs_h.myid != 0) continue;
        auto block = std::make_shared<ComplexMatrix>(naux, naux);
        for (int i = 0; i != naux; ++i)
            for (int j = 0; j != naux; ++j) (*block)(i, j) = coulomb(i, j);
        coulomb_blocks[0][0][q] = block;
    }
    Cs_LRI coefficients;
    coefficients.use_libri = true;
    RI::Tensor<double> tensor({static_cast<std::size_t>(naux), 2UL, 2UL});
    const double transition[4] = {0.2, -0.1, 0.3, 0.15};
    for (int mu = 0; mu != naux; ++mu)
        for (int lambda = 0; lambda != naux; ++lambda)
        {
            const double value = rotation(mu, lambda).real() * transition[lambda];
            tensor(mu, 0, 1) += value;
            tensor(mu, 1, 0) += value;
        }
    if (blacs_h.myid == 0) coefficients.data_libri[0][{0, {0, 0, 0}}] = tensor;
    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(kpara ? std::min(2, blacs_h.nprocs) : 1,
        kpara ? blacs_h.nprocs / std::min(2, blacs_h.nprocs) : blacs_h.nprocs, true),
                                    MPI_COMM_WORLD, 2);
    ArrayDesc desc_wfc(kctx.blacs_h);
    desc_wfc.init(2, 2, 1, 1, 0, 0);
    ArrayDesc desc(blacs_h);
    desc.init(naux, naux, 1, 1, 0, 0);
    SymmetryContext symmetry;
    Chi0 response(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, false, false);
    std::map<Vector3_Order<double>, ComplexMatrix> no_shrink;
    const std::vector<atpair_t> local_pairs =
        blacs_h.myid == 0 ? std::vector<atpair_t>{{0, 0}} : std::vector<atpair_t>{};
    response.build(LIBRPA_ROUTING_LIBRI, LIBRPA_METHOD_AUTO, coefficients, local_pairs, basis_abf,
                   no_shrink, blacs_h);

    diele_func headwing(mf, velocity, pbc.kfrac_list, basis_wfc, basis_abf, frequencies, 2, 2, 1,
                        naux, pbc, global::mpi_comm_global_h, blacs_h);
    headwing.configure_strict_2d_coulomb_head(true, TWO_PI);
    headwing.init(0.0, coulomb_blocks);
    headwing.cal_head();
    headwing.cal_wing(coefficients, 0.0, coulomb_blocks);
    diele_func reference = headwing;
    auto scaled_local = get_local_mat(scaled_eigenvectors, desc);
    reference.wing_mu_to_lambda(scaled_local, desc, retained);
    ArrayDesc desc_body(blacs_h);
    desc_body.init_square_blk(nbody, nbody, 0, 0);
    ArrayDesc desc_wing(blacs_h);
    desc_wing.init(nbody, 3, desc_body.mb(), 1, 0, 0);

    std::vector<double> qx(5000), qy(5000), weights(5000, TWO_PI / 5000), qmax(5000);
    for (int i = 0; i != 5000; ++i)
    {
        qx[i] = std::cos(TWO_PI * i / 5000);
        qy[i] = std::sin(TWO_PI * i / 5000);
        qmax[i] = TWO_PI * std::min(pbc.G.e11 / (4.0 * std::abs(qx[i])),
                                    pbc.G.e22 / (2.0 * std::abs(qy[i])));
    }
    const double gamma_area = TWO_PI * TWO_PI * pbc.G.e11 * pbc.G.e22 / 2.0;
    Matz regular_root(nbody, nbody, MAJOR::COL);
    for (int i = 0; i != nbody; ++i) regular_root(i, i) = root(i + 1, i + 1);
    std::map<double, std::map<Vector3_Order<double>, Matz>> expected;
    for (std::size_t f = 0; f != frequencies.size(); ++f)
    {
        auto wing = collect_matrix(reference.get_rpa_chi0v_wing(f), desc_wing);
        wing *= -1.0;
        assert(wing.absmax() > 1e-6);
        // The velocity inputs fix y/x = 1.5 and z = 0 independently of the
        // auxiliary basis. This detects a wrong Cartesian block distribution.
        for (int i = 0; i != nbody; ++i)
        {
            assert(std::abs(wing(i, 1) - 1.5 * wing(i, 0)) < 1e-12);
            assert(std::abs(wing(i, 2)) < 1e-12);
        }
        auto head = reference.get_rpa_chi0v_head(f);
        head *= -1.0;
        for (int i = 0; i != 3; ++i) head(i, i) += 1.0;
        for (const auto &q : pbc.klist_coul)
        {
            const auto chi = collect_response(response, frequencies[f], q, naux);
            auto epsilon = sqrt_coulomb * chi * sqrt_coulomb;
            epsilon *= -1.0;
            for (int i = 0; i != naux; ++i) epsilon(i, i) += 1.0;
            if (is_gamma_point(q))
            {
                const auto coulomb_epsilon = rotation.get_transpose(true) * epsilon * rotation;
                Matz body(nbody, nbody, MAJOR::COL);
                for (int i = 0; i != nbody; ++i)
                    for (int j = 0; j != nbody; ++j) body(i, j) = coulomb_epsilon(i + 1, j + 1);
                const auto body_inv = inverse(body);
                const auto bw = body_inv * wing;
                const auto wb = wing.get_transpose(true) * body_inv;
                const auto lind = head - wing.get_transpose(true) * bw;
                auto wc = strict_2d_average_wc_coulomb_basis(body_inv, bw, wb, lind, regular_root,
                                                             qx, qy, weights, qmax, gamma_area);
                wc = strict_2d_transform_pw_wc_to_auxiliary_basis(
                    wc, reference.get_strict_2d_pw_to_auxiliary_scale());
                if (filtered)
                {
                    Matz embedded(naux, naux, MAJOR::COL);
                    for (int i = 0; i < retained; ++i)
                        for (int j = 0; j < retained; ++j) embedded(i, j) = wc(i, j);
                    expected[frequencies[f]][q] = rotation * embedded * rotation.get_transpose(true);
                }
                else expected[frequencies[f]][q] = rotation * wc * rotation.get_transpose(true);
            }
            else
            {
                auto eps_inv = inverse(epsilon);
                for (int i = 0; i != naux; ++i) eps_inv(i, i) -= 1.0;
                expected[frequencies[f]][q] = sqrt_coulomb * eps_inv * sqrt_coulomb;
            }
        }
    }
    const auto head_values = headwing.get_head_vec();
    const std::vector<double> epsmac(head_values.begin(), head_values.end());
    auto wc_coulomb_blocks = coulomb_blocks;
    if (blacs_h.myid == 0)
        std::cout << "STRICT_2D_GW_CALLER backend=" << (gpu ? "gpu" : "cpu")
                  << " projections=cpu"
                  << " naux=" << naux << " nfreq=" << frequencies.size()
                  << " retained=" << retained << " cutoff=" << threshold
                  << " nq=" << pbc.klist_coul.size()
                  << " cpu_body=physical_radial_oracle" << std::endl;
    // The independent response/oracle above is unchanged. Select W's SCF
    // state explicitly here to test the k-group context boundary in isolation.
    const auto saved_response = response.get_chi0_q();
    Chi0 screened(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, kpara, false);
    auto response_data = response.take_chi0_q();
    screened.swap_chi0_q(response_data);
    WcCoulombSqrtCache coulomb_cache;
    const diele_func headwing_initial = headwing;
    const auto actual =
        compute_Wc_freq_q(screened, coulomb_blocks, wc_coulomb_blocks, threshold, true, 3, epsmac,
                                &headwing, blacs_h, desc, false, ".",
                                gpu, "scalapack", gpu ? "ddla" : "scalapack",
                                &coulomb_cache).complex_q;
    assert(actual.size() == frequencies.size());
    double maximum_error = 0.;
    for (const auto &frequency : expected)
    {
        assert(actual.at(frequency.first).size() == pbc.klist_coul.size());
        for (const auto &q : frequency.second)
            maximum_error = std::max(maximum_error,
                check_matrix(collect_matrix(actual.at(frequency.first).at(q.first), desc), q.second));
    }

    // Repeat with perturbed chi0 reusing the Coulomb sqrt cache across iterations,
    // and verify bit-level/machine-precision parity against an uncached evaluation.
    const auto misses_after_first = coulomb_cache.misses;
    assert(misses_after_first > 0);
    assert(coulomb_cache.hits == 0);
    const auto make_perturbed_chi0 = [&](double scale)
    {
        Chi0QMap data;
        for (const auto &[freq, qmap] : saved_response)
            for (const auto &[q, imap] : qmap)
                for (const auto &[I, jmap] : imap)
                    for (const auto &[J, mat] : jmap)
                    {
                        auto &dst = data[freq][q][I][J];
                        dst.create(mat.nr, mat.nc);
                        for (int idx = 0; idx != mat.nr * mat.nc; ++idx)
                            dst.c[idx] = scale * mat.c[idx];
                    }
        return data;
    };
    Chi0 screened_cached(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, kpara, false);
    auto data_cached = make_perturbed_chi0(0.85);
    screened_cached.swap_chi0_q(data_cached);
    diele_func headwing_cached = headwing_initial;
    const auto actual_cached =
        compute_Wc_freq_q(screened_cached, coulomb_blocks, wc_coulomb_blocks, threshold, true, 3, epsmac,
                          &headwing_cached, blacs_h, desc, false, ".",
                          gpu, "scalapack", gpu ? "ddla" : "scalapack",
                          &coulomb_cache).complex_q;
    assert(coulomb_cache.hits > 0);
    assert(coulomb_cache.misses == misses_after_first);

    Chi0 screened_uncached(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, kpara, false);
    auto data_uncached = make_perturbed_chi0(0.85);
    screened_uncached.swap_chi0_q(data_uncached);
    diele_func headwing_uncached = headwing_initial;
    const auto actual_uncached =
        compute_Wc_freq_q(screened_uncached, coulomb_blocks, wc_coulomb_blocks, threshold, true, 3, epsmac,
                          &headwing_uncached, blacs_h, desc, false, ".",
                          gpu, "scalapack", gpu ? "ddla" : "scalapack",
                          nullptr).complex_q;
    double cache_diff = 0.;
    for (const auto &[freq, qmap] : actual_uncached)
        for (const auto &[q, mat] : qmap)
            cache_diff = std::max(cache_diff,
                check_matrix(collect_matrix(actual_cached.at(freq).at(q), desc),
                             collect_matrix(mat, desc)));
    assert(cache_diff < 1e-12);

    const auto prev_gen = coulomb_cache.generation;
    coulomb_cache.invalidate();
    assert(coulomb_cache.entries.empty());
    assert(coulomb_cache.generation == prev_gen + 1);

    // Direct parity check for cal_strict_2d_wc: non-diagonal regular_coulomb_basis
    // fallback must agree to machine precision with the independent dense oracle.
    if (!filtered && !gpu && !kpara)
    {
        diele_func nondiag_hw = headwing_initial;
        auto scaled_loc = get_local_mat(scaled_eigenvectors, desc);
        nondiag_hw.wing_mu_to_lambda(scaled_loc, desc, retained, &blacs_h);
        Matz chi_g(naux, naux, MAJOR::COL);
        if (saved_response.count(frequencies[0]) &&
            saved_response.at(frequencies[0]).count(pbc.klist_coul[0]))
        {
            const auto &pairs = saved_response.at(frequencies[0]).at(pbc.klist_coul[0]);
            if (pairs.count(0) && pairs.at(0).count(0))
                for (int i = 0; i != naux; ++i)
                    for (int j = 0; j != naux; ++j) chi_g(i, j) = pairs.at(0).at(0)(i, j);
        }
        MPI_Allreduce(MPI_IN_PLACE, chi_g.ptr(), chi_g.size(), MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                      blacs_h.comm_h().comm);
        auto eps_g = sqrt_coulomb * chi_g * sqrt_coulomb;
        eps_g *= -1.0;
        for (int i = 0; i != naux; ++i) eps_g(i, i) += 1.0;
        const auto eps_coul = rotation.get_transpose(true) * eps_g * rotation;
        auto eps_coul_loc = get_local_mat(eps_coul, desc);
        // Non-diagonal Hermitian positive regular basis block (3x3 orthogonal rotation of root).
        Matz reg_rot(naux, naux, MAJOR::COL);
        reg_rot(0, 0) = 1.0;
        Matz nondiag_body_root(nbody, nbody, MAJOR::COL);
        const double q3[3][3] = {{0.36, -0.8, 0.48}, {0.48, 0.6, 0.64}, {-0.8, 0.0, 0.6}};
        Matz u3(nbody, nbody, MAJOR::COL);
        for (int i = 0; i != nbody; ++i)
            for (int j = 0; j != nbody; ++j) u3(i, j) = q3[i][j];
        nondiag_body_root = u3 * regular_root * u3.get_transpose(true);
        for (int i = 0; i != nbody; ++i)
            for (int j = 0; j != nbody; ++j) reg_rot(i + 1, j + 1) = nondiag_body_root(i, j);
        auto reg_rot_loc = get_local_mat(reg_rot, desc);
        nondiag_hw.rewrite_strict_2d_wc(eps_coul_loc, 0, desc, reg_rot_loc, &blacs_h);

        Matz body_g(nbody, nbody, MAJOR::COL);
        for (int i = 0; i != nbody; ++i)
            for (int j = 0; j != nbody; ++j) body_g(i, j) = eps_coul(i + 1, j + 1);
        const auto body_inv_g = inverse(body_g);
        auto wing_g = collect_matrix(reference.get_rpa_chi0v_wing(0), desc_wing);
        wing_g *= -1.0;
        auto head_g = reference.get_rpa_chi0v_head(0);
        head_g *= -1.0;
        for (int i = 0; i != 3; ++i) head_g(i, i) += 1.0;
        const auto bw_g = body_inv_g * wing_g;
        const auto wb_g = wing_g.get_transpose(true) * body_inv_g;
        const auto lind_g = head_g - wing_g.get_transpose(true) * bw_g;
        auto expected_nondiag = strict_2d_average_wc_coulomb_basis(
            body_inv_g, bw_g, wb_g, lind_g, nondiag_body_root, qx, qy, weights, qmax, gamma_area);
        expected_nondiag = strict_2d_transform_pw_wc_to_auxiliary_basis(
            expected_nondiag, reference.get_strict_2d_pw_to_auxiliary_scale());
        const double nondiag_err = check_matrix(collect_matrix(eps_coul_loc, desc), expected_nondiag);
        assert(nondiag_err < 1e-11);
    }

    if (blacs_h.myid == 0)
        std::cout << "STRICT_2D_GW_CALLER_PASS backend=" << (gpu ? "gpu" : "cpu")
                  << " projections=cpu"
                  << " retained=" << retained
                  << " max_error=" << maximum_error
                  << " cache_diff=" << cache_diff << std::endl;
}

void test_multilayer_wc(const BlacsCtxtHandler &blacs_h, const Matz &rotation, bool gpu = false)
{
    const int naux = rotation.nr();
    assert(naux == 4);
    const int nbody = naux - 1;
    PeriodicBoundaryData pbc;
    const double lz = 26.0;
    pbc.set_latvec({4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, lz});
    pbc.set_kgrids_kvec(2, 1, 1, {0.0, 0.0, 0.0, PI / 4.0, 0.0, 0.0});
    pbc.set_kq_mapping({0, 1});
    AtomicBasis basis_wfc(std::vector<std::size_t>{1, 1});
    AtomicBasis basis_abf(std::vector<std::size_t>{2, 2});
    MeanField mf(1, 2, 2, 2);
    for (int k = 0; k != 2; ++k)
    {
        mf.get_eigenvals()[0](k, 0) = -0.5;
        mf.get_eigenvals()[0](k, 1) = 0.5;
        mf.get_weight()[0](k, 0) = 1.0;
        mf.get_weight()[0](k, 1) = 0.0;
        auto &wfc = mf.get_eigenvectors()[0][0][k];
        wfc.create(2, 2);
        wfc.zero_out();
        wfc(0, 0) = wfc(1, 1) = 1.0;
    }
    TFGrids grids(6);
    grids.generate_minimax(1.0, 8.0);
    const auto frequencies = grids.get_freq_nodes();
    velocity_matrix_t velocity;
    initialize_velocity_matrix(velocity, 1, 2, 2);
    for (int k = 0; k != 2; ++k)
        for (int alpha = 0; alpha != 2; ++alpha)
            velocity[0][k][alpha](0, 1) = velocity[0][k][alpha](1, 0) = 0.25 + 0.1 * alpha;

    Matz root(naux, naux, MAJOR::COL);
    for (int i = 0; i != naux; ++i) root(i, i) = 4.0 * std::pow(0.5, i);
    const auto scaled_eigenvectors = rotation * root;
    const auto sqrt_coulomb = scaled_eigenvectors * rotation.get_transpose(true);
    const auto coulomb = sqrt_coulomb * sqrt_coulomb;

    atpair_k_cplx_mat_t coulomb_blocks;
    for (const auto &q : pbc.klist_coul)
    {
        if (blacs_h.myid != 0) continue;
        for (atom_t I = 0; I < 2; ++I)
        {
            for (atom_t J = I; J < 2; ++J)
            {
                auto block = std::make_shared<ComplexMatrix>(2, 2);
                for (int i = 0; i != 2; ++i)
                    for (int j = 0; j != 2; ++j) (*block)(i, j) = coulomb(2 * I + i, 2 * J + j);
                coulomb_blocks[I][J][q] = block;
            }
        }
    }

    Cs_LRI coefficients;
    coefficients.use_libri = true;
    const double transition[4] = {0.2, -0.1, 0.3, 0.15};
    if (blacs_h.myid == 0)
    {
        RI::Tensor<double> t01({2UL, 1UL, 1UL});
        RI::Tensor<double> t10({2UL, 1UL, 1UL});
        for (int mu = 0; mu != 2; ++mu)
        {
            double v0 = 0.0, v1 = 0.0;
            for (int lambda = 0; lambda != naux; ++lambda)
            {
                v0 += rotation(mu, lambda).real() * transition[lambda];
                v1 += rotation(2 + mu, lambda).real() * transition[lambda];
            }
            t01(mu, 0, 0) = v0;
            t10(mu, 0, 0) = v1;
        }
        coefficients.data_libri[0][{1, {0, 0, 0}}] = t01;
        coefficients.data_libri[1][{0, {0, 0, 0}}] = t10;
    }

    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, blacs_h.nprocs, true),
                                    MPI_COMM_WORLD, 2);
    ArrayDesc desc_wfc(kctx.blacs_h);
    desc_wfc.init(2, 2, 1, 1, 0, 0);
    ArrayDesc desc(blacs_h);
    desc.init(naux, naux, 1, 1, 0, 0);
    SymmetryContext symmetry;
    Chi0 response(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, false, false);
    std::map<Vector3_Order<double>, ComplexMatrix> no_shrink;
    const std::vector<atpair_t> local_pairs =
        blacs_h.myid == 0 ? std::vector<atpair_t>{{0, 0}, {0, 1}, {1, 1}}
                          : std::vector<atpair_t>{};
    response.build(LIBRPA_ROUTING_LIBRI, LIBRPA_METHOD_AUTO, coefficients, local_pairs, basis_abf,
                   no_shrink, blacs_h);
    const auto saved_response = response.get_chi0_q();

    auto collect_two_atom_chi = [&](double freq, const Vector3_Order<double> &q) {
        Matz result(naux, naux, MAJOR::COL);
        if (saved_response.count(freq) && saved_response.at(freq).count(q))
        {
            const auto &pairs = saved_response.at(freq).at(q);
            for (const auto &[I, jmap] : pairs)
                for (const auto &[J, mat] : jmap)
                    for (int i = 0; i != 2; ++i)
                        for (int j = 0; j != 2; ++j)
                        {
                            result(2 * I + i, 2 * J + j) = mat(i, j);
                            if (I != J && !(pairs.count(J) && pairs.at(J).count(I)))
                                result(2 * J + j, 2 * I + i) = std::conj(mat(i, j));
                        }
        }
        MPI_Allreduce(MPI_IN_PLACE, result.ptr(), result.size(), MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                      blacs_h.comm_h().comm);
        return result;
    };

    auto make_chi0_copy = [&](double scale) {
        Chi0QMap data;
        for (const auto &[freq, qmap] : saved_response)
            for (const auto &[q, imap] : qmap)
                for (const auto &[I, jmap] : imap)
                    for (const auto &[J, mat] : jmap)
                    {
                        auto &dst = data[freq][q][I][J];
                        dst.create(mat.nr, mat.nc);
                        for (int idx = 0; idx != mat.nr * mat.nc; ++idx)
                            dst.c[idx] = scale * mat.c[idx];
                    }
        return data;
    };

    diele_func headwing_base(mf, velocity, pbc.kfrac_list, basis_wfc, basis_abf, frequencies, 2, 2,
                             1, naux, pbc, global::mpi_comm_global_h, blacs_h);
    headwing_base.configure_strict_2d_coulomb_head(true, TWO_PI);
    headwing_base.init(0.0, coulomb_blocks);
    headwing_base.cal_head();
    headwing_base.cal_wing(coefficients, 0.0, coulomb_blocks);
    const auto head_values = headwing_base.get_head_vec();
    const std::vector<double> epsmac(head_values.begin(), head_values.end());
    auto wc_coulomb_blocks = coulomb_blocks;

    auto run_wc = [&](diele_func hw, double scale, WcCoulombSqrtCache *cache) {
        Chi0 ch(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, false, false);
        auto data = make_chi0_copy(scale);
        ch.swap_chi0_q(data);
        return compute_Wc_freq_q(ch, coulomb_blocks, wc_coulomb_blocks, 0.0, true, 3, epsmac, &hw,
                                 blacs_h, desc, false, ".", gpu, "scalapack",
                                 gpu ? "ddla" : "scalapack", cache)
            .complex_q;
    };

    // 1. Zero-thickness baseline (empty coord_frac)
    const auto wc_zt = run_wc(headwing_base, 1.0, nullptr);

    // 2. Monolayer invariance check (dz = 0.10 * 26 = 2.6 Bohr < 4.2 Bohr -> n_layers == 1)
    diele_func headwing_mono = headwing_base;
    headwing_mono.coord_frac[0] = {0.0, 0.0, 0.45};
    headwing_mono.coord_frac[1] = {0.0, 0.0, 0.55};
    const auto wc_mono = run_wc(headwing_mono, 1.0, nullptr);
    double mono_diff = 0.0;
    for (const auto &freq : frequencies)
        for (const auto &q : pbc.klist_coul)
            mono_diff = std::max(mono_diff, check_matrix(collect_matrix(wc_mono.at(freq).at(q), desc),
                                                         collect_matrix(wc_zt.at(freq).at(q), desc)));
    assert(mono_diff < 1e-14);

    // 3. Bilayer periodic-wrap check (0.90 and 0.35 -> unwrapped dz = 0.45 * 26 = 11.7 Bohr > 4.2 Bohr)
    diele_func headwing_bi = headwing_base;
    headwing_bi.coord_frac[0] = {0.0, 0.0, 0.90};
    headwing_bi.coord_frac[1] = {0.0, 0.0, 0.35};
    WcCoulombSqrtCache bi_cache;
    const auto wc_bi = run_wc(headwing_bi, 1.0, &bi_cache);
    const auto wc_bi_cached = run_wc(headwing_bi, 0.85, &bi_cache);
    const auto wc_bi_uncached = run_wc(headwing_bi, 0.85, nullptr);
    assert(bi_cache.hits > 0);

    // Independent dense 2-layer head-projected oracle
    diele_func ref_hw = headwing_base;
    auto scaled_local = get_local_mat(scaled_eigenvectors, desc);
    ref_hw.wing_mu_to_lambda(scaled_local, desc, naux);
    ArrayDesc desc_body(blacs_h);
    desc_body.init_square_blk(nbody, nbody, 0, 0);
    ArrayDesc desc_wing(blacs_h);
    desc_wing.init(nbody, 3, desc_body.mb(), 1, 0, 0);

    const double s_scale = headwing_base.get_strict_2d_pw_to_auxiliary_scale();
    const double c0 = TWO_PI * s_scale * s_scale;
    const double gamma_area = TWO_PI * TWO_PI * pbc.G.e11 * pbc.G.e22 / 2.0;
    const double dz_bi = 0.45 * lz;
    double n0_sq = std::norm(rotation(0, 0)) + std::norm(rotation(1, 0));
    double n1_sq = std::norm(rotation(2, 0)) + std::norm(rotation(3, 0));
    const double tot_sq = n0_sq + n1_sq;
    const double n0 = std::sqrt(n0_sq / tot_sq);
    const double n1 = std::sqrt(n1_sq / tot_sq);
    assert(std::abs(n0 - n1) > 0.05);  // verify unequal layer weights are exercised

    static constexpr std::array<double, 16> gl_x = {
        0.005299532504175034, 0.027712488463383712, 0.06718439880608414, 0.12229779582249848,
        0.19106187779867812,  0.27099161117138630,  0.35919822461037054, 0.45249374508118130,
        0.54750625491881870,  0.64080177538962946,  0.72900838882861370, 0.80893812220132188,
        0.87770220417750152,  0.93281560119391586,  0.97228751153661629, 0.99470046749582497
    };
    static constexpr std::array<double, 16> gl_w = {
        0.013576229705877047, 0.031126761969323946, 0.047579255841246392, 0.062314485627766936,
        0.07479799440828837,  0.08457825969750127,  0.09130170752246179,  0.09472530522753425,
        0.09472530522753425,  0.09130170752246179,  0.08457825969750127,  0.07479799440828837,
        0.062314485627766936, 0.047579255841246392, 0.031126761969323946, 0.013576229705877047
    };

    Matz u0_proj(naux, naux, MAJOR::COL);
    for (int i = 0; i != naux; ++i)
        for (int j = 0; j != naux; ++j)
            u0_proj(i, j) = rotation(i, 0) * std::conj(rotation(j, 0)) / tot_sq;

    double bi_max_err = 0.0;
    double bi_cache_diff = 0.0;
    double max_delta_head = 0.0;
    for (std::size_t f = 0; f != frequencies.size(); ++f)
    {
        const double freq = frequencies[f];
        auto wing = collect_matrix(ref_hw.get_rpa_chi0v_wing(f), desc_wing);
        wing *= -1.0;
        auto head = ref_hw.get_rpa_chi0v_head(f);
        head *= -1.0;
        for (int i = 0; i != 3; ++i) head(i, i) += 1.0;

        for (const auto &q : pbc.klist_coul)
        {
            bi_cache_diff = std::max(
                bi_cache_diff,
                check_matrix(collect_matrix(wc_bi_cached.at(freq).at(q), desc),
                             collect_matrix(wc_bi_uncached.at(freq).at(q), desc)));
            const auto actual_bi = collect_matrix(wc_bi.at(freq).at(q), desc);
            const auto base_zt = collect_matrix(wc_zt.at(freq).at(q), desc);
            if (!is_gamma_point(q))
            {
                assert(check_matrix(actual_bi, base_zt) < 1e-14);
                continue;
            }
            const auto chi = collect_two_atom_chi(freq, q);
            auto eps = sqrt_coulomb * chi * sqrt_coulomb;
            eps *= -1.0;
            for (int i = 0; i != naux; ++i) eps(i, i) += 1.0;
            const auto eps_coul = rotation.get_transpose(true) * eps * rotation;
            Matz body(nbody, nbody, MAJOR::COL);
            for (int i = 0; i != nbody; ++i)
                for (int j = 0; j != nbody; ++j) body(i, j) = eps_coul(i + 1, j + 1);
            const auto body_inv = inverse(body);
            const auto lind = head - wing.get_transpose(true) * (body_inv * wing);

            // 2x2 closed-form bilayer Dyson integral over Gamma cell
            std::complex<double> delta_head{0.0, 0.0};
            for (int ileb = 0; ileb != 5000; ++ileb)
            {
                const double theta = TWO_PI * ileb / 5000.0;
                const double qx = std::cos(theta), qy = std::sin(theta);
                const double qmax = TWO_PI * std::min(pbc.G.e11 / (4.0 * std::abs(qx)),
                                                      pbc.G.e22 / (2.0 * std::abs(qy)));
                const auto a_schur =
                    qx * (qx * lind(0, 0) + qy * lind(0, 1)) +
                    qy * (qx * lind(1, 0) + qy * lind(1, 1)) - (qx * qx + qy * qy);
                const double ang_pref = ((TWO_PI / 5000.0) / gamma_area) * qmax * qmax;
                for (int igl = 0; igl != 16; ++igl)
                {
                    const double qv = qmax * gl_x[igl];
                    const double wt = ang_pref * gl_x[igl] * gl_w[igl];
                    const double e = std::exp(-qv * dz_bi);
                    const double v00 = c0 * n0 * n0;
                    const double v11 = c0 * n1 * n1;
                    const double v01 = c0 * n0 * n1 * e;
                    const auto gam = (qv * a_schur) / c0;
                    const auto l00 = std::complex<double>(1.0, 0.0) + gam * v00;
                    const auto l11 = std::complex<double>(1.0, 0.0) + gam * v11;
                    const auto l01 = gam * v01;
                    const auto det = l00 * l11 - l01 * l01;
                    const auto x00 = (l11 * v00 - l01 * v01) / det;
                    const auto x01 = (l11 * v01 - l01 * v11) / det;
                    const auto x10 = (-l01 * v00 + l00 * v01) / det;
                    const auto x11 = (-l01 * v01 + l00 * v11) / det;
                    const auto vx00 = v00 * x00 + v01 * x10;
                    const auto vx01 = v00 * x01 + v01 * x11;
                    const auto vx10 = v01 * x00 + v11 * x10;
                    const auto vx11 = v01 * x01 + v11 * x11;
                    const auto wc_ml_head =
                        (-a_schur / c0) * (n0 * n0 * vx00 + n0 * n1 * (vx01 + vx10) + n1 * n1 * vx11);
                    const auto wc_zt_head =
                        (-c0 * a_schur) / (std::complex<double>(1.0, 0.0) + a_schur * qv);
                    delta_head += wt * (wc_ml_head - wc_zt_head);
                }
            }
            max_delta_head = std::max(max_delta_head, std::abs(delta_head));
            auto expected_bi = base_zt.copy();
            for (std::size_t idx = 0; idx != expected_bi.size(); ++idx)
                expected_bi.ptr()[idx] += delta_head * u0_proj.ptr()[idx];
            bi_max_err = std::max(bi_max_err, check_matrix(actual_bi, expected_bi));
        }
    }
    assert(max_delta_head > 1e-3);
    assert(bi_max_err < 1e-11);
    assert(bi_cache_diff < 1e-12);
    if (blacs_h.myid == 0)
        std::cout << "STRICT_2D_MULTILAYER_PASS backend=" << (gpu ? "gpu" : "cpu")
                  << " mono_diff=" << mono_diff
                  << " max_delta_head=" << max_delta_head
                  << " bi_max_err=" << bi_max_err
                  << " bi_cache_diff=" << bi_cache_diff << std::endl;
}
}  // namespace

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);
    bool gpu = false;
    bool kpara = false;
    bool valid = true;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg(argv[i]);
        if (arg == "--gpu") gpu = true;
        else if (arg == "--kpara") kpara = true;
        else valid = false;
    }
    if (!valid)
    {
        if (global::mpi_comm_global_h.is_root()) std::cerr << "Expected --gpu and/or --kpara\n";
        global::finalize_global_io(); global::finalize_global_mpi(); MPI_Finalize();
        return 2;
    }
#if !defined(LIBRPA_USE_CUDA) && !defined(LIBRPA_USE_HIP)
    if (gpu)
    {
        if (global::mpi_comm_global_h.is_root())
            std::cerr << "--gpu requires a CUDA/HIP build and an allocated GPU owning handle; CPU fallback is not a GPU test\n";
        global::finalize_global_io(); global::finalize_global_mpi(); MPI_Finalize();
        return 2;
    }
#endif
    {
        BlacsCtxtHandler blacs_h(MPI_COMM_WORLD);
        blacs_h.init();
        blacs_h.set_square_grid();
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        if (gpu)
        {
            blacs_h.init_ddla_handle(ddla::DdlaBackend::GPU);
            if (blacs_h.ddla_handle == nullptr ||
                ddla::ddlaGetBackend(blacs_h.ddla_handle) != ddla::DdlaBackend::GPU)
                throw std::runtime_error("Strict-2D full GPU caller requires the initialized owning GPU handle");
            ddla::DDLA_CHECK(ddla::ddlaSetDevice(blacs_h.ddla_handle));
        }
#endif
        // Three regular channels make a 2x2 MPI grid expose Cartesian block
        // sizes of 1 versus 2, which a two-channel body cannot distinguish.
        Matz identity(4, 4, MAJOR::COL);
        for (int i = 0; i != 4; ++i) identity(i, i) = 1.0;
        Matz rotation(4, 4, MAJOR::COL);
        const double values[3][3] = {{0.36, -0.8, 0.48}, {0.48, 0.6, 0.64}, {-0.8, 0.0, 0.6}};
        for (int i = 0; i != 3; ++i)
            for (int j = 0; j != 3; ++j) rotation(i, j) = values[i][j];
        rotation(3, 3) = 1.0;
        test_complete_wc(blacs_h, identity, gpu, false, kpara);
        test_complete_wc(blacs_h, rotation, gpu, false, kpara);
        test_multilayer_wc(blacs_h, rotation, gpu);
        if (gpu)
        {
            test_complete_wc(blacs_h, identity, true, true, kpara);
            test_complete_wc(blacs_h, rotation, true, true, kpara);
        }
        if (gpu && blacs_h.myid == 0)
            std::cout << "STRICT_2D_GW_GPU_FULL_CALLER_PASS cases=4" << std::endl;
    }
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
