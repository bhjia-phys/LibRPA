#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../core/atomic_basis.h"
#include "../core/dielecmodel.h"
#include "../core/gamma_cell_quad.h"
#include "../core/pbc.h"
#include "../core/qsgw/fine_optics.h"
#include "../core/qsgw/fixed_basis.h"
#include "../core/qsgw/headwing_velocity.h"
#include "../core/ri.h"
#include "../core/symmetry_context.h"
#include "../io/global_io.h"
#include "../mpi/base_blacs.h"
#include "../mpi/global_mpi.h"
#include "../utils/constants.h"
#include "librpa_compute.h"
#include "librpa_handler.h"
#include "librpa_options.h"

using librpa_int::ComplexMatrix;
using librpa_int::cplxdb;
using librpa_int::MeanField;
using librpa_int::global::finalize_global_io;
using librpa_int::global::finalize_global_mpi;
using librpa_int::global::init_global_io;
using librpa_int::global::init_global_mpi;
using librpa_int::global::mpi_comm_global_h;
using librpa_int::global::myid_global;
using librpa_int::global::size_global;
using librpa_int::qsgw::align_distributed_velocity_to_reference_wfc;
using librpa_int::qsgw::VelocityMatrix;

namespace
{

void initialize_velocity(VelocityMatrix& velocity, const int kpoints, const int states)
{
    velocity.assign(1, {});
    velocity[0].assign(kpoints, {});
    for (int kpoint = 0; kpoint < kpoints; ++kpoint)
    {
        velocity[0][kpoint].assign(3, ComplexMatrix(states, states));
    }
}

void assert_close(const cplxdb actual, const cplxdb expected, const double tolerance = 1.0e-12)
{
    assert(std::abs(actual - expected) < tolerance);
}

void assert_velocity_equal(const VelocityMatrix& actual, const VelocityMatrix& expected)
{
    assert(actual.size() == expected.size());
    for (std::size_t spin = 0; spin < actual.size(); ++spin)
    {
        assert(actual[spin].size() == expected[spin].size());
        for (std::size_t kpoint = 0; kpoint < actual[spin].size(); ++kpoint)
        {
            assert(actual[spin][kpoint].size() == expected[spin][kpoint].size());
            for (std::size_t direction = 0; direction < actual[spin][kpoint].size(); ++direction)
            {
                const auto& lhs = actual[spin][kpoint][direction];
                const auto& rhs = expected[spin][kpoint][direction];
                assert(lhs.nr == rhs.nr);
                assert(lhs.nc == rhs.nc);
                for (int row = 0; row < lhs.nr; ++row)
                {
                    for (int column = 0; column < lhs.nc; ++column)
                    {
                        assert_close(lhs(row, column), rhs(row, column));
                    }
                }
            }
        }
    }
}

void test_distributed_velocity_basis_alignment()
{
    assert(size_global == 4);
    constexpr int states = 2;
    const int kpoints = size_global;
    MeanField reference(1, kpoints, states, states, 1);
    MeanField distributed_basis(1, kpoints, states, states, 1);
    VelocityMatrix expected_velocity;
    VelocityMatrix source_velocity;
    initialize_velocity(expected_velocity, kpoints, states);

    for (int kpoint = 0; kpoint < kpoints; ++kpoint)
    {
        ComplexMatrix identity(states, states);
        identity.set_as_identity_matrix();
        reference.get_eigenvectors()[0][0][kpoint] = identity;

        const std::vector<cplxdb> phases{std::polar(1.0, 0.2 * (kpoint + 1)),
                                         std::polar(1.0, -0.3 * (kpoint + 1))};
        if (kpoint % size_global == myid_global)
        {
            ComplexMatrix phased = identity;
            for (int band = 0; band < states; ++band)
            {
                for (int ao = 0; ao < states; ++ao)
                {
                    phased(band, ao) *= phases[static_cast<std::size_t>(band)];
                }
            }
            distributed_basis.get_eigenvectors()[0][0][kpoint] = std::move(phased);
        }

        for (int direction = 0; direction < 3; ++direction)
        {
            auto& matrix = expected_velocity[0][kpoint][direction];
            matrix(0, 0) = 0.5 + kpoint + direction;
            matrix(1, 1) = -0.25 - 0.1 * kpoint;
            matrix(0, 1) = cplxdb(0.2 + 0.01 * kpoint, 0.3 + 0.02 * direction);
            matrix(1, 0) = std::conj(matrix(0, 1));
        }
    }

    source_velocity = expected_velocity;
    for (int kpoint = 0; kpoint < kpoints; ++kpoint)
    {
        const std::vector<cplxdb> phases{std::polar(1.0, 0.2 * (kpoint + 1)),
                                         std::polar(1.0, -0.3 * (kpoint + 1))};
        for (int direction = 0; direction < 3; ++direction)
        {
            for (int row = 0; row < states; ++row)
            {
                for (int column = 0; column < states; ++column)
                {
                    source_velocity[0][kpoint][direction](row, column) =
                        std::conj(phases[static_cast<std::size_t>(row)]) *
                        expected_velocity[0][kpoint][direction](row, column) *
                        phases[static_cast<std::size_t>(column)];
                }
            }
        }
    }

    const auto alignment = align_distributed_velocity_to_reference_wfc(
        distributed_basis, reference, source_velocity, mpi_comm_global_h);
    assert(alignment.maximum_relative_wfc_residual < 1.0e-14);
    assert(alignment.maximum_unitarity_residual < 1.0e-14);
    assert(alignment.maximum_transform_deviation_from_identity > 0.1);
    assert_velocity_equal(source_velocity, expected_velocity);

    MeanField missing_basis = distributed_basis;
    if (myid_global == 0)
    {
        missing_basis.get_eigenvectors()[0][0].erase(0);
    }
    VelocityMatrix untouched = expected_velocity;
    bool threw = false;
    try
    {
        (void)align_distributed_velocity_to_reference_wfc(missing_basis, reference, untouched,
                                                          mpi_comm_global_h);
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }
    assert(threw);
    assert_velocity_equal(untouched, expected_velocity);
}

void test_collective_offdiag_zero_mode_setter()
{
    LibrpaHandler* handler = librpa_create_handler(MPI_COMM_WORLD);
    assert(handler != nullptr);
    LibrpaOptions opts;
    librpa_init_options(&opts);
    opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    LibrpaQsgwControls controls;
    librpa_init_qsgw_controls(&controls);
    controls.update_hartree = 0;
    controls.export_hamiltonian = 0;
    LibrpaQsgwTask* task = librpa_create_qsgw_task(handler, &opts, &controls);
    assert(task != nullptr);

    // Valid collective call across all ranks.
    librpa_set_qsgw_offdiag_zero_mode(task, "minimax_tau");

    // Rank-asymmetric invalid mode on rank 1 must reject collectively on all ranks.
    bool threw_invalid = false;
    try
    {
        librpa_set_qsgw_offdiag_zero_mode(task, myid_global == 1 ? "bogus" : "pade");
    }
    catch (const std::exception&)
    {
        threw_invalid = true;
    }
    assert(threw_invalid);

    // Rank-asymmetric mismatch between two individually valid modes must also reject collectively.
    bool threw_mismatch = false;
    try
    {
        librpa_set_qsgw_offdiag_zero_mode(task, myid_global == 2 ? "even_lagrange" : "pade");
    }
    catch (const std::exception&)
    {
        threw_mismatch = true;
    }
    assert(threw_mismatch);

    // Subsequent collective valid update still works cleanly without deadlock.
    librpa_set_qsgw_offdiag_zero_mode(task, "pade");

    // Collective optical k-refinement setter validation.
    librpa_set_qsgw_optics_k_refinement(task, 2, 2, 1.0e-3);
    bool threw_opt_invalid = false;
    try
    {
        librpa_set_qsgw_optics_k_refinement(task, myid_global == 1 ? 0 : 2, 1, 1.0e-3);
    }
    catch (const std::exception&)
    {
        threw_opt_invalid = true;
    }
    assert(threw_opt_invalid);

    bool threw_opt_mismatch = false;
    try
    {
        librpa_set_qsgw_optics_k_refinement(task, myid_global == 3 ? 3 : 2, 1, 1.0e-3);
    }
    catch (const std::exception&)
    {
        threw_opt_mismatch = true;
    }
    assert(threw_opt_mismatch);

    librpa_set_qsgw_optics_k_refinement(task, 1, 0, 1.0e-3);

    librpa_delete_qsgw_task(task);
    librpa_destroy_handler(handler);
}

void test_refined_hr_optics_equivalence_convergence_and_voronoi()
{
    using librpa_int::AtomicBasis;
    using librpa_int::BlacsCtxtHandler;
    using librpa_int::Cs_LRI;
    using librpa_int::diele_func;
    using librpa_int::HeadwingAoOperators;
    using librpa_int::LocalizedMatrix;
    using librpa_int::Matz;
    using librpa_int::PeriodicBoundaryData;
    using librpa_int::SpaceGroupSymOp;
    using librpa_int::SymmetryContext;
    using librpa_int::SymmetrySpinOperation;
    using librpa_int::Vector3_Order;
    using librpa_int::qsgw::evaluate_refined_qsgw_headwing;
    using librpa_int::qsgw::RefinedOpticsSettings;
    using librpa_int::qsgw::solve_localized_velocity;

    assert(size_global == 4);

    auto make_mat = [](cplxdb a00, cplxdb a01, cplxdb a10, cplxdb a11)
    {
        Matz m(2, 2, librpa_int::MAJOR::ROW);
        m(0, 0) = a00;
        m(0, 1) = a01;
        m(1, 0) = a10;
        m(1, 1) = a11;
        return m;
    };

    auto make_pbc = [](const std::vector<double>& lat, int n1, int n2, int n3)
    {
        PeriodicBoundaryData pbc;
        pbc.set_latvec(lat);
        std::vector<double> kvecs;
        for (int ix = 0; ix < n1; ++ix)
            for (int iy = 0; iy < n2; ++iy)
                for (int iz = 0; iz < n3; ++iz)
                {
                    const Vector3_Order<double> kf(static_cast<double>(ix) / n1,
                                                   static_cast<double>(iy) / n2,
                                                   static_cast<double>(iz) / n3);
                    const auto kc = kf * pbc.G;
                    kvecs.push_back(kc.x * librpa_int::TWO_PI);
                    kvecs.push_back(kc.y * librpa_int::TWO_PI);
                    kvecs.push_back(kc.z * librpa_int::TWO_PI);
                }
        pbc.set_kgrids_kvec(n1, n2, n3, kvecs);
        return pbc;
    };

    // 1-atom orthorhombic D2h + time-reversal symmetric 3D narrow-gap 2-band model:
    //   H(k) = m(k) sigma_z + Delta_x(k) sigma_x
    //   m(k) = delta0 + t0 * ((1 - cos 2pi kx) + (1 - cos 2pi ky) + 0.3*(1 - cos 2pi kz))
    //   Delta_x(k) = w0 + wx*(1 - cos 2pi kx) + wy*(1 - cos 2pi ky) + wz*(1 - cos 2pi kz)
    // Purely real symmetric & even in (kx, ky, kz) => H_{ab}(i omega) = 0 for a != b,
    // and nontrivial v_a(k) ~ sin(2pi k_a) on a 3x3x3 native mesh.
    const auto pbc = make_pbc({4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 6.0}, 3, 3, 3);
    const int nk = static_cast<int>(pbc.kfrac_list.size());

    const double delta0 = 0.018;
    const double t0 = 0.25;
    const double w0 = 0.006;
    const double wx = 0.14;
    const double wy = 0.09;
    const double wz = 0.05;

    LocalizedMatrix hr;
    const double m0 = delta0 + 2.3 * t0;
    const double dx0 = w0 + wx + wy + wz;
    hr[{0, 0, 0}] = make_mat(m0, dx0, dx0, -m0);
    hr[{1, 0, 0}] = make_mat(-0.5 * t0, -0.5 * wx, -0.5 * wx, 0.5 * t0);
    hr[{-1, 0, 0}] = make_mat(-0.5 * t0, -0.5 * wx, -0.5 * wx, 0.5 * t0);
    hr[{0, 1, 0}] = make_mat(-0.5 * t0, -0.5 * wy, -0.5 * wy, 0.5 * t0);
    hr[{0, -1, 0}] = make_mat(-0.5 * t0, -0.5 * wy, -0.5 * wy, 0.5 * t0);
    hr[{0, 0, 1}] = make_mat(-0.15 * t0, -0.5 * wz, -0.5 * wz, 0.15 * t0);
    hr[{0, 0, -1}] = make_mat(-0.15 * t0, -0.5 * wz, -0.5 * wz, 0.15 * t0);

    HeadwingAoOperators ao_ops;
    ao_ops.dimension = 2;
    ao_ops.overlap[{0, 0, 0}] = make_mat(1.0, 0.0, 0.0, 1.0);
    for (int a = 0; a < 3; ++a)
        ao_ops.position[a][{0, 0, 0}] = make_mat(0.0, 0.0, 0.0, 0.0);

    // Orthorhombic spatial point group (inversion + coordinate mirrors).
    SymmetryContext sym;
    std::vector<SpaceGroupSymOp> ops;
    for (int sx : {-1, 1})
        for (int sy : {-1, 1})
            for (int sz : {-1, 1})
            {
                SpaceGroupSymOp op;
                op.rotation = librpa_int::Matrix3(sx, 0, 0, 0, sy, 0, 0, 0, sz);
                op.use_row_convention = true;
                ops.push_back(op);
            }
    sym.set_rspace_operations(ops);
    sym.set_available();

    MeanField mf(1, nk, 2, 2, 1);
    VelocityMatrix vel;
    initialize_velocity(vel, nk, 2);
    for (int ik = 0; ik < nk; ++ik)
    {
        const auto solved = solve_localized_velocity(hr, ao_ops, pbc.kfrac_list[ik], pbc.latvec);
        mf.get_eigenvals()[0](ik, 0) = solved.eigenvalues_ha[0];
        mf.get_eigenvals()[0](ik, 1) = solved.eigenvalues_ha[1];
        mf.get_weight()[0](ik, 0) = 2.0 / static_cast<double>(nk);
        mf.get_weight()[0](ik, 1) = 0.0;
        ComplexMatrix wfc(2, 2);
        for (int band = 0; band < 2; ++band)
            for (int ao = 0; ao < 2; ++ao) wfc(band, ao) = solved.ket_coefficients(ao, band);
        mf.get_eigenvectors()[0][0][ik] = std::move(wfc);
        for (int a = 0; a < 3; ++a)
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                    vel[0][ik][a](r, c) = solved.velocity_ha_bohr[a](r, c);
    }

    AtomicBasis basis_wfc;
    basis_wfc.set({2});
    AtomicBasis basis_aux;
    basis_aux.set({3});

    // Distribute Cs_LRI ONLY on ranks 0 and 1; leave ranks 2 and 3 default-constructed
    // (use_libri = false, empty maps) to verify empty MPI RI owner safety.
    Cs_LRI cs_dist;
    Cs_LRI cs_rep;
#ifdef LIBRPA_USE_LIBRI
    constexpr bool test_wing = true;
    auto make_blk = [](const double (&vals)[12])
    {
        RI::Tensor<double> blk({3, 2, 2});
        std::copy(vals, vals + 12, blk.ptr());
        return blk;
    };
    const double vals0[12]{0.40, 0.15, -0.05, 0.12, -0.30, 0.22,
                           0.18, 0.25, -0.10, -0.20, 0.08, 0.35};
    const double vals1[12]{0.07, -0.04, 0.09, -0.03, 0.11, -0.06,
                           0.05, 0.02, -0.08, 0.06, -0.05, 0.04};
    if (myid_global == 0)
    {
        cs_dist.use_libri = true;
        cs_dist.data_libri[0][{0, {0, 0, 0}}] = make_blk(vals0);
    }
    else if (myid_global == 1)
    {
        cs_dist.use_libri = true;
        cs_dist.data_libri[0][{0, {1, 0, 0}}] = make_blk(vals1);
    }
    else
    {
        cs_dist.use_libri = false;
    }
    cs_rep.use_libri = true;
    cs_rep.data_libri[0][{0, {0, 0, 0}}] = make_blk(vals0);
    cs_rep.data_libri[0][{0, {1, 0, 0}}] = make_blk(vals1);
#else
    constexpr bool test_wing = false;
    cs_dist.use_libri = false;
    cs_rep.use_libri = false;
#endif
    const Cs_LRI* cs_dist_ptr = test_wing ? &cs_dist : nullptr;
    const Cs_LRI* cs_rep_ptr = test_wing ? &cs_rep : nullptr;

    const std::vector<double> freqs{0.01, 0.05, 0.20};
    BlacsCtxtHandler blacs_h(mpi_comm_global_h.comm);
    blacs_h.init();
    blacs_h.set_square_grid();

    // 1. Exact equivalence control: base=1, depth=0 matches native diele_func head & wing,
    //    and replicated Cs ownership matches additive distributed ownership.
    librpa_int::atpair_k_cplx_mat_t dummy_vq;
    diele_func native_df(mf, vel, pbc.kfrac_list, basis_wfc, basis_aux, freqs, 2, 2, 1, 3, pbc,
                         mpi_comm_global_h, blacs_h, false, nullptr, nullptr);
    native_df.init(1.0e-4, dummy_vq);
    native_df.cal_head();
    if (test_wing) native_df.cal_wing(cs_dist, 1.0e-4, dummy_vq);

    const std::vector<LocalizedMatrix> hr_vec{hr};
    RefinedOpticsSettings s_native;
    s_native.base_factor = 1;
    s_native.refine_depth = 0;
    const auto r_native = evaluate_refined_qsgw_headwing(
        mf, hr_vec, ao_ops, pbc, &sym, basis_wfc, basis_aux, cs_dist_ptr, freqs, mpi_comm_global_h,
        test_wing, s_native);
    RefinedOpticsSettings s_native_rep = s_native;
    s_native_rep.cs_is_replicated = true;
    const auto r_native_rep = evaluate_refined_qsgw_headwing(
        mf, hr_vec, ao_ops, pbc, &sym, basis_wfc, basis_aux, cs_rep_ptr, freqs, mpi_comm_global_h,
        test_wing, s_native_rep);

    const double expected_gap = 2.0 * std::hypot(delta0, w0);
    assert(r_native.total_points == static_cast<std::size_t>(nk));
    assert(std::abs(r_native.weight_sum - 1.0) < 1.0e-14);
    assert(std::abs(r_native.min_direct_gap_ha - expected_gap) < 1.0e-12);
    assert(std::abs(r_native.indirect_gap_ha - expected_gap) < 1.0e-12);
    for (std::size_t iw = 0; iw < freqs.size(); ++iw)
    {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
            {
                assert_close(r_native.head[iw](a, b), native_df.get_head_tensors()[iw](a, b),
                             1.0e-11);
                assert_close(r_native_rep.head[iw](a, b), r_native.head[iw](a, b), 1.0e-12);
            }
        if (test_wing)
            for (int mu = 0; mu < 3; ++mu)
                for (int a = 0; a < 3; ++a)
                {
                    assert_close(r_native.wing_mu[iw](mu, a),
                                 native_df.get_wing_auxiliary()[iw](mu, a), 1.0e-11);
                    assert_close(r_native_rep.wing_mu[iw](mu, a), r_native.wing_mu[iw](mu, a),
                                 1.0e-12);
                }
    }

    // 2. Convergence and exact D2h diagonal tensor preservation vs dense 18^3 reference.
    RefinedOpticsSettings s_dense;
    s_dense.base_factor = 6;
    s_dense.refine_depth = 0;
    const auto r_dense = evaluate_refined_qsgw_headwing(
        mf, hr_vec, ao_ops, pbc, &sym, basis_wfc, basis_aux, cs_dist_ptr, freqs, mpi_comm_global_h,
        false, s_dense);

    RefinedOpticsSettings s_adapt;
    s_adapt.base_factor = 2;
    s_adapt.refine_depth = 2;
    s_adapt.refine_tol = 1.0e-2;
    const auto r_adapt = evaluate_refined_qsgw_headwing(
        mf, hr_vec, ao_ops, pbc, &sym, basis_wfc, basis_aux, cs_dist_ptr, freqs, mpi_comm_global_h,
        test_wing, s_adapt);

    assert(std::abs(r_adapt.weight_sum - 1.0) < 1.0e-13);
    assert(r_adapt.levels_executed >= 1);
    assert(r_adapt.total_points < r_dense.total_points);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            if (a != b) assert(std::abs(r_adapt.head[0](a, b)) < 1.0e-12);

    auto trace3 = [](const Matz& h)
    { return (h(0, 0).real() + h(1, 1).real() + h(2, 2).real()) / 3.0; };
    const double h_coarse = trace3(r_native.head[0]);
    const double h_adapt = trace3(r_adapt.head[0]);
    const double h_dense = trace3(r_dense.head[0]);
    assert(std::abs(h_coarse - h_dense) > 1.0e-3);
    assert(std::abs(h_adapt - h_dense) < 0.05 * std::abs(h_coarse - h_dense));

    // 3. Unwrapped vs folded LRI distinction at off-mesh k-points (period=2 mesh):
    //    R=(0,0,0) and R=(2,0,0) have identical native 2x2x2 wing, but distinct base=2 wing.
#ifdef LIBRPA_USE_LIBRI
    {
        const auto pbc2 = make_pbc({4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0}, 2, 2, 2);
        const int nk2 = static_cast<int>(pbc2.kfrac_list.size());
        HeadwingAoOperators ao2 = ao_ops;
        ao2.position[0][{0, 0, 0}] = make_mat(0.0, 0.35, 0.35, 0.0);
        MeanField mf2(1, nk2, 2, 2, 1);
        for (int ik = 0; ik < nk2; ++ik)
        {
            const auto solved =
                solve_localized_velocity(hr, ao2, pbc2.kfrac_list[ik], pbc2.latvec);
            mf2.get_eigenvals()[0](ik, 0) = solved.eigenvalues_ha[0];
            mf2.get_eigenvals()[0](ik, 1) = solved.eigenvalues_ha[1];
            mf2.get_weight()[0](ik, 0) = 2.0 / static_cast<double>(nk2);
            mf2.get_weight()[0](ik, 1) = 0.0;
        }
        Cs_LRI cs_unwrapped;
        Cs_LRI cs_folded;
        cs_unwrapped.use_libri = true;
        cs_folded.use_libri = true;
        double vals_sum[12];
        for (int i = 0; i < 12; ++i) vals_sum[i] = vals0[i] + vals1[i];
        cs_unwrapped.data_libri[0][{0, {0, 0, 0}}] = make_blk(vals0);
        cs_unwrapped.data_libri[0][{0, {2, 0, 0}}] = make_blk(vals1);
        cs_folded.data_libri[0][{0, {0, 0, 0}}] = make_blk(vals_sum);

        RefinedOpticsSettings s2_nat;
        s2_nat.base_factor = 1;
        s2_nat.refine_depth = 0;
        s2_nat.cs_is_replicated = true;
        const auto w_unw_nat = evaluate_refined_qsgw_headwing(
            mf2, hr_vec, ao2, pbc2, nullptr, basis_wfc, basis_aux, &cs_unwrapped, freqs,
            mpi_comm_global_h, true, s2_nat);
        const auto w_fld_nat = evaluate_refined_qsgw_headwing(
            mf2, hr_vec, ao2, pbc2, nullptr, basis_wfc, basis_aux, &cs_folded, freqs,
            mpi_comm_global_h, true, s2_nat);
        for (int mu = 0; mu < 3; ++mu)
            for (int a = 0; a < 3; ++a)
                assert_close(w_unw_nat.wing_mu[0](mu, a), w_fld_nat.wing_mu[0](mu, a), 1.0e-12);

        RefinedOpticsSettings s2_fine = s2_nat;
        s2_fine.base_factor = 2;
        const auto w_unw_fine = evaluate_refined_qsgw_headwing(
            mf2, hr_vec, ao2, pbc2, nullptr, basis_wfc, basis_aux, &cs_unwrapped, freqs,
            mpi_comm_global_h, true, s2_fine);
        const auto w_fld_fine = evaluate_refined_qsgw_headwing(
            mf2, hr_vec, ao2, pbc2, nullptr, basis_wfc, basis_aux, &cs_folded, freqs,
            mpi_comm_global_h, true, s2_fine);
        double max_wing_diff = 0.0;
        for (int mu = 0; mu < 3; ++mu)
            for (int a = 0; a < 3; ++a)
                max_wing_diff = std::max(
                    max_wing_diff,
                    std::abs(w_unw_fine.wing_mu[0](mu, a) - w_fld_fine.wing_mu[0](mu, a)));
        assert(max_wing_diff > 1.0e-3);
    }
#endif

    // 4. Spin-polarized insulator with empty minority channel (n_occ = {1, 0}) succeeds,
    //    while a fine-mesh indirect gap closure is rejected collectively.
    {
        MeanField mf_sp(2, nk, 2, 2, 1);
        for (int ik = 0; ik < nk; ++ik)
        {
            mf_sp.get_weight()[0](ik, 0) = 1.0 / static_cast<double>(nk);
            mf_sp.get_weight()[0](ik, 1) = 0.0;
            mf_sp.get_weight()[1](ik, 0) = 0.0;
            mf_sp.get_weight()[1](ik, 1) = 0.0;
        }
        LocalizedMatrix hr_empty_min;
        hr_empty_min[{0, 0, 0}] = make_mat(0.8, 0.0, 0.0, 1.2);
        const auto r_sp = evaluate_refined_qsgw_headwing(
            mf_sp, {hr, hr_empty_min}, ao_ops, pbc, &sym, basis_wfc, basis_aux, nullptr, freqs,
            mpi_comm_global_h, false, s_native);
        assert(r_sp.indirect_gap_ha > 1.0e-3);
        for (int a = 0; a < 3; ++a)
            assert_close(r_sp.head[0](a, a) - cplxdb{1.0, 0.0},
                         0.5 * (r_native.head[0](a, a) - cplxdb{1.0, 0.0}), 1.0e-11);

        // Construct a model with positive direct gap everywhere but negative indirect gap:
        // H(k) = (0.5 * cos(2pi kx)) I + 0.05 sigma_z => VBM(0) = +0.45 > CBM(1/2) = -0.45.
        LocalizedMatrix hr_overlap;
        hr_overlap[{0, 0, 0}] = make_mat(0.05, 0.0, 0.0, -0.05);
        hr_overlap[{1, 0, 0}] = make_mat(0.25, 0.0, 0.0, 0.25);
        hr_overlap[{-1, 0, 0}] = make_mat(0.25, 0.0, 0.0, 0.25);
        bool rejected_indirect = false;
        try
        {
            (void)evaluate_refined_qsgw_headwing(mf, {hr_overlap}, ao_ops, pbc, nullptr, basis_wfc,
                                                 basis_aux, nullptr, freqs, mpi_comm_global_h,
                                                 false, s_native);
        }
        catch (const std::runtime_error& ex)
        {
            rejected_indirect =
                std::string(ex.what()).find("indirect gap") != std::string::npos;
        }
        assert(rejected_indirect);
    }

    // 5. Sheared hexagonal C3 + antiunitary T orbit closure preserves H_xx == H_yy and H_xy == 0,
    //    and non-bijective axis swaps on singleton axes are rejected by exact integer arithmetic.
    {
        const double a_hex = 4.0;
        const auto pbc_hex = make_pbc(
            {a_hex, 0.0, 0.0, -0.5 * a_hex, 0.5 * std::sqrt(3.0) * a_hex, 0.0, 0.0, 0.0, 6.0},
            3, 3, 2);
        const int nk_hex = static_cast<int>(pbc_hex.kfrac_list.size());
        LocalizedMatrix hr_hex;
        const double h_m0 = 0.02 + 3.0 * 0.20 + 0.06;
        const double h_w0 = 0.008 + 3.0 * 0.08;
        hr_hex[{0, 0, 0}] = make_mat(h_m0, h_w0, h_w0, -h_m0);
        for (const auto& R : std::vector<Vector3_Order<int>>{
                 {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {1, 1, 0}, {-1, -1, 0}})
            hr_hex[R] = make_mat(-0.10, -0.04, -0.04, 0.10);
        hr_hex[{0, 0, 1}] = make_mat(-0.03, 0.0, 0.0, 0.03);
        hr_hex[{0, 0, -1}] = make_mat(-0.03, 0.0, 0.0, 0.03);

        SymmetryContext sym_hex;
        std::vector<SpaceGroupSymOp> hex_ops;
        SpaceGroupSymOp id_op;
        id_op.rotation = librpa_int::Matrix3::IDENTITY;
        id_op.use_row_convention = true;
        SpaceGroupSymOp c3_op;
        c3_op.rotation = librpa_int::Matrix3(0, 1, 0, -1, -1, 0, 0, 0, 1);
        c3_op.use_row_convention = true;
        SpaceGroupSymOp c3inv_op;
        c3inv_op.rotation = librpa_int::Matrix3(-1, -1, 0, 1, 0, 0, 0, 0, 1);
        c3inv_op.use_row_convention = true;
        hex_ops = {id_op, c3_op, c3inv_op};
        sym_hex.set_rspace_operations(hex_ops);
        std::vector<SymmetrySpinOperation> hex_spin_ops;
        for (int sid = 0; sid < 3; ++sid)
        {
            SymmetrySpinOperation u;
            u.spatial_id = sid;
            u.antiunitary = false;
            hex_spin_ops.push_back(u);
            SymmetrySpinOperation au;
            au.spatial_id = sid;
            au.antiunitary = true;
            hex_spin_ops.push_back(au);
        }
        sym_hex.spin_operations = hex_spin_ops;
        sym_hex.set_available();

        MeanField mf_hex(1, nk_hex, 2, 2, 1);
        for (int ik = 0; ik < nk_hex; ++ik)
        {
            mf_hex.get_weight()[0](ik, 0) = 2.0 / static_cast<double>(nk_hex);
            mf_hex.get_weight()[0](ik, 1) = 0.0;
        }
        RefinedOpticsSettings s_hex;
        s_hex.base_factor = 2;
        s_hex.refine_depth = 1;
        s_hex.refine_tol = 1.0e-3;
        const auto r_hex = evaluate_refined_qsgw_headwing(
            mf_hex, {hr_hex}, ao_ops, pbc_hex, &sym_hex, basis_wfc, basis_aux, nullptr, freqs,
            mpi_comm_global_h, false, s_hex);
        assert(std::abs(r_hex.weight_sum - 1.0) < 1.0e-13);
        assert_close(r_hex.head[0](0, 0), r_hex.head[0](1, 1), 1.0e-11);
        assert(std::abs(r_hex.head[0](0, 1)) < 1.0e-11);

        // Singleton-axis x<->y swap on (4, 1, 1) must be rejected cleanly without corrupting weights.
        const auto pbc_1d = make_pbc({4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0}, 4, 1, 1);
        SymmetryContext sym_swap;
        SpaceGroupSymOp swap_op;
        swap_op.rotation = librpa_int::Matrix3(0, 1, 0, 1, 0, 0, 0, 0, 1);
        swap_op.use_row_convention = true;
        sym_swap.set_rspace_operations({id_op, swap_op});
        sym_swap.set_available();
        MeanField mf_1d(1, 4, 2, 2, 1);
        for (int ik = 0; ik < 4; ++ik)
        {
            mf_1d.get_weight()[0](ik, 0) = 2.0 / 4.0;
            mf_1d.get_weight()[0](ik, 1) = 0.0;
        }
        RefinedOpticsSettings s_1d;
        s_1d.base_factor = 2;
        s_1d.refine_depth = 1;
        s_1d.refine_tol = 1.0e-3;
        const auto r_1d_sym = evaluate_refined_qsgw_headwing(
            mf_1d, hr_vec, ao_ops, pbc_1d, &sym_swap, basis_wfc, basis_aux, nullptr, freqs,
            mpi_comm_global_h, false, s_1d);
        const auto r_1d_nosym = evaluate_refined_qsgw_headwing(
            mf_1d, hr_vec, ao_ops, pbc_1d, nullptr, basis_wfc, basis_aux, nullptr, freqs,
            mpi_comm_global_h, false, s_1d);
        assert_close(r_1d_sym.head[0](0, 0), r_1d_nosym.head[0](0, 0), 1.0e-12);
    }

    // 6. Install refined head/wing into diele_func with Voronoi Gamma-cell quadrature
    //    and verify dynamic gamma_cell_quad switching on the same instance.
    diele_func pre_df(mf, vel, pbc.kfrac_list, basis_wfc, basis_aux, freqs, 2, 2, 1, 3, pbc,
                      mpi_comm_global_h, blacs_h, false, nullptr, nullptr);
    if (librpa_int::has_voronoi_gamma_cell_quadrature())
        pre_df.set_gamma_cell_quad(LIBRPA_GAMMA_QUAD_VORONOI);
    pre_df.set_precomputed_headwing(r_adapt.head, r_adapt.wing_mu, test_wing);
    assert(pre_df.has_wing() == test_wing);
    assert(std::abs(pre_df.get_head_vec()[0] - h_adapt) < 1.0e-12);
    pre_df.set_gamma_cell_quad(LIBRPA_GAMMA_QUAD_LEBEDEV_RAW);
    assert(pre_df.effective_gamma_cell_quad() == LIBRPA_GAMMA_QUAD_LEBEDEV_RAW);
    pre_df.set_gamma_cell_quad(LIBRPA_GAMMA_QUAD_LEBEDEV_NORM);
    assert(pre_df.effective_gamma_cell_quad() == LIBRPA_GAMMA_QUAD_LEBEDEV_NORM);
    blacs_h.exit();
}

}  // namespace

int main(int argc, char* argv[])
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    init_global_mpi(MPI_COMM_WORLD);
    init_global_io();

    test_distributed_velocity_basis_alignment();
    test_collective_offdiag_zero_mode_setter();
    test_refined_hr_optics_equivalence_convergence_and_voronoi();

    finalize_global_io();
    finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
