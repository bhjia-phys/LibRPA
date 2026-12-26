#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <chrono>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "../core/qsgw/checkpoint.h"
#include "../core/qsgw/effective_hamiltonian.h"
#include "../core/qsgw/hamiltonian_mixing.h"
#include "../core/qsgw/task.h"

using librpa_int::cplxdb;
using librpa_int::Matz;
using librpa_int::qsgw::assemble_effective_hamiltonian;
using librpa_int::qsgw::build_reference_hamiltonian;
using librpa_int::qsgw::SpinKMatrixMap;

namespace
{

template <typename Function>
std::string exception_message(Function&& function)
{
    try
    {
        function();
    }
    catch (const std::exception& error)
    {
        return error.what();
    }
    assert(false);
    return {};
}

Matz hermitian(const double diagonal0, const double diagonal1, const cplxdb off_diagonal,
               const librpa_int::MAJOR major = librpa_int::MAJOR::ROW)
{
    Matz result(2, 2, major);
    result(0, 0) = diagonal0;
    result(1, 1) = diagonal1;
    result(0, 1) = off_diagonal;
    result(1, 0) = std::conj(off_diagonal);
    return result;
}

SpinKMatrixMap one_block(const Matz& value)
{
    SpinKMatrixMap result;
    result[0][0] = value.copy();
    return result;
}

void assert_close(const cplxdb actual, const cplxdb expected, const double tolerance = 1.0e-13)
{
    assert(std::abs(actual - expected) < tolerance);
}

void test_qsgw_formula()
{
    const auto hks = one_block(hermitian(1.0, 2.0, {0.1, -0.2}, librpa_int::MAJOR::ROW));
    const auto vxc = one_block(hermitian(0.3, 0.4, {-0.2, 0.1}, librpa_int::MAJOR::COL));
    const auto exchange = one_block(hermitian(-0.5, -0.6, {0.05, 0.3}, librpa_int::MAJOR::COL));
    const auto correlation = one_block(hermitian(0.2, 0.1, {0.15, -0.1}, librpa_int::MAJOR::ROW));

    const Matz hks_before = hks.at(0).at(0).copy();
    const Matz vxc_before = vxc.at(0).at(0).copy();
    const Matz exchange_before = exchange.at(0).at(0).copy();
    const Matz correlation_before = correlation.at(0).at(0).copy();
    Matz expected(2, 2);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            expected(row, column) = hks.at(0).at(0)(row, column) - vxc.at(0).at(0)(row, column) +
                                    exchange.at(0).at(0)(row, column) +
                                    correlation.at(0).at(0)(row, column);
        }
    }

    const auto result = assemble_effective_hamiltonian(hks, vxc, exchange, correlation);
    const auto& matrix = result.at(0).at(0);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(matrix(row, column), expected(row, column));
            assert_close(hks.at(0).at(0)(row, column), hks_before(row, column));
            assert_close(vxc.at(0).at(0)(row, column), vxc_before(row, column));
            assert_close(exchange.at(0).at(0)(row, column), exchange_before(row, column));
            assert_close(correlation.at(0).at(0)(row, column), correlation_before(row, column));
        }
    }
}

void test_nonhermitian_components_use_the_legacy_upper_triangle()
{
    const auto valid = one_block(hermitian(1.0, 2.0, {0.0, 0.0}));
    auto exchange = one_block(hermitian(-0.5, -0.6, {0.05, 0.3}));
    exchange.at(0).at(0)(0, 0) += cplxdb(0.0, 4.0e-7);
    exchange.at(0).at(0)(1, 0) += cplxdb(0.0, 2.5e-7);

    librpa_int::qsgw::HermiticityResidual skew;
    const auto result = assemble_effective_hamiltonian(valid, valid, exchange, valid, nullptr, &skew);
    assert_close(skew.maximum_ha, 8.0e-7);
    assert(skew.row == 0 && skew.column == 0);
    const auto& matrix = result.at(0).at(0);
    assert_close(matrix(0, 0), cplxdb(0.5, 0.0));
    assert_close(matrix(0, 1), cplxdb(0.05, 0.3));
    assert_close(matrix(1, 0), std::conj(matrix(0, 1)));
}

void test_reference_hamiltonian_is_the_initial_eigenvalue_diagonal()
{
    librpa_int::MeanField reference(1, 2, 3, 1, 1);
    for (int kpoint = 0; kpoint < 2; ++kpoint)
    {
        for (int band = 0; band < 3; ++band)
        {
            reference.get_eigenvals()[0](kpoint, band) = 10.0 * kpoint + band + 0.25;
        }
    }
    const auto result = build_reference_hamiltonian(reference);
    for (int kpoint = 0; kpoint < 2; ++kpoint)
    {
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
                const cplxdb expected =
                    row == column ? cplxdb(10.0 * kpoint + row + 0.25, 0.0) : cplxdb(0.0, 0.0);
                assert_close(result.at(0).at(kpoint)(row, column), expected);
            }
        }
    }
}

void test_nonzero_hartree_feedback_and_qp_subtraction()
{
    const auto h0 = one_block(hermitian(-0.8, 0.6, {0.0, 0.0}));
    const auto vxc = one_block(hermitian(-0.2, -0.1, {0.03, 0.02}));
    const auto sx = one_block(hermitian(-0.4, -0.3, {0.08, -0.06}));
    const auto sc = one_block(hermitian(0.05, 0.12, {-0.02, 0.04}));
    const auto dh = one_block(hermitian(0.17, -0.09, {0.07, 0.13}, librpa_int::MAJOR::COL));
    const auto initial_dh = dh.at(0).at(0).copy();
    const auto updated = assemble_effective_hamiltonian(h0, vxc, sx, sc, &dh);
    const auto subtract = librpa_int::qsgw::build_qp_static_subtraction(updated, h0, vxc, &dh);
    for (int i = 0; i != 2; ++i)
        for (int j = 0; j != 2; ++j)
        {
            assert_close(updated.at(0).at(0)(i, j),
                         h0.at(0).at(0)(i, j) - vxc.at(0).at(0)(i, j) + sx.at(0).at(0)(i, j) +
                             sc.at(0).at(0)(i, j) + dh.at(0).at(0)(i, j));
            // A QP correction must retain the explicit Hartree already in H_live.
            assert_close(subtract.at(0).at(0)(i, j), sx.at(0).at(0)(i, j) + sc.at(0).at(0)(i, j));
            assert_close(dh.at(0).at(0)(i, j), initial_dh(i, j));
        }
    // Mixing/cuts can change the entering H independently. Subtract the actual
    // entering static part, rather than reconstructing it from the latest GW build.
    auto entering = one_block(hermitian(-0.51, 0.72, {-0.02, 0.11}));
    const auto actual = librpa_int::qsgw::build_qp_static_subtraction(entering, h0, vxc, &dh);
    for (int i = 0; i != 2; ++i)
        for (int j = 0; j != 2; ++j)
            assert_close(actual.at(0).at(0)(i, j),
                         entering.at(0).at(0)(i, j) - h0.at(0).at(0)(i, j) + vxc.at(0).at(0)(i, j) -
                             dh.at(0).at(0)(i, j));
}

void test_hartree_restart_preserves_dft_reference_and_live_operator()
{
#ifdef LIBRPA_USE_LIBRI
    using namespace librpa_int;
    using namespace librpa_int::qsgw;
    MeanField reference(1, 1, 2, 2, 1);
    reference.get_efermi() = -0.15;
    reference.get_eigenvals()[0](0, 0) = -0.8;
    reference.get_eigenvals()[0](0, 1) = 0.6;
    reference.get_weight()[0](0, 0) = 2.0;
    reference.get_eigenvectors()[0][0][0] = ComplexMatrix(2, 2);
    reference.get_eigenvectors()[0][0][0](0, 0) = 1.0;
    reference.get_eigenvectors()[0][0][0](1, 1) = 1.0;
    MeanField live = reference;
    live.get_eigenvectors()[0][0][0](0, 0) = 0.8;
    live.get_eigenvectors()[0][0][0](0, 1) = cplxdb(0.0, 0.6);
    live.get_eigenvectors()[0][0][0](1, 0) = cplxdb(0.0, 0.6);
    live.get_eigenvectors()[0][0][0](1, 1) = 0.8;
    live.get_weight()[0](0, 0) = 1.2;
    live.get_weight()[0](0, 1) = 0.8;
    live.get_eigenvals()[0](0, 0) = -0.51;
    live.get_eigenvals()[0](0, 1) = 0.72;
    const auto vxc = one_block(hermitian(-0.2, -0.1, {0.03, 0.02}));
    const auto entering = one_block(hermitian(-0.51, 0.72, {-0.02, 0.11}));
    SpinKMatrixMap empty;
    const std::vector<Vector3_Order<double>> points{{0.0, 0.0, 0.0}}, no_points;
    const std::vector<double> weights{1.0};
    Matz metric(1, 1);
    metric(0, 0) = 1.7;
    Cs_LRI raw;
    raw.use_libri = true;
    RI::Tensor<double> c({1, 2, 2});
    c(0, 0, 0) = 0.3;
    c(0, 0, 1) = -0.11;
    c(0, 1, 1) = 0.21;
    raw.data_libri[0][{0, {3, 0, 0}}] = c;
    CheckpointContext context{reference, nullptr, points, no_points, weights, vxc, empty,
                              0,         2,       0.0,    1.0,       8,       0};
    context.hartree_coulomb_q0 = &metric;
    context.hartree_cs_raw = &raw;
    IterationSummary summary;
    summary.iteration = 2;
    summary.electron_count = 2.0;
    const auto path =
        std::filesystem::temp_directory_path() /
        ("librpa-qsgw-hartree-control-" +
         std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count()) +
         ".bin");
    write_qsgw_checkpoint(path.string(), context, summary, live, nullptr, entering, empty);
    MeanField restored = reference;
    SpinKMatrixMap restored_h, unused;
    const auto restored_summary =
        read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
    for (bool projected : {false, true})
    {
        context.soc_sector_projection = projected;
        write_qsgw_checkpoint(path.string(), context, summary, live, nullptr, entering, empty);
        read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
        context.soc_sector_projection = !projected;
        bool mismatch = false;
        try { read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused); }
        catch (const std::runtime_error& e)
        {
            mismatch = std::string(e.what()).find("SOC sector projection") != std::string::npos;
        }
        assert(mismatch);
    }
    context.soc_sector_projection = false;
    // Static checkpoints carry no frequency-grid payload: reject nfreq changes
    // by default, and allow them only under the explicit opt-in override while
    // keeping all other context checks strict.
    write_qsgw_checkpoint(path.string(), context, summary, live, nullptr, entering, empty);
    context.nfreq = 12;
    ::unsetenv("LIBRPA_QSGW_ALLOW_RESTART_NFREQ_CHANGE");
    assert(!exception_message([&]() {
        read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
    }).empty());
    ::setenv("LIBRPA_QSGW_ALLOW_RESTART_NFREQ_CHANGE", "1", 1);
    const auto nfreq_override_summary =
        read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
    assert(nfreq_override_summary.iteration == 2);
    context.head_mode = 3;
    assert(!exception_message([&]() {
        read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
    }).empty());
    ::unsetenv("LIBRPA_QSGW_ALLOW_RESTART_NFREQ_CHANGE");
    context.head_mode = 0;
    context.nfreq = 8;
    // Static checkpoints also carry no Pulay/DIIS history: reject mixing_beta
    // changes by default, and allow them only under explicit opt-in override.
    const double saved_beta = context.mixing_beta;
    context.mixing_beta = 0.8;
    ::unsetenv("LIBRPA_QSGW_ALLOW_RESTART_BETA_CHANGE");
    assert(!exception_message([&]() {
        read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
    }).empty());
    ::setenv("LIBRPA_QSGW_ALLOW_RESTART_BETA_CHANGE", "1", 1);
    const auto beta_override_summary =
        read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
    assert(beta_override_summary.iteration == 2);
    context.head_mode = 3;
    assert(!exception_message([&]() {
        read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
    }).empty());
    ::unsetenv("LIBRPA_QSGW_ALLOW_RESTART_BETA_CHANGE");
    context.head_mode = 0;
    context.mixing_beta = saved_beta;
    // Live-eigenbasis flag: roundtrip must match, iteration > 1 mismatch must be rejected,
    // and fixed_reference iteration 1 (U = I) may continue under live_eigenbasis.
    context.live_eigenbasis = true;
    write_qsgw_checkpoint(path.string(), context, summary, live, nullptr, entering, empty);
    assert(read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused)
               .iteration == 2);
    context.live_eigenbasis = false;
    assert(exception_message([&]() {
               read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
           }).find("staticization basis") != std::string::npos);
    write_qsgw_checkpoint(path.string(), context, summary, live, nullptr, entering, empty);
    context.live_eigenbasis = true;
    assert(exception_message([&]() {
               read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
           }).find("staticization basis") != std::string::npos);
    IterationSummary iter1 = summary;
    iter1.iteration = 1;
    context.live_eigenbasis = false;
    write_qsgw_checkpoint(path.string(), context, iter1, live, nullptr, entering, empty);
    context.live_eigenbasis = true;
    assert(read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused)
               .iteration == 1);
    write_qsgw_checkpoint(path.string(), context, iter1, live, nullptr, entering, empty);
    context.live_eigenbasis = false;
    assert(exception_message([&]() {
               read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
           }).find("staticization basis") != std::string::npos);
    // Hamiltonian symmetrization flag: same roundtrip and iteration-1 continuation contract.
    context.symmetrize_hamiltonian = true;
    write_qsgw_checkpoint(path.string(), context, summary, live, nullptr, entering, empty);
    assert(read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused)
               .iteration == 2);
    context.symmetrize_hamiltonian = false;
    assert(exception_message([&]() {
               read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
           }).find("Hamiltonian symmetrization") != std::string::npos);
    write_qsgw_checkpoint(path.string(), context, iter1, live, nullptr, entering, empty);
    context.symmetrize_hamiltonian = true;
    assert(read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused)
               .iteration == 1);
    context.symmetrize_hamiltonian = false;
    // Optical quadrature / fine-k context: non-default settings are persisted and
    // checked strictly unless LIBRPA_QSGW_ALLOW_RESTART_OPTICS_CHANGE=1 is set.
    context.head_mode = 4;
    context.gamma_cell_quad = LIBRPA_GAMMA_QUAD_VORONOI;
    context.optics_k_base_factor = 2;
    context.optics_k_refine_depth = 2;
    context.optics_k_refine_tol = 5.0e-4;
    write_qsgw_checkpoint(path.string(), context, summary, live, nullptr, entering, empty);
    assert(read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused)
               .iteration == 2);
    context.optics_k_base_factor = 1;
    ::unsetenv("LIBRPA_QSGW_ALLOW_RESTART_OPTICS_CHANGE");
    assert(exception_message([&]() {
               read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused);
           }).find("optical quadrature") != std::string::npos);
    ::setenv("LIBRPA_QSGW_ALLOW_RESTART_OPTICS_CHANGE", "1", 1);
    assert(read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h, unused)
               .iteration == 2);
    ::unsetenv("LIBRPA_QSGW_ALLOW_RESTART_OPTICS_CHANGE");
    context.head_mode = 0;
    context.gamma_cell_quad = LIBRPA_GAMMA_QUAD_LEBEDEV_NORM;
    context.optics_k_base_factor = 1;
    context.optics_k_refine_depth = 0;
    context.optics_k_refine_tol = 1.0e-3;
    std::filesystem::remove(path);
    assert(restored_summary.iteration == 2);
    assert_close(reference.get_weight()[0](0, 0), 2.0);
    assert_close(reference.get_eigenvectors().at(0).at(0).at(0)(0, 1), 0.0);
    for (int i = 0; i != 2; ++i)
    {
        assert_close(restored.get_weight()[0](0, i), live.get_weight()[0](0, i));
        for (int j = 0; j != 2; ++j)
        {
            assert_close(restored.get_eigenvectors().at(0).at(0).at(0)(i, j),
                         live.get_eigenvectors().at(0).at(0).at(0)(i, j));
            assert_close(restored_h.at(0).at(0)(i, j), entering.at(0).at(0)(i, j));
        }
    }

    // Identical k samples with distinct real-space derivatives must never
    // share a current-HR checkpoint. Test both cut versions with Hartree on.
    const Vector3_Order<int> origin(0, 0, 0), period(1, 1, 1);
    const Matrix3 lattice = Matrix3::IDENTITY;
    HeadwingAoOperators operators;
    operators.dimension = 2;
    operators.overlap.emplace(origin, hermitian(1.0, 1.0, {}));
    operators.native_dft_hamiltonian.resize(1);
    operators.native_dft_hamiltonian[0].emplace(origin, hermitian(-0.8, 0.6, {}));
    for (auto& p : operators.position) p.emplace(origin, hermitian(0., 0., {}));
    std::vector<Vector3_Order<double>> centers{{0., 0., 0.}, {0.5, 0., 0.}};
    context.hartree_inner = true;
    context.head_mode = 3;
    context.velocity_mode = "current_hr";
    context.velocity_period = &period;
    context.velocity_lattice = &lattice;
    context.ao_operators = &operators;
    for (int cut : {0, 1})
        for (bool with_centers : {false, true})
        {
            context.cut_mode = cut;
            context.cut_shift_ha = cut ? 0.07 : 0.;
            context.velocity_centers = with_centers ? &centers : nullptr;
            write_qsgw_checkpoint(path.string(), context, summary, live, nullptr, entering, empty);
            auto restore = [&]()
            {
                return read_qsgw_checkpoint(path.string(), context, restored, nullptr, restored_h,
                                             unused);
            };
            assert(restore().iteration == 2);
            if (with_centers)
            {
                centers[1].x += 0.01;
                assert(!exception_message(restore).empty());
                centers[1].x = 0.5;
            }
            context.velocity_centers = with_centers ? nullptr : &centers;
            assert(exception_message(restore).find("velocity convention") != std::string::npos);
            std::filesystem::remove(path);
        }

    // A thermal restart must restore the live mu on both channels, while
    // retaining the input temperature and immutable reference on each grid.
    reference.set_fermi_dirac_reference(
        make_fermi_dirac_reference(0.025, reference.get_efermi(), 2.0, 1.0e-10));
    live.get_efermi() = 0.1;
    live.set_fermi_dirac_reference(
        make_fermi_dirac_reference(0.025, live.get_efermi(), 2.0, 1.0e-10));
    MeanField band_reference = reference, band_live = live, band_restored = band_reference;
    band_live.get_weight()[0](0, 0) = 1.1;
    CheckpointContext thermal{reference, &band_reference, points, points, weights,
                              vxc, vxc, 0, 2, 0.0, 1.0, 2, 0};
    const auto transform = ThermalGWTransform::from_quadrature(
        40.0, {10.0, 30.0}, {20.0, 20.0}, {0, 1}, {-1, 0, 1});
    thermal.thermal_transform = &transform;
    TFGrids response(2);
    response.generate_finite_beta_matsubara(4, 40.0);
    thermal.thermal_response = &response;
    write_qsgw_checkpoint(path.string(), thermal, summary, live, &band_live, entering, entering);
    auto restore = [&]()
    {
        return read_qsgw_checkpoint(path.string(), thermal, restored, &band_restored, restored_h,
                                     unused);
    };
    assert(restore().iteration == 2);
    assert_close(restored.get_fermi_dirac_reference().chemical_potential_ha, live.get_efermi());
    assert_close(band_restored.get_fermi_dirac_reference().chemical_potential_ha, live.get_efermi());
    assert_close(band_restored.get_fermi_dirac_reference().kbt_ha, 0.025);
    assert_close(band_restored.get_weight()[0](0, 0), 1.1);
    // Same nfreq/ntau and beta, distinct Matsubara modes or coefficients.
    const auto changed_grid = ThermalGWTransform::from_quadrature(
        40.0, {10.0, 30.0}, {20.0, 20.0}, {0, 1}, {-1, 0, 2});
    const auto changed_weights = ThermalGWTransform::from_quadrature(
        40.0, {10.0, 30.0}, {19.0, 21.0}, {0, 1}, {-1, 0, 1});
    for (const auto* changed : {&changed_grid, &changed_weights})
    {
        thermal.thermal_transform = changed;
        assert(exception_message(restore).find("GW transform") != std::string::npos);
    }
    thermal.thermal_transform = &transform;

    // The response and GW transforms are independent. Reject a change of
    // default ntau, or just one custom time, coefficient or sparse weight.
    const auto reject_response = [&]()
    {
        assert(exception_message(restore).find("response grid") != std::string::npos);
    };
    TFGrids custom(2);
    custom.generate_finite_beta_matsubara(6, 40.0);
    thermal.thermal_response = &custom;
    reject_response();
    auto times = response.get_time_nodes();
    auto matrix = response.get_fourier_t2f();
    custom.set_finite_beta_time_grid(times, 40.0, matrix);
    assert(restore().iteration == 2);
    times[0] += 0.1;
    custom.set_finite_beta_time_grid(times, 40.0, matrix);
    reject_response();
    times = response.get_time_nodes();
    matrix(1, 2) += cplxdb(0.0, 0.01);
    custom.set_finite_beta_time_grid(times, 40.0, matrix);
    reject_response();
    custom.set_finite_beta_rpa_grid(times, 40.0, {0, 1}, {0.0125, 0.025}, matrix);
    write_qsgw_checkpoint(path.string(), thermal, summary, live, &band_live, entering, entering);
    assert(restore().iteration == 2);
    custom.set_finite_beta_rpa_grid(times, 40.0, {0, 1}, {0.0125, 0.026}, matrix);
    reject_response();
    custom.set_finite_beta_rpa_grid(times, 40.0, {0, 2}, {0.0125, 0.025}, matrix);
    reject_response();
    custom.set_finite_beta_rpa_grid(times, 40.0, {0, 1}, {0.0125, 0.025}, matrix);
    reference.set_fermi_dirac_reference(
        make_fermi_dirac_reference(0.05, reference.get_efermi(), 2.0, 1.0e-10));
    assert(!exception_message(restore).empty());
    reference.clear_fermi_dirac_reference();
    assert(exception_message(restore).find("occupation model") != std::string::npos);
    std::filesystem::remove(path);
#endif
}

void test_fixed_basis_pulay_mixer()
{
    using librpa_int::qsgw::FixedBasisPulayMixer;
    using librpa_int::qsgw::measure_spin_k_hamiltonian_residual;
    using librpa_int::qsgw::mix_spin_k_hamiltonian;

    // Multi-k Hermitian fixed-point problem with spectral radius 0.68
    // mirroring the slow geometric decay of unmixed 2D QSGW, plus a band path.
    const auto make_hermitian3 = [](double d0, double d1, double d2, cplxdb a01, cplxdb a02, cplxdb a12)
    {
        Matz m(3, 3, librpa_int::MAJOR::ROW);
        m(0, 0) = d0;
        m(1, 1) = d1;
        m(2, 2) = d2;
        m(0, 1) = a01;
        m(1, 0) = std::conj(a01);
        m(0, 2) = a02;
        m(2, 0) = std::conj(a02);
        m(1, 2) = a12;
        m(2, 1) = std::conj(a12);
        return m;
    };

    SpinKMatrixMap target_grid, init_grid, target_band, init_band;
    for (int s = 0; s < 2; ++s)
    {
        for (int k = 0; k < 3; ++k)
        {
            const double p = 0.25 * (s + 1) + 0.1 * k;
            target_grid[s][k] = make_hermitian3(
                -0.8 + p, 0.3 + 0.5 * p, 1.1 - 0.2 * p,
                {0.08 * (k + 1), -0.05 * (s + 1)},
                {-0.04, 0.06 * (k + 1)},
                {0.03 * (s + 1), 0.02 * (k + 1)});
            init_grid[s][k] = make_hermitian3(
                -0.5 + p, 0.7 + 0.5 * p, 0.6 - 0.2 * p,
                {0.25, 0.15}, {-0.15, -0.08}, {-0.12, 0.09});
        }
        for (int k = 0; k < 2; ++k)
        {
            const double p = 0.15 * (s + 1) + 0.2 * k;
            target_band[s][k] = make_hermitian3(
                -0.6 + p, 0.4 + p, 0.9 - p,
                {0.05, 0.07 * (k + 1)}, {-0.03, 0.04}, {0.06, -0.02});
            init_band[s][k] = make_hermitian3(
                -0.2 + p, 0.9 + p, 0.4 - p,
                {-0.18, 0.11}, {0.09, -0.14}, {0.10, 0.05});
        }
    }

    // Contraction F(H) = H* + Lambda(H - H*) with distinct real eigenvalues
    // {0.68, 0.42, -0.25} across diagonal and off-diagonal modes.
    const auto apply_map = [](const SpinKMatrixMap& h, const SpinKMatrixMap& h_star)
    {
        SpinKMatrixMap out;
        for (const auto& [s, by_k] : h)
        {
            for (const auto& [k, m] : by_k)
            {
                const auto& star = h_star.at(s).at(k);
                Matz res(3, 3, librpa_int::MAJOR::ROW);
                for (int r = 0; r < 3; ++r)
                {
                    for (int c = 0; c < 3; ++c)
                    {
                        const double lam = (r == c) ? (r == 0 ? 0.68 : (r == 1 ? 0.42 : -0.25))
                                                    : 0.61;
                        res(r, c) = star(r, c) + lam * (m(r, c) - star(r, c));
                    }
                }
                out[s][k] = std::move(res);
            }
        }
        return out;
    };

    // Count Picard iterations needed to reach residual < 1e-8.
    SpinKMatrixMap picard = init_grid;
    int picard_iters = 0;
    for (int it = 1; it <= 60; ++it)
    {
        const auto raw = apply_map(picard, target_grid);
        if (measure_spin_k_hamiltonian_residual(raw, picard).maximum < 1.0e-8)
        {
            picard_iters = it;
            break;
        }
        picard = mix_spin_k_hamiltonian(picard, raw, 1.0);
    }
    assert(picard_iters > 25);

    // Pulay/DIIS with beta=0.8 must converge far faster to the exact same fixed point
    // on both grid and band channels, maintaining exact Hermiticity at every step.
    FixedBasisPulayMixer pulay(0.8, 6);
    SpinKMatrixMap cur_grid = init_grid;
    SpinKMatrixMap cur_band = init_band;
    int pulay_iters = 0;
    for (int it = 1; it <= 20; ++it)
    {
        const auto raw_grid = apply_map(cur_grid, target_grid);
        const auto raw_band = apply_map(cur_band, target_band);
        const double res_max = measure_spin_k_hamiltonian_residual(raw_grid, cur_grid).maximum;
        SpinKMatrixMap next_band;
        cur_grid = pulay.advance(cur_grid, raw_grid, &cur_band, &raw_band, &next_band);
        cur_band = std::move(next_band);
        for (const auto* map_ptr : {&cur_grid, &cur_band})
        {
            for (const auto& [s, by_k] : *map_ptr)
                for (const auto& [k, m] : by_k)
                    for (int r = 0; r < 3; ++r)
                    {
                        assert(m(r, r).imag() == 0.0);
                        for (int c = r + 1; c < 3; ++c)
                            assert_close(m(r, c), std::conj(m(c, r)), 1.0e-15);
                    }
        }
        if (res_max < 1.0e-8)
        {
            pulay_iters = it;
            break;
        }
    }
    assert(pulay_iters > 0 && pulay_iters <= 8);
    assert(measure_spin_k_hamiltonian_residual(cur_grid, target_grid).maximum < 1.0e-10);
    assert(measure_spin_k_hamiltonian_residual(cur_band, target_band).maximum < 1.0e-10);

    // Residual blowup must reset history cleanly.
    SpinKMatrixMap blown = target_grid;
    blown[0][0](0, 0) += 50.0;
    pulay.advance(target_grid, blown);
    assert(pulay.history_size() == 1);
    assert(pulay.last_weights().size() == 1 && std::abs(pulay.last_weights()[0] - 1.0) < 1.0e-15);

    // Changing the shifted-cut active window must also reset Pulay history.
    FixedBasisPulayMixer windowed(0.8, 6);
    const auto step1 = apply_map(init_grid, target_grid);
    const auto m1 = windowed.advance(init_grid, step1, nullptr, nullptr, nullptr, {2, 2});
    assert(windowed.history_size() == 1);
    const auto step2 = apply_map(m1, target_grid);
    const auto m2 = windowed.advance(m1, step2, nullptr, nullptr, nullptr, {2, 2});
    assert(windowed.history_size() == 2);
    const auto step3 = apply_map(m2, target_grid);
    windowed.advance(m2, step3, nullptr, nullptr, nullptr, {3, 2});
    assert(windowed.history_size() == 1);
    assert(windowed.last_weights().size() == 1 &&
           std::abs(windowed.last_weights()[0] - 1.0) < 1.0e-15);

    // Invalid beta and partial band arguments must be rejected.
    assert(!exception_message([&] { FixedBasisPulayMixer invalid(0.0); }).empty());
    assert(!exception_message([&] { FixedBasisPulayMixer invalid(1.5); }).empty());
    assert(!exception_message([&] { pulay.advance(init_grid, target_grid, &init_band); }).empty());

    // Strict k-pair dump index parser checks.
    using librpa_int::qsgw::parse_qsgw_dump_kpair_spec;
    assert((parse_qsgw_dump_kpair_spec("82,502", 512) == std::vector<int>{82, 502}));
    assert((parse_qsgw_dump_kpair_spec(" 82 , 502 , 82 ", 512) == std::vector<int>{82, 502}));
    assert(parse_qsgw_dump_kpair_spec("   ,  ", 512).empty());
    assert(!exception_message([&] { parse_qsgw_dump_kpair_spec("82x", 512); }).empty());
    assert(!exception_message([&] { parse_qsgw_dump_kpair_spec("-1", 512); }).empty());
    assert(!exception_message([&] { parse_qsgw_dump_kpair_spec("+2", 512); }).empty());
    assert(!exception_message([&] { parse_qsgw_dump_kpair_spec("1.5", 512); }).empty());
    assert(!exception_message([&] { parse_qsgw_dump_kpair_spec("512", 512); }).empty());
    assert(!exception_message([&] { parse_qsgw_dump_kpair_spec("999999999999999", 512); }).empty());
}

}  // namespace

int main()
{
    test_qsgw_formula();
    test_nonhermitian_components_use_the_legacy_upper_triangle();
    test_reference_hamiltonian_is_the_initial_eigenvalue_diagonal();
    test_nonzero_hartree_feedback_and_qp_subtraction();
    test_hartree_restart_preserves_dft_reference_and_live_operator();
    test_fixed_basis_pulay_mixer();
    std::cout << "test_qsgw_effective_hamiltonian: all tests passed\n";
    return 0;
}
