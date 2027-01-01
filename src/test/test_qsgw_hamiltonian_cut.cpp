#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "../core/qsgw/hamiltonian_cut.h"

using librpa_int::cplxdb;
using librpa_int::MAJOR;
using librpa_int::Matz;
using librpa_int::MeanField;
using librpa_int::qsgw::apply_hamiltonian_cut;
using librpa_int::qsgw::hamiltonian_cut_mode_from_int;
using librpa_int::qsgw::HamiltonianCutMode;
using librpa_int::qsgw::HamiltonianCutOptions;
using librpa_int::qsgw::SpinKMatrixMap;

namespace
{

void assert_close(const cplxdb actual, const cplxdb expected, const double tolerance = 1.0e-13)
{
    assert(std::abs(actual - expected) < tolerance);
}

Matz make_matrix(const int dimension, const double diagonal_offset)
{
    Matz result(dimension, dimension, MAJOR::ROW);
    for (int row = 0; row < dimension; ++row)
    {
        result(row, row) = diagonal_offset + row;
        for (int column = row + 1; column < dimension; ++column)
        {
            const cplxdb value(0.1 * (row + 1), 0.05 * (column + 1));
            result(row, column) = value;
            result(column, row) = std::conj(value);
        }
    }
    return result;
}

MeanField make_live_meanfield()
{
    MeanField live(1, 1, 5, 1, 1);
    live.get_efermi() = 0.0;
    live.get_eigenvals()[0](0, 0) = -2.0;
    live.get_eigenvals()[0](0, 1) = -0.5;
    live.get_eigenvals()[0](0, 2) = 0.0;
    live.get_eigenvals()[0](0, 3) = 0.4;
    live.get_eigenvals()[0](0, 4) = 0.8;
    return live;
}

void test_mode_zero_is_an_exact_uncut_copy()
{
    MeanField live = make_live_meanfield();
    live.get_efermi() = std::numeric_limits<double>::quiet_NaN();
    live.get_eigenvals()[0](0, 0) = std::numeric_limits<double>::quiet_NaN();
    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(5, 10.0);
    reference[0][0] = make_matrix(5, -3.0);
    const Matz raw_before = raw.at(0).at(0).copy();

    HamiltonianCutOptions options;
    options.mode = HamiltonianCutMode::Uncut;
    options.unoccupied_keep = 0;
    options.shift_ha = 123.0;
    const auto result = apply_hamiltonian_cut(raw, reference, live, options);

    for (int row = 0; row < 5; ++row)
    {
        for (int column = 0; column < 5; ++column)
        {
            assert_close(result.at(0).at(0)(row, column), raw_before(row, column));
            assert_close(raw.at(0).at(0)(row, column), raw_before(row, column));
        }
    }
}

void test_default_cut_retains_ten_empty_states()
{
    MeanField live(1, 1, 14, 1, 1);
    live.get_efermi() = 0.0;
    for (int band = 0; band < 14; ++band) live.get_eigenvals()[0](0, band) = band - 1.5;

    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(14, 10.0);
    reference[0][0] = make_matrix(14, -3.0);
    const auto result = apply_hamiltonian_cut(raw, reference, live, HamiltonianCutOptions{});

    // Two occupied plus ten empty states retain the complete active block.
    for (int row = 0; row < 14; ++row)
        for (int column = 0; column < 14; ++column)
        {
            const cplxdb expected =
                row < 12 && column < 12
                    ? raw.at(0).at(0)(row, column)
                    : (row == column ? reference.at(0).at(0)(row, column) + 0.00367493 : cplxdb{});
            assert_close(result.at(0).at(0)(row, column), expected);
        }
}

void test_mode_one_adds_hartree_shift_to_reference_diagonal()
{
    const MeanField live = make_live_meanfield();
    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(5, 10.0);
    reference[0][0] = make_matrix(5, -3.0);

    HamiltonianCutOptions options;
    options.mode = HamiltonianCutMode::ShiftedReferenceDiagonal;
    options.unoccupied_keep = 1;
    options.shift_ha = 2.0 / 27.211386245988;
    const auto result = apply_hamiltonian_cut(raw, reference, live, options);
    const Matz& cut = result.at(0).at(0);

    assert_close(cut(2, 2), raw.at(0).at(0)(2, 2));
    assert_close(cut(3, 3), reference.at(0).at(0)(3, 3) + options.shift_ha);
    assert_close(cut(4, 4), reference.at(0).at(0)(4, 4) + options.shift_ha);
    assert_close(cut(2, 3), 0.0);
    assert_close(cut(3, 2), 0.0);
}

void test_keep_covering_all_bands_is_uncut()
{
    const MeanField live = make_live_meanfield();
    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(5, 10.0);
    reference[0][0] = make_matrix(5, -3.0);

    for (const int keep : {5, std::numeric_limits<int>::max()})
    {
        HamiltonianCutOptions options;
        options.mode = HamiltonianCutMode::ShiftedReferenceDiagonal;
        options.unoccupied_keep = keep;
        assert(librpa_int::qsgw::active_band_count(live, 0, 0, options) == 5);
        const auto result = apply_hamiltonian_cut(raw, reference, live, options);
        for (int row = 0; row < 5; ++row)
            for (int column = 0; column < 5; ++column)
                assert_close(result.at(0).at(0)(row, column), raw.at(0).at(0)(row, column));
    }
}

void test_cut_does_not_split_degenerate_shell()
{
    MeanField live(1, 1, 5, 1, 1);
    live.get_efermi() = 0.0;
    live.get_eigenvals()[0](0, 0) = -2.0;
    live.get_eigenvals()[0](0, 1) = -0.5;
    live.get_eigenvals()[0](0, 2) = 0.40000;
    live.get_eigenvals()[0](0, 3) = 0.40002;
    live.get_eigenvals()[0](0, 4) = 0.90000;

    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(5, 10.0);
    reference[0][0] = make_matrix(5, -3.0);

    HamiltonianCutOptions options;
    options.mode = HamiltonianCutMode::ShiftedReferenceDiagonal;
    options.unoccupied_keep = 1;
    options.shift_ha = 0.05;
    // Preserve the original zero-temperature cutoff at the same spectrum.
    assert(librpa_int::qsgw::active_band_count(live, 0, 0, options) == 3);
    live.set_fermi_dirac_reference(librpa_int::make_fermi_dirac_reference(0.01, 0.0, 2.0, 1e-10));
    assert(librpa_int::qsgw::active_band_count(live, 0, 0, options) == 4);
    const auto result = apply_hamiltonian_cut(raw, reference, live, options);
    const Matz& cut = result.at(0).at(0);

    // Band 2 and 3 form a degenerate doublet; both must remain in the active block.
    assert_close(cut(2, 2), raw.at(0).at(0)(2, 2));
    assert_close(cut(3, 3), raw.at(0).at(0)(3, 3));
    assert_close(cut(2, 3), raw.at(0).at(0)(2, 3));
    assert_close(cut(3, 2), raw.at(0).at(0)(3, 2));
    // Band 4 is well separated and must be cut.
    assert_close(cut(4, 4), reference.at(0).at(0)(4, 4) + options.shift_ha);
    assert_close(cut(3, 4), 0.0);
    assert_close(cut(4, 3), 0.0);
}

void test_thermal_cut_closes_both_live_and_reference_multiplets()
{
    // Reproduces the metallic second-update pattern: live shell expansion lands
    // inside a degenerate initial reference pair, whose upper partner in turn
    // forms a live shell with the next band.
    MeanField live(1, 1, 7, 1, 1);
    live.get_efermi() = 0.0;
    live.get_eigenvals()[0](0, 0) = -2.0;
    live.get_eigenvals()[0](0, 1) = -0.5;
    live.get_eigenvals()[0](0, 2) = 0.20000;
    live.get_eigenvals()[0](0, 3) = 0.20004;  // live shell with band 2
    live.get_eigenvals()[0](0, 4) = 0.50000;
    live.get_eigenvals()[0](0, 5) = 0.50005;  // live shell with band 4
    live.get_eigenvals()[0](0, 6) = 1.20000;

    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(7, 10.0);
    reference[0][0] = make_matrix(7, -3.0);
    // Reference levels 3 and 4 are degenerate in the initial KS frame.
    reference[0][0](4, 4) = reference[0][0](3, 3);

    HamiltonianCutOptions options;
    options.mode = HamiltonianCutMode::ShiftedReferenceDiagonal;
    options.unoccupied_keep = 1;
    options.shift_ha = 0.0;

    // Zero-temperature cut keeps 2+1=3 states, which does not split (3,4);
    // with keep=2 it requests 4 states and must still reject splitting (3,4).
    options.unoccupied_keep = 2;
    bool zero_t_rejected = false;
    try { apply_hamiltonian_cut(raw, reference, live, options); }
    catch (const std::invalid_argument&) { zero_t_rejected = true; }
    assert(zero_t_rejected);

    // Thermal mode with keep=1: 2+1=3 -> live shell (2,3) -> 4 -> ref pair (3,4)
    // -> 5 -> live shell (4,5) -> 6. Band 6 remains cut.
    options.unoccupied_keep = 1;
    live.set_fermi_dirac_reference(librpa_int::make_fermi_dirac_reference(0.01, 0.0, 2.0, 1e-10));
    assert(librpa_int::qsgw::active_band_count(live, 0, 0, options) == 4);
    assert(librpa_int::qsgw::active_band_count(live, 0, 0, options, &reference[0][0]) == 6);
    const auto result = apply_hamiltonian_cut(raw, reference, live, options);
    const Matz& cut = result.at(0).at(0);
    for (int row = 0; row < 6; ++row)
        for (int col = 0; col < 6; ++col)
            assert_close(cut(row, col), raw.at(0).at(0)(row, col));
    assert_close(cut(6, 6), reference.at(0).at(0)(6, 6));
    for (int i = 0; i < 6; ++i)
    {
        assert_close(cut(i, 6), 0.0);
        assert_close(cut(6, i), 0.0);
    }
}

void test_thermal_cut_closes_swapped_reference_quartet_with_dft_solver_noise()
{
    // Reproduces the HgTe SOC Iter-2 pattern: a 4-fold reference quartet {4,5,6,7}
    // (carrying realistic ~4e-13 Ha DFT solver noise > 64*eps) swaps below a 2-fold
    // doublet {2,3} in the live QSGW spectrum ({2,3,4,5} live quartet, {6,7} live
    // doublet separated by 9e-4 Ha > 1e-4 Ha live shell tolerance).
    MeanField live(1, 1, 10, 1, 1);
    live.get_efermi() = 0.0;
    live.get_eigenvals()[0](0, 0) = -2.0;
    live.get_eigenvals()[0](0, 1) = -0.5;
    live.get_eigenvals()[0](0, 2) = 0.845277836569;
    live.get_eigenvals()[0](0, 3) = 0.845277836569;
    live.get_eigenvals()[0](0, 4) = 0.845277836569;
    live.get_eigenvals()[0](0, 5) = 0.845277836569;
    live.get_eigenvals()[0](0, 6) = 0.846179011064;
    live.get_eigenvals()[0](0, 7) = 0.846179011064;
    live.get_eigenvals()[0](0, 8) = 1.213653396817;
    live.get_eigenvals()[0](0, 9) = 1.213653396817;
    live.set_fermi_dirac_reference(librpa_int::make_fermi_dirac_reference(0.01, 0.0, 2.0, 1e-10));

    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(10, 10.0);
    reference[0][0] = make_matrix(10, -3.0);
    reference[0][0](2, 2) = 0.8013053125617;
    reference[0][0](3, 3) = 0.8013053125619;
    reference[0][0](4, 4) = 0.80244316199950;
    reference[0][0](5, 5) = 0.80244316199967;
    reference[0][0](6, 6) = 0.80244316199972;
    reference[0][0](7, 7) = 0.80244316199989;
    reference[0][0](8, 8) = 1.14015475246537;
    reference[0][0](9, 9) = 1.14015475246542;

    HamiltonianCutOptions options;
    options.mode = HamiltonianCutMode::ShiftedReferenceDiagonal;
    options.unoccupied_keep = 4;  // 2 occupied + 4 unoccupied = 6 -> lands inside ref quartet {4,5,6,7}
    options.shift_ha = 0.0734986443513;

    // Without reference, live shell stops at 6; with reference, solver-noisy quartet closes to 8.
    assert(librpa_int::qsgw::active_band_count(live, 0, 0, options) == 6);
    assert(librpa_int::qsgw::active_band_count(live, 0, 0, options, &reference[0][0]) == 8);
    const auto result = apply_hamiltonian_cut(raw, reference, live, options);
    const Matz& cut = result.at(0).at(0);
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 8; ++col)
            assert_close(cut(row, col), raw.at(0).at(0)(row, col));
    for (int row = 8; row < 10; ++row)
    {
        assert_close(cut(row, row), reference.at(0).at(0)(row, row) + options.shift_ha);
        for (int col = 0; col < 8; ++col)
        {
            assert_close(cut(row, col), 0.0);
            assert_close(cut(col, row), 0.0);
        }
    }
}

}  // namespace

int main()
{
    {
        auto live = make_live_meanfield();
        SpinKMatrixMap reference;
        reference[0][0] = make_matrix(5, 0.0);
        reference[0][0](3, 3) = reference[0][0](2, 2);
        HamiltonianCutOptions options;
        options.unoccupied_keep = 1;
        bool rejected = false;
        try { apply_hamiltonian_cut(reference, reference, live, options); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
        reference[0][0](3, 3) += 1e-9;
        apply_hamiltonian_cut(reference, reference, live, options);
        options.spinor_pt = true;
        rejected = false;
        try { apply_hamiltonian_cut(reference, reference, live, options); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    test_mode_zero_is_an_exact_uncut_copy();
    test_default_cut_retains_ten_empty_states();
    test_mode_one_adds_hartree_shift_to_reference_diagonal();
    test_keep_covering_all_bands_is_uncut();
    test_cut_does_not_split_degenerate_shell();
    test_thermal_cut_closes_both_live_and_reference_multiplets();
    test_thermal_cut_closes_swapped_reference_quartet_with_dft_solver_noise();
    std::cout << "test_qsgw_hamiltonian_cut: all tests passed\n";
    return 0;
}
