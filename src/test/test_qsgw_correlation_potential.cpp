#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/analycont.h"
#include "../core/qsgw/correlation_potential.h"
#include "../core/timefreq.h"
#include "../io/global_io.h"

using librpa_int::AnalyContPade;
using librpa_int::cplxdb;
using librpa_int::Matz;
using librpa_int::MeanField;
using librpa_int::TFGrids;
using librpa_int::qsgw::build_qsgw_correlation_potential;
using librpa_int::qsgw::compute_even_lagrange_zero_weights;
using librpa_int::qsgw::compute_minimax_zero_frequency_weights;
using librpa_int::qsgw::CorrelationPotentialMode;
using librpa_int::qsgw::CorrelationPotentialSettings;

namespace
{

void assert_close(const cplxdb actual, const cplxdb expected, const double tolerance = 1.0e-13)
{
    assert(std::abs(actual - expected) < tolerance);
}

std::vector<cplxdb> make_imagfreqs(const std::vector<double>& frequencies)
{
    std::vector<cplxdb> result;
    for (const double frequency : frequencies)
    {
        result.emplace_back(0.0, frequency);
    }
    return result;
}

std::map<double, Matz> make_sigma(const std::vector<double>& frequencies)
{
    Matz constant(2, 2);
    constant(0, 0) = 2.123456789e-7;
    constant(0, 1) = cplxdb(1.234567891e-7, 0.456789123e-7);
    constant(1, 0) = std::conj(constant(0, 1));
    constant(1, 1) = 4.234567891e-7;

    Matz slope(2, 2);
    slope(0, 0) = 0.712345678e-7;
    slope(0, 1) = cplxdb(-0.312345678e-7, 0.212345678e-7);
    slope(1, 0) = std::conj(slope(0, 1));
    slope(1, 1) = -0.423456789e-7;

    std::map<double, Matz> sigma;
    for (const double frequency : frequencies)
    {
        sigma[frequency] = constant + cplxdb(0.0, frequency) * slope;
    }
    return sigma;
}

cplxdb evaluate_element_with_upstream_pade(const std::vector<double>& source_frequencies,
                                           const std::map<double, Matz>& sigma, const int row,
                                           const int column, const cplxdb target,
                                           const std::vector<cplxdb>& resample_frequencies,
                                           const int n_params_anacon,
                                           const int n_params_anacon_resample)
{
    const auto source_imagfreqs = make_imagfreqs(source_frequencies);
    std::vector<cplxdb> source_data;
    for (const double frequency : source_frequencies)
    {
        source_data.push_back(sigma.at(frequency)(row, column));
    }

    if (resample_frequencies.empty())
    {
        return AnalyContPade(n_params_anacon, source_imagfreqs, source_data).get(target);
    }

    const AnalyContPade source_pade(n_params_anacon_resample, source_imagfreqs, source_data);
    std::vector<cplxdb> resampled_data;
    for (const cplxdb frequency : resample_frequencies)
    {
        resampled_data.push_back(source_pade.get(frequency));
    }
    return AnalyContPade(n_params_anacon, resample_frequencies, resampled_data).get(target);
}

Matz evaluate_matrix(const std::vector<double>& source_frequencies,
                     const std::map<double, Matz>& sigma, const double energy,
                     const std::vector<cplxdb>& resample_frequencies, const int n_params_anacon,
                     const int n_params_anacon_resample)
{
    Matz result(2, 2);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            result(row, column) = evaluate_element_with_upstream_pade(
                source_frequencies, sigma, row, column, cplxdb(energy, 0.0), resample_frequencies,
                n_params_anacon, n_params_anacon_resample);
        }
    }
    return 0.5 * (result + transpose(result, true));
}

Matz expected_potential(const MeanField& meanfield, const std::vector<double>& source_frequencies,
                        const std::map<double, Matz>& sigma, const CorrelationPotentialMode mode,
                        const std::vector<cplxdb>& resample_frequencies, const int n_params_anacon,
                        const int n_params_anacon_resample)
{
    const double efermi = meanfield.get_efermi();
    const double e0 = meanfield.get_eigenvals()[0](0, 0) - efermi;
    const double e1 = meanfield.get_eigenvals()[0](0, 1) - efermi;
    const Matz sigma0 = evaluate_matrix(source_frequencies, sigma, e0, resample_frequencies,
                                        n_params_anacon, n_params_anacon_resample);
    const Matz sigma1 = evaluate_matrix(source_frequencies, sigma, e1, resample_frequencies,
                                        n_params_anacon, n_params_anacon_resample);
    const Matz sigma_fermi = evaluate_matrix(source_frequencies, sigma, 0.0, resample_frequencies,
                                             n_params_anacon, n_params_anacon_resample);

    Matz expected(2, 2);
    if (mode == CorrelationPotentialMode::ModeB)
    {
        expected(0, 0) = sigma0(0, 0);
        expected(1, 1) = sigma1(1, 1);
        expected(0, 1) = sigma_fermi(0, 1);
        expected(1, 0) = sigma_fermi(1, 0);
        return expected;
    }

    expected(0, 0) = sigma0(0, 0);
    expected(1, 1) = sigma1(1, 1);
    expected(0, 1) = 0.5 * (sigma0(0, 1) + sigma1(0, 1));
    expected(1, 0) = 0.5 * (sigma1(1, 0) + sigma0(1, 0));
    return expected;
}

void run_mode_test(const CorrelationPotentialMode mode,
                   const std::vector<cplxdb>& resample_frequencies, const int n_params_anacon = -1,
                   const int n_params_anacon_resample = -1)
{
    MeanField meanfield(1, 1, 2, 2, 1);
    meanfield.get_eigenvals()[0](0, 0) = -0.4;
    meanfield.get_eigenvals()[0](0, 1) = 0.6;
    meanfield.get_efermi() = 0.1;
    const std::vector<double> source_frequencies{0.2, 1.0};
    const auto sigma = make_sigma(source_frequencies);

    CorrelationPotentialSettings settings;
    settings.mode = mode;
    settings.n_params_anacon = n_params_anacon;
    settings.n_params_anacon_resample = n_params_anacon_resample;
    settings.resample_imagfreqs = resample_frequencies;
    const Matz actual =
        build_qsgw_correlation_potential(meanfield, source_frequencies, sigma, 0, 0, settings);
    const Matz expected =
        expected_potential(meanfield, source_frequencies, sigma, mode, resample_frequencies,
                           n_params_anacon, n_params_anacon_resample);

    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(actual(row, column), expected(row, column));
        }
    }
    assert(std::abs(actual(0, 0)) > 1.0e-8);
}

void test_mode_a_and_b_match_upstream_pade_without_qsgw_rounding()
{
    run_mode_test(CorrelationPotentialMode::ModeA, {});
    run_mode_test(CorrelationPotentialMode::ModeB, {});
}

void test_optional_resampling_matches_the_upstream_two_stage_pade()
{
    run_mode_test(CorrelationPotentialMode::ModeB, {cplxdb(0.0, 0.3), cplxdb(0.0, 0.8)});
}

void test_two_stage_parameter_counts_follow_upstream_order()
{
    const std::vector<cplxdb> resample_frequencies{cplxdb(0.0, 0.3), cplxdb(0.0, 0.65),
                                                   cplxdb(0.0, 0.9)};

    MeanField meanfield(1, 1, 2, 2, 1);
    meanfield.get_eigenvals()[0](0, 0) = -0.4;
    meanfield.get_eigenvals()[0](0, 1) = 0.6;
    meanfield.get_efermi() = 0.1;
    const std::vector<double> source_frequencies{0.2, 0.6, 1.0};
    auto sigma = make_sigma(source_frequencies);
    sigma.at(0.6)(0, 0) += 1.1e-7;
    sigma.at(0.6)(0, 1) += cplxdb(0.4e-7, -0.2e-7);
    sigma.at(0.6)(1, 0) += cplxdb(-0.3e-7, 0.1e-7);
    sigma.at(0.6)(1, 1) -= 0.7e-7;

    CorrelationPotentialSettings settings;
    settings.mode = CorrelationPotentialMode::ModeB;
    settings.n_params_anacon = 2;
    settings.n_params_anacon_resample = 3;
    settings.resample_imagfreqs = resample_frequencies;
    const Matz actual =
        build_qsgw_correlation_potential(meanfield, source_frequencies, sigma, 0, 0, settings);
    const Matz correct =
        expected_potential(meanfield, source_frequencies, sigma, CorrelationPotentialMode::ModeB,
                           resample_frequencies, 2, 3);
    const Matz swapped =
        expected_potential(meanfield, source_frequencies, sigma, CorrelationPotentialMode::ModeB,
                           resample_frequencies, 3, 2);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(actual(row, column), correct(row, column));
        }
    }
    assert(std::abs(correct(0, 0) - swapped(0, 0)) > 1.0e-12);
}

Matz analytic_sigma(const int dimension, const int spin, const int kpoint, const cplxdb energy)
{
    Matz result(dimension, dimension);
    for (int row = 0; row < dimension; ++row)
    {
        for (int column = 0; column < dimension; ++column)
        {
            const cplxdb residue(0.3 + 0.17 * row + 0.09 * column + 0.05 * spin + 0.03 * kpoint,
                                 0.12 + 0.04 * row - 0.08 * column + 0.03 * spin - 0.02 * kpoint);
            const cplxdb pole(-2.1 - 0.19 * row + 0.14 * column + 0.07 * spin - 0.04 * kpoint,
                              -0.5 - 0.08 * row - 0.11 * column);
            result(row, column) = residue / (energy - pole);
        }
    }
    return result;
}

Matz analytic_hermitian_sigma(const int dimension, const int spin, const int kpoint,
                              const double energy)
{
    const Matz sigma = analytic_sigma(dimension, spin, kpoint, energy);
    return 0.5 * (sigma + transpose(sigma, true));
}

Matz analytic_static_potential(const MeanField& meanfield, const int spin, const int kpoint,
                               const CorrelationPotentialMode mode)
{
    const int dimension = meanfield.get_n_bands();
    const Matz sigma_fermi = analytic_hermitian_sigma(dimension, spin, kpoint, 0.0);
    Matz expected(dimension, dimension);
    if (mode == CorrelationPotentialMode::ModeB)
    {
        expected = sigma_fermi.copy();
    }

    // Spectral-projector form of the staticization formula, evaluated from the
    // known rational function rather than another analytic-continuation fit.
    // A: sum_i (P_i H(e_i) + H(e_i) P_i) / 2;
    // B: H(0) + sum_i P_i (H(e_i) - H(0)) P_i, where e_i = epsilon_i - E_F.
    for (int band = 0; band < dimension; ++band)
    {
        Matz projector(dimension, dimension);
        projector(band, band) = 1.0;
        const double energy =
            meanfield.get_eigenvals()[spin](kpoint, band) - meanfield.get_efermi();
        const Matz sigma_state = analytic_hermitian_sigma(dimension, spin, kpoint, energy);
        if (mode == CorrelationPotentialMode::ModeA)
        {
            expected = expected + 0.5 * (projector * sigma_state + sigma_state * projector);
        }
        else
        {
            expected = expected + projector * (sigma_state - sigma_fermi) * projector;
        }
    }
    return expected;
}

void run_complex_rational_staticization_test(MeanField& meanfield)
{
    meanfield.get_efermi() = 0.37;
    for (int spin = 0; spin < meanfield.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < meanfield.get_n_kpoints(); ++kpoint)
        {
            for (int band = 0; band < meanfield.get_n_bands(); ++band)
            {
                meanfield.get_eigenvals()[spin](kpoint, band) =
                    -0.8 + 0.63 * band + 0.17 * spin + 0.11 * kpoint;
            }
        }
    }
    const std::vector<double> source_frequencies{0.15, 0.4, 0.9, 1.7, 3.2};
    const std::vector<std::vector<cplxdb>> resample_grids{
        {}, {cplxdb(0.0, 0.25), cplxdb(0.0, 0.65), cplxdb(0.0, 1.2), cplxdb(0.0, 2.4)}};
    const int dimension = meanfield.get_n_bands();

    for (int spin = 0; spin < meanfield.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < meanfield.get_n_kpoints(); ++kpoint)
        {
            std::map<double, Matz> sigma;
            for (const double frequency : source_frequencies)
            {
                sigma.emplace(frequency,
                              analytic_sigma(dimension, spin, kpoint, cplxdb(0.0, frequency)));
            }
            const Matz sigma_zero = analytic_sigma(dimension, spin, kpoint, 0.0);
            assert(std::abs(sigma_zero(0, 1) - std::conj(sigma_zero(1, 0))) > 1.0e-2);
            assert(std::abs(sigma.begin()->second(0, 1) - std::conj(sigma.begin()->second(1, 0))) >
                   1.0e-2);

            for (const auto mode :
                 {CorrelationPotentialMode::ModeA, CorrelationPotentialMode::ModeB})
            {
                const Matz expected = analytic_static_potential(meanfield, spin, kpoint, mode);
                assert(std::abs(expected(0, 1).imag()) > 1.0e-3);
                for (const auto& resample_frequencies : resample_grids)
                {
                    for (const int final_count : {-1, 2})
                    {
                        for (const int source_count : {-1, 2})
                        {
                            if (resample_frequencies.empty() && source_count != -1)
                            {
                                continue;
                            }
                            CorrelationPotentialSettings settings;
                            settings.mode = mode;
                            settings.n_params_anacon = final_count;
                            settings.n_params_anacon_resample = source_count;
                            settings.resample_imagfreqs = resample_frequencies;
                            const Matz actual = build_qsgw_correlation_potential(
                                meanfield, source_frequencies, sigma, spin, kpoint, settings);
                            for (int row = 0; row < dimension; ++row)
                            {
                                for (int column = 0; column < dimension; ++column)
                                {
                                    assert_close(actual(row, column), expected(row, column),
                                                 2.0e-12);
                                    assert_close(actual(row, column),
                                                 std::conj(actual(column, row)));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_complex_spinor_staticization_against_analytic_rational_reference()
{
    MeanField meanfield(1, 2, 4, 2, 2);
    run_complex_rational_staticization_test(meanfield);
}

void test_spin_and_kpoint_selection_against_analytic_rational_reference()
{
    MeanField meanfield(2, 3, 3, 3, 1);
    run_complex_rational_staticization_test(meanfield);
}

}  // namespace

void test_ridge_selection_with_noisy_samples()
{
    MeanField mf(1, 1, 2, 2);
    mf.get_efermi() = 0.23;
    mf.get_eigenvals()[0](0, 0) = -0.6;
    mf.get_eigenvals()[0](0, 1) = 0.7;
    const std::vector<double> freqs{0.2, 0.5, 1, 2, 4, 8};
    const double noise[] = {0.003, -0.002, 0.001, -0.004, 0.002, -0.001};
    const cplxdb residues[2][2] = {{{0.4, 0}, {0.05, 0.03}}, {{0.05, -0.03}, {0.3, 0}}};
    std::map<double, Matz> sigma;
    for (int f = 0; f != freqs.size(); ++f)
    {
        Matz matrix(2, 2, librpa_int::MAJOR::ROW);
        const auto value = 1.0 / cplxdb{2, freqs[f]} + noise[f] * cplxdb{1, 0.3};
        for (int i = 0; i != 2; ++i)
            for (int j = 0; j != 2; ++j) matrix(i, j) = residues[i][j] * value;
        sigma.emplace(freqs[f], matrix);
    }
    // Independent NumPy solve of the documented penalized coefficient objective.
    // Non-rational samples distinguish ridge from interpolation. Unequal source
    // and final counts distinguish the two resampling stages.
    const double references[2][3] = {{0.8642652159877527, 0.4059229961160846, 0.5024598494842251},
                                     {0.8795711963916500, 0.4048744621627424, 0.5034232973694422}};
    for (int resample = 0; resample != 2; ++resample)
    {
        CorrelationPotentialSettings settings;
        settings.anacon_method = LIBRPA_ANACON_RIDGE;
        settings.n_params_anacon = 3;
        settings.n_params_anacon_resample = 4;
        if (resample) settings.resample_imagfreqs = {{0, .3}, {0, .8}, {0, 1.5}, {0, 3}, {0, 6}};
        const auto potential = build_qsgw_correlation_potential(mf, freqs, sigma, 0, 0, settings);
        for (int i = 0; i != 2; ++i)
            for (int j = 0; j != 2; ++j)
                assert(std::abs(potential(i, j) -
                                residues[i][j] * references[resample][i == j ? i : 2]) < 1e-10);
    }
}

void test_selected_methods_against_rational_matrix()
{
    MeanField mf(1, 1, 2, 2);
    mf.get_efermi() = 0.23;
    mf.get_eigenvals()[0](0, 0) = -0.6;
    mf.get_eigenvals()[0](0, 1) = 0.7;
    const std::vector<double> freqs{0.2, 0.5, 1.0, 2.0, 4.0, 8.0};
    const cplxdb residues[2][2] = {{{0.4, 0}, {0.05, 0.03}}, {{0.05, -0.03}, {0.3, 0}}};
    std::map<double, Matz> sigma;
    for (const double freq : freqs)
    {
        Matz matrix(2, 2, librpa_int::MAJOR::ROW);
        for (int i = 0; i != 2; ++i)
            for (int j = 0; j != 2; ++j) matrix(i, j) = residues[i][j] / cplxdb{2.0, freq};
        sigma.emplace(freq, matrix);
    }
    // Compare the opt-in methods with the analytic input function.
    for (const auto method : {LIBRPA_ANACON_AAA, LIBRPA_ANACON_RIDGE})
        for (const auto mode : {CorrelationPotentialMode::ModeA, CorrelationPotentialMode::ModeB})
            for (const bool resample : {false, true})
            {
                CorrelationPotentialSettings settings;
                settings.anacon_method = method;
                settings.mode = mode;
                settings.n_params_anacon = settings.n_params_anacon_resample = 3;
                if (resample)
                    settings.resample_imagfreqs = {{0, 0.3}, {0, 0.8}, {0, 1.5}, {0, 3.0}};
                const auto potential =
                    build_qsgw_correlation_potential(mf, freqs, sigma, 0, 0, settings);
                for (int i = 0; i != 2; ++i)
                    for (int j = 0; j != 2; ++j)
                    {
                        const double ei = mf.get_eigenvals()[0](0, i) - mf.get_efermi();
                        const double ej = mf.get_eigenvals()[0](0, j) - mf.get_efermi();
                        const auto expected =
                            residues[i][j] * (i == j ? 1.0 / (2.0 + ei)
                                              : mode == CorrelationPotentialMode::ModeB
                                                  ? 0.5
                                                  : 0.5 * (1.0 / (2.0 + ei) + 1.0 / (2.0 + ej)));
                        assert(std::abs(potential(i, j) - expected) < 2.0e-7);
                        assert(std::abs(potential(i, j) - std::conj(potential(j, i))) < 1.0e-14);
                    }
            }
}

void test_matsubara_two_pole_staticization()
{
    MeanField mf(1, 1, 2, 2);
    mf.get_efermi() = 0.02;
    mf.get_eigenvals()[0](0, 0) = -0.08;
    mf.get_eigenvals()[0](0, 1) = 0.22;
    const auto exact = [](cplxdb z) { return 0.05 / (z + 0.7) + 0.04 / (z - 1.1); };
    const cplxdb offdiag(0.2, 0.3);
    std::vector<double> freqs;
    std::map<double, Matz> sigma;
    for (int n = 0; n < 6; ++n)
    {
        const double w = (2 * n + 1) * std::acos(-1.0) / 8.0;
        freqs.push_back(w);
        const auto value = exact({0, w});
        Matz matrix(2, 2);
        matrix(0, 0) = value;
        matrix(0, 1) = offdiag * value;
        matrix(1, 0) = std::conj(offdiag) * value;
        matrix(1, 1) = 2.0 * value;
        sigma.emplace(w, matrix);
    }
    CorrelationPotentialSettings settings;
    settings.is_fd_matsubara = true;
    for (const auto mode : {CorrelationPotentialMode::ModeA, CorrelationPotentialMode::ModeB})
    {
        settings.mode = mode;
        const auto vc = build_qsgw_correlation_potential(mf, freqs, sigma, 0, 0, settings);
        const auto offdiag_value = mode == CorrelationPotentialMode::ModeB
                                       ? exact(0.0)
                                       : 0.5 * (exact(-0.1) + exact(0.2));
        assert_close(vc(0, 0), exact(-0.1), 1.0e-10);
        assert_close(vc(1, 1), 2.0 * exact(0.2), 1.0e-10);
        assert_close(vc(0, 1), offdiag * offdiag_value, 1.0e-10);
        assert_close(vc(1, 0), std::conj(vc(0, 1)));
    }

    // In a degenerate block Mode B uses the common energy for all entries.
    mf.get_eigenvals()[0](0, 1) = -0.08;
    const auto block = build_qsgw_correlation_potential(mf, freqs, sigma, 0, 0, settings);
    assert_close(block(0, 1), offdiag * exact(-0.1), 1.0e-10);

    // Exact 1-pole, exact constant, and sparse roundoff channels must stay finite and accurate.
    const auto points = make_imagfreqs(freqs);
    const auto one_pole = [](cplxdb z) { return 0.05 / (z + 0.7); };
    std::vector<cplxdb> d_one_pole, d_const, d_sparse;
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        d_one_pole.push_back(one_pole(points[i]));
        d_const.push_back(cplxdb(0.03, -0.01));
        d_sparse.push_back(i == 0 ? cplxdb(1.0e-19, -2.0e-19) : cplxdb(0.0, 0.0));
    }
    const librpa_int::AnalyContTwoPole fit_1p(points, d_one_pole);
    assert_close(fit_1p.get(cplxdb(-0.1, 0.0)), one_pole(cplxdb(-0.1, 0.0)), 1.0e-12);
    assert_close(fit_1p.get(cplxdb(0.0, 0.0)), one_pole(cplxdb(0.0, 0.0)), 1.0e-12);
    const librpa_int::AnalyContTwoPole fit_const(points, d_const);
    assert_close(fit_const.get(cplxdb(0.25, 0.0)), cplxdb(0.03, -0.01), 1.0e-12);
    const librpa_int::AnalyContTwoPole fit_sparse(points, d_sparse);
    assert(std::isfinite(fit_sparse.get(cplxdb(0.0, 0.0)).real()));
    assert(std::isfinite(fit_sparse.get(cplxdb(0.0, 0.0)).imag()));

    // Symmetry-forbidden off-diagonal elements with machine-epsilon roundoff (both singleton
    // and degenerate-multiplet blocks) must evaluate to exact zero instead of fitting noise.
    MeanField mf3(1, 1, 3, 3);
    mf3.get_efermi() = 0.02;
    mf3.get_eigenvals()[0](0, 0) = -0.08;
    mf3.get_eigenvals()[0](0, 1) = 0.22;
    mf3.get_eigenvals()[0](0, 2) = 0.22;
    std::map<double, Matz> sigma3;
    for (std::size_t idx = 0; idx < freqs.size(); ++idx)
    {
        const double w = freqs[idx];
        const auto value = exact({0, w});
        Matz m(3, 3);
        m.zero_out();
        m(0, 0) = value;
        m(1, 1) = 2.0 * value;
        m(2, 2) = 2.0 * value;
        if (idx == 0)
        {
            m(0, 1) = cplxdb(1.0e-18, -0.5e-18);
            m(1, 0) = cplxdb(1.0e-18, 0.5e-18);
            m(0, 2) = cplxdb(-0.7e-18, 0.3e-18);
            m(2, 0) = cplxdb(-0.7e-18, -0.3e-18);
        }
        sigma3.emplace(w, m);
    }
    const auto vc3 = build_qsgw_correlation_potential(mf3, freqs, sigma3, 0, 0, settings);
    assert_close(vc3(0, 0), exact(-0.1), 1.0e-10);
    assert_close(vc3(1, 1), 2.0 * exact(0.2), 1.0e-10);
    assert_close(vc3(2, 2), 2.0 * exact(0.2), 1.0e-10);
    assert(vc3(0, 1) == cplxdb(0.0, 0.0) && vc3(1, 0) == cplxdb(0.0, 0.0));
    assert(vc3(0, 2) == cplxdb(0.0, 0.0) && vc3(2, 0) == cplxdb(0.0, 0.0));

    // Singleton off-diagonal pair with sparse machine-epsilon roundoff also yields exact zero.
    mf3.get_eigenvals()[0](0, 2) = 0.55;
    const auto vc3_single = build_qsgw_correlation_potential(mf3, freqs, sigma3, 0, 0, settings);
    assert(vc3_single(0, 1) == cplxdb(0.0, 0.0) && vc3_single(1, 0) == cplxdb(0.0, 0.0));
    assert(vc3_single(0, 2) == cplxdb(0.0, 0.0) && vc3_single(2, 0) == cplxdb(0.0, 0.0));
}

void test_cut_avoids_unused_continuations()
{
    MeanField mf(1, 1, 2, 1, 1);
    mf.get_efermi() = 0.0;
    mf.get_eigenvals()[0](0, 0) = -0.2;
    mf.get_eigenvals()[0](0, 1) = 0.0;
    const std::vector<double> w{0.15, 0.35, 0.9, 1.8};
    auto sigma = make_sigma(w);
    const auto full = build_qsgw_correlation_potential(mf, w, sigma, 0, 0);
    using librpa_int::qsgw::build_active_correlation_potential;
    using librpa_int::qsgw::build_qsgw_correlation_map;
    using librpa_int::qsgw::HamiltonianCutMode;
    using librpa_int::qsgw::HamiltonianCutOptions;
    using librpa_int::qsgw::select_correlation_cut_window;
    using librpa_int::qsgw::SpinKFrequencyMatrixMap;
    for (int n = 0; n <= 2; ++n)
    {
        const auto cut = build_active_correlation_potential(mf, w, sigma, 0, 0, {}, n);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                assert(cut(i, j) == (i < n && j < n ? full(i, j) : cplxdb{}));
    }
    const auto expect_invalid = [&](int n, const CorrelationPotentialSettings& settings = {})
    {
        try { build_active_correlation_potential(mf, w, sigma, 0, 0, settings, n); }
        catch (const std::invalid_argument&) { return; }
        assert(false);
    };
    expect_invalid(-1);
    expect_invalid(3);

    // An empty active window must still validate the continuation method and parameters.
    {
        CorrelationPotentialSettings bad;
        bad.anacon_method = static_cast<LibrpaAnalyContMethod>(3);
        expect_invalid(0, bad);
    }
    for (const double tol : {0.0, -1.0e-6, std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()})
    {
        CorrelationPotentialSettings bad;
        bad.anacon_method = LIBRPA_ANACON_AAA;
        bad.anacon_aaa_tolerance = tol;
        expect_invalid(0, bad);
    }
    for (const double val : {-1.0e-12, std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()})
    {
        CorrelationPotentialSettings bad_lambda;
        bad_lambda.anacon_method = LIBRPA_ANACON_RIDGE;
        bad_lambda.anacon_ridge_lambda = val;
        expect_invalid(0, bad_lambda);

        CorrelationPotentialSettings bad_weight;
        bad_weight.anacon_method = LIBRPA_ANACON_RIDGE;
        bad_weight.anacon_ridge_den_weight = val;
        expect_invalid(0, bad_weight);
    }

    // Exercise the shared selector and mapper with one and two k points.
    // The (1, 1) samples at i and 2i give a valid Pade fit to 1/z.
    // Evaluating that fit at the Fermi energy (z = 0) hits the pole.
    HamiltonianCutOptions partial_cut;
    partial_cut.mode = HamiltonianCutMode::ShiftedReferenceDiagonal;
    partial_cut.unoccupied_keep = 0;
    assert(select_correlation_cut_window(true, false, partial_cut) == &partial_cut);
    assert(select_correlation_cut_window(true, true, partial_cut) == nullptr);
    assert(select_correlation_cut_window(false, false, partial_cut) == nullptr);

    const std::vector<double> w_pole{1.0, 2.0};
    auto sigma_pole = make_sigma(w_pole);
    auto sigma_reg = make_sigma(w_pole);
    for (const double freq : w_pole)
    {
        sigma_pole.at(freq)(1, 1) = cplxdb{1.0, 0.0} / cplxdb{0.0, freq};
        sigma_reg.at(freq)(1, 1) = cplxdb{1.0, 0.0} / cplxdb{2.0, freq};
    }
    const auto full_pole_base = build_qsgw_correlation_potential(mf, w_pole, sigma_reg, 0, 0);
    for (const int nk : {1, 2})
    {
        MeanField channel_mf(1, nk, 2, 1, 1);
        channel_mf.get_efermi() = 0.0;
        SpinKFrequencyMatrixMap pole_map, regular_map;
        for (int k = 0; k < nk; ++k)
        {
            channel_mf.get_eigenvals()[0](k, 0) = -0.2;
            channel_mf.get_eigenvals()[0](k, 1) = 0.0;
            pole_map[0][k] = sigma_pole;
            regular_map[0][k] = sigma_reg;
        }
        // Untraced partial cut must skip fitting the discarded (1, 1) pole.
        const auto skipped = build_qsgw_correlation_map(
            channel_mf, pole_map, w_pole, {},
            select_correlation_cut_window(true, false, partial_cut));
        for (int k = 0; k < nk; ++k)
        {
            assert_close(skipped.at(0).at(k)(0, 0), full_pole_base(0, 0));
            assert_close(skipped.at(0).at(k)(1, 1), cplxdb{});
        }
        // Tracing requests full evaluation: regular (1, 1) stays nonzero, pole fails.
        const auto traced = build_qsgw_correlation_map(
            channel_mf, regular_map, w_pole, {},
            select_correlation_cut_window(true, true, partial_cut));
        for (int k = 0; k < nk; ++k)
        {
            assert(std::abs(traced.at(0).at(k)(1, 1)) > 1.0e-3);
            assert_close(traced.at(0).at(k)(1, 1), full_pole_base(1, 1));
        }
        bool pole_rejected = false;
        try
        {
            build_qsgw_correlation_map(channel_mf, pole_map, w_pole, {},
                                       select_correlation_cut_window(true, true, partial_cut));
        }
        catch (const std::runtime_error&)
        {
            pole_rejected = true;
        }
        assert(pole_rejected);
    }

    // Multi-k OpenMP failure reporting must rethrow the lowest failing k-point index.
    {
        MeanField multi(1, 4, 2, 1, 1);
        multi.get_efermi() = 0.0;
        SpinKFrequencyMatrixMap map;
        for (int k = 0; k < 4; ++k)
        {
            multi.get_eigenvals()[0](k, 0) = -0.2;
            multi.get_eigenvals()[0](k, 1) = 0.0;
            map[0][k] = sigma_reg;
        }
        // k = 1 triggers a runtime_error (pole at z = 0); k = 3 triggers invalid_argument (NaN).
        map[0][1] = sigma_pole;
        map[0][3].begin()->second = map[0][3].begin()->second.copy();
        map[0][3].begin()->second(0, 0) = std::numeric_limits<double>::quiet_NaN();
        bool caught_k1_runtime = false;
        try
        {
            build_qsgw_correlation_map(multi, map, w_pole, {}, nullptr);
        }
        catch (const std::invalid_argument&)
        {
            assert(false);
        }
        catch (const std::runtime_error&)
        {
            caught_k1_runtime = true;
        }
        assert(caught_k1_runtime);
    }

    // Concurrent AAA tolerance-unmet fits must serialize access to global::ofs_myid.
    {
        const std::string warn_path = "test_qsgw_corr_aaa_warn.log";
        std::remove(warn_path.c_str());
        const bool was_open = librpa_int::global::ofs_myid.is_open();
        if (!was_open) librpa_int::global::ofs_myid.open(warn_path);
        const std::vector<double> w_aaa{0.1, 0.25, 0.5, 0.9, 1.5, 2.4, 3.8, 6.0};
        MeanField multi(1, 8, 2, 1, 1);
        multi.get_efermi() = 0.0;
        SpinKFrequencyMatrixMap map;
        for (int k = 0; k < 8; ++k)
        {
            multi.get_eigenvals()[0](k, 0) = -0.2;
            multi.get_eigenvals()[0](k, 1) = 0.5;
            for (const double freq : w_aaa)
            {
                Matz mat(2, 2, librpa_int::MAJOR::ROW);
                for (int i = 0; i < 2; ++i)
                    for (int j = 0; j < 2; ++j)
                        mat(i, j) = cplxdb{1.0 + 0.1 * (i + j), 0.05 * (i - j)} /
                                        cplxdb{1.5, freq} +
                                    cplxdb{0.7, -0.2} / cplxdb{0.4 + 0.05 * k, freq} +
                                    cplxdb{0.3, 0.1} / cplxdb{3.2, freq};
                map[0][k].emplace(freq, std::move(mat));
            }
        }
        CorrelationPotentialSettings aaa;
        aaa.anacon_method = LIBRPA_ANACON_AAA;
        aaa.n_params_anacon = 2;
        aaa.anacon_aaa_tolerance = 1.0e-15;
        const auto res = build_qsgw_correlation_map(multi, map, w_aaa, aaa, nullptr);
        assert(res.at(0).size() == 8);
        if (!was_open)
        {
            librpa_int::global::ofs_myid.close();
            std::ifstream in(warn_path);
            std::string line;
            int count = 0;
            while (std::getline(in, line))
                if (line.find("Warning! AAA source tolerance unmet") != std::string::npos)
                    ++count;
            assert(count == 1);
            std::remove(warn_path.c_str());
        }
    }

    // Discarded NaN must still fail validation even when active < dimension.
    sigma.begin()->second(1, 1) = std::numeric_limits<double>::quiet_NaN();
    expect_invalid(1);
}

// Two independent spinor gauges, including a rectangular coupling to a
// singleton. Two samples deliberately underresolve the two-pole model.
void test_degenerate_block_covariance()
{
    using namespace librpa_int;
    MeanField mf(1, 1, 4, 2, 2);
    mf.get_efermi() = 0.0;
    const double e[] = {-0.5, 0.3, -0.5, 0.9};
    Matz a(4, 4, MAJOR::ROW), b(4, 4, MAJOR::ROW);
    for (int i = 0; i < 4; ++i)
    {
        mf.get_eigenvals()[0](0, i) = e[i];
        for (int j = 0; j < 4; ++j)
        {
            a(i, j) = cplxdb(0.003 * (i + j + 1), 0.002 * (i - j));
            b(i, j) = cplxdb(0.001 * (i * j + 2), 0.003 * (j - i));
        }
    }
    for (double angle : {0.21, 0.78, 1.23})
    {
        Matz u(4, 4, MAJOR::ROW);
        u.zero_out();
        u(0, 0) = u(2, 2) = std::cos(angle);
        u(0, 2) = std::polar(std::sin(angle), 0.72);
        u(2, 0) = -std::conj(u(0, 2));
        u(1, 1) = std::polar(1.0, angle);
        u(3, 3) = 1.0;
        for (const auto mode : {CorrelationPotentialMode::ModeB, CorrelationPotentialMode::ModeA})
            for (int n : {2, 6})
            {
                CorrelationPotentialSettings settings;
                settings.mode = mode;
                std::vector<double> w{0.1, 0.4, 0.9, 1.3, 2.4, 4.0};
                w.resize(n);
                std::map<double, Matz> sigma, rotated;
                for (double f : w)
                {
                    Matz x(4, 4, MAJOR::ROW);
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j)
                            x(i, j) = a(i, j) / cplxdb(-2., f) + b(i, j) / cplxdb(3., f);
                    sigma[f] = x;
                    rotated[f] = transpose(u, true) * x * u;
                }
                const auto h = build_qsgw_correlation_potential(mf, w, sigma, 0, 0, settings);
                const auto g = build_qsgw_correlation_potential(mf, w, rotated, 0, 0, settings);
                const auto expected = transpose(u, true) * h * u;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                    {
                        assert_close(g(i, j), expected(i, j), 1e-11);
                        if (n == 6)
                        {
                            const auto exact = [&](double t)
                            { return a(i, j) / (t - 2.) + b(i, j) / (t + 3.); };
                            const auto target = (mode == CorrelationPotentialMode::ModeB &&
                                                 e[i] != e[j]) ? exact(0.0) :
                                                    0.5 * (exact(e[i]) + exact(e[j]));
                            assert_close(h(i, j), target, 1e-11);
                        }
                    }
            }
    }
}

void test_minimax_zero_frequency_weights_recover_tau_integral()
{
    TFGrids tfg(16);
    tfg.generate_minimax(0.0114, 25.0);
    const auto weights = compute_minimax_zero_frequency_weights(tfg);
    const auto freqs = tfg.get_freq_nodes();
    const auto taus = tfg.get_time_nodes();
    const auto wtaus = tfg.get_time_weights();
    const auto& cmat = tfg.get_costrans_t2f();
    const auto& smat = tfg.get_sintrans_t2f();
    assert(weights.size() == 16);

    double l1 = 0.0;
    for (double w : weights) l1 += std::abs(w);
    assert(l1 > 1.0 && l1 < 5.0);

    // Exact pole self-energy in imaginary time transformed via actual GreenX C/S matrices.
    const std::vector<double> poles{0.035, 0.12, 0.75, 3.2};
    for (const double eps : poles)
    {
        double tau_integral = 0.0;
        std::vector<double> ft(16);
        for (int n = 0; n < 16; ++n)
        {
            ft[n] = -0.5 * std::exp(-eps * taus[n]);
            tau_integral += 2.0 * wtaus[n] * ft[n];
        }
        double recovered = 0.0;
        for (int m = 0; m < 16; ++m)
        {
            double hm = 0.0;
            for (int n = 0; n < 16; ++n) hm += cmat(m, n) * ft[n];
            recovered += weights[m] * hm;
        }
        assert(std::abs(recovered - tau_integral) < 1.0e-12 * std::abs(tau_integral));
        const double exact = -1.0 / eps;
        assert(std::abs(recovered - exact) < 1.0e-6 * std::abs(exact));
    }

    // Verify full 4-band spinor PT-doublet covariance under mirror-plane rank-2 + 1e-14 noise,
    // random U(2) rotations, and antiunitary time reversal T: Sigma(-k, iw) = J Sigma(k, iw)^T J^dagger.
    MeanField mf(1, 1, 4, 2, 2);
    mf.get_efermi() = 0.0;
    mf.get_eigenvals()[0](0, 0) = -0.50;
    mf.get_eigenvals()[0](0, 1) = -0.50 + 1.0e-12;
    mf.get_eigenvals()[0](0, 2) = 0.40;
    mf.get_eigenvals()[0](0, 3) = 0.40 + 2.0e-12;

    std::map<double, Matz> sigma_k;
    for (int m = 0; m < 16; ++m)
    {
        Matz mat(4, 4, librpa_int::MAJOR::ROW);
        mat.zero_out();
        const auto pole_ha = [&](double eps) -> std::pair<double, double>
        {
            double h = 0.0, a = 0.0;
            for (int n = 0; n < 16; ++n)
            {
                const double ft = -0.5 * std::exp(-eps * taus[n]);
                h += cmat(m, n) * ft;
                a += smat(m, n) * ft;
            }
            return {h, a};
        };
        const auto add_block = [&](int r, int c, cplxdb res, double eps)
        {
            const auto [h, a] = pole_ha(eps);
            const cplxdb h_rc = res * h;
            const cplxdb a_rc = res * a;
            mat(r, c) += h_rc + cplxdb(0.0, 1.0) * a_rc;
            if (r != c) mat(c, r) += std::conj(h_rc) + cplxdb(0.0, 1.0) * std::conj(a_rc);
        };
        // Diagonal 2x2 doublets
        add_block(0, 0, cplxdb(0.4, 0.0), 0.8);
        add_block(1, 1, cplxdb(0.4, 0.0), 0.8);
        add_block(2, 2, cplxdb(0.35, 0.0), 0.9);
        add_block(3, 3, cplxdb(0.35, 0.0), 0.9);
        // Mirror-plane rank-2 off-diagonal block with genuinely complex residues
        // plus 1e-14 mirror-forbidden noise
        add_block(0, 2, cplxdb(0.02, 0.017), 0.05);
        add_block(0, 2, cplxdb(0.15, -0.09), 0.60);
        add_block(1, 3, cplxdb(0.015, -0.011), 0.06);
        add_block(1, 3, cplxdb(0.12, 0.07), 0.70);
        const double noise = 1.5e-14 * ((m % 3) - 1.0);
        mat(0, 3) += cplxdb(noise, -0.7 * noise);
        mat(3, 0) += cplxdb(noise, 0.7 * noise);
        mat(1, 2) += cplxdb(-0.8 * noise, 0.5 * noise);
        mat(2, 1) += cplxdb(-0.8 * noise, -0.5 * noise);
        sigma_k.emplace(freqs[m], std::move(mat));
    }

    // Construct unitary rotation U = diag(Ua, Ub) and time-reversed partner Sigma(-k, iw) = U^dagger Sigma^T U
    Matz u(4, 4, librpa_int::MAJOR::ROW);
    u.zero_out();
    const double th1 = 0.63, th2 = 1.11;
    u(0, 0) = std::cos(th1);
    u(0, 1) = std::polar(std::sin(th1), 0.42);
    u(1, 0) = -std::conj(u(0, 1));
    u(1, 1) = std::cos(th1);
    u(2, 2) = std::cos(th2);
    u(2, 3) = std::polar(std::sin(th2), -0.87);
    u(3, 2) = -std::conj(u(2, 3));
    u(3, 3) = std::cos(th2);

    std::map<double, Matz> sigma_rot, sigma_tr;
    for (const double f : freqs)
    {
        const auto& sk = sigma_k.at(f);
        sigma_rot.emplace(f, transpose(u, true) * sk * u);
        Matz tr(4, 4, librpa_int::MAJOR::ROW);
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) tr(r, c) = sk(c, r);
        sigma_tr.emplace(f, transpose(u, true) * tr * u);
    }

    CorrelationPotentialSettings s_lin;
    s_lin.mode = CorrelationPotentialMode::ModeB;
    s_lin.spinor_pt = true;
    s_lin.offdiag_zero_weights = weights;

    CorrelationPotentialSettings s_def;
    s_def.mode = CorrelationPotentialMode::ModeB;
    s_def.spinor_pt = true;

    const auto vc_k = build_qsgw_correlation_potential(mf, freqs, sigma_k, 0, 0, s_lin);
    const auto vc_rot = build_qsgw_correlation_potential(mf, freqs, sigma_rot, 0, 0, s_lin);
    const auto vc_tr = build_qsgw_correlation_potential(mf, freqs, sigma_tr, 0, 0, s_lin);
    const auto vc_def = build_qsgw_correlation_potential(mf, freqs, sigma_k, 0, 0, s_def);

    const auto exp_rot = transpose(u, true) * vc_k * u;
    Matz vc_k_conj(4, 4, librpa_int::MAJOR::ROW);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) vc_k_conj(r, c) = std::conj(vc_k(r, c));
    const auto exp_tr = transpose(u, true) * vc_k_conj * u;

    assert(std::abs(vc_k(0, 2).imag()) > 1.0e-2);
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            assert_close(vc_k(r, c), std::conj(vc_k(c, r)), 1.0e-15);
            assert_close(vc_rot(r, c), exp_rot(r, c), 1.0e-13);
            assert_close(vc_tr(r, c), exp_tr(r, c), 1.0e-13);
            // Diagonal 2x2 doublet blocks must match default energy-dependent continuation exactly.
            if ((r / 2) == (c / 2))
                assert_close(vc_k(r, c), vc_def(r, c), 1.0e-15);
        }
    }

    // Mixed 1x1 singleton + 2x2 doublet test
    MeanField mf_mix(1, 1, 3, 3, 1);
    mf_mix.get_efermi() = 0.0;
    mf_mix.get_eigenvals()[0](0, 0) = -0.6;
    mf_mix.get_eigenvals()[0](0, 1) = 0.2;
    mf_mix.get_eigenvals()[0](0, 2) = 0.7;
    std::map<double, Matz> sig_mix;
    for (int m = 0; m < 16; ++m)
    {
        Matz mat(3, 3, librpa_int::MAJOR::ROW);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                mat(r, c) = sigma_k.at(freqs[m])(r, c);
        sig_mix.emplace(freqs[m], std::move(mat));
    }
    CorrelationPotentialSettings s_mix = s_lin;
    s_mix.spinor_pt = false;
    const auto vc_mix = build_qsgw_correlation_potential(mf_mix, freqs, sig_mix, 0, 0, s_mix);
    assert_close(vc_mix(0, 2), vc_k(0, 2), 1.0e-14);
    assert_close(vc_mix(2, 0), std::conj(vc_mix(0, 2)), 1.0e-15);

    // Even Lagrange weights check & validation checks
    const auto w_lag = compute_even_lagrange_zero_weights(freqs);
    assert(w_lag.size() == 16);
    double sum_lag = 0.0;
    for (double w : w_lag) sum_lag += w;
    assert(std::abs(sum_lag - 1.0) < 1.0e-12);

    // Invalid configurations must throw
    auto expect_invalid = [](auto fn)
    {
        try { fn(); }
        catch (const std::invalid_argument&) { return; }
        assert(false);
    };
    expect_invalid([&]() {
        CorrelationPotentialSettings bad = s_lin;
        bad.mode = CorrelationPotentialMode::ModeA;
        build_qsgw_correlation_potential(mf, freqs, sigma_k, 0, 0, bad);
    });
    expect_invalid([&]() {
        CorrelationPotentialSettings bad = s_lin;
        bad.offdiag_zero_weights.pop_back();
        build_qsgw_correlation_potential(mf, freqs, sigma_k, 0, 0, bad);
    });
    expect_invalid([&]() {
        TFGrids bad_tfg(4);
        bad_tfg.generate_evenspaced(0.1, 0.5);
        compute_minimax_zero_frequency_weights(bad_tfg);
    });
}

void test_symmetry_multiplet_roundoff_covariance()
{
    using namespace librpa_int;
    MeanField mf(1, 1, 5, 5, 1);
    mf.get_efermi() = 0.0;
    // Isolated 2-fold doublet (width 5e-11 Ha) and 3-fold triplet (width 8e-11 Ha),
    // far above the 64*eps machine-roundoff threshold yet well below 1e-8 Ha.
    const double e[] = {-0.3, -0.3 + 5.0e-11, 0.4, 0.4 + 3.0e-11, 0.4 + 8.0e-11};
    Matz a(5, 5, MAJOR::ROW), b(5, 5, MAJOR::ROW);
    for (int i = 0; i < 5; ++i)
    {
        mf.get_eigenvals()[0](0, i) = e[i];
        for (int j = 0; j < 5; ++j)
        {
            a(i, j) = cplxdb(0.004 * (i + j + 1), 0.001 * (i - j));
            b(i, j) = cplxdb(0.002 * (i * j + 1), 0.002 * (j - i));
        }
    }
    const std::vector<double> w{0.1, 0.4, 0.9, 1.8, 3.2, 5.0};
    std::map<double, Matz> sigma;
    for (double f : w)
    {
        Matz x(5, 5, MAJOR::ROW);
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j)
                x(i, j) = a(i, j) / cplxdb(-2.0, f) + b(i, j) / cplxdb(3.0, f);
        sigma[f] = x;
    }
    Matz u(5, 5, MAJOR::ROW);
    u.zero_out();
    const double th = 0.63;
    u(0, 0) = u(1, 1) = std::cos(th);
    u(0, 1) = std::polar(std::sin(th), 0.41);
    u(1, 0) = -std::conj(u(0, 1));
    const double ph = 0.87;
    u(2, 2) = std::cos(ph);
    u(2, 3) = std::sin(ph);
    u(3, 2) = -std::sin(ph);
    u(3, 3) = std::cos(ph);
    u(4, 4) = std::polar(1.0, 0.55);
    std::map<double, Matz> rotated;
    for (double f : w) rotated[f] = transpose(u, true) * sigma[f] * u;

    CorrelationPotentialSettings sym_settings;
    sym_settings.mode = CorrelationPotentialMode::ModeB;
    sym_settings.is_fd_matsubara = true;
    sym_settings.symmetry_degeneracy_tol_ha = 1.0e-8;
    const auto h = build_qsgw_correlation_potential(mf, w, sigma, 0, 0, sym_settings);
    const auto g = build_qsgw_correlation_potential(mf, w, rotated, 0, 0, sym_settings);
    const auto expected = transpose(u, true) * h * u;
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) assert_close(g(i, j), expected(i, j), 1.0e-11);

    // Distinct levels separated by 1e-6 Ha (> 1e-8 Ha) must NOT be merged.
    MeanField mf_split(1, 1, 2, 2, 1);
    mf_split.get_efermi() = 0.0;
    mf_split.get_eigenvals()[0](0, 0) = -0.5;
    mf_split.get_eigenvals()[0](0, 1) = -0.5 + 1.0e-6;
    std::map<double, Matz> sigma_split;
    for (double f : w)
    {
        Matz x(2, 2, MAJOR::ROW);
        x(0, 0) = x(1, 1) = 0.03 / cplxdb(-2.0, f);
        x(0, 1) = x(1, 0) = 0.01 / cplxdb(-2.0, f);
        sigma_split[f] = x;
    }
    const auto h_split = build_qsgw_correlation_potential(mf_split, w, sigma_split, 0, 0, sym_settings);
    assert_close(h_split(0, 1), -0.005, 1.0e-11);
}

void test_live_eigenbasis_band_crossing_covariance()
{
    using namespace librpa_int;
    using librpa_int::qsgw::build_active_correlation_potential;
    using librpa_int::qsgw::build_active_correlation_potential_in_live_basis;
    using librpa_int::qsgw::build_qsgw_correlation_potential_in_live_basis;

    // Mimic a crystal high-symmetry line where a 1-fold A1 singlet (ref 2)
    // crosses below a 2-fold E doublet (ref 0, 1), so sorted live order is
    // [A1, E1, E2] while fixed-reference order remains [E1, E2, A1].
    MeanField mf(1, 1, 3, 3, 1);
    mf.get_efermi() = 0.0;
    const double e_a1 = -0.35;
    const double e_e = 0.25;
    mf.get_eigenvals()[0](0, 0) = e_a1;
    mf.get_eigenvals()[0](0, 1) = e_e;
    mf.get_eigenvals()[0](0, 2) = e_e + 4.0e-11;  // roundoff inside E doublet

    // Symmetry-covariant Sigma(i*omega) in the fixed reference basis [E1, E2, A1]:
    // E doublet block (0..1) is proportional to I_2, A1 block (2) has distinct poles,
    // no E-A1 coupling by Schur's lemma.
    const std::vector<double> w{0.08, 0.25, 0.7, 1.5, 3.0, 6.0};
    std::map<double, Matz> sigma_k;
    for (double f : w)
    {
        Matz s(3, 3, MAJOR::ROW);
        s.zero_out();
        const cplxdb sig_e = 0.06 / cplxdb(-1.8, f) + 0.02 / cplxdb(2.4, f);
        const cplxdb sig_a1 = 0.04 / cplxdb(-1.2, f) + 0.05 / cplxdb(1.9, f);
        s(0, 0) = sig_e;
        s(1, 1) = sig_e;
        s(2, 2) = sig_a1;
        sigma_k[f] = s;
    }

    // Entering live eigenframe U_k: col 0 = A1 (ref 2), cols 1..2 = rotated E (ref 0..1).
    Matz u_k(3, 3, MAJOR::ROW);
    u_k.zero_out();
    u_k(2, 0) = std::polar(1.0, 0.31);
    const double th = 0.57;
    u_k(0, 1) = std::cos(th);
    u_k(1, 1) = std::polar(std::sin(th), 0.73);
    u_k(0, 2) = -std::conj(u_k(1, 1));
    u_k(1, 2) = std::cos(th);

    // Symmetry star partner k' = g k related by sewing matrix B_g (block-diagonal
    // on E (+) A1) and an independent live-doublet gauge W_g: U_{k'} = B_g U_k W_g.
    Matz b_g(3, 3, MAJOR::ROW);
    b_g.zero_out();
    const double phi = 1.12;
    b_g(0, 0) = std::cos(phi);
    b_g(0, 1) = std::polar(std::sin(phi), -0.45);
    b_g(1, 0) = -std::conj(b_g(0, 1));
    b_g(1, 1) = std::cos(phi);
    b_g(2, 2) = std::polar(1.0, -0.82);

    Matz w_g(3, 3, MAJOR::ROW);
    w_g.zero_out();
    w_g(0, 0) = std::polar(1.0, 0.19);
    const double psi = 0.89;
    w_g(1, 1) = std::cos(psi);
    w_g(1, 2) = std::polar(std::sin(psi), 0.62);
    w_g(2, 1) = -std::conj(w_g(1, 2));
    w_g(2, 2) = std::cos(psi);

    const Matz u_kp = b_g * u_k * w_g;
    std::map<double, Matz> sigma_kp;
    for (double f : w)
    {
        // Also add a tiny cross-representation E-E off-diagonal rotation test via B_g
        // and store in column-major order to verify storage-layout normalization.
        Matz rot = b_g * sigma_k[f] * transpose(b_g, true);
        sigma_kp[f] = Matz(3, 3, rot.ptr(), MAJOR::ROW, MAJOR::COL);
    }

    CorrelationPotentialSettings settings;
    settings.mode = CorrelationPotentialMode::ModeB;
    settings.is_fd_matsubara = true;
    settings.symmetry_degeneracy_tol_ha = 1.0e-8;

    // Verify fixed-reference Mode B breaks E-doublet degeneracy under the crossing:
    const Matz vc_fixed = build_qsgw_correlation_potential(mf, w, sigma_k, 0, 0, settings);
    assert(std::abs(vc_fixed(0, 0) - vc_fixed(1, 1)) > 1.0e-3);

    // Verify live-eigenbasis Mode B preserves exact E-doublet degeneracy,
    // exact analytic two-pole values, and exact star covariance B_g Vc(k) B_g^dagger.
    const Matz vc_k = build_qsgw_correlation_potential_in_live_basis(mf, w, sigma_k, u_k, 0, 0, settings);
    const Matz vc_kp =
        build_qsgw_correlation_potential_in_live_basis(mf, w, sigma_kp, u_kp, 0, 0, settings);
    const Matz expected_kp = b_g * vc_k * transpose(b_g, true);
    const double exact_e = 0.06 / (e_e - 1.8) + 0.02 / (e_e + 2.4);
    const double exact_a1 = 0.04 / (e_a1 - 1.2) + 0.05 / (e_a1 + 1.9);
    assert_close(vc_k(0, 0), exact_e, 1.0e-10);
    assert_close(vc_k(1, 1), exact_e, 1.0e-10);
    assert_close(vc_k(2, 2), exact_a1, 1.0e-10);
    assert_close(vc_k(0, 1), 0.0, 1.0e-12);
    assert_close(vc_k(0, 2), 0.0, 1.0e-12);
    assert_close(vc_k(1, 2), 0.0, 1.0e-12);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) assert_close(vc_kp(i, j), expected_kp(i, j), 1.0e-11);

    // Cut-aware active block with hybridization + active level rising above an inactive
    // reference state (live index 3 in ref [0..2], live index 2 = ref 3 inactive,
    // live index 4 = ref 4 inactive with a pathological pole right at its own energy).
    MeanField mf_cut(1, 1, 5, 5, 1);
    mf_cut.get_efermi() = 0.0;
    mf_cut.get_eigenvals()[0](0, 0) = -0.4;
    mf_cut.get_eigenvals()[0](0, 1) = -0.4 + 3.0e-11;  // active doublet
    mf_cut.get_eigenvals()[0](0, 2) = 0.3;             // inactive ref 3
    mf_cut.get_eigenvals()[0](0, 3) = 0.5;             // active singlet above ref 3
    mf_cut.get_eigenvals()[0](0, 4) = 2.0;             // inactive ref 4

    Matz u_cut(5, 5, MAJOR::ROW);
    u_cut.zero_out();
    // Dense 3x3 unitary mixing ref {0,1,2} into live {0,1,3}.
    const double a1 = 0.43, a2 = 0.67;
    Matz r1(3, 3, MAJOR::ROW), r2(3, 3, MAJOR::ROW);
    r1.zero_out();
    r2.zero_out();
    r1(0, 0) = std::cos(a1);
    r1(0, 1) = std::polar(std::sin(a1), 0.2);
    r1(1, 0) = -std::conj(r1(0, 1));
    r1(1, 1) = std::cos(a1);
    r1(2, 2) = 1.0;
    r2(0, 0) = 1.0;
    r2(1, 1) = std::cos(a2);
    r2(1, 2) = std::polar(std::sin(a2), -0.5);
    r2(2, 1) = -std::conj(r2(1, 2));
    r2(2, 2) = std::cos(a2);
    const Matz u3 = r1 * r2;
    const int live_cols[3] = {0, 1, 3};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) u_cut(i, live_cols[j]) = u3(i, j);
    u_cut(3, 2) = 1.0;
    u_cut(4, 4) = 1.0;

    std::map<double, Matz> sigma_cut;
    std::map<double, Matz> sigma_cut_regular;
    for (double f : w)
    {
        Matz s(5, 5, MAJOR::ROW);
        s.zero_out();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
            {
                const cplxdb c1(0.01 * (i + j + 1), 0.002 * (i - j));
                const cplxdb c2(0.005 * ((i == j) ? 2.0 : 0.5), 0.001 * (j - i));
                s(i, j) = c1 / cplxdb(-2.2, f) + c2 / cplxdb(3.1, f);
            }
        s(3, 3) = 0.02 / cplxdb(-1.5, f);
        Matz s_reg = s.copy();
        s_reg(4, 4) = 0.01 / cplxdb(-1.0, f);
        // Put a pole right at ref 4's real energy (2.0) so evaluating inactive ref 4 would fail.
        s(4, 4) = 0.05 / cplxdb(-2.0, f);
        sigma_cut[f] = s;
        sigma_cut_regular[f] = s_reg;
    }

    const Matz vc_cut =
        build_active_correlation_potential_in_live_basis(mf_cut, w, sigma_cut, u_cut, 0, 0, settings, 3);
    const Matz vc_full = build_qsgw_correlation_potential_in_live_basis(
        mf_cut, w, sigma_cut_regular, u_cut, 0, 0, settings);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) assert_close(vc_cut(i, j), vc_full(i, j), 1.0e-11);

    // When U = I, live_eigenbasis must match fixed_reference identically on the active block.
    Matz eye(5, 5, MAJOR::ROW);
    eye.zero_out();
    for (int i = 0; i < 5; ++i) eye(i, i) = 1.0;
    const Matz vc_eye_live = build_active_correlation_potential_in_live_basis(
        mf_cut, w, sigma_cut_regular, eye, 0, 0, settings, 3);
    const Matz vc_eye_fixed =
        build_active_correlation_potential(mf_cut, w, sigma_cut_regular, 0, 0, settings, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) assert_close(vc_eye_live(i, j), vc_eye_fixed(i, j), 1.0e-13);
}

void test_smooth_mode_b_accidental_crossing_and_far_band_identity()
{
    using namespace librpa_int;
    constexpr double ha2ev = 27.211386245988;
    const double sigma_ha = 0.30 / ha2ev;
    const std::vector<double> w{0.04, 0.09, 0.2, 0.45, 0.9, 1.6, 2.8, 4.5, 7.0, 11.0};

    // 1. Accidental near-degeneracy at +7.95 eV rotated by 38 deg (mimics MoS2 bands 19-20).
    const double e0 = 7.95 / ha2ev;
    const double split_ha = 0.0008 / ha2ev;  // 0.8 meV splitting
    const double theta = 0.663225;           // 38 degrees
    Matz u2(2, 2, MAJOR::ROW);
    u2(0, 0) = std::cos(theta);
    u2(0, 1) = std::polar(std::sin(theta), 0.37);
    u2(1, 0) = -std::conj(u2(0, 1));
    u2(1, 1) = std::cos(theta);

    std::map<double, Matz> sigma_rot;
    for (double f : w)
    {
        Matz diag(2, 2, MAJOR::ROW);
        diag.zero_out();
        diag(0, 0) = -0.08 / cplxdb(-1.2, f) - 0.06 / cplxdb(1.8, f);
        diag(1, 1) = -0.32 / cplxdb(-0.75, f) - 0.14 / cplxdb(2.2, f);
        sigma_rot[f] = transpose(u2, true) * diag * u2;
    }

    MeanField mf_exact(1, 1, 2, 2, 1);
    mf_exact.get_efermi() = 0.0;
    mf_exact.get_eigenvals()[0](0, 0) = e0;
    mf_exact.get_eigenvals()[0](0, 1) = e0;

    MeanField mf_split(1, 1, 2, 2, 1);
    mf_split.get_efermi() = 0.0;
    mf_split.get_eigenvals()[0](0, 0) = e0 - 0.5 * split_ha;
    mf_split.get_eigenvals()[0](0, 1) = e0 + 0.5 * split_ha;

    CorrelationPotentialSettings unsmooth_cfg;
    unsmooth_cfg.mode = CorrelationPotentialMode::ModeB;
    unsmooth_cfg.smooth_degeneracy_width_ha = 0.0;

    CorrelationPotentialSettings smooth_cfg = unsmooth_cfg;
    smooth_cfg.smooth_degeneracy_width_ha = sigma_ha;

    const Matz vc_exact = build_qsgw_correlation_potential(mf_exact, w, sigma_rot, 0, 0, unsmooth_cfg);
    const Matz vc_unsmooth = build_qsgw_correlation_potential(mf_split, w, sigma_rot, 0, 0, unsmooth_cfg);
    const Matz vc_smooth = build_qsgw_correlation_potential(mf_split, w, sigma_rot, 0, 0, smooth_cfg);

    // Unsmoothed Mode B jumps discontinuously by > 100 meV (> 0.004 Ha) across the 0.8 meV split.
    assert(std::abs(vc_unsmooth(0, 1) - vc_exact(0, 1)) > 0.004);
    // Smooth Mode B stays continuous with exact degeneracy (< 5e-5 Ha), matches the
    // windowed blend formula, and stays Hermitian.
    const double w_expected =
        std::exp(-std::pow(split_ha / sigma_ha, 2) -
                 std::pow(std::abs(e0) / smooth_cfg.smooth_degeneracy_window_ha, 8));
    assert(std::abs(vc_smooth(0, 1) - vc_exact(0, 1)) < 5.0e-5);
    assert_close(vc_smooth(0, 1),
                 w_expected * vc_exact(0, 1) + (1.0 - w_expected) * vc_unsmooth(0, 1), 1.0e-6);
    assert(std::abs(vc_smooth(0, 0) - vc_exact(0, 0)) < 1.0e-3);
    assert(std::abs(vc_smooth(0, 1) - std::conj(vc_smooth(1, 0))) < 1.0e-14);

    // 2. Far-separated bands (|de| >= 6 * sigma_ha) match unsmoothed Mode B bit-for-bit.
    MeanField mf_far(1, 1, 3, 3, 1);
    mf_far.get_efermi() = 0.0;
    mf_far.get_eigenvals()[0](0, 0) = -0.20;
    mf_far.get_eigenvals()[0](0, 1) = 0.05;
    mf_far.get_eigenvals()[0](0, 2) = 0.35;
    std::map<double, Matz> sigma_far;
    for (double f : w)
    {
        Matz m(3, 3, MAJOR::ROW);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                m(i, j) = cplxdb(0.01 * (i + j + 1), 0.002 * (i - j)) / cplxdb(-1.8, f) +
                          cplxdb(0.004 * (i * j + 1), 0.001 * (j - i)) / cplxdb(2.7, f);
        sigma_far[f] = std::move(m);
    }
    const Matz vc_far_unsmooth = build_qsgw_correlation_potential(mf_far, w, sigma_far, 0, 0, unsmooth_cfg);
    const Matz vc_far_smooth = build_qsgw_correlation_potential(mf_far, w, sigma_far, 0, 0, smooth_cfg);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) assert(vc_far_smooth(i, j) == vc_far_unsmooth(i, j));

    // Also verify compatibility with linear offdiag_zero_weights on both far and near pairs.
    const auto lin_weights = compute_even_lagrange_zero_weights(w);
    CorrelationPotentialSettings lin_unsmooth = unsmooth_cfg;
    lin_unsmooth.offdiag_zero_weights = lin_weights;
    CorrelationPotentialSettings lin_smooth = smooth_cfg;
    lin_smooth.offdiag_zero_weights = lin_weights;
    const Matz vc_far_lin_u = build_qsgw_correlation_potential(mf_far, w, sigma_far, 0, 0, lin_unsmooth);
    const Matz vc_far_lin_s = build_qsgw_correlation_potential(mf_far, w, sigma_far, 0, 0, lin_smooth);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) assert(vc_far_lin_s(i, j) == vc_far_lin_u(i, j));

    // 3. Multiplet block unitary covariance + analytic blend value for nearby doublet-singlet pair.
    MeanField mf_mult(1, 1, 4, 4, 1);
    mf_mult.get_efermi() = 0.0;
    const double em[4] = {-0.20, -0.20, -0.194, 0.50};
    for (int i = 0; i < 4; ++i) mf_mult.get_eigenvals()[0](0, i) = em[i];
    Matz a(4, 4, MAJOR::ROW), b(4, 4, MAJOR::ROW);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
        {
            a(i, j) = cplxdb(0.006 * (i + j + 1), 0.002 * (i - j));
            b(i, j) = cplxdb(0.003 * (i * j + 2), 0.001 * (j - i));
        }
    Matz u4(4, 4, MAJOR::ROW);
    u4.zero_out();
    u4(0, 0) = u4(1, 1) = std::cos(0.73);
    u4(0, 1) = std::polar(std::sin(0.73), -0.51);
    u4(1, 0) = -std::conj(u4(0, 1));
    u4(2, 2) = std::polar(1.0, 0.44);
    u4(3, 3) = std::polar(1.0, -0.29);
    std::map<double, Matz> sigma_m, sigma_m_rot;
    for (double f : w)
    {
        Matz x(4, 4, MAJOR::ROW);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                x(i, j) = a(i, j) / cplxdb(-2.1, f) + b(i, j) / cplxdb(2.9, f);
        sigma_m[f] = x;
        sigma_m_rot[f] = transpose(u4, true) * x * u4;
    }
    const Matz vc_m = build_qsgw_correlation_potential(mf_mult, w, sigma_m, 0, 0, smooth_cfg);
    const Matz vc_m_rot = build_qsgw_correlation_potential(mf_mult, w, sigma_m_rot, 0, 0, smooth_cfg);
    const Matz expected_rot = transpose(u4, true) * vc_m * u4;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
        {
            assert_close(vc_m_rot(i, j), expected_rot(i, j), 1.0e-11);
            const auto exact_ij = [&](double t)
            { return a(i, j) / (t - 2.1) + b(i, j) / (t + 2.9); };
            if (em[i] == em[j])
                assert_close(vc_m(i, j), exact_ij(em[i]), 1.0e-11);
            else
            {
                const double ratio = (em[i] - em[j]) / sigma_ha;
                const double mean_e = 0.5 * (em[i] + em[j]);
                const double mratio = std::abs(mean_e) / smooth_cfg.smooth_degeneracy_window_ha;
                const double env = mratio >= 1.55 ? 36.0 : std::pow(mratio, 8);
                const double arg = ratio * ratio + env;
                const double wt = (std::abs(ratio) >= 6.0 || arg >= 36.0) ? 0.0 : std::exp(-arg);
                const auto target = wt * exact_ij(mean_e) + (1.0 - wt) * exact_ij(0.0);
                assert_close(vc_m(i, j), target, 1.0e-11);
            }
        }

    // 4. Reject negative / NaN smooth_degeneracy_width_ha and smooth_degeneracy_window_ha.
    for (double bad : {-1.0e-4, std::numeric_limits<double>::quiet_NaN()})
    {
        CorrelationPotentialSettings bad_cfg = smooth_cfg;
        bad_cfg.smooth_degeneracy_width_ha = bad;
        bool threw = false;
        try { (void)build_qsgw_correlation_potential(mf_exact, w, sigma_rot, 0, 0, bad_cfg); }
        catch (const std::invalid_argument&) { threw = true; }
        assert(threw);

        CorrelationPotentialSettings bad_win = smooth_cfg;
        bad_win.smooth_degeneracy_window_ha = bad;
        threw = false;
        try { (void)build_qsgw_correlation_potential(mf_exact, w, sigma_rot, 0, 0, bad_win); }
        catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }

    // 5. Deep semi-core near-degenerate pair (-38.55 eV, 5 meV split, mimics Mo 4p) stays
    // bit-for-bit identical to pure E = 0 Mode B so off-diagonal Pade avoids Auger branch cuts.
    MeanField mf_core(1, 1, 2, 2, 1);
    mf_core.get_efermi() = 0.0;
    mf_core.get_eigenvals()[0](0, 0) = -38.553 / ha2ev;
    mf_core.get_eigenvals()[0](0, 1) = -38.548 / ha2ev;
    const Matz vc_core_unsmooth = build_qsgw_correlation_potential(mf_core, w, sigma_rot, 0, 0, unsmooth_cfg);
    const Matz vc_core_smooth = build_qsgw_correlation_potential(mf_core, w, sigma_rot, 0, 0, smooth_cfg);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) assert(vc_core_smooth(i, j) == vc_core_unsmooth(i, j));
}

void test_thermal_even_lagrange_zero_weights_and_covariance()
{
    // 42-point thermal IR-like positive fermionic Matsubara grid (T=300K, beta=1052.58 Ha^-1).
    const double beta = 1052.5834160135562;
    const double pi_over_beta = 3.14159265358979323846 / beta;
    std::vector<double> freqs;
    for (int n : {0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 29, 38, 50, 66, 88, 117, 156, 208,
                  278, 372, 498, 668, 896, 1202, 1614, 2168, 2912, 3912, 5256, 7062, 9490,
                  12752, 17136, 23028, 30948, 41592, 55898, 75126, 100968, 135700})
        freqs.push_back((2.0 * n + 1.0) * pi_over_beta);
    assert(freqs.size() == 42);

    const auto weights = librpa_int::qsgw::compute_thermal_even_lagrange_zero_weights(freqs);
    assert(weights.size() == freqs.size());
    double sum = 0.0, l1 = 0.0;
    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        sum += weights[j];
        l1 += std::abs(weights[j]);
        if (j >= 4) assert(weights[j] == 0.0);
    }
    assert_close(sum, 1.0, 1.0e-14);
    assert_close(l1, 1.48828125, 1.0e-12);

    // Exact reproduction of any even polynomial through omega^6 at omega = 0.
    double poly0 = 0.0;
    for (std::size_t j = 0; j < freqs.size(); ++j)
    {
        const double x = freqs[j] * freqs[j];
        poly0 += weights[j] * (-0.37 + 12.5 * x - 4.2e3 * x * x + 8.1e5 * x * x * x);
    }
    assert_close(poly0, -0.37, 1.0e-12);

    // Unitary covariance and zero noise amplification on symmetry-forbidden 1e-14 off-diagonal.
    MeanField mf(1, 1, 4, 4, 2);
    mf.get_efermi() = 0.0;
    mf.get_eigenvals()[0](0, 0) = -0.35;
    mf.get_eigenvals()[0](0, 1) = -0.35;
    mf.get_eigenvals()[0](0, 2) = 0.45;
    mf.get_eigenvals()[0](0, 3) = 0.45;

    std::map<double, Matz> sigma;
    for (std::size_t m = 0; m < freqs.size(); ++m)
    {
        const double f = freqs[m];
        Matz mat(4, 4, librpa_int::MAJOR::ROW);
        mat.zero_out();
        for (int b = 0; b < 4; ++b)
        {
            const double pole = b < 2 ? -1.1 : 1.3;
            mat(b, b) = 0.12 / cplxdb(-pole, f);
        }
        // Symmetry-allowed coupling (0,2) plus 1e-14 forbidden noise in (1,3) & (0,3)
        const cplxdb c02 = cplxdb(0.05, 0.02) / (1.0 + f * f / 0.8);
        mat(0, 2) = c02;
        mat(2, 0) = std::conj(c02);
        const double nval = 1.0e-14 * ((static_cast<int>(m) % 5) - 2.0);
        mat(1, 3) = cplxdb(nval, -0.5 * nval);
        mat(3, 1) = cplxdb(nval, 0.5 * nval);
        sigma.emplace(f, std::move(mat));
    }

    Matz u(4, 4, librpa_int::MAJOR::ROW);
    u.zero_out();
    const double th1 = 0.71, th2 = 1.04;
    u(0, 0) = std::cos(th1); u(0, 1) = std::polar(std::sin(th1), 0.31);
    u(1, 0) = -std::conj(u(0, 1)); u(1, 1) = std::cos(th1);
    u(2, 2) = std::cos(th2); u(2, 3) = std::polar(std::sin(th2), -0.64);
    u(3, 2) = -std::conj(u(2, 3)); u(3, 3) = std::cos(th2);

    std::map<double, Matz> sigma_rot;
    for (const double f : freqs) sigma_rot.emplace(f, transpose(u, true) * sigma.at(f) * u);

    CorrelationPotentialSettings cfg;
    cfg.mode = CorrelationPotentialMode::ModeB;
    cfg.is_fd_matsubara = true;
    cfg.spinor_pt = true;
    cfg.offdiag_zero_weights = weights;
    cfg.smooth_degeneracy_width_ha = 0.30 / 27.211386245988;

    const auto vc = build_qsgw_correlation_potential(mf, freqs, sigma, 0, 0, cfg);
    const auto vc_rot = build_qsgw_correlation_potential(mf, freqs, sigma_rot, 0, 0, cfg);
    const auto exp_rot = transpose(u, true) * vc * u;

    assert_close(vc(0, 2), cplxdb(0.05, 0.02), 1.0e-9);
    assert(std::abs(vc(1, 3)) < 1.0e-13);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            assert_close(vc_rot(r, c), exp_rot(r, c), 1.0e-13);
}

int main()
{
    test_minimax_zero_frequency_weights_recover_tau_integral();
    test_thermal_even_lagrange_zero_weights_and_covariance();
    {
        MeanField mf(1, 1, 2, 1, 2);
        mf.get_efermi() = 0;
        mf.get_eigenvals()[0](0, 0) = -0.5;
        mf.get_eigenvals()[0](0, 1) = -0.5 + 5e-12;
        const std::vector<double> w{0.2, 1.0};
        std::map<double, Matz> sigma;
        for (double f : w)
        {
            Matz x(2, 2);
            x(0, 0) = x(1, 1) = 0.03 / cplxdb(-2., f);
            x(0, 1) = x(1, 0) = 0.01 / cplxdb(-2., f);
            sigma[f] = x;
        }
        CorrelationPotentialSettings s;
        auto vc = [&]() { return build_qsgw_correlation_potential(mf, w, sigma, 0, 0, s)(0, 1); };
        assert_close(vc(), -0.005);
        s.spinor_pt = true;
        assert_close(vc(), 0.01 / (-2.5 + 2.5e-12));
        mf.get_eigenvals()[0](0, 1) = -0.5 + 1e-8;
        assert_close(vc(), -0.005);
    }
    test_degenerate_block_covariance();
    test_symmetry_multiplet_roundoff_covariance();
    test_live_eigenbasis_band_crossing_covariance();
    test_smooth_mode_b_accidental_crossing_and_far_band_identity();
    test_cut_avoids_unused_continuations();
    test_selected_methods_against_rational_matrix();
    test_matsubara_two_pole_staticization();
    test_ridge_selection_with_noisy_samples();
    test_mode_a_and_b_match_upstream_pade_without_qsgw_rounding();
    test_optional_resampling_matches_the_upstream_two_stage_pade();
    test_two_stage_parameter_counts_follow_upstream_order();
    test_complex_spinor_staticization_against_analytic_rational_reference();
    test_spin_and_kpoint_selection_against_analytic_rational_reference();
    return 0;
}
