#pragma once

#include <map>
#include <vector>

#include "../../math/matrix_m.h"
#include "../meanfield.h"
#include "../timefreq.h"
#include "hamiltonian_cut.h"
#include "librpa_enums.h"

namespace librpa_int
{
namespace qsgw
{

enum class CorrelationPotentialMode
{
    ModeA,
    ModeB,
};

struct CorrelationPotentialSettings
{
    CorrelationPotentialMode mode = CorrelationPotentialMode::ModeB;
    LibrpaAnalyContMethod anacon_method = LIBRPA_ANACON_PADE;
    double anacon_aaa_tolerance = 1.0e-13;
    double anacon_ridge_lambda = 1.0e-12;
    double anacon_ridge_den_weight = 10.0;
    int n_params_anacon = -1;
    int n_params_anacon_resample = -1;
    std::vector<cplxdb> resample_imagfreqs;
    bool spinor_pt = false;
    bool is_fd_matsubara = false;
    // Optional real scalar weights applied to the Hermitian part
    //   H(i omega_f) = 0.5 * (Sigma(i omega_f) + Sigma(i omega_f)^dagger)
    // for distinct-level off-diagonal blocks (a != b) in Mode B:
    //   V_c(a, b) = sum_f w_f * H_{a, b}(i omega_f).
    // Empty (default) preserves the original per-block/per-element analytic continuation.
    // Diagonal level blocks (a == b) always retain energy-dependent continuation.
    std::vector<double> offdiag_zero_weights;
    double symmetry_degeneracy_tol_ha = 0.0;
    // Optional Gaussian energy-difference width (in Ha) for Mode B off-diagonal
    // value blending near accidental degeneracies, modulated by a smooth octic
    // mean-energy envelope exp(-(|(e_i + e_j)/2| / E_win)^8) around E_F:
    //   w = exp(-((e_i - e_j) / sigma)^2 - (|(e_i + e_j)/2| / E_win)^8),
    //   V_c(i, j) = w * H_{i,j}((e_i + e_j)/2) + (1 - w) * V_c^{ModeB,0}(i, j).
    // Zero width (default in low-level settings) preserves exact unsmoothed Mode B.
    // Zero window disables the mean-energy envelope; default 22 eV keeps deep
    // semi-core shells at pole-free E = 0 Mode B.
    double smooth_degeneracy_width_ha = 0.0;
    double smooth_degeneracy_window_ha = 22.0 / 27.211386245988;
};

// Solve C_t2f^T w = 2 * w_tau so sum_f w_f H(i omega_f) algebraically cancels the
// GreenX cosine transform matrix and recovers 2 * sum_n w_tau_n Sigma_c^cos(tau_n).
std::vector<double> compute_minimax_zero_frequency_weights(const TFGrids& tfg);

// Even-frequency Lagrange weights in x = omega^2 at x = 0:
//   w_j = prod_{l != j} omega_l^2 / (omega_l^2 - omega_j^2).
std::vector<double> compute_even_lagrange_zero_weights(
    const std::vector<double>& source_frequencies);

// Thermal fermionic Matsubara variant: uses the lowest k <= max_nodes positive
// frequencies whose even-Lagrange L1 norm stays well-conditioned (<= 5.0),
// zero-padded to source_frequencies.size().
std::vector<double> compute_thermal_even_lagrange_zero_weights(
    const std::vector<double>& source_frequencies,
    std::size_t max_nodes = 4);

Matz build_qsgw_correlation_potential(
    const MeanField& meanfield,
    const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis,
    int spin,
    int kpoint,
    const CorrelationPotentialSettings& settings = {});

// The caller immediately replaces the discarded rows/columns by the cut.
// Preserve the full shape and validate all inputs, including the discarded data.
Matz build_active_correlation_potential(
    const MeanField& meanfield, const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis, int spin, int kpoint,
    const CorrelationPotentialSettings& settings, int active);

// A requested matrix trace requires the complete pre-cut static potential.
const HamiltonianCutOptions* select_correlation_cut_window(
    bool apply_cut, bool write_iteration_matrices, const HamiltonianCutOptions& cut_options);

SpinKMatrixMap build_qsgw_correlation_map(
    const MeanField& live, const SpinKFrequencyMatrixMap& sigma,
    const std::vector<double>& frequencies, const CorrelationPotentialSettings& settings,
    const HamiltonianCutOptions* cut = nullptr);

// Rotate imaginary-axis Sigma from the fixed reference basis into the live
// eigenstates (columns of unitary, C_live = C_ref * U), apply staticization
// in that eigenbasis, and rotate Vc back to the fixed reference basis.
Matz build_qsgw_correlation_potential_in_live_basis(
    const MeanField& meanfield,
    const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis,
    const Matz& unitary,
    int spin,
    int kpoint,
    const CorrelationPotentialSettings& settings = {});

// Cut-aware live-eigenbasis variant: only live multiplets with nonzero support
// in the retained reference block [0, active) are continued, preserving exact
// covariance across band crossings and reference-state hybridization.
Matz build_active_correlation_potential_in_live_basis(
    const MeanField& meanfield, const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis, const Matz& unitary, int spin, int kpoint,
    const CorrelationPotentialSettings& settings, int active);

} // namespace qsgw
} // namespace librpa_int
