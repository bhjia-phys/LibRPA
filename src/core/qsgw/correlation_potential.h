#pragma once

#include <map>
#include <vector>

#include "../../math/matrix_m.h"
#include "../meanfield.h"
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
    double symmetry_degeneracy_tol_ha = 0.0;
};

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
