#pragma once

#include <complex>
#include <cstddef>
#include <deque>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

#include "../../math/complexmatrix.h"
#include "../../math/matrix.h"
#include "../../math/vector3_order.h"
#include "../meanfield.h"
#include "../qsgw/matrix_map.h"
#include "../timefreq.h"
#include "librpa_options.h"

namespace librpa_int::scgw
{

using SpinKMatrixMap = qsgw::SpinKMatrixMap;
using SpinKFrequencyMatrixMap = qsgw::SpinKFrequencyMatrixMap;

//! Precomputed SVD-regularized logarithmic-pole inverse Fourier transform
//! generalizing FHI-aims src/SCGW/poles_fit.f90 to periodic complex-Bloch k-matrices
//! with analytic static-reference subtraction Delta G(iw) = G(iw) - G_ref(iw).
class PoleFitTransform
{
public:
    PoleFitTransform() = default;
    explicit PoleFitTransform(const TFGrids& tfg,
                              int n_poles = -1,
                              double svd_reg = 1.0e-10);
    PoleFitTransform(const std::vector<double>& freq_nodes,
                     const std::vector<double>& freq_weights,
                     const std::vector<double>& time_nodes,
                     int n_poles = -1,
                     double svd_reg = 1.0e-10);

    bool initialized() const noexcept { return !freq_nodes_.empty() && !time_nodes_.empty(); }
    const std::vector<double>& freq_nodes() const noexcept { return freq_nodes_; }
    const std::vector<double>& time_nodes() const noexcept { return time_nodes_; }
    const std::vector<double>& poles() const noexcept { return poles_; }
    const std::vector<double>& even_f2p_weights() const noexcept { return even_f2p_; }
    const std::vector<double>& quad_f2p_weights() const noexcept { return quad_f2p_; }

    //! Transform a single complex-Bloch difference propagator Delta G(iw_l) (with zero 1/(iw) jump)
    //! into Delta G(+tau_j), Delta G(-tau_j), and Delta P = Delta G(0^-).
    //! Also computes the direct frequency-quadrature Delta P_quad = (1/pi) sum_l w_l Delta G^(+)(w_l)
    //! and returns max |Delta P_pole - Delta P_quad| in *out_quad_diff when non-null.
    //! When compute_tau is false, skips Delta G(+/-tau_j) and only computes Delta P.
    void transform_difference_to_time(const std::vector<ComplexMatrix>& delta_g_iw,
                                      std::vector<ComplexMatrix>& delta_g_pos_tau,
                                      std::vector<ComplexMatrix>& delta_g_neg_tau,
                                      ComplexMatrix& delta_dmat,
                                      double* out_quad_diff = nullptr,
                                      bool compute_tau = true) const;

    //! Startup FT diagnostic (analogous to FHI-aims test_FT): evaluates G_0(iw) for the
    //! given MeanField and transforms it against a deliberately shifted reference pole set
    //! so the pole-fit residual on G_0(+/-tau) and P_0 is measured non-trivially.
    double test_ft_on_meanfield(const MeanField& mf, double chemical_potential_ha) const;

private:
    std::vector<double> freq_nodes_;
    std::vector<double> freq_weights_;
    std::vector<double> time_nodes_;
    std::vector<double> poles_;
    matrix even_f2t_;               // (n_tau, n_freq): maps Delta G^(+)(w_l) -> even part at tau_j
    matrix odd_f2t_;                // (n_tau, n_freq): maps Delta G^(-)(w_l) -> odd part at +tau_j
    std::vector<double> even_f2p_;  // (n_freq): maps Delta G^(+)(w_l) -> Delta P = Delta G(0^-)
    std::vector<double> quad_f2p_;  // (n_freq): w_l / pi quadrature cross-check
};

//! Interacting Dyson propagator stored in the immutable initial-KS state basis.
class DysonPropagatorState final : public InteractingPropagator
{
public:
    int n_spins = 0;
    int n_spinor = 1;
    int n_kpoints = 0;
    int n_states = 0;
    double chemical_potential_ha = 0.0;
    double electron_count = 0.0;
    std::vector<double> kpoint_weights;
    std::vector<double> time_nodes;

    // [spin][k] -> ComplexMatrix(n_states, n_states)
    std::vector<std::vector<ComplexMatrix>> dmat_ks;
    // [spin][k][itau] -> ComplexMatrix(act, act) where act <= n_states (act == n_states when uncut)
    std::vector<std::vector<std::vector<ComplexMatrix>>> gf_pos_tau_ks;
    std::vector<std::vector<std::vector<ComplexMatrix>>> gf_neg_tau_ks;
    // Exact diagonal inactive tail for bands [act, n_states) when act < n_states
    std::vector<std::vector<std::vector<std::vector<cplxdb>>>> gf_pos_tail_ks;
    std::vector<std::vector<std::vector<std::vector<cplxdb>>>> gf_neg_tail_ks;

    ComplexMatrix get_dmat_ks(int ispin, int ispinor_bra, int ispinor_ket,
                              int ikpt) const override;
    ComplexMatrix get_gf_ks_imagtime(int ispin, int ispinor_bra, int ispinor_ket,
                                     int ikpt, double tau) const override;
    double get_kpoint_weight(int ikpt, int n_kpoints_in) const override;

    std::shared_ptr<DysonPropagatorState> clone() const;
};

//! Build the non-interacting propagator state G_0(+/-tau), P_0 from an initialized MeanField.
std::shared_ptr<DysonPropagatorState> build_noninteracting_propagator(
    const MeanField& reference,
    const std::vector<double>& kpoint_weights,
    const std::vector<double>& time_nodes);

struct DysonStepDiagnostics
{
    double chemical_potential_ha = 0.0;
    double electron_count = 0.0;
    double electron_error = 0.0;
    double effective_gap_ha = 0.0;
    double vbm_ha = 0.0;
    double cbm_ha = 0.0;
    double min_occupation_eig = 0.0;
    double max_occupation_eig = 0.0;
    double max_dmat_hermiticity_error = 0.0;
    double max_h_hf_hermiticity_error = 0.0;
    double max_p_pole_vs_quad_diff = 0.0;
    int mu_iterations = 0;
};

struct DysonStepResult
{
    std::shared_ptr<DysonPropagatorState> propagator;
    SpinKMatrixMap h_hf;
    DysonStepDiagnostics diagnostics;
};

//! Assemble H_HF = H_0 - V_xc^DFT + Delta V_H + Sigma^x (Hermitianized) in the fixed KS basis.
SpinKMatrixMap assemble_static_hf_hamiltonian(
    const SpinKMatrixMap& reference_hamiltonian,
    const SpinKMatrixMap& dft_vxc,
    const SpinKMatrixMap& exchange,
    const SpinKMatrixMap* delta_hartree,
    double* out_max_skew_ha = nullptr);

//! Solve the full-matrix imaginary-frequency Dyson equation
//!   G_s(k, iw_l; mu) = [(iw_l + mu) I - H_HF,s(k) - Sigma^c_s(k, iw_l)]^{-1},
//! adjust mu to conserve target_electrons (unless fix_mu is true), and transform to
//! G_s(k, +/-tau_j) and P_s(k) = G_s(k, 0^-).
DysonStepResult solve_dyson_step(
    const SpinKMatrixMap& h_hf,
    const SpinKFrequencyMatrixMap& sigma_c,
    const PoleFitTransform& transform,
    const std::vector<double>& kpoint_weights,
    double capacity_factor,
    double target_electrons,
    double initial_mu_ha,
    bool fix_mu,
    double mu_tolerance = 1.0e-10,
    bool allow_subspace_trace_restore = false,
    bool compute_tau = true);

struct PropagatorResidual
{
    double tau_weighted_l2 = 0.0;  // FHI-aims check_the_error style tau-weighted L2 residual
    double max_abs_g = 0.0;
    double max_abs_p = 0.0;
};

//! Measure UNMIXED propagator residual between entering and outgoing Dyson G(+/-tau), P.
PropagatorResidual measure_propagator_residual(
    const DysonPropagatorState& previous,
    const DysonPropagatorState& candidate,
    const std::vector<double>& time_weights);

struct SelfEnergyResidual
{
    double max_static_ha = 0.0;
    double max_dynamic_ha = 0.0;
    double max_total_ha = 0.0;
    double rms_total_ha = 0.0;
};

//! Measure UNMIXED self-energy residual between (H_HF_prev, Sigma^c_prev) and (H_HF_new, Sigma^c_new).
SelfEnergyResidual measure_self_energy_residual(
    const SpinKMatrixMap& prev_h_hf,
    const SpinKFrequencyMatrixMap& prev_sigma_c,
    const SpinKMatrixMap& next_h_hf,
    const SpinKFrequencyMatrixMap& next_sigma_c);

//! FHI-aims-style linear mixing directly on G(+/-tau) and P = G(0^-).
std::shared_ptr<DysonPropagatorState> mix_propagator_linear(
    const DysonPropagatorState& previous,
    const DysonPropagatorState& candidate,
    double beta);

//! Linear mixing on (H_HF, Sigma^c(iw)).
void mix_self_energy_linear(
    const SpinKMatrixMap& prev_h_hf,
    const SpinKFrequencyMatrixMap& prev_sigma_c,
    const SpinKMatrixMap& raw_h_hf,
    const SpinKFrequencyMatrixMap& raw_sigma_c,
    double beta,
    SpinKMatrixMap& mixed_h_hf,
    SpinKFrequencyMatrixMap& mixed_sigma_c);

//! Fixed-basis Pulay/DIIS mixer jointly extrapolating (H_HF(k), Sigma^c(k, iw_l))
//! on the SCF grid with frequency-quadrature inner product, applying the identical
//! real DIIS weights to the optional band-path (H_HF_band, Sigma^c_band).
class ScgwSelfEnergyPulayMixer
{
public:
    explicit ScgwSelfEnergyPulayMixer(double beta = 0.35, std::size_t max_history = 4);

    void advance(const SpinKMatrixMap& prev_h_hf,
                 const SpinKFrequencyMatrixMap& prev_sigma_c,
                 const SpinKMatrixMap& raw_h_hf,
                 const SpinKFrequencyMatrixMap& raw_sigma_c,
                 const std::vector<double>& freq_nodes,
                 SpinKMatrixMap& out_h_hf,
                 SpinKFrequencyMatrixMap& out_sigma_c,
                 const SpinKMatrixMap* prev_band_h_hf = nullptr,
                 const SpinKFrequencyMatrixMap* prev_band_sigma_c = nullptr,
                 const SpinKMatrixMap* raw_band_h_hf = nullptr,
                 const SpinKFrequencyMatrixMap* raw_band_sigma_c = nullptr,
                 SpinKMatrixMap* out_band_h_hf = nullptr,
                 SpinKFrequencyMatrixMap* out_band_sigma_c = nullptr);

    void reset();
    const std::vector<double>& last_weights() const noexcept { return last_weights_; }

private:
    struct Sample
    {
        SpinKMatrixMap res_h;
        SpinKMatrixMap damped_h;
        bool compact_float_sigc = false;
        SpinKFrequencyMatrixMap res_sigc;
        SpinKFrequencyMatrixMap damped_sigc;
        std::vector<std::complex<float>> res_sigc_f;
        std::vector<std::complex<float>> damped_sigc_f;
        SpinKMatrixMap damped_band_h;
        SpinKFrequencyMatrixMap damped_band_sigc;
        bool has_band = false;
    };

    std::vector<double> solve_weights() const;

    double beta_ = 0.35;
    std::size_t max_history_ = 4;
    std::deque<Sample> samples_;
    std::deque<std::deque<double>> gram_;
    std::vector<double> last_weights_;
};

struct ScgwQuasiparticleRow
{
    int spin = 0;
    int kpoint = 0;
    int band = 0;
    double occupation = 0.0;
    double e_dft_ha = 0.0;
    double e_hf_ha = 0.0;
    double re_sigc_qp_ha = 0.0;
    double im_sigc_qp_ha = 0.0;
    double z_factor = 1.0;
    double e_qp_ha = 0.0;
    double e_hqp_ha = 0.0;
    double spectral_peak_ha = 0.0;
    double spectral_peak_height = 0.0;
    int solver_info = 0;
};

struct RealAxisDysonResult
{
    std::vector<ScgwQuasiparticleRow> qp_rows;
    double qp_vbm_ha = 0.0;
    double qp_cbm_ha = 0.0;
    double qp_gap_ha = 0.0;
    double hqp_vbm_ha = 0.0;
    double hqp_cbm_ha = 0.0;
    double hqp_gap_ha = 0.0;
    double hf_gap_ha = 0.0;

    // Optional real-frequency grid relative to chemical_potential_ha (in Ha)
    std::vector<double> omega_grid_ha;
    // Integrated DOS spectrum A_tot(omega) [states / Ha]
    std::vector<double> dos_spectrum;
    // Per-(spin, k) trace spectral function A_s(k, omega) = -(1/pi) Im Tr G^R_s(k, omega)
    // indexed as [spin][k][iomega]
    std::vector<std::vector<std::vector<double>>> k_trace_spectrum;
};

//! Evaluate converged Dyson quasiparticle energies (in the exact H_HF eigenbasis),
//! renormalization factors Z_{nk}, and full-matrix real-frequency Dyson spectral
//! functions A_s(k, omega) = -(1/pi) Im Tr[(omega + i*eta - (H_HF - mu) - Sigma^{c,R}(omega))^{-1}]
//! (generalizing FHI-aims solve_dyson_equation_re_v2 to periodic solids and band paths).
RealAxisDysonResult evaluate_real_axis_dyson(
    const MeanField& reference_mf,
    const SpinKMatrixMap& h_hf,
    const SpinKFrequencyMatrixMap& sigma_c,
    const TFGrids& tfg,
    const LibrpaOptions& opts,
    const std::vector<double>& kpoint_weights,
    double capacity_factor,
    double chemical_potential_ha,
    int i_state_low,
    int i_state_high,
    bool compute_spectrum,
    double spec_omega_min_ha,
    double spec_omega_max_ha,
    double spec_omega_step_ha,
    double spec_eta_ha);

//! Format band tables (KS, HF, SCGW, and optional full-matrix H_QP) in the standard
//! LibRPA band-table layout (energies in eV).
void write_scgw_band_spin_tables(
    std::ostream& ks_output,
    std::ostream& hf_output,
    std::ostream& scgw_output,
    const MeanField& band_reference,
    const std::vector<Vector3_Order<double>>& kpoints,
    const RealAxisDysonResult& dyson_band,
    int spin,
    std::ostream* hqp_output = nullptr);

}  // namespace librpa_int::scgw
