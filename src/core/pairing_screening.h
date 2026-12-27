#pragma once

#include <map>
#include <vector>

#include "../math/complexmatrix.h"
#include "../math/matrix_m.h"
#include "../mpi/base_blacs.h"
#include "../mpi/base_mpi.h"
#include "atomic_basis.h"
#include "meanfield.h"
#include "pbc.h"
#include "ri.h"

namespace librpa_int
{

struct CooperPairingConfig
{
    std::vector<double> energy_grid_ha;  //!< Strictly ascending Fermi-relative energies (Ha)
    double fermi_ha = 0.0;               //!< Chemical potential / Fermi energy (Ha)
    double energy_broadening_ha = 0.0;   //!< Gaussian shell broadening sigma_E (Ha)
    double dos_floor_per_ha = 0.0;       //!< Minimum per-spin DOS floor (Ha^-1)
    double bare_mode_floor_ha = 0.0;     //!< Positive Coulomb eigenvalue floor (Ha)
    double omega_ha = 0.0;               //!< Bosonic frequency of supplied Wc (Ha)
    bool check_reciprocity = true;       //!< Verify W(E,E') = W(E',E) before symmetrizing
};

struct CooperPairingResult
{
    std::vector<double> energy_grid_ha;
    std::vector<double> dos_per_ha;
    std::vector<double> weep_ha;          //!< Row-major [n_E * n_E] symmetrized W(E, E') in Ha
    double fermi_dos_per_ha = 0.0;
    double fermi_weep_ha = 0.0;
    double gamma_fermi_weep_ha = 0.0;
    double max_reciprocity_error_ha = 0.0;
    int n_q_evaluated = 0;
    int n_q_full = 0;
    int active_bands_min = 0;
    int active_bands_max = 0;
    double active_bands_avg = 0.0;
};

//! Evaluate energy-shell averaged Cooper-channel screened interaction W(E, E') directly from
//! atom-local sparse LRI Cs, distributed bare Coulomb coul_wc, and BLACS-distributed Wc(q, iw).
//!
//! Uses LibRPA's exact LRI pair-density vertex convention matching conventional_chi0.cpp:
//!   forward(k; I, J)[mu, i, j] = sum_R exp(+2*pi*i * k_frac . R) * Cs[I, J, R](mu, i, j),
//!   D_mu(nk, mk') = sum_{I,J,i,j} [ conj(c_{nk,Ii}) c_{mk',Jj} forward(k')[mu,i,j]
//!                                 + conj(c_{nk,Jj}) c_{mk',Ii} conj(forward(k)[mu,i,j]) ],
//!   W_pair(nk, mk') = Re( D(nk, mk')^dagger * W(q, iw) * D(nk, mk') ),  q = k' - k,
//! where W(q, iw) = V_{wc,+}(q) + Wc(q, iw) uses the positive-eigenspace bare Coulomb projection.
//! Supports MPI distribution of both Cs and per-k contracted intermediates X_I(k), as well as
//! IBZ q-star weighting (q_star_weights summing to N_k).
CooperPairingResult compute_cooper_pairing_w(
    const MpiCommHandler &comm_h,
    const ArrayDesc &desc_abf,
    const MeanField &mf,
    const PeriodicBoundaryData &pbc,
    const AtomicBasis &basis_wfc,
    const AtomicBasis &basis_aux,
    const Cs_LRI &cs_data,
    const atpair_k_cplx_mat_t &coul_wc,
    const std::map<Vector3_Order<double>, Matz> &wc_q_map,
    const std::vector<Vector3_Order<double>> &qpoints,
    const std::vector<int> &q_star_weights,
    const CooperPairingConfig &config);

}  // namespace librpa_int
