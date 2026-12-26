#pragma once

#include <map>
#include <memory>
#include <vector>

#include "analycont.h"
#include "meanfield.h"
#include "timefreq.h"
#include "librpa_options.h"

namespace librpa_int::gw_qp
{
// Common input to the spectral-function and quasiparticle evaluations.
struct GwAnaconGrid
{
    std::vector<cplxdb> imagfreqs;
    bool resample;
    bool is_fd_matsubara = false;
};

std::map<int, int> make_ik_pos_map(const std::vector<int>& iks);
// Collected diagonal buffer order is [spin][collected k][frequency][requested state].
int sigc_diag_index(int isp, int ik_collect, int ifreq, int i_state, int nk_collect, int nfreq,
                    int n_states_calc);
std::vector<cplxdb> extract_sigc_state(const std::vector<cplxdb>& sigc_diag, int isp, int ik_collect,
                                      int i_state, int nk_collect, int nfreq, int n_states_calc);
std::vector<cplxdb> make_imagfreqs(const std::vector<double>& freq_nodes);
GwAnaconGrid make_gw_anacon_grid(const LibrpaOptions& opts, const MeanField& mf,
                                 const TFGrids& source_tfg, const std::vector<double>& freq_nodes);
int gw_anacon_resample_n_params(const LibrpaOptions& opts);
std::unique_ptr<AnalyCont> make_gw_anacon(const LibrpaOptions& opts, int n_params_anacon,
                                         int n_params_anacon_resample,
                                         const std::vector<cplxdb>& source_imagfreqs,
                                         const std::vector<cplxdb>& source_data,
                                         const GwAnaconGrid& anacon_grid,
                                         double state_energy_offset_ha = -1.0);

// Evaluate G0W0 or the entering QSGW state. Callers supply matching diagonal matrix elements.
void solve_diagonal(
    const MeanField& mf, const TFGrids& tfg, const LibrpaOptions& opts,
    const std::vector<cplxdb>& sigc_diag, const std::vector<int>& iks_collect, int n_kpts_this,
    const int* iks_this, int i_state_low, int n_states_calc, const double* vxc, const double* vexx,
    double* sigc_re, double* sigc_im, double* eqp, const char* context, int* solver_info = nullptr,
    const std::vector<double>* sigc_frequencies = nullptr);
}  // namespace librpa_int::gw_qp
