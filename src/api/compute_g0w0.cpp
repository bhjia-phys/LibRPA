// Public API headers
#include "librpa_compute.h"

// Standard C++ headers
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <ostream>
#include <set>
#include <string>
#include <vector>

// Headers for API
#include "compute_helper.h"
#include "gw_response_helper.h"
#include "dataset_helper.h"
#include "options.h"
#include "instance_manager.h"

// Internal headers
#include "../core/analycont.h"
#include "../core/coulmat.h"
#include "../core/dielecmodel.h"
#include "../core/epsilon.h"
#include "../core/meanfield.h"
#include "../core/gw_qp.h"
#include "../core/qpe_solver.h"
#include "../core/timefreq.h"
#if defined(LIBRPA_USE_LIBRI) && defined(LIBRPA_USE_LIBGDLA)
#include "../core/wc_q_batch.h"
#endif
#include "../io/fs.h"
#include "../io/global_io.h"
#include "../math/complexmatrix.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/constants.h"
#include "../utils/error.h"
// #include "../utils/libri_utils.h"
#include "../utils/profiler.h"
#include "../utils/utils_mem.h"

#ifdef LIBRPA_USE_LIBRI
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#endif

using librpa_int::global::profiler;
using librpa_int::global::ofs_myid;
using librpa_int::global::lib_printf;

namespace
{

using namespace librpa_int::gw_qp;

// Linearized index for public spectral-function output:
// [spin][requested k][requested state][real-frequency].
int spectral_function_index(const int isp, const int ik_this, const int i_state,
                            const int iomega, const int n_kpts_this,
                            const int n_states_calc, const int n_omegas)
{
    return (((isp * n_kpts_this + ik_this) * n_states_calc + i_state) * n_omegas
            + iomega);
}

std::vector<librpa_int::cplxdb> make_real_omegas(const int n_omegas,
                                                  const double *omegas)
{
    std::vector<librpa_int::cplxdb> real_omegas;
    real_omegas.reserve(n_omegas);
    for (int iomega = 0; iomega != n_omegas; ++iomega)
    {
        real_omegas.emplace_back(omegas[iomega], 0.0);
    }
    return real_omegas;
}

void validate_spectral_function_inputs(const int n_omegas, const double *omegas,
                                       const double *vxc, const double *vexx,
                                       const double *spectral_function)
{
    if (n_omegas < 0)
    {
        throw LIBRPA_RUNTIME_ERROR("n_omegas must be non-negative");
    }
    if (n_omegas == 0)
    {
        return;
    }
    if (n_omegas > 0 && omegas == nullptr)
    {
        throw LIBRPA_RUNTIME_ERROR("omegas is null");
    }
    if (vxc == nullptr)
    {
        throw LIBRPA_RUNTIME_ERROR("vxc is null");
    }
    if (vexx == nullptr)
    {
        throw LIBRPA_RUNTIME_ERROR("vexx is null");
    }
    if (spectral_function == nullptr)
    {
        throw LIBRPA_RUNTIME_ERROR("spectral_function is null");
    }
}

void evaluate_spectral_function_diagonal(
    const LibrpaOptions &opts, const librpa_int::MeanField &mf, const int n_params_anacon,
    const int n_params_anacon_resample, const std::vector<librpa_int::cplxdb> &sigc_diag,
    const std::vector<int> &iks_collect, const std::vector<double> &freq_nodes,
    const std::vector<librpa_int::cplxdb> &imagfreqs, const GwAnaconGrid &anacon_grid,
    const int n_spins, const int n_kpts_this, const int *iks_this, const int i_state_low,
    const int n_states_calc, const int n_omegas, const double *omegas, const double *vxc,
    const double *vexx, const double sigc_omega_imag_shift, const double gf_omega_imag_shift,
    double *spectral_function, double *sigc)
{
    const auto ik_pos = make_ik_pos_map(iks_collect);
    const int nk_collect = static_cast<int>(iks_collect.size());
    const int nfreq = static_cast<int>(freq_nodes.size());
    const auto real_omegas = make_real_omegas(n_omegas, omegas);
    const double efermi = mf.get_efermi();

    for (int isp = 0; isp != n_spins; ++isp)
    {
        const int start_isp = isp * n_kpts_this * n_states_calc;
        for (int ik_this = 0; ik_this != n_kpts_this; ++ik_this)
        {
            const int start_k = start_isp + ik_this * n_states_calc;
            const int ik = iks_this[ik_this];
            const int ik_collect = ik_pos.at(ik);
            for (int i = 0; i != n_states_calc; ++i)
            {
                const int i_state = i_state_low + i;
                const double eks_state = mf.get_eigenvals()[isp](ik, i_state);
                const double vxc_state = vxc[start_k + i];
                const double exx_state = vexx[start_k + i];
                const auto sigc_state = extract_sigc_state(
                    sigc_diag, isp, ik_collect, i, nk_collect, nfreq, n_states_calc);
                const double nan = std::numeric_limits<double>::quiet_NaN();
                for (int iomega = 0; iomega != n_omegas; ++iomega)
                {
                    const int idx = spectral_function_index(
                        isp, ik_this, i, iomega, n_kpts_this, n_states_calc, n_omegas);
                    spectral_function[idx] = nan;
                    if (sigc) sigc[2 * idx] = sigc[2 * idx + 1] = nan;
                }
                try
                {
                    const auto pade = make_gw_anacon(opts, n_params_anacon, n_params_anacon_resample,
                                                     imagfreqs, sigc_state, anacon_grid);
                    for (int iomega = 0; iomega != n_omegas; ++iomega)
                    {
                        try
                        {
                            const auto omega_gf = real_omegas[iomega]
                                                   + librpa_int::cplxdb(0.0, gf_omega_imag_shift);
                            const auto omega_sigc = real_omegas[iomega]
                                                     + librpa_int::cplxdb(0.0, sigc_omega_imag_shift);
                            const auto sigc_omega = pade->get(omega_sigc - efermi);
                            const auto gf_inv = omega_gf - eks_state + vxc_state - exx_state
                                                - sigc_omega;
                            const int idx = spectral_function_index(
                                isp, ik_this, i, iomega, n_kpts_this, n_states_calc, n_omegas);
                            if (sigc)
                            {
                                sigc[2 * idx] = sigc_omega.real();
                                sigc[2 * idx + 1] = sigc_omega.imag();
                            }
                            spectral_function[idx] = -((1.0 / librpa_int::PI) / gf_inv).imag();
                        }
                        catch (const librpa_int::AnalyContError &error)
                        {
                            ofs_myid << "Spectral evaluation frequency = " << omegas[iomega]
                                     << std::endl;
                            librpa_int::report_analycont_failure(
                                "G0W0 spectral function", isp, ik, i_state,
                                imagfreqs, sigc_state, error);
                        }
                    }
                }
                catch (const librpa_int::AnalyContError &error)
                {
                    librpa_int::report_analycont_failure("G0W0 spectral function", isp, ik,
                                                         i_state, imagfreqs, sigc_state, error);
                }
            }
        }
    }
}

void ensure_band_sigc_ks_blacs(librpa_int::Dataset &ds, const LibrpaOptions &opts,
                               const std::vector<int> &iks_output)
{
    if (ds.is_band_calc_done && ds.p_g0w0
        && ds.p_g0w0->sigc_kspace_source().rfind("band_", 0) == 0
        && !ds.p_g0w0->sigc_diag_is_ik_f_KS.empty())
    {
        return;
    }

    if (!ds.is_band_calc_done && ds.p_exx)
    {
        ds.p_exx->reset_kspace();
    }
    ds.p_g0w0->reset_kspace();
    const auto bvk_remap = librpa_int::api::build_band_bvk_remap(
        ds.atoms, ds.pbc, opts.option_bvk_remap);
    const bool use_band_kblacs_wfc = opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON;
    if (use_band_kblacs_wfc)
    {
        ds.redistribute_band_eigvecs_kpara_2d();
    }
    ds.p_g0w0->build_sigc_matrix_KS_band_blacs(ds.mf_band.get_eigenvectors(),
                                               ds.kfrac_band_list,
                                               bvk_remap, ds.blacs_h,
                                               opts.use_gpu,
                                               &iks_output);
    ds.is_band_calc_done = true;
}

void write_sigc_matrices_KS_binary(librpa_int::Dataset &ds, const std::string &output_dir,
                                   const std::string &source)
{
    profiler.start("g0w0_export_sigc_KS", "Export self-energy in KS basis");
    ds.p_g0w0->write_sigc_matrices_KS_binary(output_dir, source);
    profiler.stop("g0w0_export_sigc_KS");
}

// Publish SigC diagonal values from the rank that owns each rotated k-block.
// The caller later uses these values locally with its matching vxc/vexx input.
std::vector<librpa_int::cplxdb> collect_sigc_diag_to_callers(
    const std::map<int, std::map<int, std::map<double, std::vector<librpa_int::cplxdb>>>> &sigc_diag_is_ik_f_KS,
    const std::vector<double> &freqs,
    const librpa_int::MpiCommHandler &comm_h,
    const bool publish_local_values,
    const int n_spins,
    const int n_kpoints,
    const int n_kpts_this,
    const int *iks_this,
    const int i_state_low,
    const int n_states_calc,
    std::vector<int> &iks_collect)
{
    iks_collect =
        librpa_int::api::collect_requested_iks(comm_h, n_kpts_this, iks_this, n_kpoints);
    if (iks_collect.empty()) return {};

    const int nk_collect = static_cast<int>(iks_collect.size());
    const int nfreq = static_cast<int>(freqs.size());
    const int n_owner = n_spins * nk_collect;
    const int n_value = n_owner * nfreq * n_states_calc;

    std::vector<int> owners(n_owner, 0);
    std::vector<int> owners_sum(n_owner, 0);
    std::vector<librpa_int::cplxdb> values(n_value, librpa_int::cplxdb{0.0, 0.0});
    std::vector<librpa_int::cplxdb> values_sum(n_value, librpa_int::cplxdb{0.0, 0.0});

    if (publish_local_values)
    {
        for (int isp = 0; isp != n_spins; ++isp)
        {
            const auto it_sp = sigc_diag_is_ik_f_KS.find(isp);
            if (it_sp == sigc_diag_is_ik_f_KS.cend()) continue;
            for (int ik_collect = 0; ik_collect != nk_collect; ++ik_collect)
            {
                const int ik = iks_collect[ik_collect];
                const auto it_k = it_sp->second.find(ik);
                if (it_k == it_sp->second.cend()) continue;

                owners[isp * nk_collect + ik_collect] = 1;
                for (int ifreq = 0; ifreq != nfreq; ++ifreq)
                {
                    const double freq = freqs[ifreq];
                    const auto it_freq = it_k->second.find(freq);
                    if (it_freq == it_k->second.cend())
                    {
                        throw LIBRPA_RUNTIME_ERROR(
                            "fail to locate sigc diagonal at ik = " + std::to_string(ik) +
                            " freq = " + std::to_string(freq));
                    }
                    const auto &diag = it_freq->second;
                    if (static_cast<int>(diag.size()) < i_state_low + n_states_calc)
                    {
                        throw LIBRPA_RUNTIME_ERROR(
                            "sigc diagonal size insufficient at ik = " + std::to_string(ik) +
                            " freq = " + std::to_string(freq));
                    }
                    for (int i = 0; i != n_states_calc; ++i)
                    {
                        const int idx = sigc_diag_index(isp, ik_collect, ifreq, i,
                                                        nk_collect, nfreq, n_states_calc);
                        const int i_state = i_state_low + i;
                        values[idx] = diag[i_state];
                    }
                }
            }
        }
    }

    comm_h.allreduce(values.data(), values_sum.data(), n_value, MPI_SUM);
    comm_h.allreduce(owners.data(), owners_sum.data(), n_owner, MPI_SUM);

    for (int isp = 0; isp != n_spins; ++isp)
    {
        for (int ik_collect = 0; ik_collect != nk_collect; ++ik_collect)
        {
            const int owner_count = owners_sum[isp * nk_collect + ik_collect];
            if (owner_count != 1)
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "failed to locate a unique SigC value owner for spin = " +
                    std::to_string(isp) + " ik = " + std::to_string(iks_collect[ik_collect]) +
                    ", owner count = " + std::to_string(owner_count));
            }
        }
    }

    return values_sum;
}

} // namespace

void librpa_build_g0w0_sigma(LibrpaHandler* h, const LibrpaOptions *p_opts)
{
    auto dataset = librpa_int::api::get_dataset_instance(h);
    // Single-shot G0W0: the response is built once, so it may be exported.
    const bool export_bare_chi0 = true;
    librpa_int::api::build_gw_sigma_for_task(*dataset, *p_opts, {}, export_bare_chi0);
}

void librpa_get_g0w0_qpe_kgrid(LibrpaHandler *h, const LibrpaOptions *p_opts, const int n_spins,
                               const int n_kpts_this, const int *iks_this, int i_state_low,
                               int i_state_high, const double *vxc, const double *vexx,
                               double *sigc_re, double *sigc_im, double *eqp)
{
    using namespace librpa_int;

    auto pds = librpa_int::api::get_dataset_instance(h);
    const auto &opts = *p_opts;
    initialize_ds_global_ddla(*pds, opts);
    i_state_low = std::max(0, i_state_low);
    i_state_high = std::min(pds->mf.get_n_states(), i_state_high);
    if (n_spins != pds->mf.get_n_spins())
    {
        ofs_myid << "n_spins != pds->mf.get_n_spins(): " << n_spins << " != " << pds->mf.get_n_spins() << std::endl;
        throw LIBRPA_RUNTIME_ERROR("parsed nspins is not consitent with the SCF starting poing");
    }
    if (i_state_high <= i_state_low) return;
    const int n_states_calc = i_state_high - i_state_low;

    if (!pds->p_g0w0) librpa_build_g0w0_sigma(h, p_opts);

    profiler.start("api_get_g0w0_sigc_kgrid");

    // Decide actual routing
    LibrpaParallelRouting routing = opts.parallel_routing;
    if (routing == LIBRPA_ROUTING_AUTO)
    {
        const int n_atoms = pds->atoms.size();
        routing = decide_auto_routing(n_atoms, opts.nfreq * pds->pbc.get_n_cells_bvk());
    }

    profiler.start("g0w0_sigc_rotate_KS", "Correlation self-energy in K-S space");
    pds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(pds->blacs_h, opts.use_gpu);
    pds->is_band_calc_done = false;
    profiler.stop("g0w0_sigc_rotate_KS");
    if (opts.output_gw_sigc_ks_mat_kf == LIBRPA_SWITCH_ON)
        write_sigc_matrices_KS_binary(*pds, opts.output_dir, "kgrid");

    std::vector<int> iks_collect;
    const auto freq_nodes = pds->tfg.get_freq_nodes();
    const bool publish_local_values =
        opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON || pds->blacs_h.myid == 0;
    const auto sigc_diag = collect_sigc_diag_to_callers(
        pds->p_g0w0->sigc_diag_is_ik_f_KS, freq_nodes, pds->comm_h, publish_local_values,
        n_spins, pds->mf.get_n_kpoints(), n_kpts_this, iks_this, i_state_low,
        n_states_calc, iks_collect);
    gw_qp::solve_diagonal(pds->mf, pds->tfg, opts, sigc_diag, iks_collect,
                          n_kpts_this, iks_this, i_state_low, n_states_calc,
                          vxc, vexx, sigc_re, sigc_im, eqp, "librpa_get_g0w0_qpe_kgrid");

    profiler.stop("api_get_g0w0_sigc_kgrid");
}

void librpa_get_g0w0_sigc_kgrid(LibrpaHandler *h, const LibrpaOptions *p_opts, const int n_spins,
                                const int n_kpts_this, const int *iks_this, int i_state_low,
                                int i_state_high, const double *vxc, const double *vexx,
                                double *sigc_re, double *sigc_im)
{
    const int n_states_calc = std::max(0, i_state_high - i_state_low);
    std::vector<double> eqp(n_spins * n_kpts_this * n_states_calc);
    librpa_get_g0w0_qpe_kgrid(h, p_opts, n_spins, n_kpts_this, iks_this, i_state_low,
                              i_state_high, vxc, vexx, sigc_re, sigc_im, eqp.data());
}

void librpa_get_g0w0_spectral_function_kgrid(
    LibrpaHandler *h, const LibrpaOptions *p_opts, const int n_spins,
    const int n_kpts_this, const int *iks_this, int i_state_low, int i_state_high,
    const int n_omegas, const double *omegas, const double *vxc, const double *vexx,
    double *spectral_function, double *sigc)
{
    using namespace librpa_int;

    auto pds = librpa_int::api::get_dataset_instance(h);
    const auto &opts = *p_opts;
    initialize_ds_global_ddla(*pds, opts);
    if (n_omegas < 0)
    {
        throw LIBRPA_RUNTIME_ERROR("n_omegas must be non-negative");
    }

    i_state_low = std::max(0, i_state_low);
    i_state_high = std::min(pds->mf.get_n_states(), i_state_high);
    if (n_spins != pds->mf.get_n_spins())
    {
        ofs_myid << "n_spins != pds->mf.get_n_spins(): " << n_spins << " != "
                         << pds->mf.get_n_spins() << std::endl;
        throw LIBRPA_RUNTIME_ERROR("parsed nspins is not consitent with the SCF starting poing");
    }
    if (n_omegas == 0 || n_kpts_this == 0 || i_state_high <= i_state_low) return;
    const int n_states_calc = i_state_high - i_state_low;
    validate_spectral_function_inputs(n_omegas, omegas, vxc, vexx, spectral_function);

    if (!pds->p_g0w0) librpa_build_g0w0_sigma(h, p_opts);

    profiler.start("api_get_g0w0_spectral_function_kgrid");

    profiler.start("g0w0_sigc_rotate_KS", "Correlation self-energy in K-S space");
    pds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(pds->blacs_h,
                                                  opts.use_gpu);
    pds->is_band_calc_done = false;
    profiler.stop("g0w0_sigc_rotate_KS");
    if (opts.output_gw_sigc_ks_mat_kf == LIBRPA_SWITCH_ON)
        write_sigc_matrices_KS_binary(*pds, opts.output_dir, "kgrid");

    std::vector<int> iks_collect;
    const auto freq_nodes = pds->tfg.get_freq_nodes();
    const bool publish_local_values =
        opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON || pds->blacs_h.myid == 0;
    const auto sigc_diag = collect_sigc_diag_to_callers(
        pds->p_g0w0->sigc_diag_is_ik_f_KS, freq_nodes, pds->comm_h, publish_local_values,
        n_spins, pds->mf.get_n_kpoints(), n_kpts_this, iks_this, i_state_low,
        n_states_calc, iks_collect);
    const auto imagfreqs = make_imagfreqs(freq_nodes);
    const auto anacon_grid = make_gw_anacon_grid(opts, pds->mf, pds->tfg, freq_nodes);

    profiler.start("g0w0_spectral_function", "Compute spectral function");
    evaluate_spectral_function_diagonal(
        opts, pds->mf, opts.n_params_anacon, gw_anacon_resample_n_params(opts), sigc_diag,
        iks_collect, freq_nodes, imagfreqs, anacon_grid, n_spins, n_kpts_this, iks_this,
        i_state_low, n_states_calc, n_omegas, omegas, vxc, vexx, opts.sf_sigc_omega_shift,
        opts.sf_gf_omega_shift, spectral_function, sigc);
    profiler.stop("g0w0_spectral_function");

    profiler.stop("api_get_g0w0_spectral_function_kgrid");
}

void librpa_get_g0w0_qpe_band_k(LibrpaHandler *h, const LibrpaOptions *p_opts, const int n_spins,
                                const int n_kpts_band_this, const int *iks_band_this,
                                int i_state_low, int i_state_high, const double *vxc_band,
                                const double *vexx_band, double *sigc_band_re,
                                double *sigc_band_im, double *eqp_band)
{
    using namespace librpa_int;

    auto pds = librpa_int::api::get_dataset_instance(h);
    const auto &opts = *p_opts;
    initialize_ds_global_ddla(*pds, opts);
    if (!pds->is_band_data_set || pds->mf_band.get_n_spins() == 0)
        throw LIBRPA_RUNTIME_ERROR("Meanfield data for band calculation is not set");
    i_state_low = std::max(0, i_state_low);
    i_state_high = std::min(pds->mf_band.get_n_states(), i_state_high);
    const int n_spins_band = pds->mf_band.get_n_spins();
    if (n_spins != n_spins_band)
    {
        ofs_myid << "n_spins != pds->mf_band.get_n_spins(): " << n_spins << " != " << n_spins_band << std::endl;
        throw LIBRPA_RUNTIME_ERROR("parsed n_spins is not consitent with the band input data");
    }
    if (i_state_high <= i_state_low) return;
    const int n_states_calc = i_state_high - i_state_low;

    if (!pds->p_g0w0) librpa_build_g0w0_sigma(h, p_opts);

    profiler.start("api_get_g0w0_sigc_band_k");

    // Decide actual routing
    LibrpaParallelRouting routing = opts.parallel_routing;
    if (routing == LIBRPA_ROUTING_AUTO)
    {
        const int n_atoms = pds->atoms.size();
        routing = decide_auto_routing(n_atoms, opts.nfreq * pds->pbc.get_n_cells_bvk());
    }

    const auto iks_output =
        librpa_int::api::collect_requested_iks(pds->comm_h, n_kpts_band_this,
                                              iks_band_this, pds->mf_band.get_n_kpoints());

    profiler.start("g0w0_sigc_rotate_KS", "Correlation self-energy in K-S space");
    ensure_band_sigc_ks_blacs(*pds, opts, iks_output);
    profiler.stop("g0w0_sigc_rotate_KS");
    if (opts.output_gw_sigc_ks_mat_kf == LIBRPA_SWITCH_ON)
        write_sigc_matrices_KS_binary(*pds, opts.output_dir,
                                      "band_" + std::to_string(pds->band_data_id));

    std::vector<int> iks_collect;
    const auto freq_nodes = pds->tfg.get_freq_nodes();
    const bool publish_local_values =
        opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON || pds->blacs_h.myid == 0;
    const auto sigc_diag = collect_sigc_diag_to_callers(
        pds->p_g0w0->sigc_diag_is_ik_f_KS, freq_nodes, pds->comm_h, publish_local_values,
        n_spins, pds->mf_band.get_n_kpoints(), n_kpts_band_this, iks_band_this,
        i_state_low, n_states_calc, iks_collect);
    gw_qp::solve_diagonal(pds->mf_band, pds->tfg, opts, sigc_diag, iks_collect,
                          n_kpts_band_this, iks_band_this, i_state_low, n_states_calc,
                          vxc_band, vexx_band, sigc_band_re, sigc_band_im, eqp_band,
                          "librpa_get_g0w0_qpe_band_k");

    profiler.stop("api_get_g0w0_sigc_band_k");
}

void librpa_get_g0w0_sigc_band_k(LibrpaHandler *h, const LibrpaOptions *p_opts, const int n_spins,
                                 const int n_kpts_band_this, const int *iks_band_this,
                                 int i_state_low, int i_state_high, const double *vxc_band,
                                 const double *vexx_band, double *sigc_band_re,
                                 double *sigc_band_im)
{
    const int n_states_calc = std::max(0, i_state_high - i_state_low);
    std::vector<double> eqp_band(n_spins * n_kpts_band_this * n_states_calc);
    librpa_get_g0w0_qpe_band_k(h, p_opts, n_spins, n_kpts_band_this, iks_band_this,
                               i_state_low, i_state_high, vxc_band, vexx_band, sigc_band_re,
                               sigc_band_im, eqp_band.data());
}

void librpa_get_g0w0_spectral_function_band_k(
    LibrpaHandler *h, const LibrpaOptions *p_opts, const int n_spins,
    const int n_kpts_band_this, const int *iks_band_this, int i_state_low,
    int i_state_high, const int n_omegas, const double *omegas,
    const double *vxc_band, const double *vexx_band, double *spectral_function_band,
    double *sigc_band)
{
    using namespace librpa_int;

    auto pds = librpa_int::api::get_dataset_instance(h);
    const auto &opts = *p_opts;
    initialize_ds_global_ddla(*pds, opts);
    if (n_omegas < 0)
    {
        throw LIBRPA_RUNTIME_ERROR("n_omegas must be non-negative");
    }
    if (!pds->is_band_data_set || pds->mf_band.get_n_spins() == 0)
        throw LIBRPA_RUNTIME_ERROR("Meanfield data for band calculation is not set");

    i_state_low = std::max(0, i_state_low);
    i_state_high = std::min(pds->mf_band.get_n_states(), i_state_high);
    const int n_spins_band = pds->mf_band.get_n_spins();
    if (n_spins != n_spins_band)
    {
        ofs_myid << "n_spins != pds->mf_band.get_n_spins(): " << n_spins << " != "
                         << n_spins_band << std::endl;
        throw LIBRPA_RUNTIME_ERROR("parsed n_spins is not consitent with the band input data");
    }
    if (n_omegas == 0 || n_kpts_band_this == 0 || i_state_high <= i_state_low) return;
    const int n_states_calc = i_state_high - i_state_low;
    validate_spectral_function_inputs(n_omegas, omegas, vxc_band, vexx_band,
                                      spectral_function_band);

    if (!pds->p_g0w0) librpa_build_g0w0_sigma(h, p_opts);

    profiler.start("api_get_g0w0_spectral_function_band_k");

    const auto iks_output =
        librpa_int::api::collect_requested_iks(pds->comm_h, n_kpts_band_this,
                                              iks_band_this, pds->mf_band.get_n_kpoints());

    profiler.start("g0w0_sigc_rotate_KS", "Correlation self-energy in K-S space");
    ensure_band_sigc_ks_blacs(*pds, opts, iks_output);
    profiler.stop("g0w0_sigc_rotate_KS");
    if (opts.output_gw_sigc_ks_mat_kf == LIBRPA_SWITCH_ON)
        write_sigc_matrices_KS_binary(*pds, opts.output_dir,
                                      "band_" + std::to_string(pds->band_data_id));

    std::vector<int> iks_collect;
    const auto freq_nodes = pds->tfg.get_freq_nodes();
    const bool publish_local_values =
        opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON || pds->blacs_h.myid == 0;
    const auto sigc_diag = collect_sigc_diag_to_callers(
        pds->p_g0w0->sigc_diag_is_ik_f_KS, freq_nodes, pds->comm_h, publish_local_values,
        n_spins, pds->mf_band.get_n_kpoints(), n_kpts_band_this, iks_band_this,
        i_state_low, n_states_calc, iks_collect);
    const auto imagfreqs = make_imagfreqs(freq_nodes);
    const auto anacon_grid = make_gw_anacon_grid(opts, pds->mf_band, pds->tfg, freq_nodes);

    profiler.start("g0w0_spectral_function", "Compute spectral function");
    evaluate_spectral_function_diagonal(
        opts, pds->mf_band, opts.n_params_anacon, gw_anacon_resample_n_params(opts), sigc_diag,
        iks_collect, freq_nodes, imagfreqs, anacon_grid, n_spins, n_kpts_band_this, iks_band_this,
        i_state_low, n_states_calc, n_omegas, omegas, vxc_band, vexx_band, opts.sf_sigc_omega_shift,
        opts.sf_gf_omega_shift, spectral_function_band, sigc_band);
    profiler.stop("g0w0_spectral_function");

    profiler.stop("api_get_g0w0_spectral_function_band_k");
}
