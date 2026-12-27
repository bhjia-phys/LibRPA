#include "librpa_compute.h"
#include "librpa_options.h"

#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

#include "../core/pairing_screening.h"
#include "../core/wc_export.h"
#include "../io/global_io.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "../utils/profiler.h"
#include "instance_manager.h"
#include "wc_build_helper.h"

void librpa_init_pairing_controls(LibrpaPairingControls *controls)
{
    if (!controls) return;
    controls->energy_min_ev = -3.0;
    controls->energy_max_ev = 3.0;
    controls->energy_step_ev = 0.1;
    controls->energy_broadening_ev = 0.25;
    controls->dos_floor_per_ev = 1.0e-5;
    controls->bare_mode_floor_ha = -1.0;
    controls->ifreq = 0;
    controls->use_q_symmetry = 1;
    controls->gamma_use_cut_coulomb = 0;
    controls->export_wc_rf = 0;
    controls->export_qspace_npz = 0;
    controls->check_reciprocity = 1;
}

void librpa_compute_pairing_w(LibrpaHandler *h, const LibrpaOptions *p_opts,
                              const LibrpaPairingControls *controls,
                              const int n_energies_max,
                              double *energy_grid_ev,
                              double *dos_per_ev,
                              double *weep_ev,
                              LibrpaPairingSummary *summary)
{
    using namespace librpa_int;

    if (!p_opts) throw LIBRPA_INVALID_ARGUMENT("librpa_compute_pairing_w requires non-null options");

    LibrpaPairingControls eff{};
    if (controls)
        eff = *controls;
    else
        librpa_init_pairing_controls(&eff);

    if (!std::isfinite(eff.energy_min_ev) || !std::isfinite(eff.energy_max_ev) ||
        !std::isfinite(eff.energy_step_ev) || eff.energy_step_ev <= 0.0 ||
        !(eff.energy_min_ev < 0.0 && eff.energy_max_ev > 0.0))
    {
        throw LIBRPA_INVALID_ARGUMENT(
            "librpa_compute_pairing_w requires finite energy endpoints straddling 0 eV and positive step");
    }
    const double intervals_f = (eff.energy_max_ev - eff.energy_min_ev) / eff.energy_step_ev;
    const long long intervals = std::llround(intervals_f);
    if (!std::isfinite(intervals_f) || intervals < 1 ||
        std::abs(intervals_f - static_cast<double>(intervals)) > 1e-8)
    {
        throw LIBRPA_INVALID_ARGUMENT(
            "librpa_compute_pairing_w energy endpoints must span an integer number of energy_step_ev steps");
    }
    const int n_energies = static_cast<int>(intervals + 1);
    if (energy_grid_ev != nullptr || dos_per_ev != nullptr || weep_ev != nullptr)
    {
        if (n_energies_max < n_energies)
            throw LIBRPA_INVALID_ARGUMENT(
                "librpa_compute_pairing_w caller output buffer size is smaller than n_energies=" +
                std::to_string(n_energies));
    }
    if (eff.ifreq < 0)
        throw LIBRPA_INVALID_ARGUMENT("librpa_compute_pairing_w requires non-negative ifreq");
    if (p_opts->use_shrink_abfs == LIBRPA_SWITCH_ON)
        throw LIBRPA_RUNTIME_ERROR(
            "librpa_compute_pairing_w requires full auxiliary basis (use_shrink_abfs = off)");

    auto pds = librpa_int::api::get_dataset_instance(h);
    global::ScopedTimer timer("api_compute_pairing_w", "Compute Cooper-channel W(E, E') for IsoME");

    const bool need_full_q = (eff.use_q_symmetry == 0) || (eff.export_wc_rf != 0 && eff.export_qspace_npz == 0);
    const auto built = librpa_int::api::build_wc_for_dataset(
        *pds, *p_opts, eff.ifreq, eff.ifreq + 1, need_full_q,
        eff.gamma_use_cut_coulomb != 0, true);

    const double omega_ha = pds->tfg.get_freq_nodes().at(static_cast<std::size_t>(eff.ifreq));

    if (eff.export_wc_rf)
    {
        if (eff.export_qspace_npz)
        {
            export_dense_wc_qspace_npz(
                pds->comm_h, built.slice.wc_freq_q, built.slice.qpoints, built.slice.q_star_weights,
                pds->pbc, pds->tfg, eff.ifreq, eff.ifreq + 1, !built.slice.is_full_bz,
                p_opts->output_dir, pds->desc_abf, pds->basis_aux);
        }
        else
        {
            export_dense_wc_rspace_mtx(
                pds->comm_h, built.slice.wc_freq_q, pds->pbc, pds->tfg,
                eff.ifreq, eff.ifreq + 1, p_opts->output_wc_rf_atom_pair == LIBRPA_SWITCH_ON,
                p_opts->output_dir, pds->desc_abf, pds->basis_aux);
        }
    }

    CooperPairingConfig cfg;
    cfg.energy_grid_ha.resize(static_cast<std::size_t>(n_energies));
    for (int i = 0; i < n_energies; ++i)
    {
        const double e_ev = eff.energy_min_ev +
                            static_cast<double>(i) * (eff.energy_max_ev - eff.energy_min_ev) /
                                static_cast<double>(intervals);
        cfg.energy_grid_ha[static_cast<std::size_t>(i)] = e_ev / HA2EV;
    }
    cfg.fermi_ha = pds->mf.get_fermi_dirac_reference().enabled
                       ? pds->mf.get_fermi_dirac_reference().chemical_potential_ha
                       : pds->mf.get_efermi();
    cfg.energy_broadening_ha = eff.energy_broadening_ev / HA2EV;
    cfg.dos_floor_per_ha = eff.dos_floor_per_ev * HA2EV;
    cfg.bare_mode_floor_ha =
        eff.bare_mode_floor_ha < 0.0 ? std::max(0.0, p_opts->sqrt_coulomb_threshold)
                                     : eff.bare_mode_floor_ha;
    cfg.omega_ha = omega_ha;
    cfg.check_reciprocity = eff.check_reciprocity != 0;

    const auto &wc_q_map = built.slice.wc_freq_q.at(omega_ha);
    const auto res = compute_cooper_pairing_w(
        pds->comm_h, pds->desc_abf, pds->mf, pds->pbc, pds->basis_wfc, pds->basis_aux,
        pds->cs_data, *built.coul_wc_used, wc_q_map, built.slice.qpoints,
        built.slice.q_star_weights, cfg);

    if (energy_grid_ev != nullptr)
    {
        for (int i = 0; i < n_energies; ++i)
            energy_grid_ev[i] = res.energy_grid_ha[static_cast<std::size_t>(i)] * HA2EV;
    }
    if (dos_per_ev != nullptr)
    {
        for (int i = 0; i < n_energies; ++i)
            dos_per_ev[i] = res.dos_per_ha[static_cast<std::size_t>(i)] / HA2EV;
    }
    if (weep_ev != nullptr)
    {
        const std::size_t total = static_cast<std::size_t>(n_energies) * n_energies;
        for (std::size_t p = 0; p < total; ++p) weep_ev[p] = res.weep_ha[p] * HA2EV;
    }
    if (summary != nullptr)
    {
        summary->n_energies = n_energies;
        summary->fermi_ha = cfg.fermi_ha;
        summary->omega_ha = omega_ha;
        summary->fermi_dos_per_ev = res.fermi_dos_per_ha / HA2EV;
        summary->fermi_weep_ev = res.fermi_weep_ha * HA2EV;
        summary->fermi_mu = res.fermi_dos_per_ha * res.fermi_weep_ha;
        summary->gamma_fermi_weep_ev = res.gamma_fermi_weep_ha * HA2EV;
        summary->max_reciprocity_error_ev = res.max_reciprocity_error_ha * HA2EV;
        summary->n_q_evaluated = res.n_q_evaluated;
        summary->n_q_full = res.n_q_full;
        summary->used_metallic_static_gamma = built.used_metallic_static_gamma ? 1 : 0;
    }

    printf_comm_root(
        pds->comm_h,
        "Cooper pairing W(E, E') summary: N_sigma(E_F)=%.6f eV^-1, W(E_F,E_F)=%.6f eV "
        "(Gamma=%.6f eV), mu=%.6f, max|W-W^T|=%.3e eV\n",
        res.fermi_dos_per_ha / HA2EV, res.fermi_weep_ha * HA2EV,
        res.gamma_fermi_weep_ha * HA2EV, res.fermi_dos_per_ha * res.fermi_weep_ha,
        res.max_reciprocity_error_ha * HA2EV);
}
