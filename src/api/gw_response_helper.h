#pragma once

#include <map>
#include <vector>

#include "dataset.h"
#include "../core/chi0.h"

namespace librpa_int::api
{
struct CachedScreenedCoulomb
{
    bool populated = false;
    std::vector<double> freq_nodes;
    std::map<double, std::map<Vector3_Order<double>, Matz>> wc_freq_q;
    std::map<double, atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old>
        wc_freq_q_atom_pair;
    std::map<double, std::map<Vector3_Order<int>, Matd>> wc_gamma_freq_r;
};

//! Common response, exchange, screening and self-energy build for all GW tasks.
//! export_bare_chi0 enables output_chi0_rf / output_chi0_static for this build. Only the
//! single-shot G0W0 entry point sets it; QSGW and cRPA rebuild the response per update
//! and therefore never export it.
//! Optional wc_cache supports partially self-consistent GW0 (scGW0): when reuse_cached_wc
//! is false and wc_cache != nullptr, the newly built Wc is deep-copied into *wc_cache;
//! when reuse_cached_wc is true, chi0 and Wc are skipped and *wc_cache is cloned for Sigma_c.
void build_gw_sigma_for_task(Dataset& dataset, const LibrpaOptions& options,
                             const ResponseObserver& on_response = {},
                             bool export_bare_chi0 = false,
                             CachedScreenedCoulomb* wc_cache = nullptr,
                             bool reuse_cached_wc = false);
}  // namespace librpa_int::api
