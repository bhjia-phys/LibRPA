/*!
 * @file      dev_options.h
 * @brief     Internal options for development and prototype in C++.
 * @date      2026-06-24
 */

#pragma once

#include <optional>

namespace librpa_int {

struct DevOptions
{
    bool use_chi0_q_uhap_split;
    bool use_delayed_ft_shrink;
    bool use_chi0_q_batch;
    bool use_wc_q_batch;
    // Unset selects by the SCF distribution. Explicit false disables automatic batching.
    std::optional<bool> use_gpu_q_batch;
    bool use_real_dense_gw_wc;
    // Experimental FP64 real/complex products; no public C/Fortran ABI field.
    bool use_mixed_type_ddla;
    // Default-on acceleration fast paths for serial-k Sigma_c, chi0/Wc q-batching, and Wc q-pooling.
    bool sigc_ks_fast;
    bool chi0_q_batch_auto;
    bool chi0_q_batch_auto_gpu;
    bool wc_q_pool;

    DevOptions();
};

namespace global {

extern DevOptions dev_opts;

}  // namespace global

}  // namespace librpa_int
