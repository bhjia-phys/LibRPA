#pragma once

#include "dataset.h"
#include "../core/chi0.h"
#include "../utils/gw_options.h"

namespace librpa_int::api
{
//! Common response, exchange, screening and self-energy build for all GW tasks.
//! export_bare_chi0 enables output_chi0_rf / output_chi0_static for this build. Only the
//! single-shot G0W0 entry point sets it; QSGW and cRPA rebuild the response per update
//! and therefore never export it.
void build_gw_sigma_for_task(Dataset& dataset, const LibrpaOptions& options,
                             const ResponseObserver& on_response = {},
                             bool export_bare_chi0 = false,
                             GWInputLayout layout = GWInputLayout::Native);
}  // namespace librpa_int::api
