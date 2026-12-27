#pragma once

#include <memory>
#include <vector>

#include "librpa_options.h"
#include "../core/ri.h"
#include "../core/wc_export.h"
#include "dataset.h"

namespace librpa_int::api
{

struct BuiltWcResult
{
    PreparedWcSlice slice;
    //! Shallow map (sharing ComplexMatrix pointers) when gamma_use_cut_coulomb is active.
    std::unique_ptr<atpair_k_cplx_mat_t> owned_coul_wc;
    //! Non-owning pointer to the exact Coulomb map used as coulmat_wc during screening.
    const atpair_k_cplx_mat_t *coul_wc_used = nullptr;
    bool used_metallic_static_gamma = false;
    bool used_shrink_abfs = false;
    bool used_crystal_q_symmetry = false;
};

//! Build chi0 and screened correlation interaction Wc(q, iw) for [ifreq_start, ifreq_end)
//! without building EXX, external thermal GW transforms, or correlation self-energy.
BuiltWcResult build_wc_for_dataset(
    Dataset &ds,
    const LibrpaOptions &input_opts,
    int ifreq_start,
    int ifreq_end,
    bool restore_full_q,
    bool gamma_use_cut_coulomb,
    bool export_bare_chi0 = true);

}  // namespace librpa_int::api
