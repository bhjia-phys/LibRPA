#pragma once

#include <map>
#include <string>
#include <vector>

#include "../math/complexmatrix.h"
#include "../math/matrix_m.h"
#include "../mpi/base_blacs.h"
#include "../mpi/base_mpi.h"
#include "atomic_basis.h"
#include "pbc.h"
#include "qpoint_view.h"
#include "symmetry_context.h"
#include "timefreq.h"

namespace librpa_int
{

using DenseWcQMap = std::map<double, std::map<Vector3_Order<double>, Matz>>;

//! Validate [start, end) half-open frequency export bounds against n_freq.
int checked_wc_ifreq_end(int start, int end, int n_freq);

//! Build a PeriodicBoundaryData view with klist_coul == klist_full and 1-to-1 map_irk_ks.
PeriodicBoundaryData make_full_grid_pbc(const PeriodicBoundaryData &pbc);

//! Extract, optionally unfold from shrink ABFs, and optionally restore full-BZ q points
//! for the requested frequency index slice [ifreq_start, ifreq_end).
struct PreparedWcSlice
{
    DenseWcQMap wc_freq_q;
    std::vector<Vector3_Order<double>> qpoints;
    std::vector<int> q_star_weights;
    bool is_full_bz = false;
};

PreparedWcSlice prepare_wc_freq_q_slice(
    const MpiCommHandler &comm_h,
    const DenseWcQMap &source_wc_freq_q,
    const PeriodicBoundaryData &pbc,
    const TFGrids &tfg,
    int ifreq_start,
    int ifreq_end,
    const ArrayDesc &input_desc,
    const ArrayDesc &output_desc,
    const AtomicBasis &full_basis,
    bool restore_full_q,
    const std::map<Vector3_Order<double>, ComplexMatrix> *sinvS = nullptr,
    const SymmetryQPointView *qpoints = nullptr,
    const SymmetryContext *symmetry = nullptr);

//! Export full-BZ Wc(q, iw) to real-space MatrixMarket files Wc_Mu_* or Wc_iR_*
//! for [ifreq_start, ifreq_end), without mutating source_wc_freq_q.
void export_dense_wc_rspace_mtx(
    const MpiCommHandler &comm_h,
    const DenseWcQMap &full_bz_wc_freq_q,
    const PeriodicBoundaryData &pbc,
    const TFGrids &tfg,
    int ifreq_start,
    int ifreq_end,
    bool output_atom_pair,
    const std::string &output_dir,
    const ArrayDesc &ad_Wc,
    const AtomicBasis &atbasis_Wc);

//! Export Wc(q, iw) in compact binary NumPy ZIP64 (.npz) format, streaming one q-point
//! at a time to rank 0 so host memory stays O(n_aux^2).
void export_dense_wc_qspace_npz(
    const MpiCommHandler &comm_h,
    const DenseWcQMap &wc_freq_q,
    const std::vector<Vector3_Order<double>> &qlist,
    const std::vector<int> &q_star_weights,
    const PeriodicBoundaryData &pbc,
    const TFGrids &tfg,
    int ifreq_start,
    int ifreq_end,
    bool is_ibz_representative,
    const std::string &output_dir,
    const ArrayDesc &ad_Wc,
    const AtomicBasis &atbasis_Wc);

}  // namespace librpa_int
