#pragma once
#include <string>

#include "../ri.h"
#include "../thermal_gw_transform.h"
#include "../timefreq.h"
#include "distributed_matrix.h"
#include "headwing_velocity.h"
#include "iteration_trace.h"
namespace librpa_int::qsgw
{
struct CheckpointContext
{
    const MeanField& reference;
    const MeanField* band_reference;
    const std::vector<Vector3_Order<double>>& kpoints;
    const std::vector<Vector3_Order<double>>& band_kpoints;
    const std::vector<double>& k_weights;
    const SpinKMatrixMap& dft_vxc;
    const SpinKMatrixMap& dft_vxc_band;
    int cut_mode;
    int unoccupied_keep;
    double cut_shift_ha;
    double mixing_beta;
    int nfreq;
    int head_mode;
    std::string velocity_mode = "reference";
    const HeadwingAoOperators* ao_operators = nullptr;
    const VelocityMatrix* reference_velocity = nullptr;
    const Vector3_Order<int>* velocity_period = nullptr;
    const Matrix3* velocity_lattice = nullptr;
    // Non-null together enables fixed-DFT-density Hartree feedback. Bind the
    // physical kernel and unwrapped fit, rather than input filenames.
    const Matz* hartree_coulomb_q0 = nullptr;
    const Cs_LRI* hartree_cs_raw = nullptr;
    int hartree_bvk_remap = 0;
    const AtomPairBvKRemap<atom_t>* hartree_remap = nullptr;
    bool hartree_inner = false;
    // Set for the optional shortest-pair velocity reconstruction.
    const std::vector<Vector3_Order<double>>* velocity_centers = nullptr;
    bool soc_sector_projection = false;
    const ThermalGWTransform* thermal_transform = nullptr;
    const TFGrids* thermal_response = nullptr;
    bool live_eigenbasis = false;
    bool symmetrize_hamiltonian = false;
    int gamma_cell_quad = LIBRPA_GAMMA_QUAD_LEBEDEV_NORM;
    int optics_k_base_factor = 1;
    int optics_k_refine_depth = 0;
    double optics_k_refine_tol = 1.0e-3;
};

IterationSummary read_qsgw_checkpoint(const std::string&, const CheckpointContext&, MeanField&,
                                      MeanField*, SpinKMatrixMap&, SpinKMatrixMap&);
void write_qsgw_checkpoint(const std::string&, const CheckpointContext&, const IterationSummary&,
                           const MeanField&, const MeanField*, const SpinKMatrixMap&,
                           const SpinKMatrixMap&);
void broadcast_checkpoint_meanfield(MeanField&, const MpiCommHandler&);
}  // namespace librpa_int::qsgw
