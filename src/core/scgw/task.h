#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../meanfield_mpi.h"
#include "../qsgw/task_context.h"
#include "../qsgw/vxc_projection.h"
#include "../ri.h"
#include "dyson_solver.h"
#include "librpa_options.h"

namespace librpa_int::scgw
{

//! Borrowed execution context for Dyson scGW / scGW0 tasks.
struct TaskContext
{
    Atoms& atoms;
    AtomicBasis& basis_wfc;
    BlacsCtxtHandler& blacs_h;
    MpiCommHandler& comm_h;
    bool& is_band_calc_done;
    std::vector<Vector3_Order<double>>& kfrac_band_list;
    MeanField& mf;
    MeanField& mf_band;
    std::unique_ptr<Exx>& p_exx;
    std::unique_ptr<G0W0>& p_g0w0;
    std::unique_ptr<diele_func>& p_headwing;
    PeriodicBoundaryData& pbc;
    SymmetryContext& symmetry_context;
    TFGrids& tfg;

    const AtomicBasis& basis_aux;
    const AtomicBasis& basis_aux_shrink;
    const BasisConvention& basis_convention;

    std::function<std::vector<Matz>()> build_hartree_density;
    std::function<void(bool)> invalidate_compute_objects;
    std::function<void(int, int, int, int, int)> initialize_scf_dimension;
    std::function<void(const LibrpaOptions&)> initialize_tfgrids;
    std::function<void(const LibrpaOptions&, bool)> initialize_headwing;
    std::function<void(bool)> initialize_symmetry;
    // (opts, cache_w0, reuse_cached_w0)
    std::function<void(const LibrpaOptions&, bool, bool)> build_sigma;
    std::function<void(const LibrpaOptions&)> build_exx;
};

struct TaskControls
{
    std::string scgw_mixer = "diis_sigma";  // diis_sigma, linear_sigma, linear_g
    double scgw_mixing_beta = 0.35;
    int scgw_min_iter = 1;
    int scgw_max_iter = 25;
    double scgw_convergence_tolerance_g = 1.0e-5;
    double scgw_convergence_tolerance_ev = 1.0e-3;
    bool scgw_update_w = true;        // true: full scGW, false: scGW0 (fixed W_0)
    bool scgw_update_hartree = true;  // outer/inner Delta V_H[P - P_0]
    bool scgw_hartree_inner = true;   // inner Hartree-Dyson equilibration at fixed XC
    bool scgw_hf_inner = false;       // inner Hartree-Fock-Dyson equilibration at fixed Sigma^c
    int scgw_hartree_max_iter = 50;
    double scgw_hartree_tol_ev = 1.0e-6;
    bool scgw_fix_mu = false;         // false: conserve N_e(mu) = N_target
    int scgw_n_poles = -1;            // logarithmic pole count foriw -> tau transform
    bool scgw_output_qp = true;
    bool scgw_output_spectrum = true;
    double scgw_spec_omega_min_ev = -25.0;
    double scgw_spec_omega_max_ev = 20.0;
    double scgw_spec_omega_step_ev = 0.05;
    double scgw_spec_eta_ev = 0.15;
    int i_state_low = 0;
    int i_state_high = 2147483647;
    bool expand_ibz = false;
    int scgw_unoccupied_keep = 10;
    int scgw_cut_mode = 0;
    double scgw_cut_shift_ha = 2.0 / 27.211386245988;
    std::string scgw_restart_file = "none";
    std::string scgw_checkpoint_file = "scgw_checkpoint.bin";
};

enum class OutputKind
{
    Iterations,
    Quasiparticles,
    GridSpectrum,
    BandSpectrum,
    GwBandIter1,
    KsBand,
    HfBand,
    ScgwBand,
    Hartree,
    ScgwHqpBand
};

struct TaskOutput
{
    OutputKind kind;
    int iteration = 0;
    int spin = 0;
    bool append = false;
    std::string text;
};

struct TaskInput
{
    SpinKMatrixMap vxc;
    SpinKMatrixMap vxc_band;
    qsgw::VxcBasis vxc_basis = qsgw::VxcBasis::State;
    std::optional<Matz> hartree_coulomb_q0;
    std::optional<Cs_LRI> hartree_cs_raw;
    double inplane_area_bohr2 = 0.0;
    double auxiliary_monopole_norm_squared = 0.0;
};

class Task
{
public:
    Task(std::shared_ptr<TaskContext> dataset, const LibrpaOptions& opts, TaskControls controls);
    void prepare();
    void set_input(TaskInput input);
    void set_output(std::function<void(const TaskOutput&)> sink);
    void run();

private:
    void output_text(OutputKind kind, const std::string& text, int iteration = 0, int spin = 0,
                     bool append = false) const;

    std::shared_ptr<TaskContext> dataset_;
    LibrpaOptions options_;
    TaskControls controls_;
    TaskInput input_;
    std::function<void(const TaskOutput&)> sink_;
    std::optional<MeanField> ibz_reference_;
    std::optional<SymmetryExpandedMeanField> expanded_reference_;
    bool prepared_ = false;
    bool input_set_ = false;
    bool ran_ = false;
};

}  // namespace librpa_int::scgw
