#include "../../utils/gw_options.h"
#include "task.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "../../io/fs.h"
#include "../../io/global_io.h"
#include "../../math/utils_matrix_mpi.h"
#include "../../math/utils_matrix_m_mpi.h"
#include "../../mpi/collective_stage.h"
#include "../../utils/constants.h"
#include "../../utils/ordered_text.h"
#include "../../utils/profiler.h"
#include "../../utils/utils_mem.h"
#include "../gw_qp.h"
#include "../soc_sector_projection.h"
#include "band_remap.h"
#include "../hartree.h"
#include "band_output.h"
#include "checkpoint.h"
#include "convergence.h"
#include "correlation_potential.h"
#include "distributed_matrix.h"
#include "effective_hamiltonian.h"
#include "fine_optics.h"
#include "fixed_basis.h"
#include "hamiltonian_cut.h"
#include "hamiltonian_mixing.h"
#include "hamiltonian_symmetry.h"
#include "hartree_scf.h"
#include "iteration_trace.h"
#include "occupation.h"
#include "projection_target.h"

namespace librpa_int::qsgw
{
namespace
{
using SigmaMatrixMap = SpinKFrequencyMatrixMap;
template <class T>
bool enabled(T value)
{
    return value == LIBRPA_SWITCH_ON;
}
void configure_coulomb_head(TaskContext& ds, const LibrpaOptions& opts, const TaskInput& input)
{
    if (enabled(opts.use_2d_dielectric))
    {
        const auto normalization =
            strict_2d_coulomb_head_normalization(ds.pbc, input.auxiliary_monopole_norm_squared);
        const double scale = std::max(normalization.inplane_area_bohr2, input.inplane_area_bohr2);
        if (!(input.inplane_area_bohr2 > 0.0) ||
            std::abs(normalization.inplane_area_bohr2 - input.inplane_area_bohr2) > 1.0e-10 * scale)
            throw LIBRPA_RUNTIME_ERROR(
                "Strict 2D Coulomb metadata area is inconsistent with the input lattice");
        global::lib_printf_root(
            "Strict 2D Coulomb normalization computed from reader-v1 metadata: "
            "area=%20.12e Bohr^2, multipole_norm_squared=%20.12e, "
            "A_lambda=%20.12e, PW_to_auxiliary_scale=%20.12e\n",
            normalization.inplane_area_bohr2, normalization.auxiliary_monopole_norm_squared,
            normalization.auxiliary_head_coefficient, normalization.pw_to_auxiliary_scale);
        ds.p_headwing->configure_strict_2d_coulomb_head(true,
                                                        input.auxiliary_monopole_norm_squared);
    }
    else
        ds.p_headwing->configure_strict_2d_coulomb_head(false);
}
void broadcast_localized(LocalizedMatrix& matrices, const MpiCommHandler& comm, int dimension)
{
    int count = matrices.size();
    comm.bcast(&count, 1, 0);
    if (comm.nprocs == 1) return;
    std::vector<int> keys;
    collective_all_stage(comm, "QSGW localized operator support", [&]
    {
        keys.resize(3ull * count);
        if (!comm.is_root()) return;
        std::size_t offset = 0;
        for (const auto& [r, block] : matrices)
        {
            if (block.nr() != dimension || block.nc() != dimension)
                throw LIBRPA_INVALID_ARGUMENT("QSGW localized operator dimension mismatch");
            keys[offset++] = r.x;
            keys[offset++] = r.y;
            keys[offset++] = r.z;
        }
    });
    if (!count)
    {
        matrices.clear();
        return;
    }
    comm.bcast_large(keys.data(), keys.size(), 0);
    Matz scratch;
    collective_all_stage(comm, "QSGW localized operator storage", [&]
    {
        if (comm.is_root())
            scratch = Matz(dimension, dimension, MAJOR::ROW);
        else
        {
            matrices.clear();
            for (std::size_t i = 0; i < keys.size(); i += 3)
                matrices[{keys[i], keys[i + 1], keys[i + 2]}] =
                    Matz(dimension, dimension, MAJOR::ROW);
        }
    });
    // On every rank the ordered map now has the same support. Transfer
    // row-major blocks directly, leaving the original root storage intact.
    for (auto& item : matrices)
    {
        auto& block = item.second;
        if (block.is_row_major())
            comm.bcast_large(block.ptr(), block.size(), 0);
        else
        {
            for (int i = 0; i < dimension; ++i)
                for (int j = 0; j < dimension; ++j) scratch(i, j) = block(i, j);
            comm.bcast_large(scratch.ptr(), scratch.size(), 0);
        }
    }
}
class ScopedLegacyHeadOccupations
{
public:
    explicit ScopedLegacyHeadOccupations(MeanField& meanfield)
        : meanfield_(meanfield), live_weights_(meanfield.get_weight())
    {
        auto& weights = meanfield_.get_weight();
        for (const auto& spin_weights : weights)
        {
            if (spin_weights.nr != meanfield_.get_n_kpoints() ||
                spin_weights.nc != meanfield_.get_n_bands())
            {
                throw std::invalid_argument("QSGW head occupation matrix has an invalid shape");
            }
        }
        for (auto& spin_weights : weights)
        {
            for (int kpoint = 1; kpoint < spin_weights.nr; ++kpoint)
            {
                for (int band = 0; band < spin_weights.nc; ++band)
                    spin_weights(kpoint, band) = spin_weights(0, band);
            }
        }
    }

    ~ScopedLegacyHeadOccupations() noexcept { meanfield_.get_weight().swap(live_weights_); }

    ScopedLegacyHeadOccupations(const ScopedLegacyHeadOccupations&) = delete;
    ScopedLegacyHeadOccupations& operator=(const ScopedLegacyHeadOccupations&) = delete;

private:
    MeanField& meanfield_;
    std::vector<librpa_int::matrix> live_weights_;
};

using librpa_int::collective_all_stage;

template <typename Function>
void collective_root_stage(const librpa_int::MpiCommHandler& communicator, const std::string& label,
                           Function&& function)
{
    std::exception_ptr root_error;
    int failed = 0;
    if (communicator.is_root())
    {
        try
        {
            function();
        }
        catch (const std::exception& error)
        {
            failed = 1;
            root_error = std::current_exception();
            librpa_int::global::lib_printf(LIBRPA_VERBOSE_CRITICAL, "%s failed: %s\n",
                                           label.c_str(), error.what());
        }
        catch (...)
        {
            failed = 1;
            root_error = std::current_exception();
        }
    }
    communicator.bcast(&failed, 1, 0);
    if (failed)
    {
        if (communicator.is_root()) std::rethrow_exception(root_error);
        throw LIBRPA_RUNTIME_ERROR(label + " failed on root");
    }
}

std::string resolve_input_path(const std::string& base, const std::string& path)
{
    return librpa_int::is_absolute_path(path) ? path : librpa_int::join_path(base, path);
}

void prepare_qsgw_symmetry_context(TaskContext& dataset, const LibrpaOptions& opts)
{
    const bool symmetry_reduced_scf_grid =
        dataset.pbc.kfrac_list.size() < dataset.pbc.kfrac_list_full.size();
    if (!symmetry_reduced_scf_grid) return;

    const bool all_symmetry_routes_enabled = enabled(opts.use_symmetry_exx) &&
                                             enabled(opts.use_symmetry_gw) &&
                                             enabled(opts.use_symmetry_rpa);
    if (all_symmetry_routes_enabled) dataset.initialize_symmetry(true);
}

void validate_qsgw_reference(const TaskContext& dataset, const bool compute_band,
                             const LibrpaOptions& opts)
{
    using namespace librpa_int::qsgw;
    validate_projection_target(dataset.mf, dataset.pbc.kfrac_list, dataset.mf.get_n_spins(),
                               dataset.mf.get_n_spinor(), dataset.mf.get_n_aos(), "grid");
    const bool symmetry_reduced_scf_grid =
        dataset.pbc.kfrac_list.size() < dataset.pbc.kfrac_list_full.size();
    if (symmetry_reduced_scf_grid)
    {
        const bool all_symmetry_routes_enabled = enabled(opts.use_symmetry_exx) &&
                                                 enabled(opts.use_symmetry_gw) &&
                                                 enabled(opts.use_symmetry_rpa);
        if (!all_symmetry_routes_enabled || !dataset.symmetry_context.available ||
            dataset.symmetry_context.kstars.size() != dataset.pbc.kfrac_list.size() ||
            dataset.symmetry_context.count_kstar_members() != dataset.pbc.kfrac_list_full.size())
        {
            throw std::invalid_argument(
                "QSGW symmetry-reduced SCF input requires complete EXX/GW/RPA k-star restoration");
        }
    }
    if (compute_band)
    {
        const int complete_dimension = dataset.mf.get_n_aos() * dataset.mf.get_n_spinor();
        if (dataset.mf.get_n_bands() != complete_dimension ||
            dataset.mf_band.get_n_bands() != complete_dimension)
        {
            throw std::invalid_argument(
                "QSGW fixed-basis band rotation requires complete square grid and band references");
        }
        validate_projection_target(dataset.mf_band, dataset.kfrac_band_list,
                                   dataset.mf.get_n_spins(), dataset.mf.get_n_spinor(),
                                   dataset.mf.get_n_aos(), "band");
    }
}

SpinKMatrixMap copy_exx_root(const librpa_int::Exx& exchange, const MeanField& reference)
{
    SpinKMatrixMap result;
    for (int spin = 0; spin < reference.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < reference.get_n_kpoints(); ++kpoint)
        {
            const auto spin_it = exchange.exx_KS.find(spin);
            if (spin_it == exchange.exx_KS.end())
                throw std::runtime_error("QSGW EXX spin channel is missing");
            const auto k_it = spin_it->second.find(kpoint);
            if (k_it == spin_it->second.end() || k_it->second.nr() != reference.get_n_bands() ||
                k_it->second.nc() != reference.get_n_bands())
            {
                throw std::runtime_error("QSGW EXX fixed-basis matrix is missing or malformed");
            }
            result[spin][kpoint] = k_it->second.copy();
        }
    }
    return result;
}

SigmaMatrixMap collect_sigma_root(const librpa_int::G0W0& self_energy, const MeanField& reference,
                                  const std::vector<double>& frequencies,
                                  const librpa_int::MpiCommHandler& communicator)
{
    using librpa_int::collect_blacs_matrix_root;
    SigmaMatrixMap result;
    for (int spin = 0; spin < reference.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < reference.get_n_kpoints(); ++kpoint)
        {
            for (const double frequency : frequencies)
            {
                const Matz* local = nullptr;
                const auto spin_it = self_energy.sigc_is_ik_f_KS.find(spin);
                if (spin_it != self_energy.sigc_is_ik_f_KS.end())
                {
                    const auto k_it = spin_it->second.find(kpoint);
                    if (k_it != spin_it->second.end())
                    {
                        const auto f_it = k_it->second.find(frequency);
                        if (f_it != k_it->second.end()) local = &f_it->second;
                    }
                }
                int valid = local != nullptr && local->major() == librpa_int::MAJOR::COL &&
                                    local->nr() == self_energy.desc_sigc_is_ik_f_KS.m_loc() &&
                                    local->nc() == self_energy.desc_sigc_is_ik_f_KS.n_loc()
                                ? 1
                                : 0;
                int all_valid = 0;
                communicator.allreduce(&valid, &all_valid, 1, MPI_MIN);
                if (!all_valid)
                    throw std::runtime_error("QSGW distributed fixed-basis Sigma is incomplete");
                Matz full = collect_blacs_matrix_root(*local, self_energy.desc_sigc_is_ik_f_KS);
                if (communicator.is_root())
                {
                    if (full.nr() != reference.get_n_bands() ||
                        full.nc() != reference.get_n_bands())
                    {
                        throw std::runtime_error("QSGW collected Sigma has an invalid shape");
                    }
                    result[spin][kpoint][frequency] = std::move(full);
                }
            }
        }
    }
    return result;
}

std::string normalize_offdiag_zero_mode(const std::string& mode)
{
    if (mode == "default" || mode == "pade") return "pade";
    if (mode == "minimax_tau" || mode == "even_lagrange") return mode;
    throw LIBRPA_INVALID_ARGUMENT(
        "qsgw_offdiag_zero_mode must be pade, minimax_tau, or even_lagrange");
}

std::vector<double> resolve_offdiag_zero_weights(const librpa_int::TFGrids& tfg,
                                                 const std::vector<double>& frequencies,
                                                 const std::string& configured_mode)
{
    const std::string base_mode =
        configured_mode.empty() ? std::string("pade") : normalize_offdiag_zero_mode(configured_mode);
    const char* raw = std::getenv("LIBRPA_QSGW_OFFDIAG_ZERO_MODE");
    std::string mode = base_mode;
    if (raw != nullptr && raw[0] != '\0')
    {
        std::string env_text(raw);
        std::transform(env_text.begin(), env_text.end(), env_text.begin(),
                       [](const unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        mode = normalize_offdiag_zero_mode(env_text);
        if (mode != base_mode)
        {
            librpa_int::global::lib_printf(
                "QSGW Mode-B off-diagonal staticization: LIBRPA_QSGW_OFFDIAG_ZERO_MODE=%s "
                "overrides qsgw_offdiag_zero_mode=%s\n",
                mode.c_str(), base_mode.c_str());
        }
    }
    if (mode == "pade") return {};
    const bool is_thermal = tfg.get_grid_type() == LIBRPA_TFGRID_FD_MATSUBARA;
    std::vector<double> weights =
        mode == "minimax_tau" ? compute_minimax_zero_frequency_weights(tfg)
        : is_thermal          ? compute_thermal_even_lagrange_zero_weights(frequencies)
                              : compute_even_lagrange_zero_weights(frequencies);
    double l1 = 0.0, sum = 0.0;
    std::size_t n_active = 0;
    for (const double w : weights)
    {
        l1 += std::abs(w);
        sum += w;
        if (w != 0.0) ++n_active;
    }
    librpa_int::global::lib_printf(
        "QSGW Mode-B off-diagonal staticization: %s (nfreq=%zu, active=%zu, L1=%.9f, sum=%.9f)\n",
        mode.c_str(), weights.size(), n_active, l1, sum);
    return weights;
}

std::vector<int> parse_dump_kpair_indices(const int nk)
{
    const char* raw = std::getenv("LIBRPA_QSGW_DUMP_KPAIR");
    if (raw == nullptr || raw[0] == '\0') return {};
    return parse_qsgw_dump_kpair_spec(std::string(raw), nk);
}

void write_row_major_matz(std::ofstream& out, const Matz& m)
{
    std::vector<cplxdb> buf(static_cast<std::size_t>(m.nr()) * static_cast<std::size_t>(m.nc()));
    std::size_t pos = 0;
    for (int r = 0; r < m.nr(); ++r)
        for (int c = 0; c < m.nc(); ++c) buf[pos++] = m(r, c);
    out.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size() * sizeof(cplxdb)));
}

double resolve_smooth_degeneracy_width_ha(const double configured_ha)
{
    const char* raw = std::getenv("LIBRPA_QSGW_SMOOTH_DEGENERACY_EV");
    if (raw == nullptr || raw[0] == '\0') return configured_ha;
    const std::string text(raw);
    std::size_t consumed = 0;
    const double width_ev = std::stod(text, &consumed);
    while (consumed < text.size() &&
           std::isspace(static_cast<unsigned char>(text[consumed])))
        ++consumed;
    if (consumed != text.size() || !std::isfinite(width_ev) || width_ev < 0.0)
        throw std::invalid_argument(
            "LIBRPA_QSGW_SMOOTH_DEGENERACY_EV must be finite and non-negative: " + text);
    return width_ev / librpa_int::HA2EV;
}

SpinKMatrixMap build_correlation_map(const MeanField& live, const SigmaMatrixMap& sigma,
                                     const std::vector<double>& frequencies,
                                     const LibrpaOptions& options,
                                     const librpa_int::qsgw::HamiltonianCutOptions* cut,
                                     bool spinor_pt,
                                     const SpinKMatrixMap* reference_hamiltonian = nullptr,
                                     const std::vector<double>& offdiag_zero_weights = {},
                                     const SpinKMatrixMap* live_rotation = nullptr,
                                     double smooth_degeneracy_width_ha = 0.0)
{
    using namespace librpa_int::qsgw;
    CorrelationPotentialSettings settings;
    settings.mode = CorrelationPotentialMode::ModeB;
    settings.spinor_pt = spinor_pt;
    settings.anacon_method = options.anacon_method;
    settings.anacon_ridge_lambda = options.anacon_ridge_lambda;
    settings.anacon_ridge_den_weight = options.anacon_ridge_den_weight;
    settings.anacon_aaa_tolerance = options.anacon_aaa_tolerance;
    settings.n_params_anacon = options.n_params_anacon;
    settings.n_params_anacon_resample = options.n_params_anacon_resample < 0
                                            ? options.n_params_anacon
                                            : options.n_params_anacon_resample;
    settings.is_fd_matsubara = options.tfgrids_type == LIBRPA_TFGRID_FD_MATSUBARA;
    settings.offdiag_zero_weights = offdiag_zero_weights;
    settings.smooth_degeneracy_width_ha = smooth_degeneracy_width_ha;
    if (options.use_symmetry_exx == LIBRPA_SWITCH_ON ||
        options.use_symmetry_gw == LIBRPA_SWITCH_ON ||
        options.use_symmetry_rpa == LIBRPA_SWITCH_ON)
        settings.symmetry_degeneracy_tol_ha = 1.0e-8;

    SpinKMatrixMap result;
    const int nk = live.get_n_kpoints();
    for (int spin = 0; spin < live.get_n_spins(); ++spin)
    {
        const auto& data = sigma.at(spin);
        std::vector<Matz> blocks(nk);
        std::vector<std::exception_ptr> errors(nk);
        // Keep independent continuation fits local. Do not modify a shared map or unwind
        // through the OpenMP region. The enclosing root stage propagates failures.
#pragma omp parallel for schedule(static) if(nk > 1)
        for (int kpoint = 0; kpoint < nk; ++kpoint)
        {
            try
            {
                const Matz* ref_block =
                    reference_hamiltonian ? &reference_hamiltonian->at(spin).at(kpoint) : nullptr;
                const int active = cut ? active_band_count(live, spin, kpoint, *cut, ref_block)
                                       : live.get_n_bands();
                blocks[kpoint] =
                    live_rotation
                        ? build_active_correlation_potential_in_live_basis(
                              live, frequencies, data.at(kpoint),
                              live_rotation->at(spin).at(kpoint), spin, kpoint, settings, active)
                        : build_active_correlation_potential(
                              live, frequencies, data.at(kpoint), spin, kpoint, settings, active);
            }
            catch (...)
            {
                errors[kpoint] = std::current_exception();
            }
        }
        for (int kpoint = 0; kpoint < nk; ++kpoint)
        {
            if (errors[kpoint]) std::rethrow_exception(errors[kpoint]);
            result[spin].emplace(kpoint, std::move(blocks[kpoint]));
        }
    }
    return result;
}

// The matrices are already available for QSGW. Rotate to the entering
// eigenframe and reuse G0W0 continuation/roots without a second GW build.
void write_qsgw_qp_state(std::ostream& output, int state_index, int update,
                         const std::string& channel, const MeanField& live,
                         const std::vector<Vector3_Order<double>>& kpoints,
                         const SpinKMatrixMap& rotation, const SpinKMatrixMap& entering_hamiltonian,
                         const SpinKMatrixMap& reference_hamiltonian, const SpinKMatrixMap& dft_vxc,
                         const SpinKMatrixMap* delta_hartree, const SpinKMatrixMap& exchange,
                         const SigmaMatrixMap& sigma, const std::vector<double>& frequencies,
                         const librpa_int::TFGrids& tfg,
                         const std::vector<double>& kpoint_weights, const LibrpaOptions& options,
                         const TaskControls& controls,
                         const std::function<void(OutputKind, const std::string&, int, int)>& emit)
{
    const int low = std::max(0, controls.i_state_low);
    const int high = std::min(live.get_n_states(), controls.i_state_high);
    const int n = high - low, nk = live.get_n_kpoints(), ns = live.get_n_spins();
    if (n <= 0) return;
    std::vector<int> iks(nk);
    std::iota(iks.begin(), iks.end(), 0);
    std::vector<double> potential(ns * nk * n), exx(potential.size());
    std::vector<cplxdb> diagonal;
    diagonal.reserve(potential.size() * frequencies.size());
    const auto static_subtraction = build_qp_static_subtraction(
        entering_hamiltonian, reference_hamiltonian, dft_vxc, delta_hartree);
    for (int spin = 0; spin < ns; ++spin)
        for (int kpoint = 0; kpoint < nk; ++kpoint)
        {
            const auto& u = rotation.at(spin).at(kpoint);
            const auto adjoint = transpose(u, true);
            const auto rotate = [&](const Matz& matrix)
            {
                // BLACS Sigma/EXX are column-major; the fixed-frame rotation
                // can be row-major. Normalize storage before the BLAS product.
                const Matz aligned(matrix.nr(), matrix.nc(), matrix.ptr(), matrix.major(),
                                   u.major());
                return adjoint * aligned * u;
            };
            const auto vstatic = rotate(static_subtraction.at(spin).at(kpoint));
            const auto sigx = rotate(exchange.at(spin).at(kpoint));
            for (int band = low; band < high; ++band)
            {
                const int i = (spin * nk + kpoint) * n + band - low;
                potential[i] = vstatic(band, band).real();
                exx[i] = sigx(band, band).real();
            }
            for (double frequency : frequencies)
            {
                const auto sigc = rotate(sigma.at(spin).at(kpoint).at(frequency));
                for (int band = low; band < high; ++band) diagonal.push_back(sigc(band, band));
            }
        }
    std::vector<double> real(potential.size()), imag(potential.size()), eqp(potential.size());
    std::vector<int> info(potential.size());
    gw_qp::solve_diagonal(live, tfg, options, diagonal, iks, nk, iks.data(), low, n,
                          potential.data(), exx.data(), real.data(), imag.data(), eqp.data(),
                          "QSGW entering-state G0W0", info.data(), &frequencies);
    for (int spin = 0; spin < ns; ++spin)
        for (int kpoint = 0; kpoint < nk; ++kpoint)
            for (int band = low; band < high; ++band)
            {
                const int i = (spin * nk + kpoint) * n + band - low;
                const auto& k = kpoints.at(kpoint);
                const double weighted_occupation = live.get_weight().at(spin)(kpoint, band);
                const double occupation = channel == "grid"
                                              ? occupation_number_from_kpoint_weight(
                                                    weighted_occupation, kpoint_weights.at(kpoint))
                                              : weighted_occupation * nk;
                output << state_index << ',' << update << ',' << channel << ',' << spin + 1 << ','
                       << kpoint + 1 << ',' << k.x << ',' << k.y << ',' << k.z << ',' << band + 1
                       << ',' << occupation << ','
                       << live.get_eigenvals().at(spin)(kpoint, band) * librpa_int::HA2EV << ','
                       << potential[i] * librpa_int::HA2EV << ',' << exx[i] * librpa_int::HA2EV
                       << ',' << real[i] * librpa_int::HA2EV << ',' << imag[i] * librpa_int::HA2EV
                       << ',' << eqp[i] * librpa_int::HA2EV << ',' << info[i] << '\n';
            }
    output.flush();
    if (!output) throw LIBRPA_RUNTIME_ERROR("Cannot write QSGW quasiparticle output");
    // Use the ordinary G0W0 writers, including their energy/occupation units
    // and selected-state layout. The iteration is encoded in the filename.
    std::vector<librpa_int::matrix> vstatic_diagonal(ns);
    std::vector<cplxdb> correlation(potential.size());
    for (int spin = 0; spin < ns; ++spin)
    {
        vstatic_diagonal[spin].create(nk, live.get_n_states());
        vstatic_diagonal[spin].zero_out();
        for (int kpoint = 0; kpoint < nk; ++kpoint)
            for (int band = low; band < high; ++band)
            {
                const int i = (spin * nk + kpoint) * n + band - low;
                vstatic_diagonal[spin](kpoint, band) = potential[i];
                correlation[i] = cplxdb(real[i], imag[i]);
            }
    }
    if (channel == "grid")
    {
        std::ostringstream table;
        write_energy_qp(table, live, kpoints, {}, vstatic_diagonal, exx, correlation, nk, low, n,
                        kpoint_weights);
        emit(OutputKind::EnergyQp, table.str(), update, 0);
    }
    if (channel == "band")
        for (int spin = 0; spin < ns; ++spin)
        {
            std::ostringstream table;
            write_gw_band_spin_table(table, live, kpoints, vstatic_diagonal, exx, correlation, spin,
                                     low, n);
            emit(OutputKind::GwBand, table.str(), update, spin);
        }
}

}  // namespace

std::vector<int> parse_qsgw_dump_kpair_spec(const std::string& spec, const int nk)
{
    if (nk <= 0)
        throw std::invalid_argument("LIBRPA_QSGW_DUMP_KPAIR requires a positive k-point count");
    std::vector<int> indices;
    std::stringstream ss(spec);
    std::string token;
    while (std::getline(ss, token, ','))
    {
        std::size_t first = 0;
        while (first < token.size() && std::isspace(static_cast<unsigned char>(token[first])))
            ++first;
        std::size_t last = token.size();
        while (last > first && std::isspace(static_cast<unsigned char>(token[last - 1])))
            --last;
        if (first == last) continue;
        const std::string trimmed = token.substr(first, last - first);
        for (const char ch : trimmed)
            if (!std::isdigit(static_cast<unsigned char>(ch)))
                throw std::invalid_argument("Invalid LIBRPA_QSGW_DUMP_KPAIR index: " + trimmed);
        std::size_t consumed = 0;
        int idx = -1;
        try
        {
            idx = std::stoi(trimmed, &consumed);
        }
        catch (const std::exception&)
        {
            throw std::invalid_argument("LIBRPA_QSGW_DUMP_KPAIR index out of range: " + trimmed);
        }
        if (consumed != trimmed.size() || idx < 0 || idx >= nk)
            throw std::invalid_argument("LIBRPA_QSGW_DUMP_KPAIR index out of range: " + trimmed);
        if (std::find(indices.begin(), indices.end(), idx) == indices.end())
            indices.push_back(idx);
    }
    return indices;
}

Task::Task(std::shared_ptr<TaskContext> ds, const LibrpaOptions& opts, TaskControls controls)
    : dataset_(std::move(ds)),
      options_(opts),
      controls_(std::move(controls)),
      smooth_degeneracy_width_ha_(0.3 / librpa_int::HA2EV)
{
}
void Task::set_input(TaskInput input)
{
    if (ran_) throw LIBRPA_RUNTIME_ERROR("Cannot replace input after a QSGW run");
    input_set_ = false;
    input_ = std::move(input);
    const bool current_hr =
        gw_optics(options_).head &&
        controls_.qsgw_headwing_velocity == "current_hr";
    collective_all_stage(
        dataset_->comm_h, "QSGW native operator requirements",
        [&]
        {
            if (dataset_->comm_h.is_root() &&
                (controls_.qsgw_export_hamiltonian_for_pyatb || current_hr) && !input_.ao_operators)
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW HR export/current-HR velocity requires native H/S/r operators on root");
        });
    // Each k owner needs all native blocks to evaluate current-HR derivatives.
    if (current_hr)
    {
        auto& comm = dataset_->comm_h;
        int dim = comm.is_root() && input_.ao_operators ? input_.ao_operators->dimension : 0;
        comm.bcast(&dim, 1, 0);
        if (dim <= 0) throw LIBRPA_RUNTIME_ERROR("QSGW current-HR native operators are missing");
        if (!input_.ao_operators) input_.ao_operators.emplace();
        auto& operators = *input_.ao_operators;
        operators.dimension = dim;
        broadcast_localized(operators.overlap, comm, dim);
        for (auto& position : operators.position) broadcast_localized(position, comm, dim);
        int spins = operators.native_dft_hamiltonian.size();
        comm.bcast(&spins, 1, 0);
        operators.native_dft_hamiltonian.resize(spins);
        const int hamiltonian_dimension = dataset_->mf.get_n_aos() * dataset_->mf.get_n_spinor();
        for (auto& hamiltonian : operators.native_dft_hamiltonian)
            broadcast_localized(hamiltonian, comm, hamiltonian_dimension);
    }
    double normalization[2]{input_.inplane_area_bohr2, input_.auxiliary_monopole_norm_squared};
    dataset_->comm_h.bcast(normalization, 2, 0);
    input_.inplane_area_bohr2 = normalization[0];
    input_.auxiliary_monopole_norm_squared = normalization[1];
    const auto& comm = dataset_->comm_h;
    const auto& aux =
        enabled(options_.use_shrink_abfs) ? dataset_->basis_aux_shrink : dataset_->basis_aux;
    int has_unwrapped_lri = 0;
    if (comm.is_root())
        has_unwrapped_lri = (input_.hartree_cs_raw && !input_.hartree_cs_raw->data_libri.empty()) ? 1 : 0;
    comm.bcast(&has_unwrapped_lri, 1, 0);

    if (controls_.qsgw_update_hartree)
    {
#if !defined(LIBRPA_LIBRI_HAS_HARTREE) && !defined(LIBRPA_USE_LIBGDLA)
        throw LIBRPA_INVALID_ARGUMENT(
            "QSGW Hartree feedback requires LibRI Hartree support");
#else
        collective_root_stage(
            comm, "QSGW Hartree metric input",
            [&]
            {
                if (!input_.hartree_coulomb_q0 || !input_.hartree_cs_raw ||
                    input_.hartree_cs_raw->data_libri.empty())
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree requires a dedicated G0=0 q0 metric and unwrapped Cs on "
                        "root");
                const auto& v = *input_.hartree_coulomb_q0;
                if (v.nr() != static_cast<int>(aux.nb_total) || v.nc() != v.nr())
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree metric does not match the selected auxiliary basis");
            });
        const int naux = static_cast<int>(aux.nb_total);
        Matz metric(naux, naux, MAJOR::ROW);
        if (comm.is_root())
            for (int i = 0; i != naux; ++i)
                for (int j = 0; j != naux; ++j) metric(i, j) = (*input_.hartree_coulomb_q0)(i, j);
        comm.bcast(metric.ptr(), metric.size(), 0);
        input_.hartree_coulomb_q0 = std::move(metric);
#endif
    }
    if (controls_.qsgw_update_hartree || has_unwrapped_lri != 0)
    {
#ifdef LIBRPA_USE_LIBRI
        collective_root_stage(
            comm, "QSGW unwrapped LRI input",
            [&]
            {
                if (!input_.hartree_cs_raw || input_.hartree_cs_raw->data_libri.empty())
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW unwrapped LRI coefficients are empty on root");
                for (const auto& row : input_.hartree_cs_raw->data_libri)
                    for (const auto& entry : row.second)
                    {
                        const auto& t = entry.second;
                        if (row.first < 0 || row.first >= static_cast<int>(aux.n_atoms) ||
                            entry.first.first < 0 ||
                            entry.first.first >= static_cast<int>(aux.n_atoms) ||
                            t.shape.size() != 3 || !t.data ||
                            t.shape[0] != aux.get_atom_nb(row.first) ||
                            t.shape[1] != dataset_->basis_wfc.get_atom_nb(row.first) ||
                            t.shape[2] != dataset_->basis_wfc.get_atom_nb(entry.first.first) ||
                            t.data->size() != t.shape[0] * t.shape[1] * t.shape[2])
                            throw LIBRPA_INVALID_ARGUMENT(
                                "QSGW unwrapped LRI Cs has an incompatible tensor");
                    }
            });
        using RawBlock = std::tuple<int, libri_types<int, int>::TAC, RI::Tensor<double>>;
        std::vector<RawBlock> source;
        if (comm.is_root())
            for (const auto& i : input_.hartree_cs_raw->data_libri)
                for (const auto& jr : i.second) source.emplace_back(i.first, jr.first, jr.second);
        int count = static_cast<int>(source.size());
        comm.bcast(&count, 1, 0);
        if (!comm.is_root()) input_.hartree_cs_raw.emplace();
        input_.hartree_cs_raw->use_libri = true;
        for (int block = 0; block != count; ++block)
        {
            int header[8]{};
            if (comm.is_root())
            {
                const auto& key = std::get<1>(source[block]);
                const auto& tensor = std::get<2>(source[block]);
                header[0] = std::get<0>(source[block]);
                header[1] = key.first;
                for (int d = 0; d != 3; ++d) header[2 + d] = key.second[d];
                for (int d = 0; d != 3; ++d) header[5 + d] = static_cast<int>(tensor.shape[d]);
            }
            comm.bcast(header, 8, 0);
            RI::Tensor<double> tensor({static_cast<std::size_t>(header[5]),
                                       static_cast<std::size_t>(header[6]),
                                       static_cast<std::size_t>(header[7])});
            if (comm.is_root())
                std::copy(std::get<2>(source[block]).ptr(),
                          std::get<2>(source[block]).ptr() + tensor.data->size(), tensor.ptr());
            comm.bcast(tensor.ptr(), tensor.data->size(), 0);
            if (!comm.is_root())
                input_.hartree_cs_raw
                    ->data_libri[header[0]][{header[1], {header[2], header[3], header[4]}}] =
                    std::move(tensor);
        }
#else
        throw LIBRPA_INVALID_ARGUMENT(
            "QSGW unwrapped LRI coefficients require a build with LIBRPA_USE_LIBRI=ON");
#endif
    }
    input_set_ = true;
}
void Task::set_hr_atom_pair_images(bool enabled)
{
    if (prepared_ || ran_)
        throw LIBRPA_RUNTIME_ERROR("Set QSGW HR image convention before preparation");
    hr_atom_pair_images_ = enabled;
}
void Task::set_static_basis(const std::string& basis)
{
    if (prepared_ || ran_)
        throw LIBRPA_RUNTIME_ERROR("Set QSGW staticization basis before preparation");
    if (basis == "fixed_reference")
        live_eigenbasis_staticization_ = false;
    else if (basis == "live_eigenbasis")
        live_eigenbasis_staticization_ = true;
    else
        throw LIBRPA_INVALID_ARGUMENT(
            "qsgw_static_basis must be fixed_reference or live_eigenbasis");
}
void Task::set_smooth_degeneracy_ev(const double width_ev)
{
    if (prepared_ || ran_)
        throw LIBRPA_RUNTIME_ERROR("Set QSGW smooth degeneracy width before preparation");
    if (!std::isfinite(width_ev) || width_ev < 0.0)
        throw LIBRPA_INVALID_ARGUMENT(
            "qsgw_smooth_degeneracy_ev must be finite and non-negative");
    smooth_degeneracy_width_ha_ = width_ev / librpa_int::HA2EV;
}
void Task::set_offdiag_zero_mode(const std::string& mode)
{
    std::string validated;
    int local_code = -1;
    collective_all_stage(
        dataset_->comm_h, "QSGW off-diagonal zero-frequency mode",
        [&]
        {
            if (prepared_ || ran_)
                throw LIBRPA_RUNTIME_ERROR(
                    "Set QSGW off-diagonal zero-frequency mode before preparation");
            validated = normalize_offdiag_zero_mode(mode);
            local_code = validated == "pade" ? 0 : (validated == "minimax_tau" ? 1 : 2);
        });
    int root_code = local_code;
    dataset_->comm_h.bcast(&root_code, 1, 0);
    collective_all_stage(
        dataset_->comm_h, "QSGW off-diagonal zero-frequency mode consistency",
        [&]
        {
            if (local_code != root_code)
                throw LIBRPA_INVALID_ARGUMENT(
                    "qsgw_offdiag_zero_mode must match across all participating MPI ranks");
        });
    offdiag_zero_mode_ = std::move(validated);
}
void Task::set_optics_k_refinement(const int base_factor, const int refine_depth,
                                   const double refine_tol)
{
    collective_all_stage(
        dataset_->comm_h, "QSGW optical k-refinement controls",
        [&]
        {
            if (prepared_ || ran_)
                throw LIBRPA_RUNTIME_ERROR(
                    "Set QSGW optical k-refinement controls before preparation");
            if (base_factor < 1 || base_factor > 16)
                throw LIBRPA_INVALID_ARGUMENT("qsgw_optics_k_base_factor must be in [1, 16]");
            if (refine_depth < 0 || refine_depth > 5)
                throw LIBRPA_INVALID_ARGUMENT("qsgw_optics_k_refine_depth must be in [0, 5]");
            if (!std::isfinite(refine_tol) || refine_tol < 0.0 ||
                (refine_depth > 0 && refine_tol <= 0.0))
                throw LIBRPA_INVALID_ARGUMENT(
                    "qsgw_optics_k_refine_tol must be finite and positive when "
                    "qsgw_optics_k_refine_depth > 0");
        });
    int root_ints[2]{base_factor, refine_depth};
    double root_tol = refine_tol;
    dataset_->comm_h.bcast(root_ints, 2, 0);
    dataset_->comm_h.bcast(&root_tol, 1, 0);
    collective_all_stage(
        dataset_->comm_h, "QSGW optical k-refinement consistency",
        [&]
        {
            if (base_factor != root_ints[0] || refine_depth != root_ints[1] ||
                refine_tol != root_tol)
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW optical k-refinement settings must match across all participating MPI "
                    "ranks");
        });
    controls_.qsgw_optics_k_base_factor = base_factor;
    controls_.qsgw_optics_k_refine_depth = refine_depth;
    controls_.qsgw_optics_k_refine_tol = refine_tol;
}
void Task::set_symmetrize_hamiltonian(bool enabled)
{
    if (prepared_ || ran_)
        throw LIBRPA_RUNTIME_ERROR("Set QSGW Hamiltonian symmetrization before preparation");
    symmetrize_hamiltonian_ = enabled;
}
void Task::set_output(std::function<void(const TaskOutput&)> sink) { sink_ = std::move(sink); }
void Task::set_extension(std::shared_ptr<TaskExtension> extension)
{
    if (ran_) throw LIBRPA_RUNTIME_ERROR("Cannot attach a companion after a QSGW run");
    extension_ = std::move(extension);
}
void Task::output_text(OutputKind kind, const std::string& text, int iteration, int spin,
                       bool append) const
{
    if (sink_ && !text.empty()) sink_({kind, iteration, spin, append, text, nullptr});
}
void Task::output_hamiltonian(OutputKind kind, const LocalizedMatrix& h, int iteration,
                              int spin) const
{
    if (sink_) sink_({kind, iteration, spin, false, {}, &h});
}
void Task::prepare()
{
    if (prepared_) return;
    const auto& opts = options_;
    const std::array<int, 3> local_collective_controls{
        controls_.qsgw_update_hartree ? 1 : 0,
        (controls_.qsgw_update_hartree && controls_.qsgw_hartree_inner) ? 1 : 0,
        controls_.qsgw_cut_mode};
    auto root_collective_controls = local_collective_controls;
    dataset_->comm_h.bcast(root_collective_controls.data(),
                           static_cast<int>(root_collective_controls.size()), 0);
    collective_all_stage(
        dataset_->comm_h, "QSGW task control agreement",
        [&]
        {
            if (local_collective_controls != root_collective_controls)
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW Hartree feedback mode and cut mode must match across MPI ranks");
        });
    if (const char* error = qsgw_optics_error(opts, controls_.qsgw_headwing_velocity))
        throw LIBRPA_RUNTIME_ERROR(error);
    const bool update_head = gw_optics(opts).head;
    const bool refine_optics =
        controls_.qsgw_optics_k_base_factor > 1 || controls_.qsgw_optics_k_refine_depth > 0;
    if (refine_optics)
    {
        if (!update_head)
            throw LIBRPA_INVALID_ARGUMENT(
                "QSGW fine-k optical refinement requires analytic head/wing enabled "
                "(replace_w_head = true and option_dielect_func in {3, 4, 53})");
        if (controls_.qsgw_headwing_velocity != "current_hr")
            throw LIBRPA_INVALID_ARGUMENT(
                "QSGW fine-k optical refinement requires qsgw_headwing_velocity = current_hr");
        if (enabled(opts.use_2d_dielectric))
            throw LIBRPA_INVALID_ARGUMENT(
                "QSGW fine-k optical refinement requires 3D dielectric "
                "(use_2d_dielectric = false)");
        if (dataset_->mf.get_fermi_dirac_reference().enabled)
            throw LIBRPA_INVALID_ARGUMENT(
                "QSGW fine-k optical refinement is only supported for zero-temperature gapped "
                "states (finite-temperature metallic runs use the analytic intraband head/wing)");
    }

    const auto& dataset = dataset_;
    auto& ibz_reference = ibz_reference_;
    auto& expanded_reference = expanded_reference_;
    if (dataset->pbc.kfrac_list.size() < dataset->pbc.kfrac_list_full.size() &&
        (controls_.expand_ibz || controls_.qsgw_export_hamiltonian_for_pyatb ||
         controls_.qsgw_update_hartree ||
         (update_head && controls_.qsgw_headwing_velocity == "current_hr")))
    {
        collective_all_stage(
            dataset->comm_h, "QSGW IBZ source expansion",
            [&]
            {
                if (!enabled(opts.use_symmetry_exx) || !enabled(opts.use_symmetry_gw) ||
                    !enabled(opts.use_symmetry_rpa))
                    throw LIBRPA_RUNTIME_ERROR("QSGW IBZ expansion requires EXX/GW/RPA symmetry");
                dataset->initialize_symmetry(true);
                expanded_reference = expand_symmetry_meanfield(
                    dataset->mf, dataset->basis_wfc, dataset->pbc, dataset->symmetry_context);
                ibz_reference = dataset->mf;
            });
        const auto& full = expanded_reference->meanfield;
        dataset->invalidate_compute_objects(false);
        dataset->mf = MeanField{};
        dataset->initialize_scf_dimension(full.get_n_spins(), full.get_n_kpoints(),
                                    full.get_n_bands(), full.get_n_aos(), full.get_n_spinor());
        dataset->mf = full;
        // Keep the producer's representative Coulomb grid and star weights.
        // Only the live KS grid becomes full; P0 and W may still use q stars.
        auto& pbc = dataset->pbc;
        pbc.klist = pbc.klist_full;
        pbc.kfrac_list = pbc.kfrac_list_full;
        pbc.weight_k.assign(full.get_n_kpoints(), 1.0 / full.get_n_kpoints());
        pbc.k_to_kfull.resize(full.get_n_kpoints());
        std::iota(pbc.k_to_kfull.begin(), pbc.k_to_kfull.end(), 0);
        pbc.kfull_to_k = pbc.k_to_kfull;
        pbc.kfull_to_k_relation.assign(full.get_n_kpoints(), KFullToKRelation::DIRECT);
        global::lib_printf_root(
            "QSGW: expanded %d paired IBZ source states to %d full-grid states; "
            "no eigenproblem was solved\n",
            ibz_reference->get_n_kpoints(), full.get_n_kpoints());
    }
    if (update_head && controls_.qsgw_headwing_velocity == "current_hr")
    {
        const auto& mf = dataset->mf;
        if ((mf.get_n_spinor() != 1 && mf.get_n_spinor() != 2) ||
            (mf.get_n_spinor() == 2 && mf.get_n_spins() != 1) ||
            mf.get_n_bands() != mf.get_n_aos() * mf.get_n_spinor())
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW current-HR velocity requires a complete scalar or two-spinor AO basis; "
                "SOC has one physical spin channel");
        if (dataset->pbc.kfrac_list.size() != dataset->pbc.kfrac_list_full.size() ||
            mf.get_n_kpoints() != dataset->pbc.get_n_cells_bvk())
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW current-HR velocity requires the complete full-BZ SCF mesh; "
                "IBZ velocity sewing is unsupported");
    }
    if (controls_.qsgw_update_hartree)
    {
        collective_all_stage(
            dataset->comm_h, "QSGW Hartree geometry and Fourier convention",
            [&]
            {
                if (dataset->basis_convention.bloch_ratom != 0)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree requires the native RI translation convention and "
                        "atom-position phase 0");
                const auto& pbc = dataset->pbc;
                const int nk = dataset->mf.get_n_kpoints();
                std::size_t mesh_size = 1;
                for (int period : pbc.period_array)
                {
                    if (period <= 0 || nk <= 0 || mesh_size > static_cast<std::size_t>(nk) / period)
                        throw LIBRPA_INVALID_ARGUMENT(
                            "QSGW Hartree requires a complete regular full-BZ SCF mesh");
                    mesh_size *= period;
                }
                if (mesh_size != static_cast<std::size_t>(nk) || pbc.klist.size() != mesh_size ||
                    pbc.kfrac_list.size() != mesh_size || pbc.kfrac_list_full.size() != mesh_size)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree requires a complete regular full-BZ SCF mesh");
                const bool has_gamma =
                    std::any_of(pbc.klist.begin(), pbc.klist.end(),
                                [](const auto& k) { return k.norm() < 1.0e-10; });
                if (!has_gamma)
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW Hartree currently requires a Gamma-containing SCF mesh");
                std::set<std::array<int, 3>> residues;
                for (const auto& k : pbc.kfrac_list)
                {
                    const std::array<double, 3> fraction{k.x, k.y, k.z};
                    std::array<int, 3> residue{};
                    for (int d = 0; d != 3; ++d)
                    {
                        const double index = fraction[d] * pbc.period_array[d];
                        if (!std::isfinite(index) ||
                            std::abs(index) > std::numeric_limits<int>::max() ||
                            std::abs(index - std::round(index)) > 1.0e-8)
                            throw LIBRPA_INVALID_ARGUMENT(
                                "QSGW Hartree requires an unshifted regular SCF mesh");
                        const int integer = static_cast<int>(std::round(index));
                        residue[d] = integer % pbc.period_array[d];
                        if (residue[d] < 0) residue[d] += pbc.period_array[d];
                    }
                    if (!residues.insert(residue).second)
                        throw LIBRPA_INVALID_ARGUMENT(
                            "QSGW Hartree SCF mesh contains equivalent duplicate k points");
                }
            });
    }
    if (!uses_libri_layout(opts.parallel_routing) &&
        opts.parallel_routing != LIBRPA_ROUTING_AUTO)
    {
        throw LIBRPA_RUNTIME_ERROR("QSGW requires parallel_routing=libri, libgdla, or auto");
    }
    prepared_ = true;
}

void Task::run()
{
    if (ran_) throw LIBRPA_RUNTIME_ERROR("A QSGW task can run only once");
    prepare();
    if (!input_set_) throw LIBRPA_RUNTIME_ERROR("QSGW numerical input is missing");
    ran_ = true;
    using namespace librpa_int::global;
    const auto& dataset = dataset_;
    struct ScopedComputeInvalidator
    {
        TaskContext& ctx;
        ~ScopedComputeInvalidator() noexcept
        {
            try
            {
                if (ctx.invalidate_compute_objects) ctx.invalidate_compute_objects(false);
            }
            catch (...)
            {
            }
            ctx.is_band_calc_done = false;
        }
    } invalidate_on_exit{*dataset};
    const auto& opts = options_;
    const bool compute_band = dataset->mf_band.get_n_kpoints() > 0;
    const auto optical = gw_optics(opts);
    const bool update_head = optical.head;
    const bool update_wing = optical.wing;
    const auto emit = [&](OutputKind kind, const std::string& text, int iteration, int spin)
    { output_text(kind, text, iteration, spin); };
    ScopedTimer qsgw_timer("qsgw", "QSGW fixed-basis self-consistent calculation");
    collective_root_stage(dataset->comm_h, "QSGW reference validation",
                          [&]
                          {
                              prepare_qsgw_symmetry_context(*dataset, opts);
                              validate_qsgw_reference(*dataset, compute_band, opts);
                              const bool thermal = opts.tfgrids_type == LIBRPA_TFGRID_FD_MATSUBARA;
                              if (thermal != dataset->mf.get_fermi_dirac_reference().enabled)
                                  throw LIBRPA_INVALID_ARGUMENT(
                                      "QSGW requires fd_matsubara and an FD reference together");
                              if (thermal && update_head && controls_.interband_velocity &&
                                  controls_.qsgw_headwing_velocity != "current_hr")
                                  throw LIBRPA_INVALID_ARGUMENT(
                                      "Thermal QSGW requires intraband velocities; "
                                      "use current_hr with matching native operators");
                              if (symmetrize_hamiltonian_)
                              {
                                  const bool any_symmetry = enabled(opts.use_symmetry_exx) ||
                                                            enabled(opts.use_symmetry_gw) ||
                                                            enabled(opts.use_symmetry_rpa);
                                  if (!any_symmetry)
                                      throw LIBRPA_INVALID_ARGUMENT(
                                          "qsgw_symmetrize_hamiltonian requires active crystal "
                                          "symmetry (use_symmetry_exx/rpa/gw)");
                                  dataset->initialize_symmetry(true);
                                  if (!dataset->symmetry_context.available ||
                                      dataset->symmetry_context.spin_operations.empty() ||
                                      !dataset->basis_wfc.has_l_shells())
                                      throw LIBRPA_INVALID_ARGUMENT(
                                          "qsgw_symmetrize_hamiltonian requires initialized "
                                          "crystal symmetry operations and AO l-shell metadata");
                              }
                              const bool refine_optics =
                                  controls_.qsgw_optics_k_base_factor > 1 ||
                                  controls_.qsgw_optics_k_refine_depth > 0;
                              if (refine_optics && thermal)
                                  throw LIBRPA_INVALID_ARGUMENT(
                                      "QSGW fine-k optical refinement is not supported with "
                                      "fd_matsubara thermal occupations");
                              if (refine_optics &&
                                  update_wing &&
                                  (!input_.hartree_cs_raw ||
                                   input_.hartree_cs_raw->data_libri.empty()))
                                  throw LIBRPA_INVALID_ARGUMENT(
                                      "QSGW fine-k optical wing refinement requires dedicated "
                                      "unwrapped LRI coefficients (hartree_lri_blocks / "
                                      "prefix_lri_coeff_hartree)");
                          });
    const MeanField reference = dataset->mf;
    // Capture the DFT density before checkpoint restoration or any live update.
    // Each matrix owns separate storage; subsequent signed differences never mutate it.
    const auto hartree_reference_density =
        controls_.qsgw_update_hartree ? dataset->build_hartree_density() : std::vector<Matz>{};
    // Use the full SCF mesh as well as the loaded count: one IBZ representative
    // of a multi-k mesh must not enter the single-k supercell branch.
    const bool single_kpoint =
        reference.get_n_kpoints() == 1 && dataset->pbc.get_n_cells_bvk() == 1;
    const std::string effective_mixer =
        controls_.qsgw_mixer == "pulay"
            ? "pulay"
            : (single_kpoint ? controls_.qsgw_mixer : "none");
    const double mixing_beta =
        (effective_mixer == "linear" || effective_mixer == "pulay") ? controls_.qsgw_mixing_beta
                                                                    : 1.0;
    if (dataset->comm_h.is_root())
        lib_printf(
            "QSGW mixing from SCF input: loaded_kpoints=%d mesh=%dx%dx%d requested=%s effective=%s "
            "beta=%.8f\n",
            reference.get_n_kpoints(), dataset->pbc.period.x, dataset->pbc.period.y,
            dataset->pbc.period.z, controls_.qsgw_mixer.c_str(), effective_mixer.c_str(),
            mixing_beta);
    const double electron_count = physical_electron_count(reference, dataset->pbc.weight_k);
    const OccupationResult initial_occupations =
        analyze_qsgw_occupations(reference, dataset->pbc.weight_k, electron_count);
    const SpinKMatrixMap reference_hamiltonian = build_reference_hamiltonian(reference);

    VelocityMatrix reference_velocity;
    const auto& ao_operators = input_.ao_operators;
    std::vector<Vector3_Order<double>> ao_centers_fractional;
    collective_all_stage(
        dataset->comm_h, "QSGW localized AO centers",
        [&]
        {
            const bool reconstruct_hr = controls_.qsgw_export_hamiltonian_for_pyatb ||
                                        (update_head &&
                                         controls_.qsgw_headwing_velocity == "current_hr");
            if (!hr_atom_pair_images_ || !reconstruct_hr) return;
            if (!dataset->atoms.is_frac_set() ||
                dataset->basis_wfc.nb_total != reference.get_n_aos())
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW HR reconstruction needs matching fractional atomic centers");
            for (int ao = 0; ao < reference.get_n_aos(); ++ao)
            {
                const auto& center =
                    dataset->atoms.coords_frac.at(dataset->basis_wfc.get_i_atom(ao));
                for (int spinor = 0; spinor < reference.get_n_spinor(); ++spinor)
                    ao_centers_fractional.emplace_back(center.x, center.y, center.z);
            }
        });
    if (update_head && controls_.qsgw_headwing_velocity != "current_hr")
    {
        reference_velocity = dataset->velocity_matrix;
        if (controls_.interband_velocity)
        {
            prepare_interband_velocity(reference_velocity, reference);
            if (!dataset->p_headwing)
                throw LIBRPA_RUNTIME_ERROR("QSGW reference velocity frame is unavailable");
            align_distributed_velocity_to_reference_wfc(dataset->p_headwing->get_meanfield_df(),
                                                        reference, reference_velocity,
                                                        dataset->comm_h);
        }
    }

    std::optional<MeanField> band_reference;
    SpinKMatrixMap band_reference_hamiltonian;
    if (compute_band)
    {
        update_qsgw_band_occupations(dataset->mf_band, reference);
        band_reference = dataset->mf_band;
        band_reference_hamiltonian = build_reference_hamiltonian(*band_reference);
    }

    SpinKMatrixMap dft_vxc;
    SpinKMatrixMap dft_vxc_band;
    collective_root_stage(
        dataset->comm_h, "QSGW Vxc projection",
        [&]
        {
            const auto& source_reference = ibz_reference_ ? *ibz_reference_ : reference;
            for (int spin = 0; spin < source_reference.get_n_spins(); ++spin)
                for (int k = 0; k < source_reference.get_n_kpoints(); ++k)
                    dft_vxc[spin][k] = prepare_vxc_in_fixed_state_basis(
                        input_.vxc.at(spin).at(k), input_.vxc_basis, source_reference, spin, k);
            if (expanded_reference_)
            {
                const auto source_vxc = dft_vxc;
                dft_vxc.clear();
                for (int spin = 0; spin < reference.get_n_spins(); ++spin)
                    for (int k = 0; k < reference.get_n_kpoints(); ++k)
                    {
                        auto block =
                            source_vxc.at(spin).at(expanded_reference_->source_k[k]).copy();
                        if (expanded_reference_->antiunitary[k])
                            for (std::size_t i = 0; i < block.size(); ++i)
                                block.ptr()[i] = std::conj(block.ptr()[i]);
                        dft_vxc[spin][k] = std::move(block);
                    }
            }
            if (compute_band)
                for (int spin = 0; spin < band_reference->get_n_spins(); ++spin)
                    for (int k = 0; k < band_reference->get_n_kpoints(); ++k)
                        dft_vxc_band[spin][k] = prepare_vxc_in_fixed_state_basis(
                            input_.vxc_band.at(spin).at(k), input_.vxc_basis, *band_reference, spin,
                            k);
        });

    HamiltonianCutOptions cut_options;
    cut_options.unoccupied_keep = controls_.qsgw_unoccupied_keep;
    cut_options.mode = hamiltonian_cut_mode_from_int(controls_.qsgw_cut_mode);
    cut_options.shift_ha = controls_.qsgw_cut_shift_ha;
    const bool apply_cut = cut_options.mode != HamiltonianCutMode::Uncut;
    SpinKMatrixMap current_hamiltonian =
        apply_cut ? apply_hamiltonian_cut(reference_hamiltonian, reference_hamiltonian, dataset->mf,
                                          cut_options)
                  : reference_hamiltonian;
    SpinKMatrixMap current_band_hamiltonian =
        compute_band ? apply_hamiltonian_cut(band_reference_hamiltonian, band_reference_hamiltonian,
                                             dataset->mf_band, cut_options)
                     : band_reference_hamiltonian;

    const auto hartree_remap = controls_.qsgw_update_hartree
        ? build_qsgw_band_bvk_remap(dataset->atoms, dataset->pbc, opts.option_bvk_remap)
        : AtomPairBvKRemap<atom_t>{};
    const ThermalGWTransform* thermal_transform = nullptr;
    if (reference.get_fermi_dirac_reference().enabled &&
        (controls_.qsgw_checkpoint_file != "none" || controls_.qsgw_restart_file != "none"))
    {
        // Restart precedes build_sigma. Resolve the actual response grid here
        // so both generated and externally supplied transforms can be checked.
        collective_all_stage(dataset->comm_h, "QSGW thermal checkpoint grids", [&]
        {
            if (!dataset->thermal_transform)
                throw LIBRPA_INVALID_ARGUMENT("Missing QSGW thermal GW transform");
            thermal_transform = &dataset->thermal_transform();
            dataset->initialize_tfgrids(opts);
        });
    }
    const CheckpointContext checkpoint_context{
        reference,
        band_reference ? &*band_reference : nullptr,
        dataset->pbc.kfrac_list,
        dataset->kfrac_band_list,
        dataset->pbc.weight_k,
        dft_vxc,
        dft_vxc_band,
        controls_.qsgw_cut_mode,
        controls_.qsgw_unoccupied_keep,
        controls_.qsgw_cut_shift_ha,
        mixing_beta,
        opts.nfreq,
        update_head ? opts.option_dielect_func : 0,
        controls_.qsgw_headwing_velocity,
        ao_operators ? &*ao_operators : nullptr,
        &reference_velocity,
        &dataset->pbc.period,
        &dataset->pbc.latvec,
        controls_.qsgw_update_hartree ? &*input_.hartree_coulomb_q0 : nullptr,
        controls_.qsgw_update_hartree ? &*input_.hartree_cs_raw : nullptr,
        opts.option_bvk_remap, controls_.qsgw_update_hartree ? &hartree_remap : nullptr,
        controls_.qsgw_update_hartree && controls_.qsgw_hartree_inner,
        ao_centers_fractional.empty() ? nullptr : &ao_centers_fractional,
        soc_sector_projection_requested(dataset->comm_h.comm),
        thermal_transform, thermal_transform ? &dataset->tfg : nullptr,
        live_eigenbasis_staticization_,
        symmetrize_hamiltonian_,
        static_cast<int>(opts.gamma_cell_quad),
        controls_.qsgw_optics_k_base_factor,
        controls_.qsgw_optics_k_refine_depth,
        controls_.qsgw_optics_k_refine_tol};
    int starting_iteration = 0;
    IterationSummary starting_summary;
    starting_summary.fermi_energy_ev = reference.get_efermi() * HA2EV;
    starting_summary.gap_ev = initial_occupations.gap * HA2EV;
    starting_summary.electron_count = initial_occupations.electron_count;
    starting_summary.beta = mixing_beta;
    if (controls_.qsgw_restart_file != "none")
    {
        collective_root_stage(
            dataset->comm_h, "QSGW checkpoint restore",
            [&]
            {
                starting_summary =
                    read_qsgw_checkpoint(controls_.qsgw_restart_file, checkpoint_context,
                                         dataset->mf, compute_band ? &dataset->mf_band : nullptr,
                                         current_hamiltonian, current_band_hamiltonian);
                starting_iteration = starting_summary.iteration;
                if (starting_iteration >= controls_.qsgw_max_iter)
                    throw std::runtime_error(
                        "qsgw_max_iter must exceed the checkpoint's completed iteration");
                lib_printf("QSGW restored completed iteration %d from %s\n", starting_iteration,
                           controls_.qsgw_restart_file.c_str());
            });
        dataset->comm_h.bcast(&starting_iteration, 1, 0);
        broadcast_checkpoint_meanfield(dataset->mf, dataset->comm_h);
        broadcast_spin_k_matrix_map(current_hamiltonian, 0, dataset->comm_h);
        if (compute_band)
        {
            broadcast_checkpoint_meanfield(dataset->mf_band, dataset->comm_h);
            broadcast_spin_k_matrix_map(current_band_hamiltonian, 0, dataset->comm_h);
        }
        dataset->invalidate_compute_objects(false);
    }

    std::ostringstream qp_output;
    SpinKMatrixMap qp_rotation, qp_band_rotation;
    const bool need_entering_rotation =
        controls_.qsgw_output_qp || live_eigenbasis_staticization_;
    if (need_entering_rotation)
        collective_root_stage(dataset->comm_h, "QSGW entering frame recovery",
                              [&]
                              {
                                  qp_rotation = reference_basis_rotation(dataset->mf, reference);
                                  if (compute_band)
                                      qp_band_rotation = reference_basis_rotation(dataset->mf_band,
                                                                                  *band_reference);
                              });

    std::ostringstream trace;
    std::ostringstream eigenvalue_trace;
    std::ostringstream matrix_trace;
    SpinKMatrixMap delta_hartree, delta_hartree_band;
    HartreeGrid delta_hartree_ao, delta_hartree_path;
    double density_delta_frobenius = 0.0;
    const bool inner = controls_.qsgw_update_hartree && controls_.qsgw_hartree_inner;
    if (controls_.qsgw_update_hartree)
    {
        collective_all_stage(dataset->comm_h, "QSGW Hartree reference validation",
                             [&]
                             {
                                 validate_vxc_reference_meanfield(reference);
                                 if (compute_band && dataset->comm_h.is_root())
                                     validate_vxc_reference_meanfield(*band_reference);
                             });
    }
    int owner_density = 0;
    if (inner && dataset->comm_h.nprocs > 1)
    {
        const char* option = std::getenv("LIBRPA_HARTREE_K_OWNER");
        const int request = !(option && option[0] == '0' && !option[1]);
        dataset->comm_h.allreduce(&request, &owner_density, 1, MPI_MIN);
        if (owner_density && dataset->comm_h.is_root())
            lib_printf("QSGW Hartree: k-owner density, synchronize accepted eigenpairs only\n");
    }
    const auto band_field = [&](const HartreeGrid& mesh)
    {
        return interpolate_hartree(dataset->basis_wfc, dataset->pbc, mesh, dataset->kfrac_band_list,
                                   hartree_remap);
    };
    const auto evaluate_hartree = [&](const HartreeKernel& kernel, std::vector<Matz> density)
    {
        double norm2 = 0.0;
        for (std::size_t k = 0; k != density.size(); ++k)
            for (std::size_t n = 0; n != density[k].size(); ++n)
            {
                density[k].ptr()[n] -= hartree_reference_density[k].ptr()[n];
                norm2 += std::norm(density[k].ptr()[n]);
            }
        density_delta_frobenius = std::sqrt(norm2);
        if (kernel) return kernel(density);
        Cs_LRI unique_cs;
        unique_cs.use_libri = true;
        if (dataset->comm_h.is_root()) unique_cs = *input_.hartree_cs_raw;
        const auto& aux =
            enabled(opts.use_shrink_abfs) ? dataset->basis_aux_shrink : dataset->basis_aux;
        return compute_hartree_ao_k(dataset->basis_wfc, aux, unique_cs, *input_.hartree_coulomb_q0,
                                    dataset->pbc, density, dataset->comm_h, nullptr, hartree_remap,
                                    opts.parallel_routing, opts.use_gpu == LIBRPA_SWITCH_ON);
    };
    const auto install_hartree = [&](HartreeGrid mesh)
    {
        delta_hartree_ao = std::move(mesh);
        delta_hartree = project_hartree(delta_hartree_ao, reference, false);
        if (compute_band)
        {
            delta_hartree_path = band_field(delta_hartree_ao);
            delta_hartree_band = project_hartree(delta_hartree_path, *band_reference, false);
        }
    };
    const auto report_hartree = [&](int state, const char* phase)
    {
        if (!controls_.qsgw_update_hartree) return;
        ScopedTimer hartree_output_timer("qsgw_hartree_output");
        collective_root_stage(
            dataset->comm_h, "QSGW Delta Hartree output",
            [&]
            {
                std::ostringstream out;
                out.exceptions(std::ios::failbit | std::ios::badbit);
                out << std::scientific << std::setprecision(17);
                const double electrons =
                    physical_electron_count(dataset->mf, dataset->pbc.weight_k);
                const auto write_channel =
                    [&](const char* channel, int offset, const SpinKMatrixMap& matrices)
                {
                    for (const auto& [spin, by_k] : matrices)
                        for (const auto& [k, matrix] : by_k)
                        {
                            const auto& ao = (offset ? delta_hartree_path : delta_hartree_ao).at(k);
                            double am = 0, af = 0, km = 0, kf = 0, kd = 0;
                            for (std::size_t n = 0; n != ao.size(); ++n)
                            {
                                am = std::max(am, std::abs(ao.ptr()[n]));
                                af += std::norm(ao.ptr()[n]);
                            }
                            for (int i = 0; i != matrix.nr(); ++i)
                                for (int j = 0; j != matrix.nc(); ++j)
                                {
                                    km = std::max(km, std::abs(matrix(i, j)));
                                    kf += std::norm(matrix(i, j));
                                    if (i == j) kd = std::max(kd, std::abs(matrix(i, j)));
                                }
                            af = std::sqrt(af);
                            kf = std::sqrt(kf);
                            // The last twelve fields are invariant over this entire k block.
                            std::ostringstream stats;
                            stats.exceptions(std::ios::failbit | std::ios::badbit);
                            stats << std::scientific << std::setprecision(17)
                                  << ',' << am << ',' << af << ',' << km << ',' << kf << ',' << kd
                                  << ',' << am * HA2EV << ',' << af * HA2EV << ',' << km * HA2EV
                                  << ',' << kf * HA2EV << ',' << kd * HA2EV << ',' << electrons
                                  << ',' << density_delta_frobenius << '\n';
                            const auto suffix = stats.str();
                            std::ostringstream key;
                            key.exceptions(std::ios::failbit | std::ios::badbit);
                            key << state << ',' << phase << ',' << channel << ',' << spin + 1
                                << ',' << k + 1 << ',';
                            const auto prefix = key.str();
                            const auto row = [&](std::ostream& dest, const char* kind, int i, int j, cplxdb z)
                            {
                                dest << prefix << kind << ',' << i << ',' << j << ','
                                     << z.real() << ',' << z.imag() << ',' << z.real() * HA2EV << ','
                                     << z.imag() * HA2EV << suffix;
                            };
                            row(out, "summary", 0, 0, 0.0);
                            if (offset == 0)
                            {
                                if (controls_.qsgw_write_iteration_matrices)
                                {
                                    const auto write = [&](const char* kind, const auto& block)
                                    {
                                        utils::ordered_text_rows(block.nr(), block.nc(),
                                            [&](std::ostream& line, int i)
                                            {
                                                line << std::scientific << std::setprecision(17);
                                                for (int j = 0; j != block.nc(); ++j)
                                                    row(line, kind, i + 1, j + 1, block(i, j));
                                            },
                                            [&](const std::string& text) { out << text; });
                                    };
                                    write("ao", ao);
                                    write("ks", matrix);
                                }
                            }
                            else
                                for (int i = 0; i != matrix.nr(); ++i)
                                    row(out, "ks_diagonal", i + 1, i + 1, matrix(i, i));
                            // Append complete (spin, k) blocks in their original order so each
                            // callback preserves spin metadata and stays memory-bounded.
                            output_text(OutputKind::Hartree, out.str(), state, spin, true);
                            out.str("");
                            out.clear();
                        }
                };
                write_channel("grid", 0, delta_hartree);
                if (compute_band)
                    write_channel("band", reference.get_n_kpoints(), delta_hartree_band);
                if (controls_.qsgw_write_iteration_matrices)
                {
                    const std::string component = std::string("delta_vh_") + phase;
                    write_matrix_component_trace(matrix_trace, state, IterationChannel::Grid,
                                                 component, delta_hartree);
                    if (compute_band)
                        write_matrix_component_trace(matrix_trace, state, IterationChannel::Band,
                                                     component, delta_hartree_band);
                }
            });
    };
    collective_root_stage(
        dataset->comm_h, "QSGW trace setup",
        [&]
        {
            if (controls_.qsgw_update_hartree)
                output_text(
                    OutputKind::Hartree,
                    "state_index,phase,channel,spin,kpoint,kind,row,column,re_Ha,im_Ha,re_eV,im_eV,"
                    "ao_max_Ha,ao_frobenius_Ha,ks_max_Ha,ks_frobenius_Ha,ks_max_diagonal_Ha,"
                    "ao_max_eV,ao_frobenius_eV,ks_max_eV,ks_frobenius_eV,ks_max_diagonal_eV,"
                    "electrons,density_delta_frobenius\n");
            if (controls_.qsgw_output_qp)
            {
                qp_output << "state_index,gw_update,channel,spin,kpoint,kx,ky,kz,band,occupation,"
                             "e0_eV,vstatic_eV,sigma_x_eV,re_sigma_c_effective_eV,im_sigma_c_eV,"
                             "eqp_eV,solver_info\n"
                          << std::scientific << std::setprecision(17);
            }
            write_iteration_summary_header(trace);
            write_eigenvalue_trace_header(eigenvalue_trace);
            if (controls_.qsgw_write_iteration_matrices)
            {
                write_matrix_trace_header(matrix_trace);
                write_matrix_component_trace(matrix_trace, 0, IterationChannel::Grid, "h0",
                                             reference_hamiltonian);
                write_matrix_component_trace(matrix_trace, 0, IterationChannel::Grid, "vxc_dft",
                                             dft_vxc);
                write_wavefunction_trace(matrix_trace, 0, IterationChannel::Grid, reference);
                write_occupation_trace(matrix_trace, 0, IterationChannel::Grid, reference);
                if (compute_band)
                {
                    write_matrix_component_trace(matrix_trace, 0, IterationChannel::Band, "h0",
                                                 band_reference_hamiltonian);
                    write_matrix_component_trace(matrix_trace, 0, IterationChannel::Band, "vxc_dft",
                                                 dft_vxc_band);
                    write_wavefunction_trace(matrix_trace, 0, IterationChannel::Band,
                                             *band_reference);
                    write_occupation_trace(matrix_trace, 0, IterationChannel::Band,
                                           *band_reference);
                }
                if (starting_iteration > 0)
                {
                    write_matrix_component_trace(matrix_trace, starting_iteration,
                                                 IterationChannel::Grid, "mixed_h",
                                                 current_hamiltonian);
                    write_wavefunction_trace(matrix_trace, starting_iteration,
                                             IterationChannel::Grid, dataset->mf);
                    write_occupation_trace(matrix_trace, starting_iteration, IterationChannel::Grid,
                                           dataset->mf);
                    if (compute_band)
                    {
                        write_matrix_component_trace(matrix_trace, starting_iteration,
                                                     IterationChannel::Band, "mixed_h",
                                                     current_band_hamiltonian);
                        write_wavefunction_trace(matrix_trace, starting_iteration,
                                                 IterationChannel::Band, dataset->mf_band);
                        write_occupation_trace(matrix_trace, starting_iteration,
                                               IterationChannel::Band, dataset->mf_band);
                    }
                }
            }
            write_iteration_summary(trace, starting_summary);
            write_eigenvalue_trace(eigenvalue_trace, starting_iteration, IterationChannel::Grid,
                                   dataset->mf, dataset->pbc.kfrac_list);
            if (compute_band)
            {
                write_eigenvalue_trace(eigenvalue_trace, starting_iteration, IterationChannel::Band,
                                       dataset->mf_band, dataset->kfrac_band_list);
            }
        });
    const auto flush_traces = [&](bool append)
    {
        output_text(OutputKind::Iterations, trace.str(), 0, 0, append);
        output_text(OutputKind::Eigenvalues, eigenvalue_trace.str(), 0, 0, append);
        if (controls_.qsgw_write_iteration_matrices)
            output_text(OutputKind::Matrices, matrix_trace.str(), 0, 0, append);
        if (controls_.qsgw_output_qp)
            output_text(OutputKind::Quasiparticles, qp_output.str(), 0, 0, append);
        trace.str("");
        eigenvalue_trace.str("");
        matrix_trace.str("");
        qp_output.str("");
    };
    collective_root_stage(dataset->comm_h, "QSGW initial output", [&] { flush_traces(false); });

    bool converged = false;
    int completed_iterations = starting_iteration;
    // The export and next optical update use the same entering H in Hartree.
    // Consume it once, before any live update. Never recycle a previous state.
    std::optional<HamiltonianReconstructionResult> exported_hr;
    int exported_state = -1;
    QsgwHamiltonianCache hr_cache;
    VelocityOperatorCache vel_cache;
    const auto export_hamiltonian = [&](const int iteration, const SpinKMatrixMap& hamiltonian)
    {
        if (!controls_.qsgw_export_hamiltonian_for_pyatb) return;
        ScopedTimer hr_export_timer("qsgw_hr_export");
        collective_root_stage(
            dataset->comm_h, "QSGW complete Hamiltonian HR export",
            [&]
            {
                auto exported = reconstruct_qsgw_hamiltonian(
                    reference, hamiltonian, *ao_operators, dataset->pbc.kfrac_list,
                    dataset->pbc.period, dataset->pbc.latvec, ao_centers_fractional, &hr_cache);
                for (int spin = 0; spin < reference.get_n_spins(); ++spin)
                {
                    output_hamiltonian(OutputKind::Hamiltonian, exported.hamiltonian.at(spin),
                                       iteration, spin);
                }
                lib_printf("QSGW HR iteration %d: full complex Ry, metric %.8e FT_Ha %.8e\n",
                           iteration, exported.reference_metric_residual,
                           exported.fourier_roundtrip_residual_ha);
                if (update_head && controls_.qsgw_headwing_velocity == "current_hr" &&
                    (iteration < controls_.qsgw_max_iter || extension_))
                {
                    exported_hr.emplace(std::move(exported));
                    exported_state = iteration;
                }
            });
    };
    // Validate export inputs before the first GW build and retain the actual
    // entering state. Fresh iteration 0 is PBE; a restart keeps its saved index.
    export_hamiltonian(starting_iteration,
                       starting_iteration == 0 ? reference_hamiltonian : current_hamiltonian);
    if (extension_)
    {
        if (opts.read_sigc_mat_rf == LIBRPA_SWITCH_ON)
            throw LIBRPA_RUNTIME_ERROR("QSGW numerical companions require the live response");
        extension_->initialize(*dataset, opts, starting_iteration);
        if (starting_iteration > 0)
            extension_->read_checkpoint(*dataset, controls_.qsgw_restart_file, starting_iteration);
    }
    // The final response-only state also needs its velocity in the existing
    // numerical trace, so a frozen-state standalone calculation can reproduce U.
    const auto write_live_velocity_trace = [&](int update_index)
    {
        if (!controls_.qsgw_write_iteration_matrices ||
            controls_.qsgw_headwing_velocity == "reference")
            return;
        for (int a = 0; a < 3; ++a)
        {
            SpinKMatrixMap velocities;
            for (int spin = 0; spin < dataset->mf.get_n_spins(); ++spin)
                for (int ik = 0; ik < dataset->mf.get_n_kpoints(); ++ik)
                {
                    const auto& v = dataset->velocity_matrix[spin][ik][a];
                    Matz matrix(v.nr, v.nc, MAJOR::ROW);
                    for (int i = 0; i < v.nr; ++i)
                        for (int j = 0; j < v.nc; ++j) matrix(i, j) = v(i, j);
                    velocities[spin][ik] = std::move(matrix);
                }
            write_matrix_component_trace(matrix_trace, update_index, IterationChannel::Grid,
                                         "head_velocity_" + std::to_string(a), velocities);
        }
    };
    const auto check_magnetic_state = [&](bool initialize, bool validate)
    {
        if (enabled(opts.use_symmetry_exx) || enabled(opts.use_symmetry_gw) ||
            enabled(opts.use_symmetry_rpa))
        {
            ScopedTimer live_symmetry_timer("qsgw_live_symmetry");
            collective_all_stage(dataset->comm_h, "QSGW live magnetic covariance",
                                 [&]
                                 {
                                     if (initialize) dataset->initialize_symmetry(true);
                                     if (validate)
                                         validate_live_symmetry_state(
                                             dataset->mf, dataset->basis_wfc, dataset->pbc,
                                             dataset->symmetry_context, expanded_reference_.has_value(),
                                             &dataset->comm_h);
                                 });
        }
    };
    const auto prepare_optical_state =
        [&](int iteration, bool write_numerical_trace, bool rebuild_full_optical = true)
    {
        if (update_head)
        {
            std::optional<LiveVelocityResult> live_velocity;
            if (controls_.qsgw_headwing_velocity == "current_hr")
            {
                const auto& comm = dataset->comm_h;
                {
                    ScopedTimer current_hr_velocity_timer("qsgw_current_hr_velocity");
                // The initial cut H is a residual reference. Screen with the
                // actual entering PBE eigenpairs on a fresh first update.
                const auto& entering = starting_iteration == 0 && iteration == 1
                                           ? reference_hamiltonian
                                           : current_hamiltonian;
                HamiltonianReconstructionResult hr;
                collective_all_stage(comm, "QSGW optical Hamiltonian", [&]
                {
                    if (!comm.is_root())
                        hr.hamiltonian.resize(reference.get_n_spins());
                    else if (exported_hr && exported_state == iteration - 1)
                        hr = std::move(*exported_hr);
                    else
                        hr = reconstruct_qsgw_hamiltonian(reference, entering, *ao_operators,
                                                         dataset->pbc.kfrac_list, dataset->pbc.period,
                                                         dataset->pbc.latvec, ao_centers_fractional,
                                                         &hr_cache);
                    exported_hr.reset();
                });
                for (auto& blocks : hr.hamiltonian)
                    broadcast_localized(blocks, comm, reference.get_n_bands());
                collective_all_stage(comm, "QSGW live head/wing velocity", [&]
                {
                    live_velocity.emplace(compute_live_headwing_velocity(
                        reference, dataset->mf, entering, *ao_operators, dataset->pbc.kfrac_list,
                        dataset->pbc.period, dataset->pbc.latvec, &hr, &comm, &vel_cache));
                });
                    share_live_velocity(*live_velocity, comm);
                }
                auto& velocity = *live_velocity;
                dataset->velocity_matrix = std::move(velocity.velocity);
                if (comm.is_root())
                    lib_printf("QSGW update %d current-HR velocity: metric %.8e live_metric %.8e "
                               "frame_Ha %.8e FT_Ha %.8e\n",
                               iteration, velocity.reference_metric_residual,
                               velocity.live_metric_residual, velocity.hamiltonian_frame_residual_ha,
                               velocity.fourier_roundtrip_residual_ha);
                const bool keep_hr_for_fine_optics =
                    rebuild_full_optical && (controls_.qsgw_optics_k_base_factor > 1 ||
                                             controls_.qsgw_optics_k_refine_depth > 0);
                if (!keep_hr_for_fine_optics &&
                    (!comm.is_root() || !controls_.qsgw_write_iteration_matrices))
                    velocity.hamiltonian.clear();
            }
            else
                collective_all_stage(dataset->comm_h, "QSGW reference velocity", [&]
                {
                    dataset->velocity_matrix = reference_velocity;
                    if (controls_.qsgw_headwing_velocity == "rotate_reference")
                        align_velocity_to_reference_wfc(reference, dataset->mf,
                                                        dataset->velocity_matrix);
                });
            dataset->p_headwing.reset();
            if (!rebuild_full_optical)
            {
                collective_root_stage(dataset->comm_h, "QSGW final cRPA velocity trace",
                                      [&] { write_live_velocity_trace(iteration); });
                return;
            }
            dataset->initialize_tfgrids(opts);
            // The ordinary 3D current-HR wing can use the GW k layout after
            // covariance and velocity checks on the complete entering state.
            auto optical_opts = opts;
            if (!update_wing || extension_ || enabled(opts.use_2d_dielectric) ||
                controls_.qsgw_headwing_velocity != "current_hr")
                optical_opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
            const bool refine_optics = controls_.qsgw_optics_k_base_factor > 1 ||
                                       controls_.qsgw_optics_k_refine_depth > 0;
            if (refine_optics)
            {
                RefinedOpticsSettings refine_settings;
                auto refined = [&]
                {
                    ScopedTimer fine_k_optics_timer("qsgw_fine_k_optics");
                    const auto& headwing_basis_aux = enabled(optical_opts.use_shrink_abfs)
                                                         ? dataset->basis_aux_shrink
                                                         : dataset->basis_aux;
                    if (update_wing &&
                        (!input_.hartree_cs_raw || input_.hartree_cs_raw->data_libri.empty()))
                        throw LIBRPA_RUNTIME_ERROR(
                            "QSGW fine-k optical wing refinement lost unwrapped LRI coefficients");
                    const Cs_LRI* headwing_cs =
                        update_wing ? &*input_.hartree_cs_raw : nullptr;
                    refine_settings.base_factor = controls_.qsgw_optics_k_base_factor;
                    refine_settings.refine_depth = controls_.qsgw_optics_k_refine_depth;
                    refine_settings.refine_tol = controls_.qsgw_optics_k_refine_tol;
                    refine_settings.cs_is_replicated = true;
                    return evaluate_refined_qsgw_headwing(
                        dataset->mf, live_velocity->hamiltonian, *ao_operators, dataset->pbc,
                        dataset->symmetry_context.available ? &dataset->symmetry_context : nullptr,
                        dataset->basis_wfc, headwing_basis_aux, headwing_cs,
                        dataset->tfg.get_freq_nodes(), dataset->comm_h, update_wing,
                        refine_settings);
                }();
                if (dataset->comm_h.is_root())
                {
                    double h0_trace = 0.0;
                    if (!refined.head.empty())
                        h0_trace = (refined.head[0](0, 0).real() + refined.head[0](1, 1).real() +
                                    refined.head[0](2, 2).real()) /
                                   3.0;
                    lib_printf(
                        "QSGW update %d fine-k optics: base=%dx depth=%d tol=%.2e points=%zu "
                        "levels=%d weight_sum=%.12f min_direct_gap=%.6f eV indirect_gap=%.6f eV "
                        "Tr(H[w0])/3=%.6f\n",
                        iteration, refine_settings.base_factor, refine_settings.refine_depth,
                        refine_settings.refine_tol, refined.total_points, refined.levels_executed,
                        refined.weight_sum, refined.min_direct_gap_ha * HA2EV,
                        refined.indirect_gap_ha * HA2EV, h0_trace);
                }
                dataset->install_precomputed_headwing(optical_opts, std::move(refined.head),
                                                      std::move(refined.wing_mu), update_wing);
                if (live_velocity &&
                    (!dataset->comm_h.is_root() || !controls_.qsgw_write_iteration_matrices))
                    live_velocity->hamiltonian.clear();
            }
            // Legacy option-4 head reused the first k-point occupation row.
            // Preserve it only for the unchanged zero-temperature reference-entries map.
            else if (controls_.qsgw_headwing_velocity == "reference" &&
                     !dataset->mf.get_fermi_dirac_reference().enabled)
            {
                ScopedLegacyHeadOccupations legacy_head_occupations(dataset->mf);
                dataset->initialize_headwing(optical_opts, false);
            }
            else
            {
                dataset->initialize_headwing(optical_opts, update_wing);
            }
            // The analytic object is replaced every update. Reapply the fixed producer
            // normalization while retaining its live eigenpairs, velocity and frequencies.
            collective_all_stage(dataset->comm_h, "QSGW head/wing Coulomb normalization",
                                 [&] { configure_coulomb_head(*dataset, opts, input_); });
            if (update_wing && (!dataset->p_headwing || !dataset->p_headwing->has_wing()))
                throw LIBRPA_RUNTIME_ERROR("QSGW analytic wing was not rebuilt for the live state");
            collective_root_stage(
                dataset->comm_h, "QSGW head/wing numerical trace",
                [&]
                {
                    if (!write_numerical_trace || !controls_.qsgw_write_iteration_matrices ||
                        controls_.qsgw_headwing_velocity == "reference")
                        return;
                    if (live_velocity)
                        for (int spin = 0; spin < dataset->mf.get_n_spins(); ++spin)
                            output_hamiltonian(OutputKind::HeadHamiltonian,
                                               live_velocity->hamiltonian.at(spin), iteration,
                                               spin);
                    write_live_velocity_trace(iteration);
                    const auto& frequencies = dataset->p_headwing->get_frequency_nodes();
                    for (const auto& [name, tensors] :
                         std::vector<std::pair<std::string, const std::vector<Matz>*>>{
                             {"head_tensor", &dataset->p_headwing->get_head_tensors()},
                             {"wing_auxiliary", &dataset->p_headwing->get_wing_auxiliary()}})
                    {
                        SpinKFrequencyMatrixMap matrices;
                        for (std::size_t i = 0; i < tensors->size(); ++i)
                            matrices[0][0][frequencies.at(i)] = tensors->at(i);
                        write_frequency_matrix_component_trace(
                            matrix_trace, iteration, IterationChannel::Grid, name, matrices);
                    }
                });
        }
    };
    HartreeKernel hartree_kernel;
    if (inner && opts.parallel_routing == LIBRPA_ROUTING_LIBGDLA)
    {
        const auto& aux =
            enabled(opts.use_shrink_abfs) ? dataset->basis_aux_shrink : dataset->basis_aux;
        hartree_kernel = prepare_qsgw_hartree(
            dataset->basis_wfc, aux, *input_.hartree_cs_raw, *input_.hartree_coulomb_q0,
            dataset->pbc, dataset->comm_h, opts.use_gpu == LIBRPA_SWITCH_ON);
    }
    const bool keep_hartree_cs_for_fine_optics =
        (controls_.qsgw_optics_k_base_factor > 1 || controls_.qsgw_optics_k_refine_depth > 0) &&
        gw_optics(opts).wing;
    if (controls_.qsgw_update_hartree)
    {
        // Once the packed Hartree plan is prepared (or on non-root ranks that never
        // serialize checkpoints or run the root-only LibRI fallback), release raw Cs
        // unless fine-k optical wing refinement still needs it during outer iterations.
        if (!keep_hartree_cs_for_fine_optics &&
            (!dataset->comm_h.is_root() ||
             (hartree_kernel && controls_.qsgw_checkpoint_file == "none")))
        {
            input_.hartree_cs_raw.reset();
            release_free_mem();
        }
        auto mesh = evaluate_hartree(hartree_kernel, dataset->build_hartree_density());
        collective_root_stage(dataset->comm_h, "QSGW entering Hartree projection",
                              [&] { install_hartree(std::move(mesh)); });
    }
    FixedBasisPulayMixer pulay_mixer(mixing_beta);
    for (int iteration = starting_iteration + 1; iteration <= controls_.qsgw_max_iter; ++iteration)
    {
        completed_iterations = iteration;
        const EigenvalueSnapshot previous = eigenvalue_snapshot(dataset->mf);
        if (controls_.qsgw_write_iteration_matrices || iteration == starting_iteration + 1)
            report_hartree(iteration - 1, "entering");
        // Geometry, k-mesh, and basis shells are invariant across outer QSGW iterations.
        dataset->invalidate_compute_objects(true);
        bool spinor_pt = false;
        double smooth_degeneracy_ha = 0.0;
        {
            ScopedTimer prepare_optical_timer("qsgw_prepare_optical");
            // Invalidation clears the context. The previous update already checked
            // the entering electronic state, except on initial entry or restart.
            check_magnetic_state(true, iteration == starting_iteration + 1);
            spinor_pt = has_spinor_pt(dataset->mf, dataset->symmetry_context);
            cut_options.spinor_pt = spinor_pt;
            smooth_degeneracy_ha =
                resolve_smooth_degeneracy_width_ha(smooth_degeneracy_width_ha_);
            if (dataset->comm_h.is_root())
                lib_printf("QSGW %s block Mode B (smooth_degeneracy=%.4f eV), PT doublet check=%s\n",
                           live_eigenbasis_staticization_ ? "live-eigenbasis" : "fixed-reference",
                           smooth_degeneracy_ha * librpa_int::HA2EV,
                           spinor_pt ? "on" : "off");
            prepare_optical_state(iteration, true);
        }
        const int entering_state = iteration - 1;
        ResponseObserver response;
        if (extension_ && extension_->wants_response(entering_state))
            response = [&](const Chi0QMap& p0)
            { extension_->evaluate_response(*dataset, opts, p0, entering_state, iteration); };
        dataset->build_sigma(opts, response);
        if (!dataset->p_exx || !dataset->p_g0w0)
            throw LIBRPA_RUNTIME_ERROR("QSGW failed to build live EXX/Sigma real-space objects");
        if (update_head && !dataset->p_headwing)
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW head-only object was not rebuilt on the live frequency grid");

        {
            ScopedReferenceEigenvectors fixed_basis_projection(dataset->mf, reference);
            dataset->p_exx->build_KS_kgrid_blacs(
                dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON);
            dataset->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(
                dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON, SigmaRetention::Full);
        }
        const std::vector<double> frequencies = dataset->p_g0w0->get_sigc_frequency_nodes();
        // Apply the same thermal-grid checks even when QP diagnostics are off.
        if (opts.tfgrids_type == LIBRPA_TFGRID_FD_MATSUBARA)
            gw_qp::make_gw_anacon_grid(opts, dataset->mf, dataset->tfg, frequencies);
        const SigmaMatrixMap sigma =
            collect_sigma_root(*dataset->p_g0w0, reference, frequencies, dataset->comm_h);

        SpinKMatrixMap exchange;
        collective_root_stage(dataset->comm_h, "QSGW EXX collection",
                              [&] { exchange = copy_exx_root(*dataset->p_exx, reference); });

        SigmaMatrixMap sigma_band;
        SpinKMatrixMap exchange_band;
        if (compute_band)
        {
            dataset->p_exx->reset_kspace();
            dataset->p_g0w0->reset_kspace();
            const auto bvk_remap = build_qsgw_band_bvk_remap(dataset->atoms, dataset->pbc,
                                                                    opts.option_bvk_remap);
            {
                dataset->p_exx->build_KS_band_blacs(
                    band_reference->get_eigenvectors(), dataset->kfrac_band_list, bvk_remap,
                    dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON);
                dataset->p_g0w0->build_sigc_matrix_KS_band_blacs(
                    band_reference->get_eigenvectors(), dataset->kfrac_band_list, bvk_remap,
                    dataset->blacs_h, opts.use_gpu == LIBRPA_SWITCH_ON, nullptr, SigmaRetention::Full);
            }
            sigma_band =
                collect_sigma_root(*dataset->p_g0w0, *band_reference, frequencies, dataset->comm_h);
            collective_root_stage(
                dataset->comm_h, "QSGW band EXX collection",
                [&] { exchange_band = copy_exx_root(*dataset->p_exx, *band_reference); });
        }

        if (controls_.qsgw_output_qp)
            collective_root_stage(
                dataset->comm_h, "QSGW entering-state QP equation",
                [&]
                {
                    write_qsgw_qp_state(
                        qp_output, entering_state, iteration, "grid", dataset->mf,
                        dataset->pbc.kfrac_list, qp_rotation,
                        entering_state == 0 ? reference_hamiltonian : current_hamiltonian,
                        reference_hamiltonian, dft_vxc,
                        controls_.qsgw_update_hartree ? &delta_hartree : nullptr, exchange, sigma,
                        frequencies, dataset->tfg, dataset->pbc.weight_k, opts, controls_, emit);
                    if (compute_band)
                        write_qsgw_qp_state(
                            qp_output, entering_state, iteration, "band", dataset->mf_band,
                            dataset->kfrac_band_list, qp_band_rotation,
                            entering_state == 0 ? band_reference_hamiltonian
                                                : current_band_hamiltonian,
                            band_reference_hamiltonian, dft_vxc_band,
                            controls_.qsgw_update_hartree ? &delta_hartree_band : nullptr,
                            exchange_band, sigma_band, frequencies, dataset->tfg, {}, opts,
                            controls_, emit);
                    output_text(OutputKind::Quasiparticles, qp_output.str(), 0, 0, true);
                    qp_output.str("");
                });

        SpinKMatrixMap mixed_hamiltonian;
        SpinKMatrixMap mixed_band_hamiltonian;
        SpinKMatrixMap band_exchange_output;
        std::vector<int> dump_kpair;
        SpinKMatrixMap dump_vc;
        std::map<int, std::map<int, std::vector<double>>> dump_entering_eigs;
        double dump_entering_efermi = 0.0;
        SpinKMatrixMap correlation;
        SpinKMatrixMap correlation_band;
        SpinKMatrixMap raw;
        SpinKMatrixMap raw_band;
        double residual_l2 = 0.0;
        double residual_max = 0.0;
        std::string matrix_rows;
        {
            ScopedTimer static_update_timer("qsgw_static_update");
        collective_root_stage(
            dataset->comm_h, "QSGW raw Hamiltonian assembly",
            [&]
            {
                if (opts.anacon_method == LIBRPA_ANACON_PADE && opts.n_params_anacon > 0 &&
                    static_cast<std::size_t>(opts.n_params_anacon) < frequencies.size())
                {
                    lib_printf(
                        "QSGW note: n_params_anacon=%d subsamples nfreq=%zu source frequencies "
                        "for Pade continuation; set n_params_anacon=-1 to retain all frequency nodes\n",
                        opts.n_params_anacon, frequencies.size());
                }
                const auto offdiag_weights =
                    resolve_offdiag_zero_weights(dataset->tfg, frequencies, offdiag_zero_mode_);
                dump_kpair = parse_dump_kpair_indices(dataset->mf.get_n_kpoints());
                // The optional trace records the full pre-cut potential.
                const auto* window = select_correlation_cut_window(
                    apply_cut, controls_.qsgw_write_iteration_matrices, cut_options);
                correlation =
                    build_correlation_map(
                        dataset->mf, sigma, frequencies, opts, window, spinor_pt,
                        &reference_hamiltonian, offdiag_weights,
                        live_eigenbasis_staticization_ ? &qp_rotation : nullptr,
                        smooth_degeneracy_ha);
                if (!dump_kpair.empty())
                {
                    dump_entering_efermi = dataset->mf.get_efermi();
                    const int nb = dataset->mf.get_n_bands();
                    for (int spin = 0; spin < dataset->mf.get_n_spins(); ++spin)
                        for (const int ik : dump_kpair)
                        {
                            dump_vc[spin][ik] = correlation.at(spin).at(ik).copy();
                            auto& evec = dump_entering_eigs[spin][ik];
                            evec.resize(nb);
                            for (int b = 0; b < nb; ++b)
                                evec[b] = dataset->mf.get_eigenvals()[spin](ik, b);
                        }
                }
                if (compute_band)
                {
                    correlation_band =
                        build_correlation_map(
                            dataset->mf_band, sigma_band, frequencies, opts, window, spinor_pt,
                            &band_reference_hamiltonian, offdiag_weights,
                            live_eigenbasis_staticization_ ? &qp_band_rotation : nullptr,
                            smooth_degeneracy_ha);
                }
                HermiticityResidual skew;
                const auto report_skew = [&](const char* channel)
                {
                    lib_printf("QSGW %s before upper-triangle completion and cut "
                               "max|H-H^dagger|=%.9e Ha spin=%d k=%d row=%d col=%d\n",
                               channel, skew.maximum_ha, skew.spin, skew.kpoint, skew.row,
                               skew.column);
                };
                const SpinKMatrixMap raw_uncut = assemble_effective_hamiltonian(
                    reference_hamiltonian, dft_vxc, exchange, correlation,
                    controls_.qsgw_update_hartree ? &delta_hartree : nullptr, &skew);
                report_skew("grid");
                raw = apply_cut ? apply_hamiltonian_cut(raw_uncut, reference_hamiltonian,
                                                        dataset->mf, cut_options)
                                : raw_uncut;
                if (compute_band)
                {
                    band_exchange_output = exchange_band;
                    const SpinKMatrixMap raw_band_uncut = assemble_effective_hamiltonian(
                        band_reference_hamiltonian, dft_vxc_band, exchange_band, correlation_band,
                        controls_.qsgw_update_hartree ? &delta_hartree_band : nullptr, &skew);
                    report_skew("band");
                    raw_band = apply_hamiltonian_cut(raw_band_uncut, band_reference_hamiltonian,
                                                     dataset->mf_band, cut_options);
                }
            });
        if (symmetrize_hamiltonian_)
        {
            ScopedTimer hamiltonian_symmetry_timer("qsgw_hamiltonian_symmetry");
            broadcast_spin_k_matrix_map(raw, 0, dataset->comm_h);
            HamiltonianSymmetryAuditResult sym_audit;
            collective_all_stage(
                dataset->comm_h, "QSGW Hamiltonian symmetry audit and projection",
                [&]
                {
                    sym_audit = audit_and_symmetrize_hamiltonian(
                        raw, reference, dataset->basis_wfc, dataset->pbc,
                        dataset->symmetry_context, 2.0e-6, &dataset->comm_h);
                });
            if (dataset->comm_h.is_root())
                lib_printf(
                    "QSGW iteration %d Hamiltonian symmetry projection: raw_max=%.3e -> "
                    "projected_max=%.3e (ref_unitarity=%.3e, ops=%zu, worst spin=%d k=%d src=%d "
                    "op=%d elem=%d,%d)\n",
                    iteration, sym_audit.raw_max_residual, sym_audit.projected_max_residual,
                    sym_audit.reference_unitarity_max, sym_audit.n_operations,
                    sym_audit.worst_spin, sym_audit.worst_kpoint, sym_audit.worst_source,
                    sym_audit.worst_operation, sym_audit.worst_row + 1, sym_audit.worst_col + 1);
        }
        collective_root_stage(
            dataset->comm_h, "QSGW Hamiltonian update",
            [&]
            {
                const auto residual = measure_spin_k_hamiltonian_residual(raw, current_hamiltonian);
                residual_l2 = residual.l2;
                residual_max = residual.maximum;
                if (effective_mixer == "pulay")
                {
                    std::vector<int> cut_window;
                    if (apply_cut)
                    {
                        for (int spin = 0; spin < dataset->mf.get_n_spins(); ++spin)
                            for (int kpoint = 0; kpoint < dataset->mf.get_n_kpoints(); ++kpoint)
                                cut_window.push_back(active_band_count(
                                    dataset->mf, spin, kpoint, cut_options,
                                    &reference_hamiltonian.at(spin).at(kpoint)));
                        if (compute_band)
                            for (int spin = 0; spin < dataset->mf_band.get_n_spins(); ++spin)
                                for (int kpoint = 0; kpoint < dataset->mf_band.get_n_kpoints();
                                     ++kpoint)
                                    cut_window.push_back(active_band_count(
                                        dataset->mf_band, spin, kpoint, cut_options,
                                        &band_reference_hamiltonian.at(spin).at(kpoint)));
                    }
                    if (controls_.qsgw_update_hartree && inner)
                    {
                        const auto subtract_map = [](const SpinKMatrixMap& a, const SpinKMatrixMap& b)
                        {
                            SpinKMatrixMap out;
                            for (const auto& [s, by_k] : a)
                                for (const auto& [k, m] : by_k)
                                {
                                    const auto& bm = b.at(s).at(k);
                                    Matz diff(m.nr(), m.nc(), m.major());
                                    for (int r = 0; r < m.nr(); ++r)
                                        for (int c = 0; c < m.nc(); ++c)
                                            diff(r, c) = m(r, c) - bm(r, c);
                                    out[s][k] = std::move(diff);
                                }
                            return out;
                        };
                        const auto add_map = [](SpinKMatrixMap& a, const SpinKMatrixMap& b)
                        {
                            for (auto& [s, by_k] : a)
                                for (auto& [k, m] : by_k)
                                {
                                    const auto& bm = b.at(s).at(k);
                                    for (int r = 0; r < m.nr(); ++r)
                                        for (int c = 0; c < m.nc(); ++c) m(r, c) += bm(r, c);
                                }
                        };
                        const auto in_xc = subtract_map(current_hamiltonian, delta_hartree);
                        const auto raw_xc = subtract_map(raw, delta_hartree);
                        SpinKMatrixMap in_band_xc, raw_band_xc;
                        if (compute_band)
                        {
                            in_band_xc = subtract_map(current_band_hamiltonian, delta_hartree_band);
                            raw_band_xc = subtract_map(raw_band, delta_hartree_band);
                        }
                        mixed_hamiltonian = pulay_mixer.advance(
                            in_xc, raw_xc,
                            compute_band ? &in_band_xc : nullptr,
                            compute_band ? &raw_band_xc : nullptr,
                            compute_band ? &mixed_band_hamiltonian : nullptr,
                            std::move(cut_window));
                        add_map(mixed_hamiltonian, delta_hartree);
                        if (compute_band) add_map(mixed_band_hamiltonian, delta_hartree_band);
                    }
                    else
                    {
                        mixed_hamiltonian = pulay_mixer.advance(
                            current_hamiltonian, raw,
                            compute_band ? &current_band_hamiltonian : nullptr,
                            compute_band ? &raw_band : nullptr,
                            compute_band ? &mixed_band_hamiltonian : nullptr,
                            std::move(cut_window));
                    }
                    std::ostringstream wbuf;
                    wbuf << std::fixed << std::setprecision(6);
                    const auto& pw = pulay_mixer.last_weights();
                    for (std::size_t wi = 0; wi < pw.size(); ++wi)
                    {
                        if (wi > 0) wbuf << ",";
                        wbuf << pw[wi];
                    }
                    lib_printf("QSGW Pulay/DIIS: outer=%d history=%zu beta=%.6f weights=[%s]\n",
                               iteration, pulay_mixer.history_size(), mixing_beta,
                               wbuf.str().c_str());
                }
                else
                {
                    mixed_hamiltonian =
                        mix_spin_k_hamiltonian(current_hamiltonian, raw, mixing_beta);
                    if (compute_band)
                        mixed_band_hamiltonian =
                            mix_spin_k_hamiltonian(current_band_hamiltonian, raw_band, mixing_beta);
                }
                if (apply_cut)
                {
                    mixed_hamiltonian = apply_hamiltonian_cut(
                        mixed_hamiltonian, reference_hamiltonian, dataset->mf, cut_options);
                    if (compute_band)
                        mixed_band_hamiltonian = apply_hamiltonian_cut(
                            mixed_band_hamiltonian, band_reference_hamiltonian, dataset->mf_band,
                            cut_options);
                }
                if (controls_.qsgw_write_iteration_matrices)
                {
                    std::ostringstream rows;
                    write_frequency_matrix_component_trace(rows, iteration, IterationChannel::Grid,
                                                           "sigma_c_iw", sigma);
                    write_matrix_component_trace(rows, iteration, IterationChannel::Grid, "exx",
                                                 exchange);
                    write_matrix_component_trace(rows, iteration, IterationChannel::Grid, "vc",
                                                 correlation);
                    write_matrix_component_trace(rows, iteration, IterationChannel::Grid, "raw_h",
                                                 raw);
                    if (compute_band)
                    {
                        write_matrix_component_trace(rows, iteration, IterationChannel::Band, "exx",
                                                     exchange_band);
                        write_matrix_component_trace(rows, iteration, IterationChannel::Band, "vc",
                                                     correlation_band);
                        write_matrix_component_trace(rows, iteration, IterationChannel::Band,
                                                     "raw_h", raw_band);
                    }
                    matrix_rows = rows.str();
                }
            });
        }
        // Freeze the mixed XC and the entering active window for this solve.
        // Only the SCF mesh contributes to occupations and charge.
        // Preserve the entering live mean fields until this update is accepted so
        // an unsuccessful inner solve never leaks a rejected trial into the handler.
        const MeanField entering_mf = dataset->mf;
        const std::optional<MeanField> entering_mf_band =
            compute_band ? std::optional<MeanField>(dataset->mf_band) : std::nullopt;
        bool update_committed = false;
        struct UpdateRollback
        {
            TaskContext& ctx;
            const MeanField& saved_mf;
            const std::optional<MeanField>& saved_mf_band;
            bool& committed;
            ~UpdateRollback()
            {
                if (!committed)
                {
                    ctx.mf = saved_mf;
                    if (saved_mf_band) ctx.mf_band = *saved_mf_band;
                    if (ctx.invalidate_compute_objects) ctx.invalidate_compute_objects(true);
                }
            }
        } rollback{*dataset, entering_mf, entering_mf_band, update_committed};

        const auto fixed = mixed_hamiltonian;
        std::optional<MeanField> frozen;
        if (inner && apply_cut)
            collective_root_stage(dataset->comm_h, "QSGW frozen cut",
                                  [&] { frozen.emplace(dataset->mf); });
        HartreeMixer mixer;
        HartreeGrid trial = delta_hartree_ao;
        auto trial_ks = delta_hartree;
        OccupationResult occupations;
        FixedBasisDiagonalizationResult diagonalization;
        HartreeTrial distributed_trial(reference, dataset->comm_h);
        for (int step = 1;; ++step)
        {
            const double start = MPI_Wtime();
            broadcast_spin_k_matrix_map(mixed_hamiltonian, 0, dataset->comm_h);
            std::vector<Matz> density;
            if (owner_density)
                density = distributed_trial.evaluate(dataset->mf, mixed_hamiltonian,
                                                     dataset->pbc.weight_k, electron_count,
                                                     occupations);
            else
                collective_all_stage(
                    dataset->comm_h, "QSGW grid diagonalization",
                    [&]
                    {
                        diagonalization =
                            diagonalize_in_reference_basis(dataset->mf, reference, mixed_hamiltonian,
                                                           &dataset->comm_h);
                        occupations = update_qsgw_occupations(dataset->mf, reference,
                                                              dataset->pbc.weight_k, electron_count);
                    });
            if (!controls_.qsgw_update_hartree) break;
            const double build_start = MPI_Wtime();
            if (!owner_density) density = dataset->build_hartree_density();
            auto mesh = evaluate_hartree(hartree_kernel, std::move(density));
            const double build_end = MPI_Wtime();
            int accepted = 0;
            double error_ev = 0;
            collective_root_stage(
                dataset->comm_h, "QSGW Hartree feedback",
                [&]
                {
                    if (!inner)
                    {
                        install_hartree(std::move(mesh));
                        return;
                    }
                    error_ev = hartree_error(trial, mesh) * HA2EV;
                    if (error_ev < controls_.qsgw_hartree_tol_ev)
                    {
                        // Test the uncut fixed-basis residual, including the path.
                        // Only a trial close on the mesh needs a path transform.
                        const auto candidate = project_hartree(mesh, reference, false);
                        error_ev = std::max(
                            error_ev,
                            HA2EV *
                                measure_spin_k_hamiltonian_residual(candidate, trial_ks).maximum);
                        HartreeGrid path;
                        SpinKMatrixMap candidate_band, trial_band;
                        if (compute_band)
                        {
                            path = band_field(mesh);
                            const auto path_trial = band_field(trial);
                            candidate_band = project_hartree(path, *band_reference, false);
                            trial_band = project_hartree(path_trial, *band_reference, false);
                            error_ev = std::max({error_ev, HA2EV * hartree_error(path_trial, path),
                                                 HA2EV * measure_spin_k_hamiltonian_residual(
                                                             candidate_band, trial_band)
                                                             .maximum});
                        }
                        if (error_ev < controls_.qsgw_hartree_tol_ev)
                        {
                            if (compute_band)
                                mixed_band_hamiltonian = replace_hartree(
                                    mixed_band_hamiltonian, delta_hartree_band, trial_band,
                                    band_reference_hamiltonian, dataset->mf_band, cut_options);
                            delta_hartree_ao = std::move(mesh);
                            delta_hartree_path = std::move(path);
                            delta_hartree = candidate;
                            delta_hartree_band = std::move(candidate_band);
                            accepted = 1;
                        }
                    }
                    if (!accepted && step < controls_.qsgw_hartree_max_iter)
                        trial = mixer.advance(trial, mesh);
                });
            if (!inner) break;
            dataset->comm_h.bcast(&accepted, 1, 0);
            const bool advance = !accepted && step < controls_.qsgw_hartree_max_iter;
            if (advance && owner_density)
                trial_ks = project_hartree_root(trial, reference, dataset->comm_h, false);
            collective_root_stage(
                dataset->comm_h, "QSGW Hartree trial replacement",
                [&]
                {
                    if (advance)
                    {
                        if (!owner_density) trial_ks = project_hartree(trial, reference, false);
                        mixed_hamiltonian =
                            replace_hartree(fixed, delta_hartree, trial_ks, reference_hamiltonian,
                                            frozen ? *frozen : reference, cut_options);
                    }
                    lib_printf(
                        "QSGW Hartree outer=%d inner=%d residual_eV=%.12e gap_eV=%.12e "
                        "grid_s=%.6f field_s=%.6f mix_check_s=%.6f accepted=%d\n",
                        iteration, step, error_ev, occupations.gap * HA2EV, build_start - start,
                        build_end - build_start, MPI_Wtime() - build_end, accepted);
                    if (!accepted && step >= controls_.qsgw_hartree_max_iter)
                        throw std::runtime_error("QSGW Hartree inner loop did not converge");
                });
            if (accepted) break;
        }
        if (owner_density)
        {
            const double start = MPI_Wtime();
            diagonalization = distributed_trial.publish(dataset->mf);
            if (dataset->comm_h.is_root())
                lib_printf("QSGW Hartree accepted eigenpair sync_s=%.6f\n", MPI_Wtime() - start);
        }
        if (compute_band) broadcast_spin_k_matrix_map(mixed_band_hamiltonian, 0, dataset->comm_h);
        std::optional<FixedBasisDiagonalizationResult> band_diagonalization;
        if (compute_band)
        {
            band_diagonalization = diagonalize_in_reference_basis(dataset->mf_band, *band_reference,
                                                                  mixed_band_hamiltonian,
                                                                  &dataset->comm_h);
            update_qsgw_band_occupations(dataset->mf_band, dataset->mf);
        }
        current_hamiltonian = mixed_hamiltonian;
        if (compute_band) current_band_hamiltonian = mixed_band_hamiltonian;
        update_committed = true;
        // Projections stored on p_exx/p_g0w0 were built for the entering state in the
        // initial reference basis; drop them so subsequent public getters rebuild lazily
        // against the advanced live mean fields.
        dataset->invalidate_compute_objects(true);
        // Optional pre-check diagnostic dump for targeted k-points (root only, before check throws).
        collective_root_stage(
            dataset->comm_h, "QSGW k-pair diagnostic dump",
            [&]
            {
                if (dump_kpair.empty()) return;
                const std::string dump_path = resolve_input_path(
                    opts.output_dir,
                    "qsgw_diag_kpair_iter_" + std::to_string(iteration) + ".bin");
                std::ofstream out(dump_path, std::ios::binary | std::ios::trunc);
                if (!out)
                    throw std::runtime_error("Failed to open QSGW k-pair dump file: " + dump_path);
                const char magic[16] = "LIBRPA_KPAIR_V1";
                out.write(magic, 16);
                const int32_t hdr[5] = {
                    static_cast<int32_t>(iteration),
                    static_cast<int32_t>(dataset->mf.get_n_spins()),
                    static_cast<int32_t>(dataset->mf.get_n_bands()),
                    static_cast<int32_t>(frequencies.size()),
                    static_cast<int32_t>(dump_kpair.size())
                };
                out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                out.write(reinterpret_cast<const char*>(frequencies.data()),
                          static_cast<std::streamsize>(frequencies.size() * sizeof(double)));
                for (const int ik : dump_kpair)
                {
                    const int32_t k32 = static_cast<int32_t>(ik);
                    out.write(reinterpret_cast<const char*>(&k32), sizeof(k32));
                }
                for (const int ik : dump_kpair)
                {
                    const auto& kf = dataset->pbc.kfrac_list.at(ik);
                    const double xyz[3] = {kf.x, kf.y, kf.z};
                    out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
                }
                const double efermis[2] = {dump_entering_efermi, occupations.chemical_potential};
                out.write(reinterpret_cast<const char*>(efermis), sizeof(efermis));
                const int nb = dataset->mf.get_n_bands();
                Matz zero_mat(nb, nb, MAJOR::ROW);
                zero_mat.zero_out();
                std::vector<double> updated_eigs(nb);
                for (int spin = 0; spin < dataset->mf.get_n_spins(); ++spin)
                {
                    for (const int ik : dump_kpair)
                    {
                        const auto& e_in = dump_entering_eigs.at(spin).at(ik);
                        out.write(reinterpret_cast<const char*>(e_in.data()),
                                  static_cast<std::streamsize>(nb * sizeof(double)));
                        for (int b = 0; b < nb; ++b)
                            updated_eigs[b] = dataset->mf.get_eigenvals()[spin](ik, b);
                        out.write(reinterpret_cast<const char*>(updated_eigs.data()),
                                  static_cast<std::streamsize>(nb * sizeof(double)));
                        write_row_major_matz(out, reference_hamiltonian.at(spin).at(ik));
                        write_row_major_matz(out, dft_vxc.at(spin).at(ik));
                        write_row_major_matz(out, exchange.at(spin).at(ik));
                        write_row_major_matz(out, dump_vc.at(spin).at(ik));
                        write_row_major_matz(
                            out, controls_.qsgw_update_hartree
                                     ? delta_hartree.at(spin).at(ik)
                                     : zero_mat);
                        write_row_major_matz(out, current_hamiltonian.at(spin).at(ik));
                        for (const double freq : frequencies)
                            write_row_major_matz(out, sigma.at(spin).at(ik).at(freq));
                    }
                }
                out.flush();
                if (!out)
                    throw std::runtime_error("Write error on QSGW k-pair dump file: " + dump_path);
                lib_printf("QSGW wrote pre-check k-pair diagnostic dump: %s (%zu k-points)\n",
                           dump_path.c_str(), dump_kpair.size());
            });
        // Cover the final update too, before export, checkpoint and convergence.
        check_magnetic_state(false, true);
        // Publish only the Hamiltonian actually diagonalized at the accepted trial.
        export_hamiltonian(iteration, current_hamiltonian);
        if (need_entering_rotation && dataset->comm_h.is_root())
        {
            qp_rotation = diagonalization.unitary;
            if (compute_band) qp_band_rotation = band_diagonalization->unitary;
        }
        report_hartree(iteration, "updated");
        // Tracking is cheap and independent of the requested U-output interval.
        // The saved parent belongs to this updated state, also on restart.
        if (extension_) extension_->state_updated(*dataset, iteration);
        const double maximum_change_ev = max_eigenvalue_change(dataset->mf, previous) * HA2EV;

        int converged_flag = 0;
        collective_root_stage(
            dataset->comm_h, "QSGW reporting",
            [&]
            {
                converged_flag =
                    qsgw_iteration_converged(iteration, controls_.qsgw_min_iter, maximum_change_ev,
                                             controls_.qsgw_convergence_tolerance_ev)
                        ? 1
                        : 0;
                IterationSummary summary;
                summary.iteration = iteration;
                summary.maximum_eigenvalue_change_ev = maximum_change_ev;
                summary.residual_l2_ha = residual_l2;
                summary.residual_max_ha = residual_max;
                summary.fermi_energy_ev = occupations.chemical_potential * HA2EV;
                summary.gap_ev = occupations.gap * HA2EV;
                summary.electron_count = occupations.electron_count;
                summary.converged = converged_flag != 0;
                summary.beta = mixing_beta;
                if (controls_.qsgw_checkpoint_file != "none")
                {
                    const auto checkpoint_file =
                        resolve_input_path(opts.output_dir, controls_.qsgw_checkpoint_file);
                    write_qsgw_checkpoint(checkpoint_file, checkpoint_context, summary, dataset->mf,
                                          compute_band ? &dataset->mf_band : nullptr,
                                          current_hamiltonian, current_band_hamiltonian);
                    if (extension_)
                        extension_->write_checkpoint(*dataset, checkpoint_file, iteration);
                }
                write_iteration_summary(trace, summary);
                write_eigenvalue_trace(eigenvalue_trace, iteration, IterationChannel::Grid,
                                       dataset->mf, dataset->pbc.kfrac_list);
                if (compute_band)
                {
                    write_eigenvalue_trace(eigenvalue_trace, iteration, IterationChannel::Band,
                                           dataset->mf_band, dataset->kfrac_band_list);
                    for (int spin = 0; spin < dataset->mf_band.get_n_spins(); ++spin)
                    {
                        std::ostringstream ks_output, exx_output, qsgw_output;
                        write_qsgw_band_spin_tables(
                            ks_output, exx_output, qsgw_output, dataset->mf_band, *band_reference,
                            dataset->kfrac_band_list, band_reference_hamiltonian, dft_vxc_band,
                            band_exchange_output, spin, occupations.chemical_potential);
                        output_text(OutputKind::KsBand, ks_output.str(), iteration, spin);
                        output_text(OutputKind::ExxBand, exx_output.str(), iteration, spin);
                        output_text(OutputKind::QsgwBand, qsgw_output.str(), iteration, spin);
                    }
                }
                if (controls_.qsgw_write_iteration_matrices)
                {
                    matrix_trace << matrix_rows;
                    write_matrix_component_trace(matrix_trace, iteration, IterationChannel::Grid,
                                                 "mixed_h", current_hamiltonian);
                    if (compute_band)
                        write_matrix_component_trace(matrix_trace, iteration, IterationChannel::Band,
                                                     "mixed_h", current_band_hamiltonian);
                    write_matrix_component_trace(matrix_trace, iteration, IterationChannel::Grid,
                                                 "rotation_u", diagonalization.unitary);
                    write_wavefunction_trace(matrix_trace, iteration, IterationChannel::Grid,
                                             dataset->mf);
                    write_occupation_trace(matrix_trace, iteration, IterationChannel::Grid,
                                           dataset->mf);
                    if (compute_band)
                    {
                        write_matrix_component_trace(matrix_trace, iteration,
                                                     IterationChannel::Band, "rotation_u",
                                                     band_diagonalization->unitary);
                        write_wavefunction_trace(matrix_trace, iteration, IterationChannel::Band,
                                                 dataset->mf_band);
                        write_occupation_trace(matrix_trace, iteration, IterationChannel::Band,
                                               dataset->mf_band);
                    }
                }
                flush_traces(true);
                lib_printf("QSGW iteration %d: max_delta=% .8e eV gap=% .8f eV mixer=%s%s\n",
                           iteration, maximum_change_ev, occupations.gap * HA2EV,
                           effective_mixer.c_str(), converged_flag ? ", converged" : "");
            });
        dataset->comm_h.bcast(&converged_flag, 1, 0);
        converged = converged_flag != 0;
        if (converged) break;
    }

    if (extension_)
    {
        prepare_optical_state(completed_iterations + 1, false, false);
        extension_->evaluate_final(*dataset, opts, completed_iterations);
        collective_root_stage(dataset->comm_h, "QSGW final numerical trace",
                              [&] { flush_traces(true); });
    }
    else if (update_head && completed_iterations > starting_iteration)
    {
        collective_all_stage(
            dataset->comm_h, "QSGW final head/wing velocity",
            [&]
            {
                if (controls_.qsgw_headwing_velocity == "current_hr")
                {
                    auto velocity = compute_live_headwing_velocity(
                        reference, dataset->mf, current_hamiltonian, *ao_operators,
                        dataset->pbc.kfrac_list, dataset->pbc.period, dataset->pbc.latvec);
                    dataset->velocity_matrix = std::move(velocity.velocity);
                }
                else
                {
                    dataset->velocity_matrix = reference_velocity;
                    if (controls_.qsgw_headwing_velocity == "rotate_reference")
                        align_velocity_to_reference_wfc(reference, dataset->mf,
                                                        dataset->velocity_matrix);
                }
            });
    }

    if (dataset->comm_h.is_root())
    {
        if (!converged)
            lib_printf(LIBRPA_VERBOSE_WARN, "QSGW reached qsgw_max_iter=%d without convergence\n",
                       controls_.qsgw_max_iter);
        lib_printf("QSGW completed iterations: %d\n", completed_iterations);
    }
}
}  // namespace librpa_int::qsgw
