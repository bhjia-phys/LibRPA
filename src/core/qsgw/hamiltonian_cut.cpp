#include "hamiltonian_cut.h"
#include "degeneracy.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace librpa_int
{
namespace qsgw
{
namespace
{

void validate_options(const HamiltonianCutOptions& options)
{
    if (options.unoccupied_keep < 0)
        throw std::invalid_argument(
            "QSGW Hamiltonian cut requires non-negative unoccupied_keep");
    if (!std::isfinite(options.shift_ha))
        throw std::invalid_argument(
            "QSGW Hamiltonian cut shift must be finite");
    switch (options.mode)
    {
        case HamiltonianCutMode::Uncut:
        case HamiltonianCutMode::ShiftedReferenceDiagonal:
            return;
    }
    throw std::invalid_argument("Unsupported QSGW Hamiltonian cut mode");
}

void validate_matrix(const Matz& matrix, const int dimension,
                     const std::string& label)
{
    if (matrix.nr() != dimension || matrix.nc() != dimension)
        throw std::invalid_argument(
            "QSGW Hamiltonian cut " + label + " dimension differs");
    for (int row = 0; row < dimension; ++row)
    {
        for (int column = 0; column < dimension; ++column)
        {
            const cplxdb value = matrix(row, column);
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                throw std::invalid_argument(
                    "QSGW Hamiltonian cut " + label +
                    " contains non-finite data");
        }
    }
}

bool same_reference_multiplet(const double left, const double right, const bool thermal)
{
    if (same_level(left, right)) return true;
    if (!thermal) return false;
    // Match symmetry_degeneracy_tol_ha (1e-8 Ha ~ 0.27 ueV) so real DFT solver
    // noise (~1e-13--1e-10 Ha) inside high-symmetry reference multiplets never
    // causes a thermal cut to slice a degenerate multiplet when live and
    // reference level orderings swap across QSGW iterations.
    constexpr double reference_multiplet_tol_ha = 1.0e-8;
    return std::abs(left - right) <=
           reference_multiplet_tol_ha * std::max({1.0, std::abs(left), std::abs(right)});
}

} // namespace

HamiltonianCutMode hamiltonian_cut_mode_from_int(const int mode)
{
    switch (mode)
    {
        case 0: return HamiltonianCutMode::Uncut;
        case 1:
            return HamiltonianCutMode::ShiftedReferenceDiagonal;
        case 2:
            throw std::invalid_argument(
                "QSGW Hamiltonian cut mode 2 was removed; shifted cut is mode 1");
        default:
            throw std::invalid_argument("QSGW Hamiltonian cut mode must be 0 or 1");
    }
}

int active_band_count(const MeanField& live, int spin, int kpoint,
                      const HamiltonianCutOptions& options,
                      const Matz* reference_hamiltonian)
{
    validate_options(options);
    const int dimension = live.get_n_bands();
    if (spin < 0 || spin >= live.get_n_spins() || kpoint < 0 || kpoint >= live.get_n_kpoints())
        throw std::invalid_argument("QSGW cut spin or k point out of range");
    if (options.mode == HamiltonianCutMode::Uncut) return dimension;
    if (!std::isfinite(live.get_efermi()))
        throw std::invalid_argument("QSGW Hamiltonian cut Fermi energy is non-finite");
    if (reference_hamiltonian != nullptr)
        validate_matrix(*reference_hamiltonian, dimension, "reference");
    int occupied = 0;
    for (int band = 0; band < dimension; ++band)
    {
        const double energy = live.get_eigenvals()[spin](kpoint, band);
        if (!std::isfinite(energy))
            throw std::invalid_argument("QSGW Hamiltonian cut eigenvalue is non-finite");
        if (energy < live.get_efermi()) ++occupied;
    }
    int active = occupied + std::min(dimension - occupied, options.unoccupied_keep);
    if (live.get_fermi_dirac_reference().enabled)
    {
        // Close the thermal window over both near-degenerate live shells and
        // initial reference multiplets so the fixed-frame cut preserves symmetry
        // across outer iterations when live and reference level orderings shift.
        const auto& levels = live.get_eigenvals()[spin];
        constexpr double shell_tolerance_ha = 1.0e-4;
        while (active > 0 && active < dimension)
        {
            while (active < dimension &&
                   std::abs(levels(kpoint, active) - levels(kpoint, active - 1)) <=
                       shell_tolerance_ha)
                ++active;
            if (reference_hamiltonian == nullptr || active >= dimension) break;
            int extended = active;
            for (int i = 0; i < active; ++i)
                for (int j = active; j < dimension; ++j)
                    if (same_reference_multiplet((*reference_hamiltonian)(i, i).real(),
                                                 (*reference_hamiltonian)(j, j).real(), true))
                        extended = std::max(extended, j + 1);
            if (extended <= active) break;
            active = extended;
        }
    }
    if (options.spinor_pt && active % 2)
        throw std::invalid_argument("QSGW Hamiltonian cut would leave an unpaired PT state");
    return active;
}

SpinKMatrixMap apply_hamiltonian_cut(
    const SpinKMatrixMap& hamiltonian,
    const SpinKMatrixMap& reference_hamiltonian,
    const MeanField& live_meanfield,
    const HamiltonianCutOptions& options)
{
    validate_options(options);
    if (!live_meanfield.initialized())
        throw std::invalid_argument(
            "QSGW Hamiltonian cut mean field is not initialized");
    if (options.mode != HamiltonianCutMode::Uncut &&
        !std::isfinite(live_meanfield.get_efermi()))
        throw std::invalid_argument(
            "QSGW Hamiltonian cut Fermi energy is non-finite");
    if (hamiltonian.size() != reference_hamiltonian.size() ||
        static_cast<int>(hamiltonian.size()) != live_meanfield.get_n_spins())
        throw std::invalid_argument(
            "QSGW Hamiltonian cut spin layout differs");

    const int dimension = live_meanfield.get_n_bands();
    SpinKMatrixMap result;
    for (const auto& [spin, by_kpoint] : hamiltonian)
    {
        const auto reference_spin = reference_hamiltonian.find(spin);
        if (spin < 0 || spin >= live_meanfield.get_n_spins() ||
            reference_spin == reference_hamiltonian.end() ||
            by_kpoint.size() != reference_spin->second.size() ||
            static_cast<int>(by_kpoint.size()) !=
                live_meanfield.get_n_kpoints())
            throw std::invalid_argument(
                "QSGW Hamiltonian cut k-point layout differs");

        for (const auto& [kpoint, matrix] : by_kpoint)
        {
            const auto reference_kpoint =
                reference_spin->second.find(kpoint);
            if (kpoint < 0 || kpoint >= live_meanfield.get_n_kpoints() ||
                reference_kpoint == reference_spin->second.end())
                throw std::invalid_argument(
                    "QSGW Hamiltonian cut k-point keys differ");
            validate_matrix(matrix, dimension, "input");
            validate_matrix(reference_kpoint->second, dimension,
                            "reference");

            Matz cut = matrix.copy();
            if (options.mode != HamiltonianCutMode::Uncut)
            {
                const auto& h0 = reference_kpoint->second;
                const int active_limit =
                    active_band_count(live_meanfield, spin, kpoint, options, &h0);
                // The cut is a projector in the initial KS frame. Its rank is
                // determined by live occupations, its multiplets by the reference.
                const bool thermal = live_meanfield.get_fermi_dirac_reference().enabled;
                for (int i = 0; i < active_limit; ++i)
                    for (int j = active_limit; j < dimension; ++j)
                        if (same_reference_multiplet(h0(i, i).real(), h0(j, j).real(), thermal))
                            throw std::invalid_argument(
                                "QSGW Hamiltonian cut splits a degenerate reference level at spin " +
                                std::to_string(spin) + ", k point " + std::to_string(kpoint) +
                                ". Adjust qsgw_unoccupied_keep or disable the cut");
                for (int row = 0; row < dimension; ++row)
                {
                    for (int column = 0; column < dimension; ++column)
                    {
                        if (row < active_limit && column < active_limit)
                            continue;
                        cut(row, column) =
                            row == column ? reference_kpoint->second(row, row) + options.shift_ha
                                          : cplxdb(0.0, 0.0);
                    }
                }
            }
            result[spin][kpoint] = std::move(cut);
        }
    }
    return result;
}

} // namespace qsgw
} // namespace librpa_int
