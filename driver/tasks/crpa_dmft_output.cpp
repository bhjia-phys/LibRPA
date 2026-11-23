#include "crpa_dmft_output.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

#include "../driver.h"
#include "../../src/utils/constants.h"
#include "librpa_compute.h"

namespace driver
{
namespace
{
using Z = std::complex<double>;

Z element(const double* values, std::size_t index)
{
    if (!values) throw std::runtime_error("DMFT export requires the final cached model arrays");
    const Z value(values[2 * index], values[2 * index + 1]);
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
        throw std::runtime_error("DMFT export encountered a nonfinite model/tensor value");
    return value;
}

void compare_operator(const std::vector<double>& actual, const double* reference,
                      double tolerance, const char* message)
{
    double error = 0, scale = 0;
    for (std::size_t i = 0; i < actual.size() / 2; ++i)
    {
        const auto expected = element(reference, i);
        error += std::norm(element(actual.data(), i) - expected);
        scale += std::norm(expected);
    }
    if (!std::isfinite(error) || !std::isfinite(scale) ||
        std::sqrt(error) > tolerance * std::max(1.0, std::sqrt(scale)))
        throw std::runtime_error(message);
}

std::ofstream output(const std::filesystem::path& filename)
{
    std::ofstream stream(filename);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << std::setprecision(17);
    return stream;
}
}  // namespace

void check_crpa_dmft_destination(const std::string& directory)
{
    const auto target = std::filesystem::path(directory) / "dmft_export";
    auto pending = target;
    pending += ".pending";
    if (std::filesystem::exists(target) || std::filesystem::exists(pending))
        throw std::runtime_error("DMFT export refuses an existing destination or pending package");
}

void write_crpa_dmft(const LibrpaCrpaResult* result,
                     const LibrpaCrpaContinuedResult* continued,
                     const std::string& directory)
{
    LibrpaCrpaModelInfo info;
    librpa_crpa_model_info(result, &info);
    if (info.n_spinor != 1 || info.n_spins != 1 || info.n_output_sites != 1)
        throw std::runtime_error(
            "DMFT export currently requires one nonmagnetic scalar output site; "
            "SOC, separate collinear frames and multiple sites are not supported");
    int atom, start, n;
    librpa_crpa_model_site(result, 0, 0, &atom, &start, &n);
    if (atom < 0 || atom >= info.n_atoms || start != 0 || n != info.n_output || n < 1 || n > 7 ||
        info.n_kpoints <= 0 || info.n_bands < n)
        throw std::runtime_error("DMFT export has an unsupported or inconsistent singleton space");
    if (!continued || librpa_crpa_continued_size(continued) != 1)
        throw std::runtime_error("DMFT export requires the complete zero-frequency continuation");
    LibrpaCrpaContinuedTensor tensor;
    librpa_crpa_continued_tensor(continued, 0, 0, &tensor);
    if (tensor.atom_index != atom || tensor.n_orbitals != n || tensor.spin_left != 0 ||
        tensor.spin_right != 0 || !tensor.status || !tensor.subset_spread_ha)
        throw std::runtime_error("DMFT export static tensor does not match the actual output frame");
    const auto entries = static_cast<std::size_t>(n) * n * n * n;
    const double fit_tolerance = driver_params.crpa_fit_tol_ev / librpa_int::HA2EV;
    if (!std::isfinite(tensor.max_source_residual_ha) ||
        !std::isfinite(tensor.max_holdout_residual_ha) ||
        tensor.max_source_residual_ha > fit_tolerance ||
        tensor.max_holdout_residual_ha > fit_tolerance)
        throw std::runtime_error("DMFT export refuses failed static source/holdout diagnostics");
    double spread = 0;
    for (std::size_t i = 0; i < entries; ++i)
    {
        element(tensor.values_ha_ri, i);
        if (tensor.status[i] != 0 || !std::isfinite(tensor.subset_spread_ha[i]) ||
            tensor.subset_spread_ha[i] > fit_tolerance)
            throw std::runtime_error(
                "DMFT export refuses a flagged static tensor; native diagnostics are retained");
        spread = std::max(spread, tensor.subset_spread_ha[i]);
    }

    int count;
    const int* selected;
    librpa_crpa_result_bands(result, 0, 0, 0, &count, &selected);
    if (count < n || !selected)
        throw std::runtime_error("DMFT export has an incomplete construction window B");
    const std::vector<int> bands(selected, selected + count);
    for (int b = 0; b < count; ++b)
        if (bands[b] < 0 || bands[b] >= info.n_bands ||
            (b && bands[b] != bands[b - 1] + 1))
            throw std::runtime_error("DMFT export requires a contiguous band-index window B");
    const double tolerance = driver_params.crpa_residual_tol;
    if (!std::isfinite(tolerance) || tolerance <= 0)
        throw std::runtime_error("DMFT export requires a positive residual tolerance");
    std::vector<double> projectors;
    std::vector<double> identity(2 * n * n, 0), ones(count, 1), q(2 * n * count);
    for (int a = 0; a < n; ++a) identity[2 * (a * n + a)] = 1;
    for (int k = 0; k < info.n_kpoints; ++k)
    {
        librpa_crpa_result_bands(result, 0, 0, k, &count, &selected);
        if (count != static_cast<int>(bands.size()) || !selected ||
            !std::equal(bands.begin(), bands.end(), selected))
            throw std::runtime_error("DMFT export requires the same B indices at every k point");
        LibrpaCrpaModelK state;
        librpa_crpa_model_k(result, 0, k, &state);
        double outside = 0;
        for (int a = 0; a < n; ++a)
            for (int band = 0; band < info.n_bands; ++band)
            {
                const auto value = element(state.output_projector_ri, a * info.n_bands + band);
                if (band < bands.front() || band > bands.back()) outside += std::norm(value);
            }
        if (!std::isfinite(outside) || std::sqrt(outside) > tolerance * std::sqrt(n))
            throw std::runtime_error("DMFT band rows would discard nonzero orbital support");
        std::vector<double> energies(count), occupations(count), projected(2 * n * n);
        for (int b = 0; b < count; ++b)
        {
            const int band = bands[b];
            energies[b] = state.energies_ha[band];
            occupations[b] = state.occupations[band];
            if (!std::isfinite(energies[b]) || !std::isfinite(occupations[b]))
                throw std::runtime_error("DMFT export requires finite donor poles and occupations");
            for (int a = 0; a < n; ++a)
            {
                // Native Q is local x band. DMFT consumes P=Q^dagger,
                // with orbital varying fastest, and no k-weight factor.
                const auto value = element(state.output_projector_ri, a * info.n_bands + band);
                q[2 * (a * count + b)] = value.real();
                q[2 * (a * count + b) + 1] = value.imag();
                projectors.push_back(value.real());
                projectors.push_back(-value.imag());
            }
        }
        librpa_crpa_project_one_body(n, count, q.data(), ones.data(), projected.data());
        compare_operator(projected, identity.data(), tolerance,
                         "DMFT projector is not an isometry in the exported B rows");
        librpa_crpa_project_one_body(n, count, q.data(), energies.data(), projected.data());
        compare_operator(projected, state.output_h_ha_ri, tolerance,
                         "DMFT row selection changes the cached projected Hamiltonian");
        librpa_crpa_project_one_body(n, count, q.data(), occupations.data(), projected.data());
        compare_operator(projected, state.output_density_ri, tolerance,
                         "DMFT row selection changes the cached projected density");
    }

    std::vector<double> fermion(2 * entries);
    librpa_crpa_tensor_to_fermion(n, tensor.values_ha_ri, fermion.data());
    double averages[6];
    librpa_crpa_tensor_averages(n, tensor.values_ha_ri, averages);
    for (double value : averages)
        if (!std::isfinite(value))
            throw std::runtime_error("DMFT compatibility U/J averages are nonfinite");
    // Match the supplied DMFT spatial-tensor-to-UJ converter's realness gate.
    constexpr double scalar_imag_tolerance_ev = 1e-10;
    if (std::abs(averages[1] * librpa_int::HA2EV) > scalar_imag_tolerance_ev ||
        std::abs(averages[5] * librpa_int::HA2EV) > scalar_imag_tolerance_ev)
        throw std::runtime_error("DMFT scalar U/J averages have non-negligible imaginary parts");

    const auto target = std::filesystem::path(directory) / "dmft_export";
    auto pending = target;
    pending += ".pending";
    check_crpa_dmft_destination(directory);
    if (!std::filesystem::create_directory(pending))
        throw std::runtime_error("cannot create pending DMFT export directory");
    std::filesystem::create_directory(pending / "crpa");
    {
        auto space = output(pending / "crpa/space.json");
        space << "{\"correlated_atoms\":[{\"atom_id\":" << atom
              << ",\"impurity_id\":0,\"orbitals\":[";
        for (int a = 0; a < n; ++a)
        {
            if (a) space << ',';
            const std::string label = librpa_crpa_model_label(result, 0, 0, a);
            if (std::any_of(label.begin(), label.end(), [](unsigned char c) { return c < 32; }))
                throw std::runtime_error("DMFT export orbital label contains a control character");
            space << std::quoted(label);
        }
        space << "]}]}\n";
        space.close();
    }
    {
        auto file = output(pending / "crpa/projectors.dat");
        for (std::size_t i = 0; i < projectors.size(); i += 2)
            file << projectors[i] << ' ' << projectors[i + 1] << '\n';
        file.close();
    }
    {
        auto file = output(pending / "crpa/Uijkl_impurity0.dat");
        file << "i j k l real imag\n";
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k)
                    for (int l = 0; l < n; ++l)
                    {
                        const auto value = element(fermion.data(), ((i * n + j) * n + k) * n + l);
                        file << i << ' ' << j << ' ' << k << ' ' << l << ' '
                             << value.real() * librpa_int::HA2EV << ' '
                             << value.imag() * librpa_int::HA2EV << '\n';
                    }
        file.close();
    }
    {
        auto file = output(pending / "crpa/UJ.dat");
        file << "# impurity_id U J (eV)\n0 " << averages[0] * librpa_int::HA2EV << ' '
             << averages[4] * librpa_int::HA2EV << '\n';
        file.close();
    }
    {
        auto file = output(pending / "README.md");
        file << "# Static cRPA interface for a matching fixed donor\n\n"
             << "One nonmagnetic scalar site; atom " << atom << ", impurity 0, " << n
             << " ordered spatial orbitals. No impurity equivalence was inferred.\n\n"
             << "Projectors are P=<psi|phi>, dimensionless, headerless real/imag pairs in "
             << "spin/k/band/orbital order. One spin, " << info.n_kpoints << " k points; "
             << "original zero-based band range " << bands.front() << " through " << bands.back()
             << " at EVERY k. Use the identical donor eigenvectors/gauge, k order, "
             << "occupations, energy reference and actual DMFT band window. "
             << "No k weights or renormalization are applied to P.\n\n"
             << "The tensor is full complex F_ij,kl=U_ik,jl in eV, including all zeros. "
             << "It is U(0) from the selected native continuation of U-v, NOT the first "
             << "positive imaginary-frequency value or a direct zero-frequency solve.\n\n"
             << "Every static entry has status 0. Maximum subset spread: "
             << spread * librpa_int::HA2EV << " eV; source residual: "
             << tensor.max_source_residual_ha * librpa_int::HA2EV << " eV; holdout residual: "
             << tensor.max_holdout_residual_ha * librpa_int::HA2EV << " eV. "
             << "These checks do not certify causality or material/basis/k convergence.\n\n"
             << "UJ.dat contains the same tensor's intraorbital U and distinct exchange J means. "
             << "The inspected DMFT crpa=true path consumes U/J for its scalar interaction/DC; "
             << "it does NOT automatically preserve the full tensor in the impurity solver. "
             << "The generic real spin-orbital tensor route is not generated here.\n\n"
             << "Matching dft/outputs_to_DMFT data and correlated-atom/symmetry/solver metadata "
             << "are still required. No DMFT solver was run by this export. The native "
             << "[model](../crpa_model.npz) retains donor poles, occupations and final-frame "
             << "operators; its metadata identifies the matching static geometry archive.\n";
        file.close();
    }
    // Readers only see the final package after every payload closes successfully.
    // An I/O failure leaves a visibly pending directory rather than a partial ready package.
    std::filesystem::rename(pending, target);
}
}  // namespace driver
