#include "hamiltonian_symmetry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../math/complexmatrix.h"
#include "../../math/lapack_connector.h"
#include "../../utils/error.h"
#include "../dielecmodel.h"

namespace librpa_int
{
namespace qsgw
{
namespace
{

constexpr double kReferenceSewingTolerance = 2.0e-7;
constexpr double kHermitianTolerance = 1.0e-10;

struct ResidualPeak
{
    double value = 0.0;
    int spin = -1;
    int target = -1;
    int source = -1;
    int operation = -1;
    int row = -1;
    int col = -1;

    void merge(const ResidualPeak& other)
    {
        if (!std::isfinite(other.value))
            throw LIBRPA_RUNTIME_ERROR("QSGW Hamiltonian symmetry audit found non-finite residual");
        if (other.value > value) *this = other;
    }
};

struct TargetOperationEntry
{
    int source = -1;
    std::size_t operation = 0;
};

ComplexMatrix pack_reference_wfc(const MeanField& reference, int spin, int kpoint)
{
    const int bands = reference.get_n_bands();
    const int naos = reference.get_n_aos();
    const int components = reference.get_n_spinor();
    ComplexMatrix result(naos * components, bands);
    for (int component = 0; component < components; ++component)
    {
        const auto* c = reference.find_wfc(spin, component, kpoint);
        if (c == nullptr || c->nr != bands || c->nc != naos)
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW Hamiltonian symmetry projection requires complete reference KS coefficients");
        for (int band = 0; band < bands; ++band)
            for (int ao = 0; ao < naos; ++ao)
            {
                const auto value = (*c)(band, ao);
                if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                    throw LIBRPA_RUNTIME_ERROR(
                        "QSGW Hamiltonian symmetry projection found non-finite reference KS "
                        "coefficients");
                result(component * naos + ao, band) = value;
            }
    }
    return result;
}

ComplexMatrix invert_reference_frame(const ComplexMatrix& c, int bands, int dimension)
{
    ComplexMatrix work = c;
    const auto adjoint = transpose(c, true);
    const bool rectangular = bands != dimension;
    if (rectangular) work = adjoint * c;
    const auto gram = work;
    std::vector<int> pivot(bands);
    std::vector<std::complex<double>> lwork(bands);
    int info = 0;
    LapackConnector::getrf(bands, bands, work.c, bands, pivot.data(), info);
    if (!info)
        LapackConnector::getri(bands, work.c, bands, pivot.data(), lwork.data(), bands, info);
    if (info)
        throw LIBRPA_RUNTIME_ERROR(
            "QSGW Hamiltonian symmetry projection found a singular reference KS frame");
    if (rectangular)
    {
        const auto infinity_norm = [](const ComplexMatrix& matrix)
        {
            double result = 0.0;
            for (int row = 0; row < matrix.nr; ++row)
            {
                double sum = 0.0;
                for (int col = 0; col < matrix.nc; ++col) sum += std::abs(matrix(row, col));
                if (!std::isfinite(sum)) return std::numeric_limits<double>::infinity();
                result = std::max(result, sum);
            }
            return result;
        };
        const double condition = infinity_norm(gram) * infinity_norm(work);
        if (!std::isfinite(condition) ||
            condition * std::numeric_limits<double>::epsilon() > kReferenceSewingTolerance)
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW Hamiltonian symmetry projection found an ill-conditioned reference KS frame");
        work = work * adjoint;
    }
    return work;
}

ComplexMatrix compute_reference_sewing(const SymmetryContext& context,
                                       const std::vector<SpeciesBasisLayout>& layouts,
                                       const std::map<atom_t, std::size_t>& atom_nw,
                                       const MeanField& reference,
                                       const PeriodicBoundaryData& pbc,
                                       const ComplexMatrix& target_packed,
                                       const ComplexMatrix& target_inverse,
                                       int spin, int target, int source,
                                       std::size_t operation, int lmax,
                                       double& unitarity_out)
{
    const int bands = reference.get_n_bands();
    const int naos = reference.get_n_aos();
    const int components = reference.get_n_spinor();
    const int dimension = naos * components;
    const auto& op = context.spin_operations.at(operation);
    auto member = build_symmetry_kspace_operation_member(
        context, static_cast<int>(op.spatial_id), op.antiunitary, pbc.kfrac_list[target],
        pbc.kfrac_list[source], lmax);
    member.action_id = operation;

    ComplexMatrix generated(dimension, bands);
    if (components == 2)
    {
        const std::array<ComplexMatrix, 2> source_c{*reference.find_wfc(spin, 0, source),
                                                    *reference.find_wfc(spin, 1, source)};
        const auto rotated = rotate_headwing_spinor_wfc_to_kstar_member(
            context, member, layouts, atom_nw, pbc.kfrac_list[source], source_c,
            &pbc.kfrac_list[target]);
        for (int component = 0; component < 2; ++component)
            for (int ao = 0; ao < naos; ++ao)
                for (int band = 0; band < bands; ++band)
                    generated(component * naos + ao, band) = rotated[component](band, ao);
    }
    else
    {
        generated = transpose(rotate_headwing_wfc_to_kstar_member(
                                  context, member, layouts, atom_nw, pbc.kfrac_list[source],
                                  *reference.find_wfc(spin, 0, source), &pbc.kfrac_list[target]),
                              false);
    }

    const auto sewing = target_inverse * generated;
    if (bands != dimension)
    {
        const auto reconstructed = target_packed * sewing;
        double span_max = 0.0;
        double scale = 0.0;
        for (int i = 0; i < generated.size; ++i)
        {
            span_max = std::max(span_max, std::abs(reconstructed.c[i] - generated.c[i]));
            scale = std::max(scale, std::abs(generated.c[i]));
        }
        if (!(scale > 0.0) || !std::isfinite(span_max) ||
            span_max / scale > kReferenceSewingTolerance)
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW Hamiltonian symmetry projection reference subspace is not closed under "
                "symmetry");
    }

    const auto metric = transpose(sewing, true) * sewing;
    double unitarity = 0.0;
    for (int row = 0; row < bands; ++row)
        for (int col = 0; col < bands; ++col)
            unitarity = std::max(unitarity, std::abs(metric(row, col) - (row == col ? 1.0 : 0.0)));
    if (!std::isfinite(unitarity) || unitarity > kReferenceSewingTolerance)
    {
        std::ostringstream oss;
        oss << "QSGW Hamiltonian symmetry projection reference sewing is not unitary: k=" << target
            << ", source=" << source << ", spin=" << spin << ", operation=" << operation
            << ", unitarity=" << unitarity << " > " << kReferenceSewingTolerance;
        throw LIBRPA_RUNTIME_ERROR(oss.str());
    }
    unitarity_out = unitarity;
    return sewing;
}

double matrix_max_abs(const Matz& matrix)
{
    double maximum = 0.0;
    for (int row = 0; row < matrix.nr(); ++row)
        for (int col = 0; col < matrix.nc(); ++col)
            maximum = std::max(maximum, std::abs(matrix(row, col)));
    return maximum;
}

void validate_input_hamiltonian(const SpinKMatrixMap& hamiltonian, const MeanField& reference)
{
    const int spins = reference.get_n_spins();
    const int nk = reference.get_n_kpoints();
    const int bands = reference.get_n_bands();
    if (static_cast<int>(hamiltonian.size()) != spins)
        throw std::invalid_argument(
            "QSGW Hamiltonian symmetry projection spin count does not match reference");
    for (int spin = 0; spin < spins; ++spin)
    {
        const auto spin_it = hamiltonian.find(spin);
        if (spin_it == hamiltonian.end() || static_cast<int>(spin_it->second.size()) != nk)
            throw std::invalid_argument(
                "QSGW Hamiltonian symmetry projection k-point map does not match reference");
        for (int k = 0; k < nk; ++k)
        {
            const auto k_it = spin_it->second.find(k);
            if (k_it == spin_it->second.end() || k_it->second.nr() != bands ||
                k_it->second.nc() != bands)
                throw std::invalid_argument(
                    "QSGW Hamiltonian symmetry projection matrix shape does not match reference");
            const Matz& m = k_it->second;
            for (int row = 0; row < bands; ++row)
                for (int col = 0; col < bands; ++col)
                {
                    const auto v = m(row, col);
                    if (!std::isfinite(v.real()) || !std::isfinite(v.imag()))
                        throw std::invalid_argument(
                            "QSGW Hamiltonian symmetry projection received non-finite entry");
                    if (std::abs(v - std::conj(m(col, row))) > kHermitianTolerance)
                        throw std::invalid_argument(
                            "QSGW Hamiltonian symmetry projection requires Hermitian input");
                }
        }
    }
}

void reduce_peak_mpi(ResidualPeak& peak, double& ref_unitarity_max, const MpiCommHandler* comm)
{
    if (!comm || comm->nprocs <= 1) return;
    double global_ref_unitarity = ref_unitarity_max;
    comm->allreduce(&ref_unitarity_max, &global_ref_unitarity, 1, MPI_MAX);
    ref_unitarity_max = global_ref_unitarity;

    struct DoubleInt
    {
        double value;
        int rank;
    };
    DoubleInt local_in{peak.value, comm->myid};
    DoubleInt global_out{0.0, 0};
    MPI_Allreduce(&local_in, &global_out, 1, MPI_DOUBLE_INT, MPI_MAXLOC, comm->comm);
    int meta[6]{peak.spin, peak.target, peak.source, peak.operation, peak.row, peak.col};
    comm->bcast(meta, 6, global_out.rank);
    peak.value = global_out.value;
    peak.spin = meta[0];
    peak.target = meta[1];
    peak.source = meta[2];
    peak.operation = meta[3];
    peak.row = meta[4];
    peak.col = meta[5];
}

}  // namespace

HamiltonianSymmetryAuditResult audit_and_symmetrize_hamiltonian(
    SpinKMatrixMap& hamiltonian, const MeanField& reference, const AtomicBasis& basis,
    const PeriodicBoundaryData& pbc, const SymmetryContext& symmetry, const double audit_tolerance,
    const MpiCommHandler* comm)
{
    if (!std::isfinite(audit_tolerance) || !(audit_tolerance > 0.0))
        throw std::invalid_argument(
            "QSGW Hamiltonian symmetry audit tolerance must be finite and positive");
    const int spins = reference.get_n_spins();
    const int nk = reference.get_n_kpoints();
    const int bands = reference.get_n_bands();
    const int naos = reference.get_n_aos();
    const int components = reference.get_n_spinor();
    const int dimension = naos * components;
    if (!reference.initialized() || spins <= 0 || nk <= 0 || bands <= 0 || bands > dimension ||
        pbc.kfrac_list.size() != static_cast<std::size_t>(nk))
        throw std::invalid_argument(
            "QSGW Hamiltonian symmetry projection received malformed reference mean field");
    if (!symmetry.available || symmetry.spin_operations.empty() || !basis.has_l_shells())
        throw std::invalid_argument(
            "QSGW Hamiltonian symmetry projection requires active crystal symmetry and AO l-shell "
            "metadata");
    validate_spin_operations_for_storage(symmetry, spins, components);
    validate_input_hamiltonian(hamiltonian, reference);

    const int n_bvk = pbc.get_n_cells_bvk();
    if (nk > n_bvk)
        throw std::invalid_argument(
            "QSGW Hamiltonian symmetry projection k-point count exceeds BvK mesh");
    const bool full_bz = (nk == n_bvk);

    const auto layouts = basis.build_species_basis_layouts(symmetry.atom_to_type);
    const auto atom_nw = basis.get_atom_nb_map();
    int lmax = 0;
    for (const auto& layout : layouts) lmax = std::max(lmax, layout.max_l);

    auto context = symmetry;
    context.kspace_actions.clear();
    for (std::size_t operation = 0; operation < context.spin_operations.size(); ++operation)
        context.kspace_actions.push_back({operation, {operation}});

    const int stride = comm ? comm->nprocs : 1;
    const int myid = comm ? comm->myid : 0;
    if (stride <= 0 || myid < 0 || myid >= stride)
        throw LIBRPA_RUNTIME_ERROR("Invalid communicator for QSGW Hamiltonian symmetry projection");

    std::vector<int> targets;
    for (int target = myid; target < nk; target += stride) targets.push_back(target);
    const std::size_t n_local = targets.size();

    // Precompute owned reference frames, inverses, and valid symmetry routes.
    std::vector<std::vector<ComplexMatrix>> target_packed(n_local);
    std::vector<std::vector<ComplexMatrix>> target_inverse(n_local);
    std::vector<std::vector<TargetOperationEntry>> target_ops(n_local);
    std::vector<std::vector<Matz>> projected_local(n_local);

    ResidualPeak raw_peak;
    double ref_unitarity_max = 0.0;
    std::exception_ptr first_error;
    int has_error = 0;

    std::vector<std::vector<double>> input_scales(spins, std::vector<double>(nk, 1.0));
    for (int spin = 0; spin < spins; ++spin)
        for (int k = 0; k < nk; ++k)
            input_scales[spin][k] = std::max(1.0, matrix_max_abs(hamiltonian.at(spin).at(k)));

#pragma omp parallel for schedule(dynamic) if (n_local > 1)
    for (int idx = 0; idx < static_cast<int>(n_local); ++idx)
    {
        int failed = 0;
#pragma omp atomic read
        failed = has_error;
        if (failed) continue;
        try
        {
            const int target = targets[idx];
            target_packed[idx].reserve(spins);
            target_inverse[idx].reserve(spins);
            for (int spin = 0; spin < spins; ++spin)
            {
                auto packed = pack_reference_wfc(reference, spin, target);
                auto inv = invert_reference_frame(packed, bands, dimension);
                target_packed[idx].push_back(std::move(packed));
                target_inverse[idx].push_back(std::move(inv));
            }

            auto& ops = target_ops[idx];
            const auto same_k_mod_g = [](const Vector3_Order<double>& a,
                                         const Vector3_Order<double>& b)
            {
                const double dx = a.x - b.x;
                const double dy = a.y - b.y;
                const double dz = a.z - b.z;
                return std::abs(dx - std::round(dx)) < 1e-8 &&
                       std::abs(dy - std::round(dy)) < 1e-8 &&
                       std::abs(dz - std::round(dz)) < 1e-8;
            };
            for (std::size_t operation = 0; operation < context.spin_operations.size(); ++operation)
            {
                const auto& op = context.spin_operations[operation];
                auto source_k = apply_space_group_rotation_to_kpoint(
                    context.rspace_operations.at(op.spatial_id), pbc.kfrac_list[target]);
                if (op.antiunitary) source_k = source_k * -1.0;
                if (full_bz)
                {
                    const int source =
                        fold_fractional_kpoint_to_targets(source_k, pbc.kfrac_list, 1e-8)
                            .target_k_index;
                    if (source < 0)
                        throw LIBRPA_RUNTIME_ERROR(
                            "QSGW Hamiltonian symmetry projection requires a symmetry-closed full "
                            "k grid");
                    ops.push_back({source, operation});
                }
                else if (same_k_mod_g(source_k, pbc.kfrac_list[target]))
                {
                    ops.push_back({target, operation});
                }
            }
            if (ops.empty())
                throw LIBRPA_RUNTIME_ERROR(
                    "QSGW Hamiltonian symmetry projection found no symmetry operation for k=" +
                    std::to_string(target));
            if (!full_bz && symmetry.kstars.size() == static_cast<std::size_t>(nk))
            {
                const auto& star =
                    find_symmetry_kstar_for_ibz_kpoint(symmetry, pbc.kfrac_list[target]);
                if (ops.size() * star.members.size() != context.spin_operations.size())
                    throw LIBRPA_RUNTIME_ERROR(
                        "QSGW Hamiltonian symmetry projection little-group order disagrees with "
                        "k-star multiplicity");
            }

            std::vector<ComplexMatrix> average(spins);
            for (int spin = 0; spin < spins; ++spin)
            {
                average[spin].create(bands, bands);
                average[spin].zero_out();
            }

            ResidualPeak local_peak;
            double local_unitarity = 0.0;
            for (const auto& entry : ops)
            {
                const auto& op = context.spin_operations[entry.operation];
                for (int spin = 0; spin < spins; ++spin)
                {
                    double unitarity = 0.0;
                    const auto sewing = compute_reference_sewing(
                        context, layouts, atom_nw, reference, pbc, target_packed[idx][spin],
                        target_inverse[idx][spin], spin, target, entry.source, entry.operation,
                        lmax, unitarity);
                    local_unitarity = std::max(local_unitarity, unitarity);

                    const Matz& h_src_mat = hamiltonian.at(spin).at(entry.source);
                    const Matz& h_tgt_mat = hamiltonian.at(spin).at(target);
                    ComplexMatrix h_src(bands, bands);
                    for (int row = 0; row < bands; ++row)
                        for (int col = 0; col < bands; ++col)
                            h_src(row, col) =
                                op.antiunitary ? std::conj(h_src_mat(row, col))
                                               : h_src_mat(row, col);

                    const auto transformed = sewing * h_src * transpose(sewing, true);
                    const double scale =
                        std::max(input_scales[spin][target], input_scales[spin][entry.source]);
                    for (int row = 0; row < bands; ++row)
                        for (int col = 0; col < bands; ++col)
                        {
                            const double diff =
                                std::abs(h_tgt_mat(row, col) - transformed(row, col)) / scale;
                            local_peak.merge({diff, spin, target, entry.source,
                                              static_cast<int>(entry.operation), row, col});
                            average[spin](row, col) += transformed(row, col);
                        }
                }
            }

            const double inv_count = 1.0 / static_cast<double>(ops.size());
            projected_local[idx].reserve(spins);
            for (int spin = 0; spin < spins; ++spin)
            {
                const auto major = hamiltonian.at(spin).at(target).major();
                Matz block(bands, bands, major);
                for (int row = 0; row < bands; ++row)
                {
                    block(row, row) = {average[spin](row, row).real() * inv_count, 0.0};
                    for (int col = row + 1; col < bands; ++col)
                    {
                        const auto sym_val =
                            0.5 * inv_count *
                            (average[spin](row, col) + std::conj(average[spin](col, row)));
                        block(row, col) = sym_val;
                        block(col, row) = std::conj(sym_val);
                    }
                }
                projected_local[idx].push_back(std::move(block));
            }

#pragma omp critical(qsgw_ham_sym_pass1)
            {
                raw_peak.merge(local_peak);
                ref_unitarity_max = std::max(ref_unitarity_max, local_unitarity);
            }
        }
        catch (...)
        {
#pragma omp critical(qsgw_ham_sym_err)
            {
                if (!first_error) first_error = std::current_exception();
            }
#pragma omp atomic write
            has_error = 1;
        }
    }

    if (comm && comm->nprocs > 1)
    {
        int any_error = 0;
        comm->allreduce(&has_error, &any_error, 1, MPI_MAX);
        if (any_error)
        {
            if (first_error) std::rethrow_exception(first_error);
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW Hamiltonian symmetry audit failed on another MPI rank");
        }
    }
    else if (first_error)
    {
        std::rethrow_exception(first_error);
    }

    reduce_peak_mpi(raw_peak, ref_unitarity_max, comm);

    if (!std::isfinite(raw_peak.value) || raw_peak.value > audit_tolerance)
    {
        std::ostringstream oss;
        oss << "QSGW Hamiltonian symmetry audit failed before projection: residual="
            << raw_peak.value << " > tolerance=" << audit_tolerance
            << " (spin=" << raw_peak.spin << ", k=" << raw_peak.target
            << ", source=" << raw_peak.source << ", operation=" << raw_peak.operation
            << ", row=" << raw_peak.row + 1 << ", col=" << raw_peak.col + 1 << ")";
        throw LIBRPA_RUNTIME_ERROR(oss.str());
    }

    // Raw audit passed: install projected blocks and synchronize across ranks.
    for (std::size_t idx = 0; idx < n_local; ++idx)
    {
        const int target = targets[idx];
        for (int spin = 0; spin < spins; ++spin)
            hamiltonian[spin][target] = std::move(projected_local[idx][spin]);
    }
    if (comm && comm->nprocs > 1)
    {
        for (int spin = 0; spin < spins; ++spin)
            for (int k = 0; k < nk; ++k)
            {
                const int owner = k % comm->nprocs;
                auto& block = hamiltonian.at(spin).at(k);
                comm->bcast_large(block.ptr(), block.size(), owner);
            }
    }

    // Pass 2: verify post-projection covariance across all operations.
    std::vector<std::vector<double>> projected_scales(spins, std::vector<double>(nk, 1.0));
    for (int spin = 0; spin < spins; ++spin)
        for (int k = 0; k < nk; ++k)
            projected_scales[spin][k] = std::max(1.0, matrix_max_abs(hamiltonian.at(spin).at(k)));

    ResidualPeak projected_peak;
    std::exception_ptr pass2_error;
    int pass2_has_error = 0;
#pragma omp parallel for schedule(dynamic) if (n_local > 1)
    for (int idx = 0; idx < static_cast<int>(n_local); ++idx)
    {
        int failed = 0;
#pragma omp atomic read
        failed = pass2_has_error;
        if (failed) continue;
        try
        {
            const int target = targets[idx];
            ResidualPeak local_peak;
            for (const auto& entry : target_ops[idx])
            {
                const auto& op = context.spin_operations[entry.operation];
                for (int spin = 0; spin < spins; ++spin)
                {
                    double unitarity = 0.0;
                    const auto sewing = compute_reference_sewing(
                        context, layouts, atom_nw, reference, pbc, target_packed[idx][spin],
                        target_inverse[idx][spin], spin, target, entry.source, entry.operation,
                        lmax, unitarity);
                    const Matz& h_src_mat = hamiltonian.at(spin).at(entry.source);
                    const Matz& h_tgt_mat = hamiltonian.at(spin).at(target);
                    ComplexMatrix h_src(bands, bands);
                    for (int row = 0; row < bands; ++row)
                        for (int col = 0; col < bands; ++col)
                            h_src(row, col) = op.antiunitary ? std::conj(h_src_mat(row, col))
                                                             : h_src_mat(row, col);
                    const auto transformed = sewing * h_src * transpose(sewing, true);
                    const double scale = std::max(projected_scales[spin][target],
                                                  projected_scales[spin][entry.source]);
                    for (int row = 0; row < bands; ++row)
                        for (int col = 0; col < bands; ++col)
                        {
                            const double diff =
                                std::abs(h_tgt_mat(row, col) - transformed(row, col)) / scale;
                            local_peak.merge({diff, spin, target, entry.source,
                                              static_cast<int>(entry.operation), row, col});
                        }
                }
            }
#pragma omp critical(qsgw_ham_sym_pass2)
            {
                projected_peak.merge(local_peak);
            }
        }
        catch (...)
        {
#pragma omp critical(qsgw_ham_sym_pass2_err)
            {
                if (!pass2_error) pass2_error = std::current_exception();
            }
#pragma omp atomic write
            pass2_has_error = 1;
        }
    }

    if (comm && comm->nprocs > 1)
    {
        int any_error = 0;
        comm->allreduce(&pass2_has_error, &any_error, 1, MPI_MAX);
        if (any_error)
        {
            if (pass2_error) std::rethrow_exception(pass2_error);
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW post-projection symmetry check failed on another MPI rank");
        }
    }
    else if (pass2_error)
    {
        std::rethrow_exception(pass2_error);
    }

    double dummy_unitarity = ref_unitarity_max;
    reduce_peak_mpi(projected_peak, dummy_unitarity, comm);
    if (!std::isfinite(projected_peak.value) || projected_peak.value > kReferenceSewingTolerance)
    {
        std::ostringstream oss;
        oss << "QSGW projected Hamiltonian failed post-projection covariance check: residual="
            << projected_peak.value << " > " << kReferenceSewingTolerance
            << " (spin=" << projected_peak.spin << ", k=" << projected_peak.target
            << ", source=" << projected_peak.source << ", operation=" << projected_peak.operation
            << ")";
        throw LIBRPA_RUNTIME_ERROR(oss.str());
    }

    HamiltonianSymmetryAuditResult result;
    result.raw_max_residual = raw_peak.value;
    result.projected_max_residual = projected_peak.value;
    result.reference_unitarity_max = ref_unitarity_max;
    result.n_operations = context.spin_operations.size();
    result.worst_spin = raw_peak.spin;
    result.worst_kpoint = raw_peak.target;
    result.worst_source = raw_peak.source;
    result.worst_operation = raw_peak.operation;
    result.worst_row = raw_peak.row;
    result.worst_col = raw_peak.col;
    return result;
}

}  // namespace qsgw
}  // namespace librpa_int
