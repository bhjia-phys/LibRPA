#include "meanfield_mpi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_map>

#include "../io/stl_io_helper.h"
#include "../math/lapack_connector.h"
#include "../math/matrix_m.h"
#include "../math/spatial_fft.h"
#include "../math/scalapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/constants.h"
#include "../utils/profiler.h"
#include "atomic_basis.h"
#include "dielecmodel.h"
#include "librpa_enums.h"
#include "symmetry_context.h"
#include "symmetry_spin_kernel.h"
#include "sparse_symmetry_rotation.h"
#include "utils_atomic_basis_blacs.h"
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
#include "../interface/ddla/device_connector.h"
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#endif

namespace librpa_int
{

SymmetryExpandedMeanField expand_symmetry_meanfield(const MeanField &source,
                                                    const AtomicBasis &basis,
                                                    const PeriodicBoundaryData &pbc,
                                                    const SymmetryContext &context)
{
    const int nk = pbc.get_n_cells_bvk(), loaded = source.get_n_kpoints();
    const int bands = source.get_n_bands(), naos = source.get_n_aos();
    const int spins = source.get_n_spins(), components = source.get_n_spinor();
    const auto layouts = basis.build_species_basis_layouts(context.atom_to_type);
    const auto atom_nw = basis.get_atom_nb_map();
    if (bands <= 0 || bands > naos * components || loaded != pbc.kfrac_list.size() ||
        nk != pbc.kfrac_list_full.size() || pbc.weight_k.size() != loaded ||
        !can_restore_symmetry_kstar_meanfield(context, layouts, source, pbc.kfrac_list, atom_nw))
        throw LIBRPA_RUNTIME_ERROR(
            "IBZ meanfield expansion requires complete source coefficients and k stars");
    validate_spin_operations_for_storage(context, spins, components);
    SymmetryExpandedMeanField result{MeanField(spins, nk, bands, naos, components),
                                     std::vector<int>(nk, -1), std::vector<bool>(nk)};
    result.meanfield.get_efermi() = source.get_efermi();
    if (source.get_fermi_dirac_reference().enabled)
        result.meanfield.set_fermi_dirac_reference(source.get_fermi_dirac_reference());
    for (int ik = 0; ik < loaded; ++ik)
    {
        const auto &star = find_symmetry_kstar_for_ibz_kpoint(context, pbc.kfrac_list[ik]);
        const double weight = pbc.weight_k[ik];
        if (!std::isfinite(weight) || weight <= 0 ||
            std::abs(weight * nk - star.members.size()) > 1e-8)
            throw LIBRPA_RUNTIME_ERROR(
                "IBZ expansion requires normalized star-multiplicity k weights");
        for (const auto &member : star.members)
        {
            const int target =
                fold_fractional_kpoint_to_targets(member.k_bz, pbc.kfrac_list_full, 1e-8)
                    .target_k_index;
            if (target < 0 || result.source_k[target] >= 0)
                throw LIBRPA_RUNTIME_ERROR(
                    "IBZ expansion has a missing or duplicate k-star member");
            result.source_k[target] = ik;
            result.antiunitary[target] = member.time_reversal;
            for (int spin = 0; spin < spins; ++spin)
            {
                for (int component = 0; component < components; ++component)
                {
                    const auto *c = source.find_wfc(spin, component, ik);
                    if (!c || c->nr != bands || c->nc != naos)
                        throw LIBRPA_RUNTIME_ERROR("IBZ expansion requires complete KS coefficients");
                }
                if (components == 2)
                {
                    const std::array<ComplexMatrix, 2> input{*source.find_wfc(spin, 0, ik),
                                                             *source.find_wfc(spin, 1, ik)};
                    auto rotated = rotate_headwing_spinor_wfc_to_kstar_member(
                        context, member, layouts, atom_nw, pbc.kfrac_list[ik], input,
                        &pbc.kfrac_list_full[target]);
                    for (int component = 0; component < 2; ++component)
                        result.meanfield.get_eigenvectors()[spin][component][target] =
                            std::move(rotated[component]);
                }
                else
                    result.meanfield.get_eigenvectors()[spin][0][target] =
                        rotate_headwing_wfc_to_kstar_member(
                            context, member, layouts, atom_nw, pbc.kfrac_list[ik],
                            *source.find_wfc(spin, 0, ik), &pbc.kfrac_list_full[target]);
                for (int band = 0; band < bands; ++band)
                {
                    result.meanfield.get_eigenvals()[spin](target, band) =
                        source.get_eigenvals()[spin](ik, band);
                    // Loaded body occupations contain the star weight. Expand
                    // to physical f/N_full exactly once, retaining source f.
                    result.meanfield.get_weight()[spin](target, band) =
                        source.get_weight()[spin](ik, band) / (weight * nk);
                    result.meanfield.get_unweighted_weight()[spin](target, band) =
                        source.get_weight()[spin](ik, band) / weight;
                }
            }
        }
    }
    if (std::find(result.source_k.begin(), result.source_k.end(), -1) != result.source_k.end())
        throw LIBRPA_RUNTIME_ERROR("IBZ expansion does not cover the complete full mesh");
    return result;
}

void validate_symmetry_band_weights(const MeanField &mf, const AtomicBasis &basis,
                                    const PeriodicBoundaryData &pbc,
                                    const SymmetryContext &symmetry,
                                    const std::vector<std::vector<std::vector<double>>> &weights,
                                    const MpiCommHandler *owners)
{
    const int bands = mf.get_n_bands(), naos = mf.get_n_aos();
    const int components = mf.get_n_spinor();
    const int spins = mf.get_n_spins(), nk = mf.get_n_kpoints();
    if (spins <= 0 || nk <= 0 || bands <= 0 ||
        pbc.kfrac_list.size() != static_cast<std::size_t>(nk) ||
        mf.get_eigenvals().size() != static_cast<std::size_t>(spins) ||
        mf.get_weight().size() != static_cast<std::size_t>(spins))
        throw LIBRPA_RUNTIME_ERROR("magnetic covariance found malformed k grid or E/f storage");
    for (int spin = 0; spin < spins; ++spin)
    {
        const auto &e = mf.get_eigenvals()[spin], &f = mf.get_weight()[spin];
        if (e.nr != nk || e.nc != bands || f.nr != nk || f.nc != bands)
            throw LIBRPA_RUNTIME_ERROR("magnetic covariance found malformed E/f storage");
    }
    if (!weights.empty())
    {
        if (weights.size() != static_cast<std::size_t>(spins))
            throw LIBRPA_RUNTIME_ERROR("malformed magnetic endpoint spin count");
        for (const auto &by_k : weights)
        {
            if (by_k.size() != static_cast<std::size_t>(nk))
                throw LIBRPA_RUNTIME_ERROR("malformed magnetic endpoint k count");
            for (const auto &by_band : by_k)
            {
                if (by_band.size() != static_cast<std::size_t>(bands))
                    throw LIBRPA_RUNTIME_ERROR("malformed magnetic endpoint band count");
                for (double w : by_band)
                    if (!std::isfinite(w))
                        throw LIBRPA_RUNTIME_ERROR("non-finite magnetic endpoint weight");
            }
        }
    }
    if (weights.empty() && mf.get_n_kpoints() < pbc.get_n_cells_bvk())
    {
        // Validate all operation routes and little-group constraints without
        // changing the live IBZ state, fixed reference, or public output grid.
        const auto expanded = expand_symmetry_meanfield(mf, basis, pbc, symmetry);
        auto full_pbc = pbc;
        full_pbc.klist = pbc.klist_full;
        full_pbc.kfrac_list = pbc.kfrac_list_full;
        full_pbc.weight_k.assign(pbc.get_n_cells_bvk(), 1.0 / pbc.get_n_cells_bvk());
        validate_symmetry_band_weights(expanded.meanfield, basis, full_pbc, symmetry, {}, owners);
        return;
    }
    const int dimension = naos * components;
    if (bands <= 0 || bands > dimension || mf.get_n_kpoints() != pbc.get_n_cells_bvk() ||
        !basis.has_l_shells() || !symmetry.available)
        throw LIBRPA_RUNTIME_ERROR(
            "magnetic endpoint weights require replicated full-grid KS coefficients");
    for (int spin = 0; spin < mf.get_n_spins(); ++spin)
        for (int k = 0; k < mf.get_n_kpoints(); ++k)
        {
            for (int component = 0; component < components; ++component)
            {
                const auto *c = mf.find_wfc(spin, component, k);
                if (!c || c->nr != bands || c->nc != naos)
                    throw LIBRPA_RUNTIME_ERROR(
                        "magnetic covariance requires complete KS coefficients");
                for (int i = 0; i < c->size; ++i)
                    if (!std::isfinite(c->c[i].real()) || !std::isfinite(c->c[i].imag()))
                        throw LIBRPA_RUNTIME_ERROR(
                            "magnetic covariance found non-finite KS coefficients");
            }
            for (int band = 0; band < bands; ++band)
                if (!std::isfinite(mf.get_eigenvals()[spin](k, band)) ||
                    !std::isfinite(mf.get_weight()[spin](k, band)))
                    throw LIBRPA_RUNTIME_ERROR("magnetic covariance found non-finite E/f");
        }
    validate_spin_operations_for_storage(symmetry, mf.get_n_spins(), components);
    const auto layouts = basis.build_species_basis_layouts(symmetry.atom_to_type);
    const auto atom_nw = basis.get_atom_nb_map();
    int lmax = 0;
    for (const auto &layout : layouts) lmax = std::max(lmax, layout.max_l);

    // Include little-group operations too: checking only the chosen k-star
    // routes would miss a target that breaks a stabilizer of a representative.
    auto context = symmetry;
    context.kspace_actions.clear();
    for (std::size_t operation = 0; operation < context.spin_operations.size(); ++operation)
        context.kspace_actions.push_back({operation, {operation}});

    constexpr double tolerance = 2e-7;
    const auto packed = [&](int spin, int k)
    {
        ComplexMatrix result(dimension, bands);
        for (int component = 0; component < components; ++component)
        {
            const auto *c = mf.find_wfc(spin, component, k);
            if (!c || c->nr != bands || c->nc != naos)
                throw LIBRPA_RUNTIME_ERROR(
                    "magnetic endpoint weights found an incomplete KS frame");
            for (int band = 0; band < bands; ++band)
                for (int ao = 0; ao < naos; ++ao)
                    result(component * naos + ao, band) = (*c)(band, ao);
        }
        return result;
    };
    const int stride = owners ? owners->nprocs : 1;
    if (stride <= 0 || (owners && (owners->myid < 0 || owners->myid >= stride)))
        throw LIBRPA_RUNTIME_ERROR("Invalid magnetic covariance owner communicator");
    std::vector<int> targets;
    for (int target = owners ? owners->myid : 0; target < mf.get_n_kpoints(); target += stride)
        targets.push_back(target);
    std::exception_ptr first_error;
    int has_error = 0;
#pragma omp parallel for schedule(dynamic) if (targets.size() > 1)
    for (int idx = 0; idx < static_cast<int>(targets.size()); ++idx)
    {
        int failed = 0;
#pragma omp atomic read
        failed = has_error;
        if (failed) continue;
        try
        {
            const int target = targets[idx];
            std::vector<ComplexMatrix> inverse;
            for (int spin = 0; spin < mf.get_n_spins(); ++spin)
            {
                auto c = packed(spin, target);
                const auto adjoint = transpose(c, true);
                const bool rectangular = bands != dimension;
                if (rectangular) c = adjoint * c;
                const auto gram = c;
                std::vector<int> pivot(bands);
                std::vector<std::complex<double>> work(bands);
                int info = 0;
                LapackConnector::getrf(bands, bands, c.c, bands, pivot.data(), info);
                if (!info)
                    LapackConnector::getri(bands, c.c, bands, pivot.data(), work.data(), bands, info);
                if (info)
                    throw LIBRPA_RUNTIME_ERROR("magnetic endpoint weights found a singular KS frame");
                if (rectangular)
                {
                    const auto infinity_norm = [](const ComplexMatrix &matrix)
                    {
                        double result = 0;
                        for (int row = 0; row < matrix.nr; ++row)
                        {
                            double sum = 0;
                            for (int col = 0; col < matrix.nc; ++col)
                                sum += std::abs(matrix(row, col));
                            if (!std::isfinite(sum))
                                return std::numeric_limits<double>::infinity();
                            result = std::max(result, sum);
                        }
                        return result;
                    };
                    const double condition = infinity_norm(gram) * infinity_norm(c);
                    if (!std::isfinite(condition) ||
                        condition * std::numeric_limits<double>::epsilon() > tolerance)
                        throw LIBRPA_RUNTIME_ERROR("magnetic covariance found an ill-conditioned KS frame");
                    // A left inverse recovers the sewing only inside the retained
                    // span. The reconstruction check below must also pass.
                    c = c * adjoint;
                }
                inverse.push_back(std::move(c));
            }
            for (std::size_t operation = 0; operation < context.spin_operations.size(); ++operation)
            {
                const auto &op = context.spin_operations[operation];
                auto source_k = apply_space_group_rotation_to_kpoint(
                    context.rspace_operations.at(op.spatial_id), pbc.kfrac_list[target]);
                if (op.antiunitary) source_k = source_k * -1.0;
                const int source =
                    fold_fractional_kpoint_to_targets(source_k, pbc.kfrac_list, 1e-8).target_k_index;
                if (source < 0)
                    throw LIBRPA_RUNTIME_ERROR(
                        "magnetic endpoint weights require a symmetry-closed k grid");
                auto member = build_symmetry_kspace_operation_member(
                    context, static_cast<int>(op.spatial_id), op.antiunitary, pbc.kfrac_list[target],
                    pbc.kfrac_list[source], lmax);
                member.action_id = operation;
                for (int spin = 0; spin < mf.get_n_spins(); ++spin)
                {
                    ComplexMatrix generated(dimension, bands);
                    if (components == 2)
                    {
                        const std::array<ComplexMatrix, 2> source_c{*mf.find_wfc(spin, 0, source),
                                                                    *mf.find_wfc(spin, 1, source)};
                        const auto rotated = rotate_headwing_spinor_wfc_to_kstar_member(
                            context, member, layouts, atom_nw, pbc.kfrac_list[source], source_c,
                            &pbc.kfrac_list[target]);
                        for (int component = 0; component < 2; ++component)
                            for (int ao = 0; ao < naos; ++ao)
                                for (int band = 0; band < bands; ++band)
                                    generated(component * naos + ao, band) =
                                        rotated[component](band, ao);
                    }
                    else
                        generated =
                            transpose(rotate_headwing_wfc_to_kstar_member(
                                          context, member, layouts, atom_nw, pbc.kfrac_list[source],
                                          *mf.find_wfc(spin, 0, source), &pbc.kfrac_list[target]),
                                      false);
                    const auto sewing = inverse[spin] * generated;
                    const auto metric = transpose(sewing, true) * sewing;
                    // Sewing maps source columns into target rows. B^dagger B acts
                    // on the source only. Report its indices separately from the
                    // energy/occupation commutators, which have one index at each k.
                    struct Peak
                    {
                        double value = 0;
                        int row = -1, col = -1;
                        void record(double x, int i, int j)
                        {
                            if (!std::isfinite(x))
                                throw LIBRPA_RUNTIME_ERROR("magnetic covariance found non-finite residual");
                            if (x > value) *this = {x, i, j};
                        }
                    };
                    Peak span, unitarity, energy, occupation, endpoint;
                    if (bands != dimension)
                    {
                        const auto reconstructed = packed(spin, target) * sewing;
                        double scale = 0;
                        for (int i = 0; i < generated.size; ++i)
                        {
                            span.record(std::abs(reconstructed.c[i] - generated.c[i]),
                                        i / bands, i % bands);
                            scale = std::max(scale, std::abs(generated.c[i]));
                        }
                        if (!(scale > 0))
                            throw LIBRPA_RUNTIME_ERROR("magnetic covariance found a zero KS frame");
                        span.value /= scale;
                    }
                    for (int row = 0; row < bands; ++row)
                        for (int col = 0; col < bands; ++col)
                        {
                            unitarity.record(std::abs(metric(row, col) - (row == col ? 1.0 : 0.0)),
                                             row, col);
                            const double b = std::abs(sewing(row, col));
                            const double et = mf.get_eigenvals()[spin](target, row);
                            const double es = mf.get_eigenvals()[spin](source, col);
                            energy.record(b * std::abs(et - es) /
                                              std::max({1.0, std::abs(et), std::abs(es)}),
                                          row, col);
                            occupation.record(b * mf.get_n_kpoints() *
                                                  std::abs(mf.get_weight()[spin](target, row) -
                                                           mf.get_weight()[spin](source, col)),
                                              row, col);
                            if (!weights.empty())
                                endpoint.record(b * std::abs(weights[spin][target][row] -
                                                             weights[spin][source][col]),
                                                row, col);
                        }
                    const auto residual = std::max({span.value, unitarity.value, energy.value,
                                                    occupation.value, endpoint.value});
                    if (!std::isfinite(residual) || residual > tolerance)
                    {
                        std::ostringstream message;
                        message << "magnetic KS/endpoint-weight covariance failed: k=" << target
                                << ", source=" << source << ", spin=" << spin
                                << ", operation=" << operation << ", residual=" << residual
                                << ", spatial_id=" << op.spatial_id << ", antiunitary=" << op.antiunitary
                                << ", tolerance=" << tolerance;
                        const auto report = [&](const char *name, const Peak &peak, const char *indices)
                        {
                            message << ", " << name << "=" << peak.value;
                            if (peak.value > tolerance)
                                message << " (" << indices << " 1-based: " << peak.row + 1
                                        << "," << peak.col + 1 << ")";
                        };
                        if (bands != dimension) report("span", span, "component-AO/source band");
                        report("unitarity", unitarity, "source/source bands");
                        report("energy", energy, "target/source bands");
                        report("occupation", occupation, "target/source bands");
                        if (!weights.empty()) report("endpoint", endpoint, "target/source bands");
                        throw LIBRPA_RUNTIME_ERROR(message.str());
                    }
                }
            }
        }
        catch (...)
        {
#pragma omp critical(validate_sym_band_weights_err)
            {
                if (!first_error) first_error = std::current_exception();
            }
#pragma omp atomic write
            has_error = 1;
        }
    }
    if (first_error) std::rethrow_exception(first_error);
}

void redistribute_meanfield_eigvecs_kblacs(
    MeanField &mf, const KPointBlacsParallelContext &kblacs_ctxt,
    const ArrayDesc &desc_wfc_src, const ArrayDesc &desc_wfc_dst,
    const std::string &label)
{
    global::profiler.start("redistribute_meanfield_eigvecs_kblacs_opt");
    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR(label + " k-point BLACS context is not initialized");
    if (!desc_wfc_src.is_initialized() || !desc_wfc_dst.is_initialized())
        throw LIBRPA_RUNTIME_ERROR(label + " wave-function descriptors are not initialized");
    if (desc_wfc_src.ictxt() != kblacs_ctxt.blacs_h.ictxt ||
        desc_wfc_dst.ictxt() != kblacs_ctxt.blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR(label + " wave-function descriptors use the wrong BLACS context");

    const int n_spins = mf.get_n_spins();
    const int n_spinor = mf.get_n_spinor();
    const int n_kpoints = mf.get_n_kpoints();
    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    if (n_spins <= 0 || n_spinor <= 0 || n_kpoints <= 0 || n_aos <= 0 ||
        n_states <= 0)
        throw LIBRPA_RUNTIME_ERROR(label + " mean-field dimensions are not initialized");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR(label + " k-point BLACS context has inconsistent dimensions");
    if (desc_wfc_src.m() != n_aos || desc_wfc_src.n() != n_states ||
        desc_wfc_dst.m() != n_aos || desc_wfc_dst.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR(label + " wave-function descriptors have inconsistent dimensions");

    using WfcMap = std::map<int, std::map<int, std::map<int, ComplexMatrix>>>;
    WfcMap wfc_dst;
    std::vector<cplxdb> dummy(1, C_ZERO);
    const std::size_t src_size = static_cast<std::size_t>(desc_wfc_src.m_loc()) *
                                 desc_wfc_src.n_loc();

    for (int ispin = 0; ispin != n_spins; ++ispin)
    {
        for (int ispinor = 0; ispinor != n_spinor; ++ispinor)
        {
            for (const int ik : kblacs_ctxt.kpoints_local())
            {
                const auto *src = mf.find_wfc(ispin, ispinor, ik);
                const int bad_local =
                    (src_size > 0 && src == nullptr) ||
                    (src != nullptr &&
                     (src->nr != desc_wfc_src.n_loc() ||
                      src->nc != desc_wfc_src.m_loc() ||
                      static_cast<std::size_t>(src->size) != src_size));
                int bad = 0;
                MPI_Allreduce(&bad_local, &bad, 1, MPI_INT, MPI_MAX,
                              kblacs_ctxt.comm_blacs_h.comm);
                if (bad)
                    throw LIBRPA_RUNTIME_ERROR(
                        label + " source wave-function block is missing or inconsistent for k-point " +
                        std::to_string(ik));

                ComplexMatrix dst(desc_wfc_dst.n_loc(), desc_wfc_dst.m_loc(), false);
                ScalapackConnector::pgemr2d_f(
                    n_aos, n_states, src == nullptr ? dummy.data() : src->c, 1, 1,
                    desc_wfc_src.desc, dst.c == nullptr ? dummy.data() : dst.c, 1, 1,
                    desc_wfc_dst.desc, kblacs_ctxt.blacs_h.ictxt);
                wfc_dst[ispin][ispinor][ik] = std::move(dst);
            }
        }
    }

    mf.get_eigenvectors().swap(wfc_dst);
    global::ofs_myid << "Redistributed " << label
                     << " eigenvectors into permanent k-BLACS blocks "
                     << "(mb, nb) = (" << desc_wfc_dst.mb() << ", "
                     << desc_wfc_dst.nb() << ")" << std::endl;
    global::profiler.stop("redistribute_meanfield_eigvecs_kblacs_opt");
}

static void collect_Rs(const std::vector<Vector3_Order<int>> &Rs, std::vector<int> &n_Rs_all,
                       std::vector<int> &Rs_all, int &nR_max, const MpiCommHandler &comm_h)
{
    n_Rs_all.resize(comm_h.nprocs);
    for (int pid = 0; pid < comm_h.nprocs; pid++) n_Rs_all[pid] = 0;
    const int n_Rs_this = Rs.size();
    n_Rs_all[comm_h.myid] = n_Rs_this;
    // global::ofs_myid << global::myid_global << " " << global::size_global << std::endl;
    // comm_h.barrier();
    MPI_Allreduce(MPI_IN_PLACE, n_Rs_all.data(), comm_h.nprocs, mpi_datatype<int>::value, MPI_SUM, comm_h.comm);
    nR_max = *std::max_element(n_Rs_all.cbegin(), n_Rs_all.cend());
    Rs_all.resize(3 * nR_max * comm_h.nprocs);
    for (int iR = 0; iR < n_Rs_this; iR++)
    {
        Rs_all[comm_h.myid * nR_max * 3 + iR * 3] = Rs[iR].x;
        Rs_all[comm_h.myid * nR_max * 3 + iR * 3 + 1] = Rs[iR].y;
        Rs_all[comm_h.myid * nR_max * 3 + iR * 3 + 2] = Rs[iR].z;
    }
    MPI_Allreduce(MPI_IN_PLACE, Rs_all.data(), comm_h.nprocs * nR_max * 3, mpi_datatype<int>::value, MPI_SUM, comm_h.comm);
}

static void check_same_imagtimes(const std::vector<double> &imagtimes,
                                 const MpiCommHandler &comm_h)
{
    const int n_tau = imagtimes.size();
    int n_tau_min = 0, n_tau_max = 0;
    MPI_Allreduce(&n_tau, &n_tau_min, 1, mpi_datatype<int>::value, MPI_MIN, comm_h.comm);
    MPI_Allreduce(&n_tau, &n_tau_max, 1, mpi_datatype<int>::value, MPI_MAX, comm_h.comm);
    if (n_tau_min != n_tau_max)
        throw LIBRPA_RUNTIME_ERROR("imaginary-time lists differ in k-point BLACS context");
    if (n_tau == 0) return;

    std::vector<double> imagtimes_all(n_tau * comm_h.nprocs);
    MPI_Allgather(imagtimes.data(), n_tau, mpi_datatype<double>::value,
                  imagtimes_all.data(), n_tau, mpi_datatype<double>::value, comm_h.comm);
    for (int pid = 0; pid != comm_h.nprocs; ++pid)
    {
        for (int it = 0; it != n_tau; ++it)
        {
            if (imagtimes_all[pid * n_tau + it] != imagtimes[it])
                throw LIBRPA_RUNTIME_ERROR("imaginary-time lists differ in k-point BLACS context");
        }
    }
}

static std::vector<const SymmetryKAtomRotation*> build_rotations_by_from(
    const SymmetryKStarMember &member, const std::size_t n_atoms)
{
    std::vector<const SymmetryKAtomRotation*> rotations(n_atoms, nullptr);
    for (const auto &rotation : member.atom_rotations)
    {
        if (rotation.atom_from < 0 || rotation.atom_from >= static_cast<int>(n_atoms))
        {
            throw LIBRPA_RUNTIME_ERROR("k-star atom rotation source is out of range");
        }
        rotations[static_cast<std::size_t>(rotation.atom_from)] = &rotation;
    }
    for (const auto *rotation : rotations)
    {
        if (rotation == nullptr)
        {
            throw LIBRPA_RUNTIME_ERROR("k-star atom rotations do not cover every atom");
        }
    }
    return rotations;
}

static std::unordered_map<int, std::vector<atpair_t>> build_source_pair_requests(
    const std::unordered_map<int, std::set<atpair_t>> &target_pairs,
    const SymmetryKStarMember &member,
    const std::size_t n_atoms)
{
    const auto rotations = build_rotations_by_from(member, n_atoms);
    std::unordered_map<int, std::vector<atpair_t>> requests;
    for (const auto &[pid, pairs] : target_pairs)
    {
        std::set<atpair_t> source_pairs;
        for (const auto &pair : pairs)
        {
            const auto *rot_i = rotations.at(static_cast<std::size_t>(pair.first));
            const auto *rot_j = rotations.at(static_cast<std::size_t>(pair.second));
            source_pairs.insert({static_cast<atom_t>(rot_i->atom_to),
                                 static_cast<atom_t>(rot_j->atom_to)});
        }
        requests[pid] = std::vector<atpair_t>(source_pairs.cbegin(), source_pairs.cend());
    }
    return requests;
}

static ComplexMatrix matz_to_complex_matrix(const Matz &mat)
{
    ComplexMatrix block(mat.nr(), mat.nc());
    for (int i = 0; i != mat.nr(); ++i)
    {
        for (int j = 0; j != mat.nc(); ++j)
        {
            block(i, j) = mat(i, j);
        }
    }
    return block;
}

// For C_bz = C_ibz M, the product C^T f C* transforms as M^T D M*.
// An antiunitary operation conjugates this entire product.
static symmetry_atom_block_matrix_map_t rotate_wfc_product_blocks(
    const SymmetryContext &ctx,
    const std::vector<SpeciesBasisLayout> &layouts,
    const SymmetryKStarMember &member,
    const symmetry_atom_block_matrix_map_t &source_blocks,
    const std::map<atom_t, size_t> &atom_nbasis,
    const Vector3_Order<double> &k_ibz,
    const std::set<atpair_t> *target_pairs,
    const Vector3_Order<double> *k_bz_target)
{
    const auto rotation = build_symmetry_kspace_rotation_matrix(
        ctx, layouts, member, atom_nbasis, k_ibz, member.time_reversal, k_bz_target);
    std::vector<int> offsets(atom_nbasis.size() + 1, 0);
    for (std::size_t atom = 0; atom != atom_nbasis.size(); ++atom)
        offsets[atom + 1] = offsets[atom] + static_cast<int>(atom_nbasis.at(static_cast<atom_t>(atom)));

    std::vector<const SymmetryKAtomRotation *> by_from(atom_nbasis.size(), nullptr);
    for (const auto &atom_rotation : member.atom_rotations)
    {
        if (atom_rotation.atom_from < 0
            || atom_rotation.atom_from >= static_cast<int>(atom_nbasis.size()))
            throw LIBRPA_RUNTIME_ERROR("k-star density restore has an invalid atom map");
        by_from[static_cast<std::size_t>(atom_rotation.atom_from)] = &atom_rotation;
    }

    const auto get_source_block = [&source_blocks](const atom_t atom_i, const atom_t atom_j) {
        const auto row_iter = source_blocks.find(atom_i);
        if (row_iter != source_blocks.end())
        {
            const auto col_iter = row_iter->second.find(atom_j);
            if (col_iter != row_iter->second.end()) return col_iter->second;
        }
        const auto col_iter = source_blocks.find(atom_j);
        if (col_iter != source_blocks.end())
        {
            const auto row_iter = col_iter->second.find(atom_i);
            if (row_iter != col_iter->second.end()) return transpose(row_iter->second, true);
        }
        throw LIBRPA_RUNTIME_ERROR("missing atom block while restoring a wavefunction product");
    };

    symmetry_atom_block_matrix_map_t rotated;
    for (std::size_t atom_i = 0; atom_i != atom_nbasis.size(); ++atom_i)
    {
        const auto *rotation_i = by_from[atom_i];
        if (rotation_i == nullptr) throw LIBRPA_RUNTIME_ERROR("incomplete k-star atom map");
        const auto source_i = static_cast<atom_t>(rotation_i->atom_to);
        const int row_i = offsets.at(static_cast<std::size_t>(source_i));
        const int col_i = offsets.at(atom_i);
        const int n_i = static_cast<int>(atom_nbasis.at(static_cast<atom_t>(atom_i)));
        const int n_source_i = static_cast<int>(atom_nbasis.at(source_i));
        ComplexMatrix M_i(n_source_i, n_i);
        for (int i = 0; i != n_source_i; ++i)
            for (int j = 0; j != n_i; ++j)
                M_i(i, j) = rotation(row_i + i, col_i + j);

        for (std::size_t atom_j = 0; atom_j != atom_nbasis.size(); ++atom_j)
        {
            const atpair_t pair{static_cast<atom_t>(atom_i), static_cast<atom_t>(atom_j)};
            if (target_pairs != nullptr && target_pairs->count(pair) == 0) continue;
            const auto *rotation_j = by_from[atom_j];
            if (rotation_j == nullptr) throw LIBRPA_RUNTIME_ERROR("incomplete k-star atom map");
            const auto source_j = static_cast<atom_t>(rotation_j->atom_to);
            const int row_j = offsets.at(static_cast<std::size_t>(source_j));
            const int col_j = offsets.at(atom_j);
            const int n_j = static_cast<int>(atom_nbasis.at(static_cast<atom_t>(atom_j)));
            const int n_source_j = static_cast<int>(atom_nbasis.at(source_j));
            ComplexMatrix M_j(n_source_j, n_j);
            for (int i = 0; i != n_source_j; ++i)
                for (int j = 0; j != n_j; ++j)
                    M_j(i, j) = rotation(row_j + i, col_j + j);

            const auto source = get_source_block(source_i, source_j);
            ComplexMatrix transformed;
            if (member.time_reversal)
                transformed = transpose(M_i, true) * conj(source) * M_j;
            else
                transformed = transpose(M_i, false) * source * conj(M_j);
            rotated[static_cast<atom_t>(atom_i)][static_cast<atom_t>(atom_j)] =
                std::move(transformed);
        }
    }
    return rotated;
}

static Matz complex_matrix_to_colmajor_matz(const ComplexMatrix &block)
{
    Matz mat(block.nr, block.nc, MAJOR::COL);
    for (int i = 0; i != block.nr; ++i)
    {
        for (int j = 0; j != block.nc; ++j)
        {
            mat(i, j) = block(i, j);
        }
    }
    return mat;
}

struct WfcGemmWorkspace
{
    ArrayDesc desc_wfc_compute;
    ArrayDesc desc_out_opt;
    Matz out_opt;
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    std::optional<ddla::vector<cplxdb>> bra, ket, product;
    std::optional<std::array<int, 3>> bra_key;
#endif

    // End the GEMM stage before host Fourier/rotation workspaces are created.
    // Keeping device matrices through those stages would raise combined peak storage.
    void release_device_buffers()
    {
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        if (bra) ddla::DDLA_CHECK(ddla::ddlaSetDevice(bra->handle()));
        if (bra) bra->reset();
        if (ket) ket->reset();
        if (product) product->reset();
        bra.reset();
        ket.reset();
        product.reset();
        bra_key.reset();
#endif
    }
};

static void check_wfc_gemm_context(const ArrayDesc &desc_wfc, const ArrayDesc &desc_out,
                                   const BlacsCtxtHandler &blacs_h)
{
    if (!blacs_h.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("active BLACS context is not initialized");
    if (!desc_wfc.is_initialized() || !desc_out.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm descriptors are not initialized");
    if (desc_wfc.ictxt() != blacs_h.ictxt || desc_out.ictxt() != blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm descriptors must use the active k-point BLACS context");
}

static WfcGemmWorkspace create_wfc_gemm_workspace(const ArrayDesc &desc_wfc,
                                                  const ArrayDesc &desc_out,
                                                  const BlacsCtxtHandler &blacs_h)
{
    check_wfc_gemm_context(desc_wfc, desc_out, blacs_h);

    WfcGemmWorkspace workspace;
    // Keep an equivalent mutable descriptor for DDLA metadata. The matrix data
    // itself stays in MeanField and is consumed directly.
    workspace.desc_wfc_compute = ArrayDesc(blacs_h);
    workspace.desc_wfc_compute.init(
        desc_wfc.m(), desc_wfc.n(), desc_wfc.mb(), desc_wfc.nb(),
        desc_wfc.irsrc(), desc_wfc.icsrc());
    workspace.desc_out_opt = ArrayDesc(blacs_h);
    workspace.desc_out_opt.init(desc_out.m(), desc_out.n(),
                                desc_wfc.mb(), desc_wfc.mb(),
                                desc_out.irsrc(), desc_out.icsrc());
    workspace.out_opt.resize(workspace.desc_out_opt.m_loc(),
                             workspace.desc_out_opt.n_loc(), MAJOR::COL);
    return workspace;
}

static void pgemm_wfc_scaled_wfc_h(const int n_aos, const int n_cols,
                                   const cplxdb *wfc_bra_ptr,
                                   const cplxdb *scaled_wfc_ket_ptr,
                                   const std::array<int, 3> &immutable_bra_key,
                                   const ArrayDesc &desc_wfc,
                                   WfcGemmWorkspace &workspace,
                                   Matz &out, const ArrayDesc &desc_out,
                                   const BlacsCtxtHandler &blacs_h)
{
    global::profiler.start(__FUNCTION__, LIBRPA_VERBOSE_DEBUG);
    check_wfc_gemm_context(desc_wfc, desc_out, blacs_h);
    if (n_aos != desc_wfc.m() || n_aos != desc_out.m() || n_aos != desc_out.n())
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm matrix dimensions are inconsistent");
    if (n_cols < 0 || n_cols > desc_wfc.n())
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm column count is inconsistent with descriptor");
    if (!workspace.desc_wfc_compute.is_initialized() || !workspace.desc_out_opt.is_initialized() ||
        workspace.desc_wfc_compute.ictxt() != blacs_h.ictxt ||
        workspace.desc_out_opt.ictxt() != blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm workspace is not initialized on the active k-point BLACS context");
    if (workspace.desc_wfc_compute.m() != desc_wfc.m() ||
        workspace.desc_wfc_compute.n() != desc_wfc.n() ||
        workspace.desc_out_opt.m() != desc_out.m() ||
        workspace.desc_out_opt.n() != desc_out.n() ||
        workspace.desc_wfc_compute.mb() != desc_wfc.mb() ||
        workspace.desc_wfc_compute.nb() != desc_wfc.nb() ||
        workspace.desc_wfc_compute.irsrc() != desc_wfc.irsrc() ||
        workspace.desc_wfc_compute.icsrc() != desc_wfc.icsrc())
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm workspace layout differs from stored eigenvectors");

    std::vector<cplxdb> dummy(1, C_ZERO);
    const cplxdb *wfc_bra = wfc_bra_ptr == nullptr ? dummy.data() : wfc_bra_ptr;
    const cplxdb *scaled_wfc_ket =
        scaled_wfc_ket_ptr == nullptr ? dummy.data() : scaled_wfc_ket_ptr;
    cplxdb *out_opt = workspace.out_opt.ptr() == nullptr
                          ? dummy.data()
                          : workspace.out_opt.ptr();

#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    auto &blacs_h_nc = const_cast<BlacsCtxtHandler &>(blacs_h);
    if (blacs_h_nc.ddla_handle == nullptr)
        blacs_h_nc.init_ddla_handle();
    workspace.desc_wfc_compute.set_ddla_handle(blacs_h_nc.ddla_handle);
    workspace.desc_out_opt.set_ddla_handle(blacs_h_nc.ddla_handle);

    auto handle = blacs_h_nc.ddla_handle;
    // LibRI GPU contractions can change the calling thread's current device.
    // Re-select the device owning this BLACS handle before using its stream.
    ddla::DDLA_CHECK(ddla::ddlaSetDevice(handle));
    const size_t size_ab = static_cast<size_t>(workspace.desc_wfc_compute.m_loc()) *
                           workspace.desc_wfc_compute.n_loc();
    const size_t size_c  = static_cast<size_t>(workspace.desc_out_opt.m_loc()) *
                           workspace.desc_out_opt.n_loc();
    const size_t alloc_size_ab = std::max<size_t>(size_ab, 1);
    const size_t alloc_size_c = std::max<size_t>(size_c, 1);
    if (workspace.bra && workspace.bra->handle() != handle)
        throw LIBRPA_RUNTIME_ERROR("WFC workspace belongs to a different DDLA handle");
    if (!workspace.bra)
    {
        workspace.bra.emplace(handle, alloc_size_ab);
        workspace.ket.emplace(handle, alloc_size_ab);
        workspace.product.emplace(handle, alloc_size_c);
    }
    auto *d_A = workspace.bra->data();
    auto *d_B = workspace.ket->data();
    auto *d_C = workspace.product->data();
    if (size_ab > 0)
    {
        // The owning operation reads a const MeanField throughout this stage.
        // The key is (spin, bra component, k), including immutable zero stand-ins;
        // a reusable raw pointer to a mutable scaled buffer is never a cache key.
        if (workspace.bra_key != immutable_bra_key)
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, d_A, wfc_bra, size_ab * sizeof(cplxdb)));
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, d_B, scaled_wfc_ket, size_ab * sizeof(cplxdb)));
    }
    workspace.bra_key = immutable_bra_key;
    ddla::pgemm(handle, 'N', 'C', n_aos, n_aos, n_cols, C_ONE,
                d_A, workspace.desc_wfc_compute.desc,
                d_B, workspace.desc_wfc_compute.desc,
                C_ZERO, d_C, workspace.desc_out_opt.desc);
    if (size_c > 0)
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, out_opt, d_C, size_c * sizeof(cplxdb)));
    ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
#else
    (void)immutable_bra_key;
    global::profiler.start("pgemm_entry_wait", LIBRPA_VERBOSE_DEBUG);
    if (blacs_h.nprocs > 1) blacs_h.barrier();
    global::profiler.stop("pgemm_entry_wait");
    global::profiler.start("pgemm", LIBRPA_VERBOSE_DEBUG);
    if (blacs_h.nprocs == 1)
    {
        if (n_aos > 0 && n_cols > 0)
            LapackConnector::gemm_f('N', 'C', n_aos, n_aos, n_cols, C_ONE,
                                    wfc_bra, workspace.desc_wfc_compute.lld(),
                                    scaled_wfc_ket, workspace.desc_wfc_compute.lld(),
                                    C_ZERO, out_opt, workspace.desc_out_opt.lld());
        else if (n_aos > 0)
            std::fill_n(out_opt, static_cast<std::size_t>(workspace.desc_out_opt.lld()) * n_aos, C_ZERO);
    }
    else
    {
        ScalapackConnector::pgemm_f('N', 'C', n_aos, n_aos, n_cols, C_ONE,
                                    wfc_bra, 1, 1,
                                    workspace.desc_wfc_compute.desc,
                                    scaled_wfc_ket, 1, 1,
                                    workspace.desc_wfc_compute.desc,
                                    C_ZERO, out_opt, 1, 1,
                                    workspace.desc_out_opt.desc);
    }
    global::profiler.stop("pgemm");
    global::profiler.start("pgemm_exit_wait", LIBRPA_VERBOSE_DEBUG);
    if (blacs_h.nprocs > 1) blacs_h.barrier();
    global::profiler.stop("pgemm_exit_wait");
#endif
    global::profiler.start("pgemr2d", LIBRPA_VERBOSE_DEBUG);
    if (blacs_h.nprocs == 1 &&
        workspace.desc_out_opt.m_loc() == desc_out.m_loc() &&
        workspace.desc_out_opt.n_loc() == desc_out.n_loc() &&
        workspace.desc_out_opt.lld() == desc_out.lld())
    {
        const std::size_t copy_elems =
            static_cast<std::size_t>(desc_out.m_loc()) * desc_out.n_loc();
        if (copy_elems > 0 && out.ptr() != nullptr)
            std::memcpy(out.ptr(), out_opt, copy_elems * sizeof(cplxdb));
    }
    else
    {
        ScalapackConnector::pgemr2d_f(n_aos, n_aos,
                                      out_opt, 1, 1,
                                      workspace.desc_out_opt.desc,
                                      out.ptr() == nullptr ? dummy.data() : out.ptr(),
                                      1, 1, desc_out.desc,
                                      blacs_h.ictxt);
    }
    global::profiler.stop("pgemr2d");
    global::profiler.start("pgemr2d_exit_wait", LIBRPA_VERBOSE_DEBUG);
    if (blacs_h.nprocs > 1) blacs_h.barrier();
    global::profiler.stop("pgemr2d_exit_wait");
    global::profiler.stop(__FUNCTION__);
}

// A k-point communicator of size one can still own only a BLACS slice
// of each matrix. Transform that slice without gathering full AO matrices.
static std::optional<std::array<int, 3>> local_mesh(
    const MpiCommHandler &comm, const std::vector<Vector3_Order<double>> &ks,
    const std::vector<Vector3_Order<int>> &rs, int nk)
{
    if (comm.nprocs != 1 || nk <= 1 || ks.size() != rs.size() ||
        ks.size() != static_cast<std::size_t>(nk) ||
        std::set<Vector3_Order<int>>(rs.begin(), rs.end()).size() != rs.size())
        return std::nullopt;
    return SpatialFFT::mesh_period(ks);
}

// The rank-local contribution to one owner's R blocks is a rectangular
// sum. Zero filling costs a full FFT for each owner. On 8^3 the 128x128
// sum beat GEMM at 1, 4 and 7 threads, whereas 64x64 did not consistently.
static void project_k_slice(const std::vector<Vector3_Order<double>> &ks,
                            const std::vector<int> &iks, const int *coordinates, int nr,
                            const Matz &kmat, Matz &rmat, MAJOR layout,
                            const std::map<Vector3_Order<int>, std::vector<cplxdb>> &tetra_weights = {})
{
    const int nk = static_cast<int>(iks.size());
    const bool interleaved = layout == MAJOR::ROW;
    const int elements = interleaved ? kmat.nc() : kmat.nr();
    if (!elements || !nk)
    {
        rmat = C_ZERO;
        return;
    }
    const std::size_t pairs = iks.size() * nr;
    if (tetra_weights.empty() && pairs >= 32 * ks.size())
    {
        if (const std::optional<std::array<int, 3>> period = SpatialFFT::mesh_period(ks))
        {
            std::vector<Vector3_Order<double>> local;
            std::vector<Vector3_Order<int>> cells;
            for (int ik : iks) local.push_back(ks[ik]);
            for (int i = 0; i < nr; ++i)
                cells.emplace_back(coordinates[3*i], coordinates[3*i+1], coordinates[3*i+2]);
            SpatialFFT fft(SpatialFFT::Kind::q_to_r, *period, Matrix3::IDENTITY, local);
            const double scale = ks.size();
            const std::string fft_timer = interleaved
                ? "project_k_slice_fft_interleaved"
                : "project_k_slice_fft_contiguous";
            global::profiler.start(fft_timer);
            if (interleaved)
                fft.q_to_r_interleaved(cells, kmat.ptr(), rmat.ptr(), elements, scale);
            else
            {
                std::vector<SpatialFFT::QSource> src;
                std::vector<cplxdb *> dst;
                for (std::size_t i = 0; i < iks.size(); ++i)
                    src.push_back({kmat.ptr() + i * elements, false});
                for (std::size_t i = 0; i < cells.size(); ++i)
                    dst.push_back(rmat.ptr() + i * elements);
                fft.q_to_r(cells, src, dst, elements, scale);
            }
            global::profiler.stop(fft_timer);
            return;
        }
    }

    Matz phases(nk, nr, layout);
#pragma omp parallel for schedule(static) if (pairs > 4096)
    for (int ir = 0; ir < nr; ++ir)
    {
        const int *r = coordinates + 3 * ir;
        if (!tetra_weights.empty())
        {
            const auto &weights = tetra_weights.at({r[0], r[1], r[2]});
            for (int ik = 0; ik < nk; ++ik)
                phases(ik, ir) = weights[iks[ik]] * static_cast<double>(ks.size());
            continue;
        }
        for (int ik = 0; ik < nk; ++ik)
        {
            const Vector3_Order<double> &k = ks[iks[ik]];
            const double angle = -(k.x * r[0] + k.y * r[1] + k.z * r[2]) * TWO_PI;
            phases(ik, ir) = cplxdb{std::cos(angle), std::sin(angle)};
        }
    }
    if (interleaved)
        LapackConnector::gemm_f('N', 'N', nr, elements, nk, C_ONE, phases.ptr(), nr,
                                kmat.ptr(), nk, C_ZERO, rmat.ptr(), nr);
    else
        LapackConnector::gemm_f('N', 'N', elements, nr, nk, C_ONE, kmat.ptr(), elements,
                                phases.ptr(), nk, C_ZERO, rmat.ptr(), elements);
}

std::map<Vector3_Order<int>, ComplexMatrix> get_dmat_cplx_Rs_kpara(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf, const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::vector<Vector3_Order<int>>& Rs, const MpiCommHandler &comm_h)
{
    global::profiler.start(__FUNCTION__);
    std::map<Vector3_Order<int>, ComplexMatrix> dmat_local;

    // Collect Rs requested by each process
    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, comm_h);
    // global::ofs_myid << "get_dmat_cplx_Rs_kpara nRs_all " << n_Rs_all << std::endl;

    const int n_aos = mf.get_n_aos();
    const size_t size = n_aos * n_aos;

    const auto iks_local = mf.get_iks_local();
    // global::ofs_myid << "iks_local " << iks_local << std::endl;
    const int nk_local = iks_local.size();
    // Check if there is duplicate k-point data
    int nk_local_sum;
    MPI_Allreduce(&nk_local, &nk_local_sum, 1, MPI_INT, MPI_SUM, comm_h.comm);
    if (nk_local_sum > mf.get_n_kpoints())
        throw LIBRPA_RUNTIME_ERROR("found duplicated k-point eigenvectors data");
    else if (nk_local_sum < mf.get_n_kpoints())
        throw LIBRPA_RUNTIME_ERROR("missing k-point eigenvectors data");

    if (local_mesh(comm_h, kfrac_list, Rs, nk_local))
    {
        std::map<Vector3_Order<int>, ComplexMatrix> result =
            mf.get_dmat_cplx_Rs(ispin, ispinor_bra, ispinor_ket, kfrac_list, Rs);
        global::profiler.stop(__FUNCTION__);
        return result;
    }

    Matz kmat(size, nk_local, MAJOR::COL);
    Matz rmat(size, nR_max, MAJOR::COL);

    // NOTE: Support dimension (number of basis) up to 46300 (Gamma-only) or 1930 (k 8x8x8) due to range of int of axpy.
    //       Need division into batches for larger system, particularly for memory consideration
    for (int ik_local = 0; ik_local < nk_local; ik_local++)
    {
        const auto dmat_k = mf.get_dmat_cplx(ispin, ispinor_bra, ispinor_ket, iks_local[ik_local]);
        memcpy(kmat.ptr() + size * ik_local, dmat_k.c, size * sizeof(Matz::type));
    }

    for (int pid = 0; pid < comm_h.nprocs; pid++)
    {
        const auto nR_this = n_Rs_all[pid];
        // NOTE: MPI_Reduce requires all processes use the same sendcount, but rmat is simply zero where nk_local == 0.
        const size_t count = size * nR_this;
        // global::ofs_myid << "get_dmat_cplx_Rs_kpara pid " << pid << " nR_this " << nR_this << " count " << count << " matsize " << rmat.size() << std::endl;

        if (nR_this < 1) continue;
        project_k_slice(kfrac_list, iks_local, Rs_all.data() + pid * nR_max * 3,
                        nR_this, kmat, rmat, MAJOR::COL);
        if (comm_h.myid == pid)
        {
            MPI_Reduce(MPI_IN_PLACE, rmat.ptr(), count, mpi_datatype<Matz::type>::value, MPI_SUM, pid, comm_h.comm);
            for (int iR = 0; iR < nR_this; iR++)
            {
                const int index = pid * nR_max * 3 + iR * 3;
                ComplexMatrix m(n_aos, n_aos);
                memcpy(m.c, rmat.ptr() + size * iR, size * sizeof(Matz::type));
                Vector3_Order<int> R{Rs_all[index], Rs_all[index+1], Rs_all[index+2]};
                // global::ofs_myid << "iR " << iR << " R " << R << std::endl;
                dmat_local.emplace(R, std::move(m));
            }
        }
        else
        {
            MPI_Reduce(rmat.ptr(), rmat.ptr(), count, mpi_datatype<cplxdb>::value, MPI_SUM, pid, comm_h.comm);
        }
        comm_h.barrier(); // May try out non-blocking later
    }

    global::profiler.stop(__FUNCTION__);
    return dmat_local;
}

std::map<Vector3_Order<int>, ComplexMatrix> get_dmat_cplx_Rs_kpara(
    int ispin, const MeanField &mf, const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::vector<Vector3_Order<int>>& Rs, const MpiCommHandler &comm_h)
{
    return get_dmat_cplx_Rs_kpara(ispin, 0, 0, mf, kfrac_list, Rs, comm_h);
}

std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> get_gf_cplx_imagtimes_Rs_kpara(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf, const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs, const MpiCommHandler &comm_h, const std::vector<bool> &band_mask)
{
    std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> gf;

    // Collect Rs requested by each process
    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, comm_h);
    // global::ofs_myid << "get_gf_cplx_imagtimes_Rs_kpara nRs_all " << n_Rs_all << std::endl;

    const int n_aos = mf.get_n_aos();
    const size_t size = n_aos * n_aos;

    const auto iks_local = mf.get_iks_local();
    // global::ofs_myid << "iks_local " << iks_local << std::endl;
    // Check if there is duplicate k-point data
    const int nk_local = iks_local.size();
    int nk_local_sum;
    MPI_Allreduce(&nk_local, &nk_local_sum, 1, MPI_INT, MPI_SUM, comm_h.comm);
    if (nk_local_sum > mf.get_n_kpoints())
        throw LIBRPA_RUNTIME_ERROR("found duplicated k-point eigenvectors data");
    else if (nk_local_sum < mf.get_n_kpoints())
        throw LIBRPA_RUNTIME_ERROR("missing k-point eigenvectors data");

    if (local_mesh(comm_h, kfrac_list, Rs, nk_local))
        return mf.get_gf_cplx_imagtimes_Rs(ispin, ispinor_bra, ispinor_ket, kfrac_list,
                                           imagtimes, Rs, band_mask);

    // Each rank projects its local k slice for every destination rank.
    std::map<Vector3_Order<int>, std::vector<cplxdb>> tetra_weights;
    if (mf.get_fermi_dirac_reference().enabled && tetrahedron_source_g_requested())
        for (int pid = 0; pid < comm_h.nprocs; ++pid)
            for (int iR = 0; iR < n_Rs_all[pid]; ++iR)
            {
                const auto r = Rs_all.data() + (pid * nR_max + iR) * 3;
                const Vector3_Order<int> R{r[0], r[1], r[2]};
                if (!tetra_weights.count(R))
                    tetra_weights.emplace(R, build_tetrahedron_fourier_weights(kfrac_list, R));
            }

    Matz kmat(size, nk_local, MAJOR::COL);
    Matz rmat(size, nR_max, MAJOR::COL);

    for (auto tau: imagtimes)
    {
        std::map<Vector3_Order<int>, ComplexMatrix> gf_tau;
        // TODO: this part is the same as denstiy matrix calculation, so it may be extracted to a common function
        for (int ik_local = 0; ik_local < nk_local; ik_local++)
        {
            const auto dmat_k = mf.get_gf_cplx_imagtime(ispin, ispinor_bra, ispinor_ket, iks_local[ik_local], tau, band_mask);
            memcpy(kmat.ptr() + size * ik_local, dmat_k.c, size * sizeof(Matz::type));
        }

        for (int pid = 0; pid < comm_h.nprocs; pid++)
        {
            const auto nR_this = n_Rs_all[pid];
            // NOTE: MPI_Reduce requires all processes use the same sendcount, but rmat is simply zero where nk_local == 0.
            const size_t count = size * nR_this;
            // global::ofs_myid << "get_dmat_cplx_Rs_kpara pid " << pid << " nR_this " << nR_this << " count " << count << " matsize " << rmat.size() << std::endl;

            if (nR_this < 1) continue;
            project_k_slice(kfrac_list, iks_local, Rs_all.data() + pid * nR_max * 3,
                            nR_this, kmat, rmat, MAJOR::COL, tetra_weights);
            if (comm_h.myid == pid)
            {
                MPI_Reduce(MPI_IN_PLACE, rmat.ptr(), count, mpi_datatype<cplxdb>::value, MPI_SUM, pid, comm_h.comm);
                for (int iR = 0; iR < nR_this; iR++)
                {
                    const auto R_this = Rs_all.data() + pid * nR_max * 3 + iR * 3;
                    ComplexMatrix m(n_aos, n_aos);
                    memcpy(m.c, rmat.ptr() + size * iR, size * sizeof(cplxdb));
                    Vector3_Order<int> R{R_this[0], R_this[1], R_this[2]};
                    gf_tau.emplace(R, std::move(m));
                }
            }
            else
            {
                MPI_Reduce(rmat.ptr(), rmat.ptr(), count, mpi_datatype<cplxdb>::value, MPI_SUM, pid, comm_h.comm);
            }
            comm_h.barrier(); // May try out non-blocking later
        }
        gf.emplace(tau, std::move(gf_tau));
    }

    return gf;
}

std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> get_gf_cplx_imagtimes_Rs_kpara(
    int ispin, const MeanField &mf, const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs, const MpiCommHandler &comm_h, const std::vector<bool> &band_mask)
{
    return get_gf_cplx_imagtimes_Rs_kpara(ispin, 0, 0, mf, kfrac_list, imagtimes, Rs, comm_h, band_mask);
}

static void transform_blacs_slice(SpatialFFT &fft, const std::vector<int> &iks,
                                  const std::vector<Vector3_Order<int>> &rs,
                                  std::map<Vector3_Order<int>, Matz> &blocks,
                                  std::size_t elements)
{
    if (!elements) return;
    std::vector<SpatialFFT::QSource> src(iks.size());
    std::vector<cplxdb *> dst;
    for (std::size_t i = 0; i < rs.size(); ++i)
    {
        cplxdb *data = blocks.at(rs[i]).ptr();
        src.at(iks[i]) = {data, false};
        dst.push_back(data);
    }
    // Occupation weights already include 1/Nk.
    fft.q_to_r(rs, src, dst, elements, iks.size());
}

std::map<Vector3_Order<int>, Matz> get_dmat_cplx_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm)
{
    global::profiler.start(__FUNCTION__);

    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("density-matrix descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and density-matrix descriptors must use the same BLACS context");

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<Vector3_Order<int>, Matz> dmat_Rs;
    for (const auto &R: Rs)
    {
        dmat_Rs.emplace(R, Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL));
    }
    if (nR_max == 0)
    {
        global::profiler.stop(__FUNCTION__);
        return dmat_Rs;
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    const size_t dm_size_loc = static_cast<size_t>(desc_dm.m_loc()) * desc_dm.n_loc();
    if (dm_size_loc > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("local density-matrix block is too large for MPI collectives");
    const int n_elem = static_cast<int>(dm_size_loc);

    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    Matz dmat_k(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");
    const std::optional<std::array<int, 3>> period =
        local_mesh(kblacs_ctxt.comm_kpoint_h, kfrac_list, Rs, nk_local);
    std::optional<SpatialFFT> fft;
    if (period) fft.emplace(SpatialFFT::Kind::q_to_r, *period, Matrix3::IDENTITY, kfrac_list);
    Matz kmat;
    if (!fft) kmat.resize(nk_local, n_elem, MAJOR::COL);

    const double occ_thres = mf.density_weight_cutoff();
    const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
    for (int ik_local = 0; ik_local != nk_local; ++ik_local)
    {
        const int ik = iks_local[ik_local];
        const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
        const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
        if ((wfc_bra == nullptr || wfc_ket == nullptr) && wfc_size_loc > 0)
            throw LIBRPA_RUNTIME_ERROR("missing local wave-function block for k-point " +
                                      std::to_string(ik));
        if (wfc_size_loc > 0 && wfc_bra != nullptr &&
            static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
            throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
        if (wfc_size_loc > 0 && wfc_ket != nullptr &&
            static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
            throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

        int nocc = 0;
        std::vector<double> weights;
        weights.reserve(n_states);
        for (; nocc != n_states; ++nocc)
        {
            const double weight = mf.get_weight()[ispin](ik, nocc) * scale_spin;
            if (weight < occ_thres) break;
            weights.push_back(weight);
        }

        scaled_wfc_ket = C_ZERO;
        if (wfc_ket != nullptr && wfc_size_loc > 0)
            std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c, wfc_size_loc * sizeof(cplxdb));
        const int wfc_m_loc = desc_wfc.m_loc();
        std::vector<char> scale_wfc_col(desc_wfc.n_loc(), false);
        std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 1.0);
        for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
        {
            const int jglob = desc_wfc.indx_l2g_c(jloc);
            if (jglob < 0 || jglob >= nocc) continue;
            scale_wfc_col[jloc] = true;
            wfc_col_scale[jloc] = weights[jglob];
        }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
        for (size_t i = 0; i < wfc_size_loc; ++i)
        {
            const int jloc = static_cast<int>(i / wfc_m_loc);
            if (scale_wfc_col[jloc])
                scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
        }

        dmat_k = C_ZERO;
        if (nocc > 0)
        {
            const cplxdb *wfc_bra_ptr = wfc_bra == nullptr ? dummy.data() : wfc_bra->c;
            pgemm_wfc_scaled_wfc_h(n_aos, nocc, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                   {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                   dmat_k, desc_dm,
                                   kblacs_ctxt.blacs_h);
        }
        if (fft)
        {
            if (n_elem) std::copy_n(dmat_k.ptr(), n_elem, dmat_Rs.at(Rs[ik_local]).ptr());
        }
        else
        {
#pragma omp parallel for schedule(static) if (n_elem > 4096)
            for (int i = 0; i != n_elem; ++i)
                kmat.ptr()[ik_local + static_cast<size_t>(i) * nk_local] = dmat_k.ptr()[i];
        }
    }

    wfc_gemm_workspace.release_device_buffers();
    if (fft)
    {
        transform_blacs_slice(*fft, iks_local, Rs, dmat_Rs, n_elem);
        global::profiler.stop(__FUNCTION__);
        return dmat_Rs;
    }
    for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
    {
        const int nR_this = n_Rs_all[pid];
        if (nR_this < 1) continue;

        Matz rmat(nR_this, n_elem, MAJOR::COL);
        project_k_slice(kfrac_list, iks_local, Rs_all.data() + pid * nR_max * 3,
                        nR_this, kmat, rmat, MAJOR::ROW);
        const size_t count = static_cast<size_t>(nR_this) * n_elem;
        if (count > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw LIBRPA_RUNTIME_ERROR("local density-matrix Fourier block is too large for MPI collectives");
        const int count_int = static_cast<int>(count);
        if (kblacs_ctxt.comm_kpoint_h.myid == pid)
        {
            kblacs_ctxt.comm_kpoint_h.reduce(MPI_IN_PLACE, rmat.ptr(), count_int, pid, MPI_SUM);
            for (int iR = 0; iR != nR_this; ++iR)
            {
                const int index = pid * nR_max * 3 + iR * 3;
                Vector3_Order<int> R{Rs_all[index], Rs_all[index + 1], Rs_all[index + 2]};
                auto &m = dmat_Rs[R];
                m.resize(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
                const auto *rmat_iR = rmat.ptr() + iR;
#pragma omp parallel for schedule(static) if (n_elem > 4096)
                for (int i = 0; i != n_elem; ++i)
                {
                    m.ptr()[i] = rmat_iR[static_cast<size_t>(i) * nR_this];
                }
            }
        }
        else
        {
            kblacs_ctxt.comm_kpoint_h.reduce(MPI_IN_PLACE, rmat.ptr(), count_int, pid, MPI_SUM);
        }
    }

    global::profiler.stop(__FUNCTION__);
    return dmat_Rs;
}

std::map<Vector3_Order<int>, Matz> get_dmat_cplx_Rs_kblacs_para(
    int ispin, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm)
{
    return get_dmat_cplx_Rs_kblacs_para(ispin, 0, 0, mf, kfrac_list, Rs, kblacs_ctxt, desc_wfc, desc_dm);
}

std::map<Vector3_Order<int>, Matz> get_symmetry_restored_dmat_cplx_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const SymmetryContext &symmetry_context, const PeriodicBoundaryData &pbc,
    const AtomicBasis &atbasis_wfc)
{
    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("density-matrix descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and density-matrix descriptors must use the same BLACS context");

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    if (!can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw))
    {
        auto direct = get_dmat_cplx_Rs_kblacs_para(
            ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, Rs,
            kblacs_ctxt, desc_wfc, desc_dm);
        return direct;
    }

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<Vector3_Order<int>, Matz> dmat_Rs;
    for (const auto &R : Rs)
    {
        dmat_Rs.emplace(R, Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL));
    }
    if (nR_max == 0)
    {
        return dmat_Rs;
    }

    const auto target_pair_distribution =
        get_balanced_ap_distribution_for_consec_descriptor(
            atbasis_wfc, atbasis_wfc, desc_dm, true);
    IndexScheduler target_sched;
    target_sched.init(target_pair_distribution, atbasis_wfc, atbasis_wfc, desc_dm, false);

    std::set<atpair_t> target_pairs_local_set(target_sched.atpairs.cbegin(),
                                              target_sched.atpairs.cend());
    std::map<atpair_t, std::size_t> target_pair_offsets;
    std::size_t block_size_total = 0;
    for (const auto &pair : target_sched.atpairs)
    {
        target_pair_offsets[pair] = block_size_total;
        block_size_total += atbasis_wfc.get_atom_nb(pair.first)
                          * atbasis_wfc.get_atom_nb(pair.second);
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    const size_t dm_size_loc = static_cast<size_t>(desc_dm.m_loc()) * desc_dm.n_loc();
    if (dm_size_loc > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("local density-matrix block is too large for MPI collectives");

    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    Matz dmat_k(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    const double occ_thres = mf.density_weight_cutoff();
    const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
    const auto member_kfrac_targets =
        build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);

    for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
    {
        const int nR_this = n_Rs_all[pid];
        if (nR_this < 1) continue;

        const std::size_t count =
            static_cast<std::size_t>(nR_this) * block_size_total;
        if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            throw LIBRPA_RUNTIME_ERROR(
                "local symmetry-restored density-matrix block is too large for MPI collectives");
        }
        std::vector<cplxdb> buffer(count, C_ZERO);

        for (int ik_local = 0; ik_local != nk_local; ++ik_local)
        {
            const int ik = iks_local[ik_local];
            const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
            const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
            if ((wfc_bra == nullptr || wfc_ket == nullptr) && wfc_size_loc > 0)
                throw LIBRPA_RUNTIME_ERROR("missing local wave-function block for k-point " +
                                          std::to_string(ik));
            if (wfc_size_loc > 0 && wfc_bra != nullptr &&
                static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
            if (wfc_size_loc > 0 && wfc_ket != nullptr &&
                static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

            int nocc = 0;
            std::vector<double> weights;
            weights.reserve(n_states);
            for (; nocc != n_states; ++nocc)
            {
                const double weight = mf.get_weight()[ispin](ik, nocc) * scale_spin;
                if (weight < occ_thres) break;
                weights.push_back(weight);
            }

            scaled_wfc_ket = C_ZERO;
            if (wfc_ket != nullptr && wfc_size_loc > 0)
                std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c,
                            wfc_size_loc * sizeof(cplxdb));
            const int wfc_m_loc = desc_wfc.m_loc();
            std::vector<char> scale_wfc_col(desc_wfc.n_loc(), false);
            std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 1.0);
            for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
            {
                const int jglob = desc_wfc.indx_l2g_c(jloc);
                if (jglob < 0 || jglob >= nocc) continue;
                scale_wfc_col[jloc] = true;
                wfc_col_scale[jloc] = weights[jglob];
            }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
            for (size_t i = 0; i < wfc_size_loc; ++i)
            {
                const int jloc = static_cast<int>(i / wfc_m_loc);
                if (scale_wfc_col[jloc])
                    scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
            }

            dmat_k = C_ZERO;
            if (nocc > 0)
            {
                const cplxdb *wfc_bra_ptr = wfc_bra == nullptr ? dummy.data() : wfc_bra->c;
                pgemm_wfc_scaled_wfc_h(n_aos, nocc, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                       {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                       dmat_k, desc_dm,
                                       kblacs_ctxt.blacs_h);
            }

            wfc_gemm_workspace.release_device_buffers();
            const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik)];
            const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
            const auto star_factor =
                1.0 / static_cast<double>(star.members.size());

            for (std::size_t imember = 0; imember != star.members.size(); ++imember)
            {
                const auto &member = star.members[imember];
                const Vector3_Order<double> *k_bz_target = nullptr;
                if (!member_kfrac_targets.empty()
                    && static_cast<std::size_t>(ik) < member_kfrac_targets.size()
                    && imember < member_kfrac_targets[static_cast<std::size_t>(ik)].size())
                {
                    k_bz_target = &member_kfrac_targets[static_cast<std::size_t>(ik)][imember];
                }
                const auto &k_for_phase = k_bz_target == nullptr ? member.k_bz : *k_bz_target;
                const auto source_pair_requests = build_source_pair_requests(
                    target_pair_distribution, member, atbasis_wfc.n_atoms);
                const auto source_pair_mats = get_ap_map_from_blacs_dist(
                    dmat_k, source_pair_requests, atbasis_wfc, atbasis_wfc, desc_dm);

                symmetry_atom_block_matrix_map_t source_blocks;
                for (const auto &[pair, mat] : source_pair_mats)
                {
                    source_blocks[pair.first][pair.second] = matz_to_complex_matrix(mat);
                }

                auto rotated_blocks = rotate_wfc_product_blocks(
                    symmetry_context, wfc_layouts, member, source_blocks, atom_nw,
                    k_ibz, &target_pairs_local_set, k_bz_target);

                for (int iR = 0; iR != nR_this; ++iR)
                {
                    const int index = pid * nR_max * 3 + iR * 3;
                    const Vector3_Order<int> R{Rs_all[index],
                                               Rs_all[index + 1],
                                               Rs_all[index + 2]};
                    const std::size_t R_offset =
                        static_cast<std::size_t>(iR) * block_size_total;
                    for (const auto &atom_i_blocks : rotated_blocks)
                    {
                        const auto atom_i = atom_i_blocks.first;
                        for (const auto &atom_j_block : atom_i_blocks.second)
                        {
                            const atpair_t pair{atom_i, atom_j_block.first};
                            const auto offset_iter = target_pair_offsets.find(pair);
                            if (offset_iter == target_pair_offsets.end()) continue;
                            const auto angle = -(k_for_phase * R) * TWO_PI;
                            const cplxdb phase{std::cos(angle), std::sin(angle)};
                            const cplxdb factor = star_factor * phase;
                            const auto &block = atom_j_block.second;
                            const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                            const std::size_t block_offset = R_offset + offset_iter->second;
                            for (int i = 0; i != block.nr; ++i)
                            {
                                for (int j = 0; j != block.nc; ++j)
                                {
                                    buffer[block_offset + static_cast<std::size_t>(i) * n_J + j] +=
                                        factor * block(i, j);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (kblacs_ctxt.comm_kpoint_h.myid == pid)
        {
            kblacs_ctxt.comm_kpoint_h.reduce(
                MPI_IN_PLACE, buffer.data(), static_cast<int>(count), pid, MPI_SUM);
            for (int iR = 0; iR != nR_this; ++iR)
            {
                const int index = pid * nR_max * 3 + iR * 3;
                const Vector3_Order<int> R{Rs_all[index],
                                           Rs_all[index + 1],
                                           Rs_all[index + 2]};
                ap_p_map<Matz> dmat_ap;
                const std::size_t R_offset =
                    static_cast<std::size_t>(iR) * block_size_total;
                for (const auto &pair : target_sched.atpairs)
                {
                    const auto n_I = atbasis_wfc.get_atom_nb(pair.first);
                    const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                    Matz block(n_I, n_J, MAJOR::COL);
                    const std::size_t block_offset =
                        R_offset + target_pair_offsets.at(pair);
                    for (std::size_t i = 0; i != n_I; ++i)
                    {
                        for (std::size_t j = 0; j != n_J; ++j)
                        {
                            block(i, j) = buffer[block_offset + i * n_J + j];
                        }
                    }
                    dmat_ap[pair] = std::move(block);
                }
                auto &mat = dmat_Rs.at(R);
                mat = C_ZERO;
                fill_local_mat_from_ap_dist_scheduler(
                    mat, dmat_ap, target_sched, atbasis_wfc, atbasis_wfc, desc_dm);
            }
        }
        else
        {
            kblacs_ctxt.comm_kpoint_h.reduce(
                buffer.data(), buffer.data(), static_cast<int>(count), pid, MPI_SUM);
        }
    }

    return dmat_Rs;
}

// A wavefunction transforms as C M, so its AO product transforms as
// M^T G conj(M), followed by conjugation for antiunitary operations.
struct GFStarColumn
{
    Vector3_Order<double> k;
    SparseSymmetryRotation rotation;
    bool conjugate;
};

struct GFStarPlan
{
    std::vector<int> sources;
    std::vector<int> targets;
    std::vector<std::size_t> offsets{0};
    std::vector<GFStarColumn> columns;
    std::vector<std::optional<GFStarColumn>> inverse;
    std::size_t total_sources = 0;

    template <typename TOut>
    void pack_colmajor(std::size_t source, const Matz &gf_k, matrix_m<TOut> &kmat) const
    {
        auto matrix = matz_to_complex_matrix(gf_k);
        const int n = matrix.nr;
        const std::size_t n_elem = static_cast<std::size_t>(n) * n;
        const auto first = offsets[source], last = offsets[source + 1];
        const auto stride = columns.size();
        // A split star can start at a different member. Undo its
        // antiunitary operation first, then return to the common IBZ gauge.
        if (inverse[source])
        {
            const auto &op = *inverse[source];
            if (op.conjugate)
                for (int i = 0; i < n * n; ++i) matrix.c[i] = std::conj(matrix.c[i]);
            ComplexMatrix ibz(n, n);
            std::vector<cplxdb> scratch(n);
            for (int i = 0; i < n; ++i)
            {
                op.rotation.multiply_row(i, matrix.c, n, scratch.data());
                for (int j = 0; j < n; ++j)
                    ibz(i, j) = op.rotation.multiply_adjoint_column(scratch.data(), j);
            }
            matrix = std::move(ibz);
        }
        const int ncols = static_cast<int>(last - first);
#pragma omp parallel if (ncols > 1)
        {
            std::vector<cplxdb> scratch(n);
#pragma omp for schedule(static)
            for (int idx = 0; idx < ncols; ++idx)
            {
                const auto col = first + static_cast<std::size_t>(idx);
                const auto &op = columns[col];
                if constexpr (std::is_same_v<TOut, double>)
                {
                    double *dst_re = kmat.ptr() + col * n_elem;
                    double *dst_im = kmat.ptr() + (stride + col) * n_elem;
                    for (int i = 0; i < n; ++i)
                    {
                        op.rotation.multiply_row(i, matrix.c, n, scratch.data());
                        for (int j = 0; j < n; ++j)
                        {
                            const auto raw = op.rotation.multiply_adjoint_column(scratch.data(), j);
                            const auto value = op.conjugate ? std::conj(raw) : raw;
                            const std::size_t pos = static_cast<std::size_t>(i) +
                                                    static_cast<std::size_t>(n) * j;
                            dst_re[pos] = value.real();
                            dst_im[pos] = value.imag();
                        }
                    }
                }
                else
                {
                    cplxdb *dst = kmat.ptr() + col * n_elem;
                    for (int i = 0; i < n; ++i)
                    {
                        op.rotation.multiply_row(i, matrix.c, n, scratch.data());
                        for (int j = 0; j < n; ++j)
                        {
                            const auto raw = op.rotation.multiply_adjoint_column(scratch.data(), j);
                            const std::size_t pos = static_cast<std::size_t>(i) +
                                                    static_cast<std::size_t>(n) * j;
                            dst[pos] = op.conjugate ? std::conj(raw) : raw;
                        }
                    }
                }
            }
        }
    }
};

// Full-grid input has per-member occupations (no star multiplicity).
// Only the rank holding a representative rotates its product. R owners
// still receive contributions from every member via the usual reduction.
static constexpr double kStarEnergyTolerance = 1e-11;

bool symmetry_allows_gf_reuse(const MeanField &mf, const SymmetryContext &ctx,
                              const std::vector<Vector3_Order<double>> &kfrac)
{
    if (mf.get_n_spins() != 1 || mf.get_n_spinor() != 1 || ctx.kstars.size() >= kfrac.size())
        return true;
    if (!ctx.available || kfrac.size() != static_cast<std::size_t>(mf.get_n_kpoints()))
        return false;
    const auto targets = build_symmetry_full_grid_kstar_member_kfrac_targets(ctx, kfrac);
    if (targets.empty()) return false;

    // A broken occupied star also invalidates rotating C-G products across
    // its real-space images, even if the Fourier sum uses more k sources.
    // Unoccupied splittings alone can still use the sign-specific subgroups.
    const auto &weight = mf.get_weight()[0];
    const auto &energy = mf.get_eigenvals()[0];
    std::map<Vector3_Order<double>, int> indices;
    for (int i = 0; i < mf.get_n_kpoints(); ++i) indices.emplace(kfrac[i], i);
    for (const auto &members : targets)
    {
        if (members.empty()) return false;
        const int first = indices.at(members.front());
        for (const auto &k : members)
        {
            const int other = indices.at(k);
            for (int band = 0; band < mf.get_n_states(); ++band)
            {
                const double occ = weight(first, band);
                if (occ != weight(other, band) ||
                    (occ > 0 && !(std::abs(energy(first, band) - energy(other, band)) <= kStarEnergyTolerance)))
                    return false;
            }
        }
    }
    return true;
}

bool symmetry_allows_x_reuse(const MeanField &mf, const SymmetryContext &ctx)
{
    if (mf.get_n_spinor() != 1) return false;
    if (mf.get_n_spins() == 1) return true;
    // For collinear IBZ input each channel already reconstructs the full star.
    // A full-grid calculation would need independent spectral checks for both
    // channels. Never transfer a product across channels or spinor components.
    if (mf.get_n_spins() != 2 || !ctx.available ||
        ctx.kstars.size() != static_cast<std::size_t>(mf.get_n_kpoints()) ||
        ctx.count_kstar_members() <= ctx.kstars.size() || ctx.spin_operations.empty())
        return false;
    std::vector<bool> covered(ctx.rspace_operations.size());
    for (const auto &op : ctx.spin_operations)
    {
        if (op.spatial_id >= covered.size() ||
            classify_collinear_action_effective(op.spin_u, op.antiunitary, 1e-8) !=
                CollinearChannelAction::Keep)
            return false;
        covered[op.spatial_id] = true;
    }
    return std::all_of(covered.begin(), covered.end(), [](bool present) { return present; });
}

std::vector<bool> gw_x_symmetry_operations(const MeanField &mf, const SymmetryContext &ctx,
                                            const std::vector<Vector3_Order<double>> &kfrac)
{
    if (ctx.kstars.size() >= kfrac.size()) return {}; // IBZ or no reduction
    const auto targets = build_symmetry_full_grid_kstar_member_kfrac_targets(ctx, kfrac);
    std::vector<bool> allowed(ctx.rspace_operations.size(), !targets.empty());
    const auto &energy = mf.get_eigenvals()[0];
    std::map<Vector3_Order<double>, int> indices;
    for (int i = 0; i < mf.get_n_kpoints(); ++i) indices.emplace(kfrac.at(i), i);

    // Unlike G(k), a C-G product in real space cannot split individual
    // k stars. Reject an operation if even one virtual band breaks it.
    for (const auto &members : targets)
        for (std::size_t op = 0; op < allowed.size(); ++op)
        {
            if (!allowed[op]) continue;
            for (const auto &k : members)
            {
                const auto rotated = apply_space_group_rotation_to_kpoint(ctx.rspace_operations[op], k);
                const auto it = std::find_if(members.begin(), members.end(), [&](const auto &candidate) {
                    return same_fractional_kpoint(rotated, candidate);
                });
                if (it == members.end())
                {
                    allowed[op] = false;
                    break;
                }
                const int i = indices.at(k), j = indices.at(*it);
                for (int b = 0; b < mf.get_n_states(); ++b)
                {
                    const double a = energy(i, b), z = energy(j, b);
                    const double scale = std::max({1.0, std::abs(a), std::abs(z)});
                    if (!(std::abs(a - z) <= kStarEnergyTolerance * scale))
                    {
                        allowed[op] = false;
                        break;
                    }
                }
                if (!allowed[op]) break;
            }
        }
    return allowed;
}

static GFStarPlan build_full_grid_gf_plan(
    const SymmetryContext &ctx, const std::vector<SpeciesBasisLayout> &layouts,
    const std::map<atom_t, size_t> &atom_nw, const std::vector<Vector3_Order<double>> &kfrac,
    const KPointBlacsParallelContext &ctxt,
    const symmetry_kstar_representative_indices_t &reps,
    const symmetry_kstar_member_kfrac_targets_t &targets, const MeanField &mf,
    const std::vector<double> &imagtimes)
{
    GFStarPlan plan;
    const auto &local = ctxt.kpoints_local();
    const int nao = mf.get_n_aos();
    const bool positive = std::any_of(imagtimes.begin(), imagtimes.end(), [](double t) { return t > 0; });
    const bool negative = std::any_of(imagtimes.begin(), imagtimes.end(), [](double t) { return t <= 0; });
    const auto &weight = mf.get_weight()[0];
    const auto &energy = mf.get_eigenvals()[0];
    // Full-grid eigensolvers can preserve a subgroup more accurately than
    // the nominal crystal group. Split a star when any contributing band
    // differs. This is a prefilter, not a bound on the AO product error.
    const auto compatible = [&](int a, int b) {
        if (a == b) return true;
        for (int ib = 0; ib < mf.get_n_states(); ++ib)
        {
            if (weight(a, ib) != weight(b, ib)) return false;
            const double occ = 0.5 * weight(a, ib);
            if ((positive && occ < 1.0 / mf.get_n_kpoints()) || (negative && occ > 0))
                if (!(std::abs(energy(a, ib) - energy(b, ib)) <= kStarEnergyTolerance)) return false;
        }
        return true;
    };
    std::map<Vector3_Order<double>, int> indices;
    for (int i = 0; i < mf.get_n_kpoints(); ++i) indices.emplace(kfrac[i], i);
    for (std::size_t s = 0; s < reps.size(); ++s)
    {
        const auto &star = ctx.kstars[s];
        const auto rotation = [&](std::size_t j, bool inverse) {
            const auto &member = star.members[j];
            const auto &k = targets[s][j];
            const auto m = build_symmetry_kspace_rotation_matrix(
                ctx, layouts, member, atom_nw, kfrac[reps[s]], member.time_reversal, &k);
            if (m.nr != nao || m.nc != nao)
                throw LIBRPA_RUNTIME_ERROR("Inconsistent AO dimension for k-star Green's function");
            // Forward is M^T, its inverse is conj(M).
            return GFStarColumn{k, inverse ? SparseSymmetryRotation(conj(m))
                                           : SparseSymmetryRotation(m, true), member.time_reversal};
        };
        std::vector<std::pair<int, std::vector<std::size_t>>> groups{{reps[s], {}}};
        for (std::size_t j = 0; j < star.members.size(); ++j)
        {
            const int ik = indices.at(targets[s][j]);
            auto it = std::find_if(groups.begin(), groups.end(),
                [&](const auto &g) { return compatible(g.first, ik); });
            if (it == groups.end()) groups.push_back({ik, {j}});
            else it->second.push_back(j);
        }
        plan.total_sources += groups.size();
        for (const auto &[ik, members] : groups)
        {
            if (std::find(local.begin(), local.end(), ik) == local.end()) continue;
            plan.sources.push_back(ik);
            plan.inverse.emplace_back();
            if (ik != reps[s]) plan.inverse.back() = rotation(members.front(), true);
            for (const auto j : members)
            {
                plan.targets.push_back(indices.at(targets[s][j]));
                plan.columns.push_back(rotation(j, false));
            }
            plan.offsets.push_back(plan.columns.size());
        }
    }
    return plan;
}

template <typename TOut>
static std::map<double, std::map<Vector3_Order<int>, matrix_m<TOut>>> gf_kblacs_impl(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const std::vector<bool> &band_mask, const GFStarPlan *plan)
{
    static constexpr bool is_real_out = std::is_same_v<TOut, double>;
    if (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(mf.get_n_bands()))
        throw LIBRPA_RUNTIME_ERROR("Green's-function band mask has inconsistent size");

    global::profiler.start("get_gf_cplx_imagtimes_Rs_kblacs_para", LIBRPA_VERBOSE_DEBUG);

    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("Green's-function descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and Green's-function descriptors must use the same BLACS context");

    global::profiler.start("gf_check_same_imagtimes", LIBRPA_VERBOSE_DEBUG);
    check_same_imagtimes(imagtimes, kblacs_ctxt.comm_global_h);
    global::profiler.stop("gf_check_same_imagtimes");

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    global::profiler.start("gf_collect_Rs", LIBRPA_VERBOSE_DEBUG);
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);
    global::profiler.stop("gf_collect_Rs");

    std::map<double, std::map<Vector3_Order<int>, matrix_m<TOut>>> gf;
    if (imagtimes.empty())
    {
        global::profiler.stop("get_gf_cplx_imagtimes_Rs_kblacs_para");
        return gf;
    }
    if (nR_max == 0)
    {
        for (const auto tau: imagtimes) gf.emplace(tau, std::map<Vector3_Order<int>, matrix_m<TOut>>{});
        global::profiler.stop("get_gf_cplx_imagtimes_Rs_kblacs_para");
        return gf;
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    const size_t gf_size_loc = static_cast<size_t>(desc_dm.m_loc()) * desc_dm.n_loc();
    if (gf_size_loc > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("local Green's-function block is too large for MPI collectives");
    const int n_elem = static_cast<int>(gf_size_loc);

    const auto &iks_local = plan ? plan->sources : kblacs_ctxt.kpoints_local();
    const int n_sources = static_cast<int>(iks_local.size());
    const int nk_local = plan ? static_cast<int>(plan->columns.size()) : n_sources;
    int nk_sum = 0;
    global::profiler.start("gf_check_kpoint_distribution", LIBRPA_VERBOSE_DEBUG);
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    global::profiler.stop("gf_check_kpoint_distribution");
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    global::profiler.start("gf_workspace_init", LIBRPA_VERBOSE_DEBUG);
    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    Matz gf_k(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    const std::optional<std::array<int, 3>> period =
        local_mesh(kblacs_ctxt.comm_kpoint_h, kfrac_list, Rs, nk_local);
    std::optional<SpatialFFT> fft;
    // Star expansion packs one column per target, not per local source.
    if (period && !plan) fft.emplace(SpatialFFT::Kind::q_to_r, *period, Matrix3::IDENTITY, kfrac_list);

    const int nprocs_k = kblacs_ctxt.comm_kpoint_h.nprocs;
    const int myid_k = kblacs_ctxt.comm_kpoint_h.myid;
    std::vector<int> r_offsets(nprocs_k + 1, 0);
    for (int pid = 0; pid < nprocs_k; ++pid)
        r_offsets[pid + 1] = r_offsets[pid] + n_Rs_all[pid];
    const int nR_total = r_offsets[nprocs_k];
    std::vector<Vector3_Order<int>> Rs_flat;
    matrix_m<TOut> kmat;
    matrix_m<TOut> phase_mat;
    bool phase_mat_ready = false;
    const int k_cols = is_real_out ? 2 * nk_local : nk_local;
    const auto &k_indices = plan ? plan->targets : iks_local;
    const std::optional<std::array<int, 3>> slice_fft_period =
        (!fft && nk_local > 0) ? SpatialFFT::mesh_period(kfrac_list) : std::nullopt;
    std::optional<SpatialFFT> slice_fft;
    if (!fft)
    {
        if (n_elem > 0 && k_cols > 0)
            kmat.resize(n_elem, k_cols, MAJOR::COL);
        Rs_flat.reserve(nR_total);
        for (int pid = 0; pid < nprocs_k; ++pid)
        {
            for (int iR = 0; iR < n_Rs_all[pid]; ++iR)
            {
                const int index = pid * nR_max * 3 + iR * 3;
                Rs_flat.emplace_back(Rs_all[index], Rs_all[index + 1], Rs_all[index + 2]);
            }
        }
    }
    auto ensure_phase_mat = [&]() {
        if (phase_mat_ready || nk_local <= 0 || nR_total <= 0) return;
        phase_mat.resize(k_cols, nR_total, MAJOR::COL);
        const std::size_t n_pairs = static_cast<std::size_t>(nk_local) * nR_total;
#pragma omp parallel for schedule(static) if (n_pairs > 4096)
        for (int ir = 0; ir < nR_total; ++ir)
        {
            const auto &R = Rs_flat[ir];
            if constexpr (is_real_out)
            {
                double *pcol = phase_mat.ptr() + static_cast<std::size_t>(ir) * k_cols;
                for (int ik = 0; ik < nk_local; ++ik)
                {
                    const auto &k = kfrac_list[k_indices[ik]];
                    const double angle = -(k.x * R.x + k.y * R.y + k.z * R.z) * TWO_PI;
                    pcol[ik] = std::cos(angle);
                    pcol[nk_local + ik] = -std::sin(angle);
                }
            }
            else
            {
                cplxdb *pcol = phase_mat.ptr() + static_cast<std::size_t>(ir) * nk_local;
                for (int ik = 0; ik < nk_local; ++ik)
                {
                    const auto &k = kfrac_list[k_indices[ik]];
                    const double angle = -(k.x * R.x + k.y * R.y + k.z * R.z) * TWO_PI;
                    pcol[ik] = cplxdb{std::cos(angle), std::sin(angle)};
                }
            }
        }
        phase_mat_ready = true;
    };
    global::profiler.stop("gf_workspace_init");

    std::vector<double> scales(n_states);
    std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 0.0);
    for (const auto tau: imagtimes)
    {
        std::map<Vector3_Order<int>, matrix_m<TOut>> gf_tau;
        std::map<Vector3_Order<int>, Matz> gf_tau_fft;
        if (fft)
        {
            for (const auto &R: Rs)
                gf_tau_fft.emplace(R, Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL));
        }
        else
        {
            for (const auto &R: Rs)
                gf_tau.emplace(R, matrix_m<TOut>(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL));
        }

        for (int ik_local = 0; ik_local != n_sources; ++ik_local)
        {
            const int ik = iks_local[ik_local];
            const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
            const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
            if ((wfc_bra == nullptr || wfc_ket == nullptr) && wfc_size_loc > 0)
                throw LIBRPA_RUNTIME_ERROR("missing local wave-function block for k-point " +
                                          std::to_string(ik));
            if (wfc_size_loc > 0 && wfc_bra != nullptr &&
                static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
            if (wfc_size_loc > 0 && wfc_ket != nullptr &&
                static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

            global::profiler.start("gf_scale_wfc", LIBRPA_VERBOSE_DEBUG);
#pragma omp parallel for schedule(static) if (n_states > 64)
            for (int ib = 0; ib != n_states; ++ib)
            {
                scales[ib] = !band_mask.empty() && !band_mask[ib]
                    ? 0.0
                    : mf.green_spectral_amplitude(
                          ispin, ik, ib, tau, 1.0 / static_cast<double>(n_kpoints));
            }

            const int wfc_m_loc = desc_wfc.m_loc();
            for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
            {
                const int jglob = desc_wfc.indx_l2g_c(jloc);
                wfc_col_scale[jloc] = (jglob < 0 || jglob >= n_states) ? 0.0 : scales[jglob];
            }
            if (wfc_ket != nullptr && wfc_size_loc > 0)
            {
                const cplxdb *src_ket = wfc_ket->c;
                cplxdb *dst_ket = scaled_wfc_ket.ptr();
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
                for (size_t i = 0; i < wfc_size_loc; ++i)
                {
                    const int jloc = static_cast<int>(i / wfc_m_loc);
                    dst_ket[i] = src_ket[i] * wfc_col_scale[jloc];
                }
            }
            else if (wfc_size_loc > 0)
            {
                scaled_wfc_ket = C_ZERO;
            }

            gf_k = C_ZERO;
            global::profiler.stop("gf_scale_wfc");
            const cplxdb *wfc_bra_ptr = wfc_bra == nullptr ? dummy.data() : wfc_bra->c;
            pgemm_wfc_scaled_wfc_h(n_aos, n_states, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                   {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                   gf_k, desc_dm,
                                   kblacs_ctxt.blacs_h);
            global::profiler.start("gf_pack_kmat", LIBRPA_VERBOSE_DEBUG);
            if (plan)
            {
                if (n_elem > 0) plan->pack_colmajor<TOut>(ik_local, gf_k, kmat);
            }
            else if (fft)
            {
                if (n_elem > 0) std::copy_n(gf_k.ptr(), n_elem, gf_tau_fft.at(Rs[ik_local]).ptr());
            }
            else if (n_elem > 0)
            {
                if constexpr (is_real_out)
                {
                    double *dst_re = kmat.ptr() + static_cast<std::size_t>(ik_local) * n_elem;
                    double *dst_im = kmat.ptr() + static_cast<std::size_t>(nk_local + ik_local) * n_elem;
                    const cplxdb *src = gf_k.ptr();
#pragma omp parallel for schedule(static) if (n_elem > 4096)
                    for (int i = 0; i < n_elem; ++i)
                    {
                        dst_re[i] = src[i].real();
                        dst_im[i] = src[i].imag();
                    }
                }
                else
                {
                    std::memcpy(kmat.ptr() + static_cast<std::size_t>(ik_local) * n_elem,
                                gf_k.ptr(), static_cast<std::size_t>(n_elem) * sizeof(cplxdb));
                }
            }
            global::profiler.stop("gf_pack_kmat");
        }

        if (fft)
        {
            global::profiler.start("gf_k_to_R_local", LIBRPA_VERBOSE_DEBUG);
            transform_blacs_slice(*fft, iks_local, Rs, gf_tau_fft, n_elem);
            global::profiler.stop("gf_k_to_R_local");
            if constexpr (is_real_out)
            {
                for (auto &[R, mat_c] : gf_tau_fft)
                {
                    Matd mat_r(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
                    const cplxdb *src = mat_c.ptr();
                    double *dst = mat_r.ptr();
#pragma omp parallel for schedule(static) if (n_elem > 4096)
                    for (int i = 0; i < n_elem; ++i) dst[i] = src[i].real();
                    gf_tau.emplace(R, std::move(mat_r));
                }
                gf.emplace(tau, std::move(gf_tau));
            }
            else
            {
                gf.emplace(tau, std::move(gf_tau_fft));
            }
            continue;
        }

        if (n_elem > 0 && nR_total > 0)
        {
            constexpr std::size_t kMaxReduceBytes = 128ULL << 20;
            const std::size_t elem_bytes = static_cast<std::size_t>(n_elem) * sizeof(TOut);
            const std::size_t max_r_by_int =
                static_cast<std::size_t>(std::numeric_limits<int>::max()) / static_cast<std::size_t>(n_elem);
            const std::size_t max_r_by_mem = std::max<std::size_t>(1, kMaxReduceBytes / elem_bytes);
            const std::size_t max_r_batch = std::max<std::size_t>(1, std::min(max_r_by_int, max_r_by_mem));

            auto run_k_to_r_gemm = [&](int r_global_start, int r_cnt, matrix_m<TOut> &rmat) {
                global::profiler.start("gf_k_to_R_local", LIBRPA_VERBOSE_DEBUG);
                if (nk_local > 0)
                {
                    const std::size_t pairs = static_cast<std::size_t>(nk_local) * r_cnt;
                    if (slice_fft_period && pairs >= 32 * static_cast<std::size_t>(n_kpoints))
                    {
                        if (!slice_fft)
                        {
                            std::vector<Vector3_Order<double>> local_ks;
                            local_ks.reserve(nk_local);
                            for (int ik : k_indices) local_ks.push_back(kfrac_list[ik]);
                            slice_fft.emplace(SpatialFFT::Kind::q_to_r, *slice_fft_period,
                                              Matrix3::IDENTITY, local_ks);
                        }
                        std::vector<Vector3_Order<int>> cells(
                            Rs_flat.begin() + r_global_start,
                            Rs_flat.begin() + r_global_start + r_cnt);
                        global::profiler.start("project_k_slice_fft_interleaved");
                        if constexpr (is_real_out)
                        {
                            Matz kmat_c(n_elem, nk_local, MAJOR::COL);
                            for (int ik = 0; ik < nk_local; ++ik)
                            {
                                const double *re = kmat.ptr() + static_cast<std::size_t>(ik) * n_elem;
                                const double *im = kmat.ptr() + static_cast<std::size_t>(nk_local + ik) * n_elem;
                                cplxdb *dst = kmat_c.ptr() + static_cast<std::size_t>(ik) * n_elem;
                                for (int i = 0; i < n_elem; ++i) dst[i] = cplxdb{re[i], im[i]};
                            }
                            Matz rmat_c(n_elem, r_cnt, MAJOR::COL);
                            std::vector<SpatialFFT::QSource> src;
                            std::vector<cplxdb *> dst;
                            src.reserve(nk_local);
                            dst.reserve(r_cnt);
                            for (int ik = 0; ik < nk_local; ++ik)
                                src.push_back({kmat_c.ptr() + static_cast<std::size_t>(ik) * n_elem, false});
                            for (int ir = 0; ir < r_cnt; ++ir)
                                dst.push_back(rmat_c.ptr() + static_cast<std::size_t>(ir) * n_elem);
                            slice_fft->q_to_r(cells, src, dst, n_elem, static_cast<double>(n_kpoints));
                            const std::size_t total = static_cast<std::size_t>(n_elem) * r_cnt;
                            for (std::size_t i = 0; i < total; ++i) rmat.ptr()[i] = rmat_c.ptr()[i].real();
                        }
                        else
                        {
                            std::vector<SpatialFFT::QSource> src;
                            std::vector<cplxdb *> dst;
                            src.reserve(nk_local);
                            dst.reserve(r_cnt);
                            for (int ik = 0; ik < nk_local; ++ik)
                                src.push_back({kmat.ptr() + static_cast<std::size_t>(ik) * n_elem, false});
                            for (int ir = 0; ir < r_cnt; ++ir)
                                dst.push_back(rmat.ptr() + static_cast<std::size_t>(ir) * n_elem);
                            slice_fft->q_to_r(cells, src, dst, n_elem, static_cast<double>(n_kpoints));
                        }
                        global::profiler.stop("project_k_slice_fft_interleaved");
                    }
                    else
                    {
                        ensure_phase_mat();
                        const TOut one = TOut(1.0);
                        const TOut zero = TOut(0.0);
                        const TOut *phase_ptr =
                            phase_mat.ptr() + static_cast<std::size_t>(r_global_start) * k_cols;
                        LapackConnector::gemm_f('N', 'N', n_elem, r_cnt, k_cols, one,
                                                kmat.ptr(), n_elem,
                                                phase_ptr, k_cols,
                                                zero, rmat.ptr(), n_elem);
                    }
                }
                else
                {
                    std::fill_n(rmat.ptr(), static_cast<std::size_t>(n_elem) * r_cnt, TOut{});
                }
                global::profiler.stop("gf_k_to_R_local");
            };

            int pid = 0;
            while (pid < nprocs_k)
            {
                while (pid < nprocs_k && n_Rs_all[pid] < 1) ++pid;
                if (pid >= nprocs_k) break;

                int pid_end = pid + 1;
                std::size_t batch_nR = static_cast<std::size_t>(n_Rs_all[pid]);
                while (pid_end < nprocs_k &&
                       batch_nR + static_cast<std::size_t>(n_Rs_all[pid_end]) <= max_r_batch)
                {
                    batch_nR += static_cast<std::size_t>(n_Rs_all[pid_end]);
                    ++pid_end;
                }

                if (nprocs_k == 1 || pid_end - pid == 1)
                {
                    const int nR_this = n_Rs_all[pid];
                    const int r_base = r_offsets[pid];
                    for (int r_off = 0; r_off < nR_this; r_off += static_cast<int>(max_r_batch))
                    {
                        const int r_cnt = std::min(static_cast<int>(max_r_batch), nR_this - r_off);
                        matrix_m<TOut> rmat(n_elem, r_cnt, MAJOR::COL);
                        run_k_to_r_gemm(r_base + r_off, r_cnt, rmat);

                        const int count_int = n_elem * r_cnt;
                        if (nprocs_k > 1)
                        {
                            global::profiler.start("gf_k_to_R_reduce", LIBRPA_VERBOSE_DEBUG);
                            if (myid_k == pid)
                                MPI_Reduce(MPI_IN_PLACE, rmat.ptr(), count_int,
                                           mpi_datatype<TOut>::value, MPI_SUM, pid,
                                           kblacs_ctxt.comm_kpoint_h.comm);
                            else
                                MPI_Reduce(rmat.ptr(), rmat.ptr(), count_int,
                                           mpi_datatype<TOut>::value, MPI_SUM, pid,
                                           kblacs_ctxt.comm_kpoint_h.comm);
                            global::profiler.stop("gf_k_to_R_reduce");
                        }
                        if (myid_k == pid)
                        {
                            global::profiler.start("gf_store_R", LIBRPA_VERBOSE_DEBUG);
                            for (int i = 0; i < r_cnt; ++i)
                            {
                                auto &m = gf_tau.at(Rs_flat[r_base + r_off + i]);
                                std::memcpy(m.ptr(),
                                            rmat.ptr() + static_cast<std::size_t>(i) * n_elem,
                                            elem_bytes);
                            }
                            global::profiler.stop("gf_store_R");
                        }
                    }
                }
                else
                {
                    const int r_base = r_offsets[pid];
                    const int batch_nR_int = static_cast<int>(batch_nR);
                    matrix_m<TOut> sendbuf(n_elem, batch_nR_int, MAJOR::COL);
                    run_k_to_r_gemm(r_base, batch_nR_int, sendbuf);

                    std::vector<int> recvcounts(nprocs_k, 0);
                    for (int p = pid; p < pid_end; ++p)
                        recvcounts[p] = n_Rs_all[p] * n_elem;
                    const int my_recv = recvcounts[myid_k];
                    std::vector<TOut> recvbuf(std::max(1, my_recv));

                    global::profiler.start("gf_k_to_R_reduce", LIBRPA_VERBOSE_DEBUG);
                    MPI_Reduce_scatter(sendbuf.ptr(), recvbuf.data(), recvcounts.data(),
                                       mpi_datatype<TOut>::value, MPI_SUM,
                                       kblacs_ctxt.comm_kpoint_h.comm);
                    global::profiler.stop("gf_k_to_R_reduce");

                    if (my_recv > 0)
                    {
                        global::profiler.start("gf_store_R", LIBRPA_VERBOSE_DEBUG);
                        const int my_r_base = r_offsets[myid_k];
                        const int my_nR = n_Rs_all[myid_k];
                        for (int i = 0; i < my_nR; ++i)
                        {
                            auto &m = gf_tau.at(Rs_flat[my_r_base + i]);
                            std::memcpy(m.ptr(),
                                        recvbuf.data() + static_cast<std::size_t>(i) * n_elem,
                                        elem_bytes);
                        }
                        global::profiler.stop("gf_store_R");
                    }
                }
                pid = pid_end;
            }
        }
        gf.emplace(tau, std::move(gf_tau));
    }

    wfc_gemm_workspace.release_device_buffers();
    global::profiler.stop("get_gf_cplx_imagtimes_Rs_kblacs_para");
    return gf;
}

std::map<double, std::map<Vector3_Order<int>, Matz>> get_gf_cplx_imagtimes_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const std::vector<bool> &band_mask)
{
    return gf_kblacs_impl<cplxdb>(ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, std::move(imagtimes),
                                  Rs, kblacs_ctxt, desc_wfc, desc_dm, band_mask, nullptr);
}

std::map<double, std::map<Vector3_Order<int>, Matd>> get_gf_real_imagtimes_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const std::vector<bool> &band_mask)
{
    return gf_kblacs_impl<double>(ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, std::move(imagtimes),
                                  Rs, kblacs_ctxt, desc_wfc, desc_dm, band_mask, nullptr);
}

std::map<double, std::map<Vector3_Order<int>, Matz>>
get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const SymmetryContext &symmetry_context, const PeriodicBoundaryData &pbc,
    const AtomicBasis &atbasis_wfc, const std::vector<bool> &band_mask)
{
    if (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(mf.get_n_bands()))
        throw LIBRPA_RUNTIME_ERROR("Green's-function band mask has inconsistent size");

    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("Green's-function descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and Green's-function descriptors must use the same BLACS context");

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    // Full-grid restoration assumes the supplied orbitals respect the
    // requested crystal symmetry. Split stars with incompatible spectra.
    if (desc_dm.nprocs() == 1 && mf.get_n_spinor() == 1 && mf.get_n_spins() == 1 &&
        mf.get_n_bands() == n_aos && band_mask.empty() && !wfc_layouts.empty() &&
        symmetry_context.available && symmetry_context.kstars.size() < kfrac_list.size())
    {
        const auto reps = build_symmetry_full_grid_kstar_representative_indices(
            symmetry_context, kfrac_list);
        const auto targets = build_symmetry_full_grid_kstar_member_kfrac_targets(
            symmetry_context, kfrac_list);
        if (!reps.empty() && !targets.empty())
        {
            // Rotation metadata is consumed on the owner only. Agree on
            // failures before peers enter the Fourier collectives.
            GFStarPlan plan;
            int ready = 1;
            try
            {
                plan = build_full_grid_gf_plan(
                    symmetry_context, wfc_layouts, atom_nw, kfrac_list, kblacs_ctxt,
                    reps, targets, mf, imagtimes);
            }
            catch (const std::exception &e)
            {
                global::ofs_myid << "GF full-grid k-star plan unavailable: " << e.what() << std::endl;
                ready = 0;
            }
            MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, kblacs_ctxt.comm_global_h.comm);
            if (!ready)
                return get_gf_cplx_imagtimes_Rs_kblacs_para(ispin, ispinor_bra, ispinor_ket,
                    mf, kfrac_list, imagtimes, Rs, kblacs_ctxt, desc_wfc, desc_dm, band_mask);
            auto reduced = gf_kblacs_impl<cplxdb>(ispin, ispinor_bra, ispinor_ket, mf, kfrac_list,
                imagtimes, Rs, kblacs_ctxt, desc_wfc, desc_dm, band_mask, &plan);
            global::ofs_myid << "GF full-grid k-stars: representatives=" << plan.total_sources
                             << " crystal_stars=" << reps.size()
                             << " members=" << n_kpoints << " local_sources=" << plan.sources.size()
                             << " local_members=" << plan.columns.size() << std::endl;
            return reduced;
        }
    }
    if (!can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw))
    {
        return get_gf_cplx_imagtimes_Rs_kblacs_para(
            ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, imagtimes, Rs,
            kblacs_ctxt, desc_wfc, desc_dm, band_mask);
    }

    check_same_imagtimes(imagtimes, kblacs_ctxt.comm_global_h);
    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<double, std::map<Vector3_Order<int>, Matz>> gf;
    for (const auto tau : imagtimes)
    {
        auto &gf_tau = gf[tau];
        for (const auto &R : Rs)
        {
            gf_tau.emplace(R, Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL));
        }
    }
    if (imagtimes.empty() || nR_max == 0)
    {
        return gf;
    }

    const auto target_pair_distribution =
        get_balanced_ap_distribution_for_consec_descriptor(
            atbasis_wfc, atbasis_wfc, desc_dm, true);
    IndexScheduler target_sched;
    target_sched.init(target_pair_distribution, atbasis_wfc, atbasis_wfc, desc_dm, false);

    std::set<atpair_t> target_pairs_local_set(target_sched.atpairs.cbegin(),
                                              target_sched.atpairs.cend());
    std::map<atpair_t, std::size_t> target_pair_offsets;
    std::size_t block_size_total = 0;
    for (const auto &pair : target_sched.atpairs)
    {
        target_pair_offsets[pair] = block_size_total;
        block_size_total += atbasis_wfc.get_atom_nb(pair.first)
                          * atbasis_wfc.get_atom_nb(pair.second);
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    if (block_size_total > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("local Green's-function atom-pair block is too large for MPI collectives");

    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    Matz gf_k(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    const double full_k_count =
        static_cast<double>(symmetry_context.count_kstar_members());
    if (full_k_count <= 0.0)
        throw LIBRPA_RUNTIME_ERROR("k-star restore found zero full-k members");
    const auto member_kfrac_targets =
        build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);

    for (const auto tau : imagtimes)
    {
        for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
        {
            const int nR_this = n_Rs_all[pid];
            if (nR_this < 1) continue;

            const std::size_t count =
                static_cast<std::size_t>(nR_this) * block_size_total;
            if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "local symmetry-restored Green's-function block is too large for MPI collectives");
            }
            std::vector<cplxdb> buffer(count, C_ZERO);

            for (int ik_local = 0; ik_local != nk_local; ++ik_local)
            {
                const int ik = iks_local[ik_local];
                const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
                const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
                if ((wfc_bra == nullptr || wfc_ket == nullptr) && wfc_size_loc > 0)
                    throw LIBRPA_RUNTIME_ERROR("missing local wave-function block for k-point " +
                                              std::to_string(ik));
                if (wfc_size_loc > 0 && wfc_bra != nullptr &&
                    static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                    throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
                if (wfc_size_loc > 0 && wfc_ket != nullptr &&
                    static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                    throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

                const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik)];
                const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
                const auto star_factor =
                    1.0 / static_cast<double>(star.members.size());
                const auto kpoint_weight =
                    static_cast<double>(star.members.size()) / full_k_count;

                std::vector<double> scales(n_states);
#pragma omp parallel for schedule(static) if (n_states > 64)
                for (int ib = 0; ib != n_states; ++ib)
                {
                    scales[ib] = !band_mask.empty() && !band_mask[ib]
                        ? 0.0
                        : mf.green_spectral_amplitude(ispin, ik, ib, tau, kpoint_weight);
                }

                scaled_wfc_ket = C_ZERO;
                if (wfc_ket != nullptr && wfc_size_loc > 0)
                    std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c,
                                wfc_size_loc * sizeof(cplxdb));
                const int wfc_m_loc = desc_wfc.m_loc();
                std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 0.0);
                for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
                {
                    const int jglob = desc_wfc.indx_l2g_c(jloc);
                    if (jglob < 0 || jglob >= n_states) continue;
                    wfc_col_scale[jloc] = scales[jglob];
                }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
                for (size_t i = 0; i < wfc_size_loc; ++i)
                {
                    const int jloc = static_cast<int>(i / wfc_m_loc);
                    scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
                }

                gf_k = C_ZERO;
                const cplxdb *wfc_bra_ptr = wfc_bra == nullptr ? dummy.data() : wfc_bra->c;
                pgemm_wfc_scaled_wfc_h(n_aos, n_states, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                       {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                       gf_k, desc_dm,
                                       kblacs_ctxt.blacs_h);

                for (std::size_t imember = 0; imember != star.members.size(); ++imember)
                {
                    const auto &member = star.members[imember];
                    const Vector3_Order<double> *k_bz_target = nullptr;
                    if (!member_kfrac_targets.empty()
                        && static_cast<std::size_t>(ik) < member_kfrac_targets.size()
                        && imember < member_kfrac_targets[static_cast<std::size_t>(ik)].size())
                    {
                        k_bz_target = &member_kfrac_targets[static_cast<std::size_t>(ik)][imember];
                    }
                    const auto &k_for_phase = k_bz_target == nullptr ? member.k_bz : *k_bz_target;
                    const auto source_pair_requests = build_source_pair_requests(
                        target_pair_distribution, member, atbasis_wfc.n_atoms);
                    const auto source_pair_mats = get_ap_map_from_blacs_dist(
                        gf_k, source_pair_requests, atbasis_wfc, atbasis_wfc, desc_dm);

                    symmetry_atom_block_matrix_map_t source_blocks;
                    for (const auto &[pair, mat] : source_pair_mats)
                    {
                        source_blocks[pair.first][pair.second] = matz_to_complex_matrix(mat);
                    }

                    auto rotated_blocks = rotate_wfc_product_blocks(
                        symmetry_context, wfc_layouts, member, source_blocks, atom_nw,
                        k_ibz, &target_pairs_local_set, k_bz_target);

                    for (int iR = 0; iR != nR_this; ++iR)
                    {
                        const int index = pid * nR_max * 3 + iR * 3;
                        const Vector3_Order<int> R{Rs_all[index],
                                                   Rs_all[index + 1],
                                                   Rs_all[index + 2]};
                        const auto angle = -(k_for_phase * R) * TWO_PI;
                        const cplxdb phase{std::cos(angle), std::sin(angle)};
                        const cplxdb factor = star_factor * phase;
                        const std::size_t R_offset =
                            static_cast<std::size_t>(iR) * block_size_total;
                        for (const auto &atom_i_blocks : rotated_blocks)
                        {
                            const auto atom_i = atom_i_blocks.first;
                            for (const auto &atom_j_block : atom_i_blocks.second)
                            {
                                const atpair_t pair{atom_i, atom_j_block.first};
                                const auto offset_iter = target_pair_offsets.find(pair);
                                if (offset_iter == target_pair_offsets.end()) continue;
                                const auto &block = atom_j_block.second;
                                const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                                const std::size_t block_offset = R_offset + offset_iter->second;
                                for (int i = 0; i != block.nr; ++i)
                                {
                                    for (int j = 0; j != block.nc; ++j)
                                    {
                                        buffer[block_offset + static_cast<std::size_t>(i) * n_J + j] +=
                                            factor * block(i, j);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (kblacs_ctxt.comm_kpoint_h.myid == pid)
            {
                kblacs_ctxt.comm_kpoint_h.reduce(
                    MPI_IN_PLACE, buffer.data(), static_cast<int>(count), pid, MPI_SUM);
                for (int iR = 0; iR != nR_this; ++iR)
                {
                    const int index = pid * nR_max * 3 + iR * 3;
                    const Vector3_Order<int> R{Rs_all[index],
                                               Rs_all[index + 1],
                                               Rs_all[index + 2]};
                    ap_p_map<Matz> gf_ap;
                    const std::size_t R_offset =
                        static_cast<std::size_t>(iR) * block_size_total;
                    for (const auto &pair : target_sched.atpairs)
                    {
                        const auto n_I = atbasis_wfc.get_atom_nb(pair.first);
                        const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                        Matz block(n_I, n_J, MAJOR::COL);
                        const std::size_t block_offset =
                            R_offset + target_pair_offsets.at(pair);
                        for (std::size_t i = 0; i != n_I; ++i)
                        {
                            for (std::size_t j = 0; j != n_J; ++j)
                            {
                                block(i, j) = buffer[block_offset + i * n_J + j];
                            }
                        }
                        gf_ap[pair] = std::move(block);
                    }
                    auto &mat = gf.at(tau).at(R);
                    mat = C_ZERO;
                    fill_local_mat_from_ap_dist_scheduler(
                        mat, gf_ap, target_sched, atbasis_wfc, atbasis_wfc, desc_dm);
                }
            }
            else
            {
                kblacs_ctxt.comm_kpoint_h.reduce(
                    buffer.data(), buffer.data(), static_cast<int>(count), pid, MPI_SUM);
            }
        }
    }

    wfc_gemm_workspace.release_device_buffers();
    return gf;
}

std::map<double, std::map<Vector3_Order<int>, Matd>>
get_symmetry_restored_gf_real_imagtimes_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const SymmetryContext &symmetry_context, const PeriodicBoundaryData &pbc,
    const AtomicBasis &atbasis_wfc, const std::vector<bool> &band_mask)
{
    if (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(mf.get_n_bands()))
        throw LIBRPA_RUNTIME_ERROR("Green's-function band mask has inconsistent size");
    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("Green's-function descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and Green's-function descriptors must use the same BLACS context");

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    if (desc_dm.nprocs() == 1 && mf.get_n_spinor() == 1 && mf.get_n_spins() == 1 &&
        mf.get_n_bands() == n_aos && band_mask.empty() && !wfc_layouts.empty() &&
        symmetry_context.available && symmetry_context.kstars.size() < kfrac_list.size())
    {
        const auto reps = build_symmetry_full_grid_kstar_representative_indices(
            symmetry_context, kfrac_list);
        const auto targets = build_symmetry_full_grid_kstar_member_kfrac_targets(
            symmetry_context, kfrac_list);
        if (!reps.empty() && !targets.empty())
        {
            GFStarPlan plan;
            int ready = 1;
            try
            {
                plan = build_full_grid_gf_plan(
                    symmetry_context, wfc_layouts, atom_nw, kfrac_list, kblacs_ctxt,
                    reps, targets, mf, imagtimes);
            }
            catch (const std::exception &e)
            {
                global::ofs_myid << "GF full-grid k-star plan unavailable: " << e.what() << std::endl;
                ready = 0;
            }
            MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, kblacs_ctxt.comm_global_h.comm);
            if (!ready)
                return get_gf_real_imagtimes_Rs_kblacs_para(
                    ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, std::move(imagtimes), Rs,
                    kblacs_ctxt, desc_wfc, desc_dm, band_mask);
            auto reduced = gf_kblacs_impl<double>(
                ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, std::move(imagtimes), Rs,
                kblacs_ctxt, desc_wfc, desc_dm, band_mask, &plan);
            global::ofs_myid << "GF full-grid k-stars (real): representatives=" << plan.total_sources
                             << " crystal_stars=" << reps.size()
                             << " members=" << n_kpoints << " local_sources=" << plan.sources.size()
                             << " local_members=" << plan.columns.size() << std::endl;
            return reduced;
        }
    }
    if (!can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw))
    {
        return get_gf_real_imagtimes_Rs_kblacs_para(
            ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, std::move(imagtimes), Rs,
            kblacs_ctxt, desc_wfc, desc_dm, band_mask);
    }

    auto gf_cplx = get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para(
        ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, std::move(imagtimes), Rs,
        kblacs_ctxt, desc_wfc, desc_dm, symmetry_context, pbc, atbasis_wfc, band_mask);
    std::map<double, std::map<Vector3_Order<int>, Matd>> gf_real;
    for (auto &[tau, rmap] : gf_cplx)
    {
        auto &dst_rmap = gf_real[tau];
        for (auto &[R, mat_c] : rmap)
        {
            dst_rmap.emplace(R, mat_c.get_real());
            mat_c.clear();
        }
    }
    return gf_real;
}

std::map<double, std::map<Vector3_Order<int>, Matz>> get_gf_cplx_imagtimes_Rs_kblacs_para(
    int ispin, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const std::vector<bool> &band_mask)
{
    return get_gf_cplx_imagtimes_Rs_kblacs_para(ispin, 0, 0, mf, kfrac_list, imagtimes, Rs, kblacs_ctxt, desc_wfc, desc_dm, band_mask);
}

//! Fetch one atom-pair block from a block map, zero-filled when absent.
static ComplexMatrix get_block_or_zero(const symmetry_atom_block_matrix_map_t &blocks,
                                       const atom_t atom_i, const atom_t atom_j,
                                       const int n_i, const int n_j)
{
    const auto it_i = blocks.find(atom_i);
    if (it_i != blocks.end())
    {
        const auto it_j = it_i->second.find(atom_j);
        if (it_j != it_i->second.end())
        {
            return it_j->second;
        }
    }
    ComplexMatrix zero(n_i, n_j);
    zero.zero_out();
    return zero;
}

std::map<double, std::map<Vector3_Order<int>, SpinorBlocks4<Matz>>>
get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para_spinor(
    int ispin, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const SymmetryContext &symmetry_context, const PeriodicBoundaryData &pbc,
    const AtomicBasis &atbasis_wfc)
{
    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (mf.get_n_spinor() != 2)
        throw LIBRPA_RUNTIME_ERROR("spinor k-BLACS Green's-function restore requires n_spinor == 2");
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("Green's-function descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and Green's-function descriptors must use the same BLACS context");

    check_same_imagtimes(imagtimes, kblacs_ctxt.comm_global_h);

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    if (!can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor k-BLACS Green's-function restore requires a restorable k-star context");
    }

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<double, std::map<Vector3_Order<int>, SpinorBlocks4<Matz>>> gf;
    for (const auto tau : imagtimes)
    {
        auto &gf_tau = gf[tau];
        for (const auto &R : Rs)
        {
            SpinorBlocks4<Matz> blocks;
            blocks.b00 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
            blocks.b01 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
            blocks.b10 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
            blocks.b11 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
            gf_tau.emplace(R, std::move(blocks));
        }
    }
    if (imagtimes.empty() || nR_max == 0)
    {
        return gf;
    }

    const auto target_pair_distribution =
        get_balanced_ap_distribution_for_consec_descriptor(
            atbasis_wfc, atbasis_wfc, desc_dm, true);
    IndexScheduler target_sched;
    target_sched.init(target_pair_distribution, atbasis_wfc, atbasis_wfc, desc_dm, false);

    std::set<atpair_t> target_pairs_local_set(target_sched.atpairs.cbegin(),
                                              target_sched.atpairs.cend());
    std::map<atpair_t, std::size_t> target_pair_offsets;
    std::size_t block_size_total = 0;
    for (const auto &pair : target_sched.atpairs)
    {
        target_pair_offsets[pair] = block_size_total;
        block_size_total += atbasis_wfc.get_atom_nb(pair.first)
                          * atbasis_wfc.get_atom_nb(pair.second);
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    if (block_size_total > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4)
        throw LIBRPA_RUNTIME_ERROR("local Green's-function atom-pair block is too large for MPI collectives");

    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    // Zero stand-in for a missing (bra, ket) wfc channel: keeps the pgemm
    // collective intact while contributing a zero source block.
    Matz zero_wfc_stand_in(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    zero_wfc_stand_in = C_ZERO;
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    const double full_k_count =
        static_cast<double>(symmetry_context.count_kstar_members());
    if (full_k_count <= 0.0)
        throw LIBRPA_RUNTIME_ERROR("k-star restore found zero full-k members");
    const auto member_kfrac_targets =
        build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);

    // Identity orbital action for the per-atom-pair kernel call: the spatial
    // rotation is applied per channel beforehand, so the kernel only performs
    // the SU(2) mixing and the Theta remap.
    const auto identity_orbit = [](std::size_t spatial_id, const ComplexMatrix &block) {
        (void)spatial_id;
        return block;
    };

    for (const auto tau : imagtimes)
    {
        for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
        {
            const int nR_this = n_Rs_all[pid];
            if (nR_this < 1) continue;

            const std::size_t count =
                static_cast<std::size_t>(nR_this) * block_size_total;
            if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4)
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "local symmetry-restored Green's-function block is too large for MPI collectives");
            }
            // Four channels packed channel-major into one buffer: the reduce
            // rounds are unchanged from the scalar path.
            std::vector<cplxdb> buffer(4 * count, C_ZERO);

            for (int ik_local = 0; ik_local != nk_local; ++ik_local)
            {
                const int ik = iks_local[ik_local];
                const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik)];
                const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
                const auto star_factor =
                    1.0 / static_cast<double>(star.members.size());
                const auto kpoint_weight =
                    static_cast<double>(star.members.size()) / full_k_count;

                std::vector<double> scales(n_states);
#pragma omp parallel for schedule(static) if (n_states > 64)
                for (int ib = 0; ib != n_states; ++ib)
                {
                    scales[ib] = mf.green_spectral_amplitude(ispin, ik, ib, tau, kpoint_weight);
                }

                // Four source blocks G^{ab}(k_ibz, tau), zero-filled when a
                // (bra, ket) wfc channel is missing. pgemm is collective over
                // the k-group BLACS grid, so it is called unconditionally with
                // a zero stand-in block (the scalar path skips the collective
                // only because it can throw on missing wfc; spinor zero-fill
                // must not break the collective).
                Matz gf_k[4];
                for (int s = 0; s != 4; ++s)
                {
                    gf_k[s] = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
                    gf_k[s] = C_ZERO;
                    const int ispinor_bra = s / 2;
                    const int ispinor_ket = s % 2;
                    const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
                    const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
                    if (wfc_size_loc > 0 && wfc_bra != nullptr &&
                        static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                        throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
                    if (wfc_size_loc > 0 && wfc_ket != nullptr &&
                        static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                        throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

                    scaled_wfc_ket = C_ZERO;
                    if (wfc_ket != nullptr && wfc_size_loc > 0)
                        std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c,
                                    wfc_size_loc * sizeof(cplxdb));
                    const int wfc_m_loc = desc_wfc.m_loc();
                    std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 0.0);
                    for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
                    {
                        const int jglob = desc_wfc.indx_l2g_c(jloc);
                        if (jglob < 0 || jglob >= n_states) continue;
                        wfc_col_scale[jloc] = scales[jglob];
                    }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
                    for (size_t i = 0; i < wfc_size_loc; ++i)
                    {
                        const int jloc = static_cast<int>(i / wfc_m_loc);
                        scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
                    }

                    const cplxdb *wfc_bra_ptr =
                        wfc_bra == nullptr ? zero_wfc_stand_in.ptr() : wfc_bra->c;
                    pgemm_wfc_scaled_wfc_h(n_aos, n_states, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                           {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                           gf_k[s], desc_dm,
                                           kblacs_ctxt.blacs_h);
                }

                wfc_gemm_workspace.release_device_buffers();
                for (std::size_t imember = 0; imember != star.members.size(); ++imember)
                {
                    const auto &member = star.members[imember];
                    const auto &op = resolve_symmetry_kstar_member_spin_operation(
                        symmetry_context, member);
                    const Vector3_Order<double> *k_bz_target = nullptr;
                    if (!member_kfrac_targets.empty()
                        && static_cast<std::size_t>(ik) < member_kfrac_targets.size()
                        && imember < member_kfrac_targets[static_cast<std::size_t>(ik)].size())
                    {
                        k_bz_target = &member_kfrac_targets[static_cast<std::size_t>(ik)][imember];
                    }
                    const auto &k_for_phase = k_bz_target == nullptr ? member.k_bz : *k_bz_target;

                    // Spatial part only: time reversal is suppressed here and
                    // applied by the kernel remap; gauge phases are excluded
                    // and applied after the kernel as plain unitary factors.
                    SymmetryKStarMember spatial_member = member;
                    spatial_member.time_reversal = false;
                    const auto source_pair_requests = build_source_pair_requests(
                        target_pair_distribution, member, atbasis_wfc.n_atoms);
                    const auto gauge_phases = build_symmetry_kstar_member_target_gauge_phases(
                        symmetry_context, member, atom_nw.size(), k_bz_target);

                    symmetry_atom_block_matrix_map_t rotated[4];
                    for (int s = 0; s != 4; ++s)
                    {
                        const auto source_pair_mats = get_ap_map_from_blacs_dist(
                            gf_k[s], source_pair_requests, atbasis_wfc, atbasis_wfc, desc_dm);
                        symmetry_atom_block_matrix_map_t source_blocks;
                        for (const auto &[pair, mat] : source_pair_mats)
                        {
                            source_blocks[pair.first][pair.second] = matz_to_complex_matrix(mat);
                        }
                        rotated[s] = rotate_symmetry_kspace_operator_blocks(
                            symmetry_context, wfc_layouts, spatial_member, source_blocks,
                            atom_nw, k_ibz, false, &target_pairs_local_set, nullptr);
                    }

                    for (const auto &atom_i_blocks : rotated[0])
                    {
                        const auto atom_i = atom_i_blocks.first;
                        const auto n_I = atbasis_wfc.get_atom_nb(atom_i);
                        for (const auto &atom_j_block : atom_i_blocks.second)
                        {
                            const auto atom_j = atom_j_block.first;
                            const auto n_J = atbasis_wfc.get_atom_nb(atom_j);
                            const SpinorBlocks4<ComplexMatrix> pair_in{
                                get_block_or_zero(rotated[0], atom_i, atom_j, n_I, n_J),
                                get_block_or_zero(rotated[1], atom_i, atom_j, n_I, n_J),
                                get_block_or_zero(rotated[2], atom_i, atom_j, n_I, n_J),
                                get_block_or_zero(rotated[3], atom_i, atom_j, n_I, n_J),
                            };
                            auto pair_out = transform_spinor_bilinear(
                                op, pair_in, identity_orbit,
                                BilinearConvention::SourceToTarget_DXDdag);
                            const auto gauge_factor =
                                gauge_phases[atom_i] * std::conj(gauge_phases[atom_j]);
                            pair_out.b00 *= gauge_factor;
                            pair_out.b01 *= gauge_factor;
                            pair_out.b10 *= gauge_factor;
                            pair_out.b11 *= gauge_factor;

                            const atpair_t pair{atom_i, atom_j};
                            const auto offset_iter = target_pair_offsets.find(pair);
                            if (offset_iter == target_pair_offsets.end()) continue;
                            for (int iR = 0; iR != nR_this; ++iR)
                            {
                                const int index = pid * nR_max * 3 + iR * 3;
                                const Vector3_Order<int> R{Rs_all[index],
                                                           Rs_all[index + 1],
                                                           Rs_all[index + 2]};
                                const auto angle = -(k_for_phase * R) * TWO_PI;
                                const cplxdb phase{std::cos(angle), std::sin(angle)};
                                const cplxdb factor = star_factor * phase;
                                const ComplexMatrix *channel_blocks[4] = {
                                    &pair_out.b00, &pair_out.b01, &pair_out.b10, &pair_out.b11};
                                for (int s = 0; s != 4; ++s)
                                {
                                    const std::size_t block_offset =
                                        (static_cast<std::size_t>(s) * nR_this + iR)
                                            * block_size_total
                                        + offset_iter->second;
                                    const auto &block = *channel_blocks[s];
                                    for (int i = 0; i != block.nr; ++i)
                                    {
                                        for (int j = 0; j != block.nc; ++j)
                                        {
                                            buffer[block_offset + static_cast<std::size_t>(i) * n_J + j] +=
                                                factor * block(i, j);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            const int packed_count = static_cast<int>(4 * count);
            if (kblacs_ctxt.comm_kpoint_h.myid == pid)
            {
                kblacs_ctxt.comm_kpoint_h.reduce(
                    MPI_IN_PLACE, buffer.data(), packed_count, pid, MPI_SUM);
                for (int iR = 0; iR != nR_this; ++iR)
                {
                    const int index = pid * nR_max * 3 + iR * 3;
                    const Vector3_Order<int> R{Rs_all[index],
                                               Rs_all[index + 1],
                                               Rs_all[index + 2]};
                    auto &blocks = gf.at(tau).at(R);
                    Matz *channel_mats[4] = {&blocks.b00, &blocks.b01, &blocks.b10, &blocks.b11};
                    for (int s = 0; s != 4; ++s)
                    {
                        ap_p_map<Matz> gf_ap;
                        const std::size_t R_offset =
                            (static_cast<std::size_t>(s) * nR_this + iR) * block_size_total;
                        for (const auto &pair : target_sched.atpairs)
                        {
                            const auto n_I = atbasis_wfc.get_atom_nb(pair.first);
                            const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                            Matz block(n_I, n_J, MAJOR::COL);
                            const std::size_t block_offset =
                                R_offset + target_pair_offsets.at(pair);
                            for (std::size_t i = 0; i != n_I; ++i)
                            {
                                for (std::size_t j = 0; j != n_J; ++j)
                                {
                                    block(i, j) = buffer[block_offset + i * n_J + j];
                                }
                            }
                            gf_ap[pair] = std::move(block);
                        }
                        auto &mat = *channel_mats[s];
                        mat = C_ZERO;
                        fill_local_mat_from_ap_dist_scheduler(
                            mat, gf_ap, target_sched, atbasis_wfc, atbasis_wfc, desc_dm);
                    }
                }
            }
            else
            {
                kblacs_ctxt.comm_kpoint_h.reduce(
                    buffer.data(), buffer.data(), packed_count, pid, MPI_SUM);
            }
        }
    }

    return gf;
}

std::map<double, std::map<Vector3_Order<int>, Matz>>
extract_spinor_gf_block_kblacs(
    std::map<double, std::map<Vector3_Order<int>, SpinorBlocks4<Matz>>>&& gf_spinor,
    const int ispinor_bra, const int ispinor_ket)
{
    if (ispinor_bra < 0 || ispinor_bra > 1 || ispinor_ket < 0 || ispinor_ket > 1)
    {
        throw LIBRPA_RUNTIME_ERROR("spinor Green's-function block index out of range");
    }
    std::map<double, std::map<Vector3_Order<int>, Matz>> gf_block;
    for (auto &tau_entry : gf_spinor)
    {
        auto &gf_R = gf_block[tau_entry.first];
        for (auto &R_entry : tau_entry.second)
        {
            auto &blocks = R_entry.second;
            if (ispinor_bra == 0 && ispinor_ket == 0) gf_R[R_entry.first] = std::move(blocks.b00);
            else if (ispinor_bra == 0 && ispinor_ket == 1) gf_R[R_entry.first] = std::move(blocks.b01);
            else if (ispinor_bra == 1 && ispinor_ket == 0) gf_R[R_entry.first] = std::move(blocks.b10);
            else gf_R[R_entry.first] = std::move(blocks.b11);
        }
    }
    return gf_block;
}

std::map<Vector3_Order<int>, SpinorBlocks4<Matz>>
get_symmetry_restored_dmat_cplx_Rs_kblacs_para_spinor(
    int ispin, const MeanField &mf, const std::vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<Vector3_Order<int>> &Rs, const KPointBlacsParallelContext &kblacs_ctxt,
    const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm, const SymmetryContext &symmetry_context,
    const PeriodicBoundaryData &pbc, const AtomicBasis &atbasis_wfc)
{
    global::profiler.start(__FUNCTION__);

    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (mf.get_n_spinor() != 2)
        throw LIBRPA_RUNTIME_ERROR("spinor k-BLACS density-matrix restore requires n_spinor == 2");
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("density-matrix descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR(
            "wave-function and density-matrix descriptors must use the same BLACS context");

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts =
        atbasis_wfc.has_l_shells()
            ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
            : std::vector<SpeciesBasisLayout>{};
    if (!can_restore_symmetry_kstar_meanfield(symmetry_context, wfc_layouts, mf, kfrac_list,
                                              atom_nw))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor k-BLACS density-matrix restore requires a restorable k-star context");
    }

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<Vector3_Order<int>, SpinorBlocks4<Matz>> dmat_Rs;
    for (const auto &R : Rs)
    {
        SpinorBlocks4<Matz> blocks;
        blocks.b00 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
        blocks.b01 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
        blocks.b10 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
        blocks.b11 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
        dmat_Rs.emplace(R, std::move(blocks));
    }
    if (nR_max == 0)
    {
        global::profiler.stop(__FUNCTION__);
        return dmat_Rs;
    }

    const auto target_pair_distribution =
        get_balanced_ap_distribution_for_consec_descriptor(atbasis_wfc, atbasis_wfc, desc_dm, true);
    IndexScheduler target_sched;
    target_sched.init(target_pair_distribution, atbasis_wfc, atbasis_wfc, desc_dm, false);

    std::set<atpair_t> target_pairs_local_set(target_sched.atpairs.cbegin(),
                                              target_sched.atpairs.cend());
    std::map<atpair_t, std::size_t> target_pair_offsets;
    std::size_t block_size_total = 0;
    for (const auto &pair : target_sched.atpairs)
    {
        target_pair_offsets[pair] = block_size_total;
        block_size_total +=
            atbasis_wfc.get_atom_nb(pair.first) * atbasis_wfc.get_atom_nb(pair.second);
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    if (block_size_total > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4)
        throw LIBRPA_RUNTIME_ERROR(
            "local symmetry-restored density-matrix block is too large for MPI collectives");

    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    // Zero stand-in for a missing (bra, ket) wfc channel: keeps the pgemm
    // collective intact while contributing a zero source block.
    Matz zero_wfc_stand_in(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    zero_wfc_stand_in = C_ZERO;
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm, kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    const double occ_thres = mf.density_weight_cutoff();
    const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
    const auto member_kfrac_targets =
        build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);

    // Identity orbital action for the per-atom-pair kernel call: the spatial
    // rotation is applied per channel beforehand, so the kernel only performs
    // the SU(2) mixing and the Theta remap.
    const auto identity_orbit = [](std::size_t spatial_id, const ComplexMatrix &block)
    {
        (void)spatial_id;
        return block;
    };

    for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
    {
        const int nR_this = n_Rs_all[pid];
        if (nR_this < 1) continue;

        const std::size_t count = static_cast<std::size_t>(nR_this) * block_size_total;
        if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4)
        {
            throw LIBRPA_RUNTIME_ERROR(
                "local symmetry-restored density-matrix block is too large for MPI collectives");
        }
        // Four channels packed channel-major into one buffer: the reduce
        // rounds are unchanged from the scalar path.
        std::vector<cplxdb> buffer(4 * count, C_ZERO);

        for (int ik_local = 0; ik_local != nk_local; ++ik_local)
        {
            const int ik = iks_local[ik_local];
            const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik)];
            const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
            const auto star_factor = 1.0 / static_cast<double>(star.members.size());

            int nocc = 0;
            std::vector<double> weights;
            weights.reserve(n_states);
            for (; nocc != n_states; ++nocc)
            {
                const double weight = mf.get_weight()[ispin](ik, nocc) * scale_spin;
                if (weight < occ_thres) break;
                weights.push_back(weight);
            }

            // Four source blocks D^{ab}(k_ibz), zero-filled when a (bra, ket)
            // wfc channel is missing. pgemm is collective over the k-group
            // BLACS grid, so it is called unconditionally with a zero
            // stand-in block; spinor zero-fill must not break the collective.
            Matz dmat_k[4];
            for (int s = 0; s != 4; ++s)
            {
                dmat_k[s] = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
                dmat_k[s] = C_ZERO;
                const int ispinor_bra = s / 2;
                const int ispinor_ket = s % 2;
                const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
                const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
                if (wfc_bra != nullptr && static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                    throw LIBRPA_RUNTIME_ERROR(
                        "wave-function bra block size is inconsistent with descriptor");
                if (wfc_ket != nullptr && static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                    throw LIBRPA_RUNTIME_ERROR(
                        "wave-function ket block size is inconsistent with descriptor");

                scaled_wfc_ket = C_ZERO;
                if (wfc_ket != nullptr && wfc_size_loc > 0)
                    std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c, wfc_size_loc * sizeof(cplxdb));
                const int wfc_m_loc = desc_wfc.m_loc();
                std::vector<char> scale_wfc_col(desc_wfc.n_loc(), false);
                std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 1.0);
                for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
                {
                    const int jglob = desc_wfc.indx_l2g_c(jloc);
                    if (jglob < 0 || jglob >= nocc) continue;
                    scale_wfc_col[jloc] = true;
                    wfc_col_scale[jloc] = weights[jglob];
                }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
                for (size_t i = 0; i < wfc_size_loc; ++i)
                {
                    const int jloc = static_cast<int>(i / wfc_m_loc);
                    if (scale_wfc_col[jloc]) scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
                }

                if (nocc > 0)
                {
                    const cplxdb *wfc_bra_ptr =
                        wfc_bra == nullptr ? zero_wfc_stand_in.ptr() : wfc_bra->c;
                    pgemm_wfc_scaled_wfc_h(n_aos, nocc, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                           {ispin, ispinor_bra, ik}, desc_wfc,
                                           wfc_gemm_workspace, dmat_k[s], desc_dm,
                                           kblacs_ctxt.blacs_h);
                }
            }

            wfc_gemm_workspace.release_device_buffers();
            for (std::size_t imember = 0; imember != star.members.size(); ++imember)
            {
                const auto &member = star.members[imember];
                const auto &op =
                    resolve_symmetry_kstar_member_spin_operation(symmetry_context, member);
                const Vector3_Order<double> *k_bz_target = nullptr;
                if (!member_kfrac_targets.empty() &&
                    static_cast<std::size_t>(ik) < member_kfrac_targets.size() &&
                    imember < member_kfrac_targets[static_cast<std::size_t>(ik)].size())
                {
                    k_bz_target = &member_kfrac_targets[static_cast<std::size_t>(ik)][imember];
                }
                const auto &k_for_phase = k_bz_target == nullptr ? member.k_bz : *k_bz_target;

                // Spatial part only: time reversal is suppressed here and
                // applied by the kernel remap; gauge phases are excluded and
                // applied after the kernel as plain unitary factors.
                SymmetryKStarMember spatial_member = member;
                spatial_member.time_reversal = false;
                const auto source_pair_requests = build_source_pair_requests(
                    target_pair_distribution, member, atbasis_wfc.n_atoms);
                const auto gauge_phases = build_symmetry_kstar_member_target_gauge_phases(
                    symmetry_context, member, atom_nw.size(), k_bz_target);

                symmetry_atom_block_matrix_map_t rotated[4];
                for (int s = 0; s != 4; ++s)
                {
                    const auto source_pair_mats = get_ap_map_from_blacs_dist(
                        dmat_k[s], source_pair_requests, atbasis_wfc, atbasis_wfc, desc_dm);
                    symmetry_atom_block_matrix_map_t source_blocks;
                    for (const auto &[pair, mat] : source_pair_mats)
                    {
                        source_blocks[pair.first][pair.second] = matz_to_complex_matrix(mat);
                    }
                    rotated[s] = rotate_symmetry_kspace_operator_blocks(
                        symmetry_context, wfc_layouts, spatial_member, source_blocks, atom_nw,
                        k_ibz, false, &target_pairs_local_set, nullptr);
                }

                for (const auto &atom_i_blocks : rotated[0])
                {
                    const auto atom_i = atom_i_blocks.first;
                    const auto n_I = atbasis_wfc.get_atom_nb(atom_i);
                    for (const auto &atom_j_block : atom_i_blocks.second)
                    {
                        const auto atom_j = atom_j_block.first;
                        const auto n_J = atbasis_wfc.get_atom_nb(atom_j);
                        // Union of the four channel block key sets, zero-filled
                        // per channel: a pair present in only some channels must
                        // not drop out of the joint kernel.
                        const SpinorBlocks4<ComplexMatrix> pair_in{
                            get_block_or_zero(rotated[0], atom_i, atom_j, n_I, n_J),
                            get_block_or_zero(rotated[1], atom_i, atom_j, n_I, n_J),
                            get_block_or_zero(rotated[2], atom_i, atom_j, n_I, n_J),
                            get_block_or_zero(rotated[3], atom_i, atom_j, n_I, n_J),
                        };
                        auto pair_out = transform_spinor_bilinear(
                            op, pair_in, identity_orbit, BilinearConvention::SourceToTarget_DXDdag);
                        const auto gauge_factor =
                            gauge_phases[atom_i] * std::conj(gauge_phases[atom_j]);
                        pair_out.b00 *= gauge_factor;
                        pair_out.b01 *= gauge_factor;
                        pair_out.b10 *= gauge_factor;
                        pair_out.b11 *= gauge_factor;

                        const atpair_t pair{atom_i, atom_j};
                        const auto offset_iter = target_pair_offsets.find(pair);
                        if (offset_iter == target_pair_offsets.end()) continue;
                        for (int iR = 0; iR != nR_this; ++iR)
                        {
                            const int index = pid * nR_max * 3 + iR * 3;
                            const Vector3_Order<int> R{Rs_all[index], Rs_all[index + 1],
                                                       Rs_all[index + 2]};
                            const auto angle = -(k_for_phase * R) * TWO_PI;
                            const cplxdb phase{std::cos(angle), std::sin(angle)};
                            const cplxdb factor = star_factor * phase;
                            const ComplexMatrix *channel_blocks[4] = {&pair_out.b00, &pair_out.b01,
                                                                      &pair_out.b10, &pair_out.b11};
                            for (int s = 0; s != 4; ++s)
                            {
                                const std::size_t block_offset =
                                    (static_cast<std::size_t>(s) * nR_this + iR) *
                                        block_size_total +
                                    offset_iter->second;
                                const auto &block = *channel_blocks[s];
                                for (int i = 0; i != block.nr; ++i)
                                {
                                    for (int j = 0; j != block.nc; ++j)
                                    {
                                        buffer[block_offset + static_cast<std::size_t>(i) * n_J +
                                               j] += factor * block(i, j);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        const int packed_count = static_cast<int>(4 * count);
        if (kblacs_ctxt.comm_kpoint_h.myid == pid)
        {
            kblacs_ctxt.comm_kpoint_h.reduce(MPI_IN_PLACE, buffer.data(), packed_count, pid,
                                             MPI_SUM);
            for (int iR = 0; iR != nR_this; ++iR)
            {
                const int index = pid * nR_max * 3 + iR * 3;
                const Vector3_Order<int> R{Rs_all[index], Rs_all[index + 1], Rs_all[index + 2]};
                auto &blocks = dmat_Rs.at(R);
                Matz *channel_mats[4] = {&blocks.b00, &blocks.b01, &blocks.b10, &blocks.b11};
                for (int s = 0; s != 4; ++s)
                {
                    ap_p_map<Matz> dmat_ap;
                    const std::size_t R_offset =
                        (static_cast<std::size_t>(s) * nR_this + iR) * block_size_total;
                    for (const auto &pair : target_sched.atpairs)
                    {
                        const auto n_I = atbasis_wfc.get_atom_nb(pair.first);
                        const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                        Matz block(n_I, n_J, MAJOR::COL);
                        const std::size_t block_offset = R_offset + target_pair_offsets.at(pair);
                        for (std::size_t i = 0; i != n_I; ++i)
                        {
                            for (std::size_t j = 0; j != n_J; ++j)
                            {
                                block(i, j) = buffer[block_offset + i * n_J + j];
                            }
                        }
                        dmat_ap[pair] = std::move(block);
                    }
                    auto &mat = *channel_mats[s];
                    mat = C_ZERO;
                    fill_local_mat_from_ap_dist_scheduler(mat, dmat_ap, target_sched, atbasis_wfc,
                                                          atbasis_wfc, desc_dm);
                }
            }
        }
        else
        {
            kblacs_ctxt.comm_kpoint_h.reduce(buffer.data(), buffer.data(), packed_count, pid,
                                             MPI_SUM);
        }
    }

    global::profiler.stop(__FUNCTION__);
    return dmat_Rs;
}

namespace
{
bool collective_tetrahedron_flag(const MpiCommHandler &comm_h, bool (*query)(), const char *name)
{
    comm_h.check_initialized();
    int val = 0;
    int err = 0;
    std::string msg;
    try
    {
        val = query() ? 1 : 0;
    }
    catch (const std::exception &caught)
    {
        err = 1;
        msg = caught.what();
    }
    int state[3]{err, val, -val};
    MPI_Allreduce(MPI_IN_PLACE, state, 3, MPI_INT, MPI_MAX, comm_h.comm);
    if (state[0] != 0)
        throw std::invalid_argument(msg.empty()
                                        ? (std::string(name) + " failed on another MPI rank")
                                        : msg);
    const int val_max = state[1];
    const int val_min = -state[2];
    if (val_min != val_max)
        throw std::invalid_argument(std::string(name) + " setting differs between MPI ranks");
    return val_max != 0;
}
}  // namespace

bool collective_tetrahedron_full_gw_requested(const MpiCommHandler &comm_h)
{
    return collective_tetrahedron_flag(comm_h, &tetrahedron_full_gw_requested,
                                       "LIBRPA_TETRA_FULL_GW");
}

bool collective_tetrahedron_source_g_requested(const MpiCommHandler &comm_h)
{
    return collective_tetrahedron_flag(comm_h, &tetrahedron_source_g_requested,
                                       "LIBRPA_TETRA_SOURCE_G");
}

bool thermal_gf_all_times_are_real(
    const MpiCommHandler &comm_h,
    const MeanField &mf,
    const PeriodicBoundaryData &pbc,
    const SymmetryContext &symmetry_context,
    const bool use_symmetry_context,
    const AtomicBasis &atbasis_wfc,
    const std::vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<double> &all_taus,
    const std::vector<bool> &band_mask)
{
    const bool tetra_source_g = collective_tetrahedron_source_g_requested(comm_h);
    const auto &fd = mf.get_fermi_dirac_reference();
    if (mf.has_interacting_propagator() || mf.get_n_spinor() != 1 || mf.get_n_spins() <= 0 ||
        mf.get_n_bands() <= 0 || mf.get_n_aos() <= 0 || !fd.enabled || !std::isfinite(fd.kbt_ha) ||
        fd.kbt_ha <= 0.0 || all_taus.empty() || tetra_source_g ||
        kfrac_list.size() != static_cast<std::size_t>(mf.get_n_kpoints()) ||
        (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(mf.get_n_bands())))
    {
        return false;
    }
    // Reject tau == 0.0 (where green_spectral_amplitude switches to wg) and nonfinite taus.
    for (const double tau : all_taus)
    {
        if (!std::isfinite(tau) || tau == 0.0) return false;
    }

    double r_max = 1.0;
    for (const auto &R : pbc.Rlist)
    {
        const double l1 = static_cast<double>(std::abs(R.x) + std::abs(R.y) + std::abs(R.z));
        if (l1 > r_max) r_max = l1;
    }
    const double k_tol = 1.0e-12 / (TWO_PI * r_max);
    const auto frac_zero = [](double x, double tol) -> bool {
        return std::abs(x - std::round(x)) <= tol;
    };

    const auto check_full_k_projectors =
        [&](const MeanField &check_mf,
            const std::vector<Vector3_Order<double>> &check_kfracs) -> bool
    {
        const std::size_t nk = check_kfracs.size();
        const int ns = check_mf.get_n_spins();
        const int nb = check_mf.get_n_bands();
        const int nao = check_mf.get_n_aos();
        const std::size_t n_taus = all_taus.size();
        if (nk == 0 || static_cast<std::size_t>(check_mf.get_n_kpoints()) != nk) return false;
        constexpr std::size_t kIntMax =
            static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (static_cast<std::size_t>(ns) > kIntMax / n_taus ||
            static_cast<std::size_t>(ns) * n_taus > kIntMax / static_cast<std::size_t>(nao))
        {
            return false;
        }

        // Require finite k-coordinates and bijective k <-> -k (mod Z^3) pairing with no duplicates.
        for (std::size_t i = 0; i < nk; ++i)
        {
            if (!std::isfinite(check_kfracs[i].x) || !std::isfinite(check_kfracs[i].y) ||
                !std::isfinite(check_kfracs[i].z))
            {
                return false;
            }
            for (std::size_t j = i + 1; j < nk; ++j)
            {
                if (frac_zero(check_kfracs[i].x - check_kfracs[j].x, 1.0e-9) &&
                    frac_zero(check_kfracs[i].y - check_kfracs[j].y, 1.0e-9) &&
                    frac_zero(check_kfracs[i].z - check_kfracs[j].z, 1.0e-9))
                {
                    return false;
                }
            }
        }
        std::vector<int> partner(nk, -1);
        for (std::size_t i = 0; i < nk; ++i)
        {
            int found = -1;
            for (std::size_t j = 0; j < nk; ++j)
            {
                if (frac_zero(check_kfracs[i].x + check_kfracs[j].x, k_tol) &&
                    frac_zero(check_kfracs[i].y + check_kfracs[j].y, k_tol) &&
                    frac_zero(check_kfracs[i].z + check_kfracs[j].z, k_tol))
                {
                    if (found >= 0) return false;
                    found = static_cast<int>(j);
                }
            }
            if (found < 0) return false;
            partner[i] = found;
        }
        std::vector<std::pair<int, int>> pairs;
        pairs.reserve(nk);
        for (std::size_t i = 0; i < nk; ++i)
        {
            const int j = partner[i];
            if (partner[static_cast<std::size_t>(j)] != static_cast<int>(i)) return false;
            if (static_cast<int>(i) <= j) pairs.emplace_back(static_cast<int>(i), j);
        }

        const std::size_t n_pairs = pairs.size();
        const std::size_t total_tasks = static_cast<std::size_t>(ns) * n_pairs;
        const double inv_nk = 1.0 / static_cast<double>(nk);
        const std::size_t st_count = static_cast<std::size_t>(ns) * n_taus;
        const std::size_t nao_sz = static_cast<std::size_t>(nao);
        const std::size_t nb_sz = static_cast<std::size_t>(nb);
        std::vector<double> im_bound(st_count, 0.0);
        std::vector<double> amp_max_sum(st_count, 0.0);
        std::vector<double> basis_cond_sum(static_cast<std::size_t>(ns), 0.0);
        std::vector<double> diag_sum(st_count * nao_sz, 0.0);
        int local_ok = 1;

        const auto &eskb = check_mf.get_eigenvals();
        const cplxdb c_one{1.0, 0.0};
        const cplxdb c_zero{0.0, 0.0};
        std::vector<std::size_t> my_tasks;
        for (std::size_t task = static_cast<std::size_t>(comm_h.myid); task < total_tasks;
             task += static_cast<std::size_t>(comm_h.nprocs))
        {
            my_tasks.push_back(task);
        }

#pragma omp parallel if (my_tasks.size() > 1)
        {
            std::vector<double> thr_im_bound(st_count, 0.0);
            std::vector<double> thr_amp_max(st_count, 0.0);
            std::vector<double> thr_basis_cond(static_cast<std::size_t>(ns), 0.0);
            std::vector<double> thr_diag_sum(st_count * nao_sz, 0.0);
            std::vector<double> amps_k(n_taus * nb_sz, 0.0);
            std::vector<double> amps_bar(n_taus * nb_sz, 0.0);
            std::vector<double> amax_k(n_taus, 0.0);
            std::vector<double> amax_bar(n_taus, 0.0);
            std::vector<double> col_sq(nao_sz, 0.0);
            std::vector<cplxdb> scaled_cm(nao_sz * nb_sz);
            std::vector<cplxdb> g_k(nao_sz * nao_sz);
            std::vector<cplxdb> g_bar(nao_sz * nao_sz);
            int thr_ok = 1;

#pragma omp for schedule(dynamic)
            for (std::size_t idx_t = 0; idx_t < my_tasks.size(); ++idx_t)
            {
                if (!thr_ok) continue;
                const std::size_t task = my_tasks[idx_t];
                const int ispin = static_cast<int>(task / n_pairs);
                const auto [ik, ik_bar] = pairs[task % n_pairs];
                const ComplexMatrix *wfc_k = check_mf.find_wfc(ispin, 0, ik);
                const ComplexMatrix *wfc_bar = check_mf.find_wfc(ispin, 0, ik_bar);
                if (!wfc_k || !wfc_bar || wfc_k->nr != nb || wfc_k->nc != nao || !wfc_k->c ||
                    wfc_bar->nr != nb || wfc_bar->nc != nao || !wfc_bar->c)
                {
                    thr_ok = 0;
                    continue;
                }

                const auto dx = check_kfracs[static_cast<std::size_t>(ik)].x +
                                check_kfracs[static_cast<std::size_t>(ik_bar)].x;
                const auto dy = check_kfracs[static_cast<std::size_t>(ik)].y +
                                check_kfracs[static_cast<std::size_t>(ik_bar)].y;
                const auto dz = check_kfracs[static_cast<std::size_t>(ik)].z +
                                check_kfracs[static_cast<std::size_t>(ik_bar)].z;
                const double delta_k =
                    std::max(std::abs(dx - std::round(dx)),
                             std::max(std::abs(dy - std::round(dy)), std::abs(dz - std::round(dz))));

                double max_col_sq_k = 0.0;
                double max_col_sq_bar = 0.0;
                const int n_sides = (ik == ik_bar) ? 1 : 2;
                for (int side = 0; side < n_sides && thr_ok; ++side)
                {
                    const int side_k = (side == 0) ? ik : ik_bar;
                    const ComplexMatrix &wfc = (side == 0) ? *wfc_k : *wfc_bar;
                    auto &amps_side = (side == 0) ? amps_k : amps_bar;
                    auto &amax_side = (side == 0) ? amax_k : amax_bar;
                    std::fill(amps_side.begin(), amps_side.end(), 0.0);
                    std::fill(amax_side.begin(), amax_side.end(), 0.0);
                    std::fill(col_sq.begin(), col_sq.end(), 0.0);

                    for (int ib = 0; ib < nb; ++ib)
                    {
                        if (!std::isfinite(eskb[ispin](side_k, ib)))
                        {
                            thr_ok = 0;
                            break;
                        }
                        const cplxdb *row = wfc.c + static_cast<std::size_t>(ib) * nao_sz;
                        const bool active =
                            band_mask.empty() || band_mask[static_cast<std::size_t>(ib)];
                        for (std::size_t a = 0; a < nao_sz; ++a)
                        {
                            if (!std::isfinite(row[a].real()) || !std::isfinite(row[a].imag()))
                            {
                                thr_ok = 0;
                                break;
                            }
                            if (active) col_sq[a] += std::norm(row[a]);
                        }
                        if (!thr_ok || !active) continue;

                        for (std::size_t it = 0; it < n_taus; ++it)
                        {
                            const double amp = check_mf.green_spectral_amplitude(
                                ispin, side_k, ib, all_taus[it], 1.0);
                            if (!std::isfinite(amp))
                            {
                                thr_ok = 0;
                                break;
                            }
                            amps_side[it * nb_sz + static_cast<std::size_t>(ib)] = amp;
                            const double abs_amp = std::abs(amp);
                            if (abs_amp > amax_side[it]) amax_side[it] = abs_amp;
                            const double weighted_amp = abs_amp * inv_nk;
                            double *diag_row =
                                thr_diag_sum.data() +
                                (static_cast<std::size_t>(ispin) * n_taus + it) * nao_sz;
                            for (std::size_t a = 0; a < nao_sz; ++a)
                                diag_row[a] += weighted_amp * std::norm(row[a]);
                        }
                        if (!thr_ok) break;
                    }
                    if (!thr_ok) break;
                    double side_col_max = 0.0;
                    for (std::size_t a = 0; a < nao_sz; ++a)
                    {
                        if (!std::isfinite(col_sq[a]))
                        {
                            thr_ok = 0;
                            break;
                        }
                        if (col_sq[a] > side_col_max) side_col_max = col_sq[a];
                    }
                    if (side == 0)
                        max_col_sq_k = side_col_max;
                    else
                        max_col_sq_bar = side_col_max;
                }
                if (!thr_ok) continue;

                thr_basis_cond[static_cast<std::size_t>(ispin)] +=
                    inv_nk * (max_col_sq_k + (ik != ik_bar ? max_col_sq_bar : 0.0));
                for (std::size_t it = 0; it < n_taus; ++it)
                {
                    const std::size_t st = static_cast<std::size_t>(ispin) * n_taus + it;
                    thr_amp_max[st] +=
                        inv_nk * (amax_k[it] + (ik != ik_bar ? amax_bar[it] : 0.0));

                    if (amax_k[it] == 0.0)
                    {
                        std::fill(g_k.begin(), g_k.end(), c_zero);
                    }
                    else
                    {
                        const double *ak = amps_k.data() + it * nb_sz;
                        for (std::size_t ib = 0; ib < nb_sz; ++ib)
                        {
                            const double sc = ak[ib];
                            const cplxdb *src_col = wfc_k->c + ib * nao_sz;
                            cplxdb *dst_col = scaled_cm.data() + ib * nao_sz;
                            if (sc == 0.0)
                                std::fill_n(dst_col, nao_sz, c_zero);
                            else
                                for (std::size_t a = 0; a < nao_sz; ++a) dst_col[a] = sc * src_col[a];
                        }
                        LapackConnector::gemm_f('N', 'C', nao, nao, nb, c_one, scaled_cm.data(),
                                                nao, wfc_k->c, nao, c_zero, g_k.data(), nao);
                    }

                    double pair_err = 0.0;
                    if (ik == ik_bar)
                    {
                        double g_abs_max = 0.0;
                        for (std::size_t idx = 0; idx < nao_sz * nao_sz; ++idx)
                        {
                            pair_err = std::max(pair_err, std::abs(g_k[idx].imag()));
                            g_abs_max = std::max(g_abs_max, std::abs(g_k[idx]));
                        }
                        pair_err += PI * r_max * delta_k * g_abs_max;
                    }
                    else
                    {
                        if (amax_bar[it] == 0.0)
                        {
                            std::fill(g_bar.begin(), g_bar.end(), c_zero);
                        }
                        else
                        {
                            const double *ab = amps_bar.data() + it * nb_sz;
                            for (std::size_t ib = 0; ib < nb_sz; ++ib)
                            {
                                const double sc = ab[ib];
                                const cplxdb *src_col = wfc_bar->c + ib * nao_sz;
                                cplxdb *dst_col = scaled_cm.data() + ib * nao_sz;
                                if (sc == 0.0)
                                    std::fill_n(dst_col, nao_sz, c_zero);
                                else
                                    for (std::size_t a = 0; a < nao_sz; ++a)
                                        dst_col[a] = sc * src_col[a];
                            }
                            LapackConnector::gemm_f('N', 'C', nao, nao, nb, c_one,
                                                    scaled_cm.data(), nao, wfc_bar->c, nao, c_zero,
                                                    g_bar.data(), nao);
                        }
                        double g_bar_max = 0.0;
                        for (std::size_t idx = 0; idx < nao_sz * nao_sz; ++idx)
                        {
                            pair_err =
                                std::max(pair_err, std::abs(g_k[idx] - std::conj(g_bar[idx])));
                            g_bar_max = std::max(g_bar_max, std::abs(g_bar[idx]));
                        }
                        pair_err += TWO_PI * r_max * delta_k * g_bar_max;
                    }
                    if (!std::isfinite(pair_err))
                    {
                        thr_ok = 0;
                        break;
                    }
                    thr_im_bound[st] += inv_nk * pair_err;
                }
            }

#pragma omp critical
            {
                if (!thr_ok) local_ok = 0;
                for (std::size_t i = 0; i < st_count; ++i)
                {
                    im_bound[i] += thr_im_bound[i];
                    amp_max_sum[i] += thr_amp_max[i];
                }
                for (std::size_t i = 0; i < static_cast<std::size_t>(ns); ++i)
                    basis_cond_sum[i] += thr_basis_cond[i];
                for (std::size_t i = 0; i < thr_diag_sum.size(); ++i)
                    diag_sum[i] += thr_diag_sum[i];
            }
        }

        MPI_Allreduce(MPI_IN_PLACE, &local_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
        if (!local_ok) return false;
        MPI_Allreduce(MPI_IN_PLACE, im_bound.data(), static_cast<int>(im_bound.size()),
                      MPI_DOUBLE, MPI_SUM, comm_h.comm);
        MPI_Allreduce(MPI_IN_PLACE, amp_max_sum.data(), static_cast<int>(amp_max_sum.size()),
                      MPI_DOUBLE, MPI_SUM, comm_h.comm);
        MPI_Allreduce(MPI_IN_PLACE, basis_cond_sum.data(), static_cast<int>(basis_cond_sum.size()),
                      MPI_DOUBLE, MPI_SUM, comm_h.comm);
        MPI_Allreduce(MPI_IN_PLACE, diag_sum.data(), static_cast<int>(diag_sum.size()),
                      MPI_DOUBLE, MPI_SUM, comm_h.comm);

        for (int ispin = 0; ispin < ns; ++ispin)
        {
            std::vector<double> diag_scale(n_taus, 0.0);
            double global_diag_max = 0.0;
            for (std::size_t it = 0; it < n_taus; ++it)
            {
                const double *diag_row =
                    diag_sum.data() +
                    (static_cast<std::size_t>(ispin) * n_taus + it) * nao_sz;
                double row_max = 0.0;
                for (std::size_t a = 0; a < nao_sz; ++a) row_max = std::max(row_max, diag_row[a]);
                diag_scale[it] = row_max;
                global_diag_max = std::max(global_diag_max, row_max);
            }
            const double basis_cond = basis_cond_sum[static_cast<std::size_t>(ispin)];
            for (std::size_t it = 0; it < n_taus; ++it)
            {
                const std::size_t st = static_cast<std::size_t>(ispin) * n_taus + it;
                const double cond_scale = amp_max_sum[st] * basis_cond;
                const double scale =
                    std::max(std::max(diag_scale[it], cond_scale), 1.0e-15 * global_diag_max);
                if (!std::isfinite(im_bound[st]) || !std::isfinite(scale) ||
                    im_bound[st] > 1.0e-12 * scale)
                    return false;
            }
        }
        return true;
    };

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts =
        atbasis_wfc.has_l_shells()
            ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
            : std::vector<SpeciesBasisLayout>{};
    const bool can_try_symmetry_kstar_restore = use_symmetry_context && !wfc_layouts.empty();
    const auto full_grid_kstar_representatives =
        can_try_symmetry_kstar_restore
            ? build_symmetry_full_grid_kstar_representative_indices(symmetry_context, kfrac_list)
            : symmetry_kstar_representative_indices_t{};
    const bool restore_symmetry_kstars_from_full_grid = !full_grid_kstar_representatives.empty();
    const bool restore_symmetry_kstars =
        can_try_symmetry_kstar_restore && !restore_symmetry_kstars_from_full_grid &&
        can_restore_symmetry_kstar_meanfield(symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw);

    if (restore_symmetry_kstars)
    {
        // Certify on the exact member k-fraction targets and rotated wavefunctions used by
        // get_symmetry_restored_gf_cplx_imagtimes_Rs (not canonical pbc.kfrac_list_full),
        // so any rounded reciprocal-lattice distortion in latvec * member_q_bz_keys is caught.
        int expand_ok = 1;
        MeanField restored_mf;
        std::vector<Vector3_Order<double>> restored_kfracs;
        try
        {
            const std::size_t nk_full = symmetry_context.count_kstar_members();
            const int ns = mf.get_n_spins();
            const int nb = mf.get_n_bands();
            const int nao = mf.get_n_aos();
            if (nk_full == 0 ||
                nk_full > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                expand_ok = 0;
            }
            else
            {
                const auto member_targets =
                    build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);
                if (!member_targets.empty() && member_targets.size() != kfrac_list.size())
                    expand_ok = 0;
                restored_mf.set(ns, static_cast<int>(nk_full), nb, nao, 1);
                restored_mf.get_efermi() = mf.get_efermi();
                restored_mf.set_fermi_dirac_reference(fd);
                restored_kfracs.reserve(nk_full);
                int dst_k = 0;
                for (int ik_ibz = 0; ik_ibz < mf.get_n_kpoints() && expand_ok; ++ik_ibz)
                {
                    const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik_ibz)];
                    const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
                    if (!member_targets.empty() &&
                        member_targets[static_cast<std::size_t>(ik_ibz)].size() !=
                            star.members.size())
                    {
                        expand_ok = 0;
                        break;
                    }
                    for (std::size_t im = 0; im < star.members.size() && expand_ok; ++im)
                    {
                        const auto &member = star.members[im];
                        const auto &k_target =
                            member_targets.empty()
                                ? member.k_bz
                                : member_targets[static_cast<std::size_t>(ik_ibz)][im];
                        restored_kfracs.push_back(k_target);
                        for (int spin = 0; spin < ns; ++spin)
                        {
                            const auto *w = mf.find_wfc(spin, 0, ik_ibz);
                            if (!w || w->nr != nb || w->nc != nao || !w->c)
                            {
                                expand_ok = 0;
                                break;
                            }
                            restored_mf.get_eigenvectors()[spin][0][dst_k] =
                                rotate_headwing_wfc_to_kstar_member(
                                    symmetry_context, member, wfc_layouts, atom_nw, k_ibz, *w,
                                    &k_target);
                            for (int ib = 0; ib < nb; ++ib)
                                restored_mf.get_eigenvals()[spin](dst_k, ib) =
                                    mf.get_eigenvals()[spin](ik_ibz, ib);
                        }
                        ++dst_k;
                    }
                }
                if (expand_ok && static_cast<std::size_t>(dst_k) != nk_full) expand_ok = 0;
            }
        }
        catch (...)
        {
            expand_ok = 0;
        }
        MPI_Allreduce(MPI_IN_PLACE, &expand_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
        if (!expand_ok) return false;
        return check_full_k_projectors(restored_mf, restored_kfracs);
    }

    if (!check_full_k_projectors(mf, kfrac_list)) return false;

    if (restore_symmetry_kstars_from_full_grid)
    {
        // Full-grid k-star restore can substitute rotated representative wavefunctions when
        // they agree within 1e-6. Certify the rotated full-grid meanfield on the exact member
        // target coordinates as well so real tensors are never selected if symmetry restoration
        // introduces a complex gauge or distorted k-target phase.
        int rep_ok = 1;
        MeanField rep_mf;
        std::vector<Vector3_Order<double>> rep_kfracs;
        try
        {
            const int nk_full = static_cast<int>(kfrac_list.size());
            const int ns = mf.get_n_spins();
            const int nb = mf.get_n_bands();
            const int nao = mf.get_n_aos();
            rep_mf.set(ns, nk_full, nb, nao, 1);
            rep_mf.get_efermi() = mf.get_efermi();
            rep_mf.set_fermi_dirac_reference(fd);
            rep_kfracs.resize(static_cast<std::size_t>(nk_full));
            const auto member_targets =
                build_symmetry_full_grid_kstar_member_kfrac_targets(symmetry_context, kfrac_list);
            std::vector<char> filled(static_cast<std::size_t>(nk_full), 0);
            for (std::size_t ist = 0; ist < symmetry_context.kstars.size(); ++ist)
            {
                const int ik_rep = full_grid_kstar_representatives[ist];
                const auto &star = symmetry_context.kstars[ist];
                for (std::size_t im = 0; im < star.members.size(); ++im)
                {
                    const auto &member = star.members[im];
                    const auto &k_target = member_targets[ist][im];
                    const int target =
                        fold_fractional_kpoint_to_targets(k_target, kfrac_list, 1.0e-8)
                            .target_k_index;
                    if (target < 0 || filled[static_cast<std::size_t>(target)])
                    {
                        rep_ok = 0;
                        break;
                    }
                    filled[static_cast<std::size_t>(target)] = 1;
                    rep_kfracs[static_cast<std::size_t>(target)] = k_target;
                    for (int spin = 0; spin < ns; ++spin)
                    {
                        const auto *w = mf.find_wfc(spin, 0, ik_rep);
                        if (!w || w->nr != nb || w->nc != nao || !w->c)
                        {
                            rep_ok = 0;
                            break;
                        }
                        rep_mf.get_eigenvectors()[spin][0][target] =
                            rotate_headwing_wfc_to_kstar_member(
                                symmetry_context, member, wfc_layouts, atom_nw, kfrac_list[ik_rep],
                                *w, &k_target);
                        for (int ib = 0; ib < nb; ++ib)
                            rep_mf.get_eigenvals()[spin](target, ib) =
                                mf.get_eigenvals()[spin](ik_rep, ib);
                    }
                    if (!rep_ok) break;
                }
                if (!rep_ok) break;
            }
            if (rep_ok && std::find(filled.begin(), filled.end(), 0) != filled.end()) rep_ok = 0;
        }
        catch (...)
        {
            rep_ok = 0;
        }
        MPI_Allreduce(MPI_IN_PLACE, &rep_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
        if (!rep_ok) return false;
        return check_full_k_projectors(rep_mf, rep_kfracs);
    }

    return true;
}
}
