#include "headwing_velocity.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../../utils/constants.h"
#include "../pbc.h"
#include "../../math/spatial_fft.h"

namespace librpa_int::qsgw
{
using localized_operator::complete_hermitian_upper;
using localized_operator::fourier;
using localized_operator::maximum_entry;
using localized_operator::phase;
using localized_operator::zero_matrix;

namespace
{
void diagonalize_localized_model(const Matz& hamiltonian, const Matz& overlap_matrix,
                                 std::vector<double>& eigenvalues, Matz& coefficients,
                                 LocalizedVelocityWorkspace* workspace = nullptr)
{
    const int n = hamiltonian.nr();
    coefficients = hamiltonian.copy();
    coefficients.swap_to_col_major();
    Matz overlap = overlap_matrix.copy();
    overlap.swap_to_col_major();
    eigenvalues.resize(n);
    const int itype = 1;
    const char jobz = 'V', uplo = 'U';
    int info = 0;
    int n_copy = n;
    LocalizedVelocityWorkspace local_ws;
    LocalizedVelocityWorkspace& ws = workspace ? *workspace : local_ws;
    if (ws.dim != n || ws.work.empty())
    {
        ws.dim = n;
        ws.rwork.resize(static_cast<std::size_t>(std::max(1, 3 * n - 2)));
        int lwork = -1;
        cplxdb query{};
        // Use the existing LAPACK ABI on column-major copies. The older
        // ComplexMatrix zhegv connector passes info by value, losing failure status.
        zhegv_(&itype, &jobz, &uplo, &n_copy, coefficients.ptr(), &n_copy, overlap.ptr(), &n_copy,
               eigenvalues.data(), &query, &lwork, ws.rwork.data(), &info);
        if (info != 0)
            throw std::runtime_error("Localized generalized eigensolve workspace query failed");
        const int opt = std::max(std::max(1, 2 * n - 1), static_cast<int>(std::ceil(query.real())));
        ws.work.resize(static_cast<std::size_t>(opt));
    }
    int lwork = static_cast<int>(ws.work.size());
    zhegv_(&itype, &jobz, &uplo, &n_copy, coefficients.ptr(), &n_copy, overlap.ptr(), &n_copy,
           eigenvalues.data(), ws.work.data(), &lwork, ws.rwork.data(), &info);
    if (info != 0)
    {
        std::ostringstream message;
        message << "Localized generalized eigensolve failed (LAPACK info=" << info << ")";
        if (info > n) message << ": overlap is not positive definite";
        throw std::runtime_error(message.str());
    }
    coefficients.swap_to_row_major();
}

Matz ket_coefficients(const MeanField& mf, const int spin, const int ik)
{
    const int n = mf.get_n_bands();
    Matz u(n, n, MAJOR::ROW);
    if (mf.get_n_aos() * mf.get_n_spinor() != n)
        throw std::invalid_argument("QSGW live velocity needs the complete square AO reference");
    for (int spinor = 0; spinor < mf.get_n_spinor(); ++spinor)
    {
        const auto* block = mf.find_wfc(spin, spinor, ik);
        if (!block || block->nr != n || block->nc != mf.get_n_aos())
            throw std::invalid_argument(
                "QSGW live velocity requires replicated complete wavefunctions");
        for (int band = 0; band < n; ++band)
            for (int ao = 0; ao < mf.get_n_aos(); ++ao)
                u(ao * mf.get_n_spinor() + spinor, band) = (*block)(band, ao);
    }
    maximum_entry(u);
    return u;
}

double metric_error(const Matz& u, const Matz& s)
{
    Matz error = transpose(u, true) * s * u;
    for (int i = 0; i < error.nr(); ++i) error(i, i) -= 1.0;
    return maximum_entry(error);
}

double localized_hermiticity_error(const LocalizedMatrix& blocks, const int n)
{
    double result = 0.0;
    for (const auto& [r, block] : blocks)
    {
        if (block.nr() != n || block.nc() != n)
            throw std::invalid_argument("QSGW native DFT Hamiltonian has inconsistent dimensions");
        maximum_entry(block);
        const auto opposite = blocks.find(Vector3_Order<int>(-r.x, -r.y, -r.z));
        if (opposite == blocks.end())
            result = std::max(result, maximum_entry(block));
        else
        {
            if (opposite->second.nr() != n || opposite->second.nc() != n)
                throw std::invalid_argument(
                    "QSGW native DFT Hamiltonian has inconsistent dimensions");
            maximum_entry(opposite->second);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    result =
                        std::max(result, std::abs(block(i, j) - std::conj(opposite->second(j, i))));
        }
    }
    return result;
}

// A column of the panel is one matrix element sampled on the whole
// k or R grid. Apply all phase factors to a tile with one complex GEMM.
// A large system falls back to the original streaming sum. Bounds are
// on extra work storage, in addition to the original checked input.
template<class Weight>
std::vector<Matz> mesh_transform(const std::vector<const Matz*>& input, std::size_t rows,
                                 int n, const Weight& weight)
{
    constexpr std::size_t phases = (16u << 20) / sizeof(cplxdb);
    constexpr std::size_t scratch = (32u << 20) / sizeof(cplxdb);
    constexpr std::size_t result_limit = (256u << 20) / sizeof(cplxdb);
    if (n <= 0 || rows < 2 || input.size() < 2 || input.size() > phases / rows ||
        rows > result_limit / n / n)
        return {};
    const int width = static_cast<int>(std::min<std::size_t>(2048, scratch / (rows + input.size())));
    if (width <= 0) return {};
    const int elements = n * n;
    const int sources = static_cast<int>(input.size());
    const int targets = static_cast<int>(rows);
    Matz weights(targets, sources, MAJOR::ROW);
    for (int row = 0; row < targets; ++row)
        for (int col = 0; col < sources; ++col) weights(row, col) = weight(row, col);
    std::vector<Matz> result;
    result.reserve(rows);
    for (int i = 0; i < targets; ++i) result.emplace_back(n, n, MAJOR::ROW);
    for (int begin = 0; begin < elements; begin += width)
    {
        const int count = std::min(width, elements - begin);
        Matz values(sources, count, MAJOR::ROW);
#pragma omp parallel for schedule(static) if (sources * count >= 65536)
        for (int j = 0; j < sources; ++j)
        {
            const auto& block = *input[j];
            auto* dest = values.ptr() + j * count;
            if (block.is_row_major())
                std::copy_n(block.ptr() + begin, count, dest);
            else
                for (int i = 0; i < count; ++i)
                    dest[i] = block((begin + i) / n, (begin + i) % n);
        }
        auto sums = weights * values;
        sums.swap_to_row_major();
#pragma omp parallel for schedule(static) if (targets * count >= 65536)
        for (int i = 0; i < targets; ++i)
            std::copy_n(sums.ptr() + i * count, count, result[i].ptr() + begin);
    }
    return result;
}

// All blocks have already passed FourierSum's dimension and finiteness checks.
std::vector<Matz> forward_mesh(const LocalizedMatrix& input,
                               const std::vector<Vector3_Order<double>>& kpoints, int n)
{
    std::vector<const Matz*> blocks;
    std::vector<Vector3_Order<int>> cells;
    for (const auto& [r, block] : input)
    {
        blocks.push_back(&block);
        cells.push_back(r);
    }
    return mesh_transform(blocks, kpoints.size(), n,
        [&](int i, int j) { return phase(kpoints[i], cells[j]); });
}

std::vector<int> images(const int index, const int size)
{
    if (size % 2 == 0 && index == size / 2) return {-size / 2, size / 2};
    return {index <= size / 2 ? index : index - size};
}
}  // namespace

LocalizedVelocityResult solve_localized_velocity(const LocalizedMatrix& hamiltonian,
                                                 const HeadwingAoOperators& operators,
                                                 const LocalizedVelocityPlan& plan,
                                                 const Vector3_Order<double>& kpoint_fractional,
                                                 const Matrix3& lattice_bohr,
                                                 LocalizedVelocityWorkspace& workspace)
{
    const int n = operators.dimension;
    if (n <= 0 || hamiltonian.empty() || operators.overlap.empty())
        throw std::invalid_argument("Localized velocity requires a nonempty square H/S model");
    const Matz h = fourier(hamiltonian, kpoint_fractional, n, lattice_bohr);
    const Matz s =
        complete_hermitian_upper(fourier(operators.overlap, kpoint_fractional, n, lattice_bohr));
    std::vector<double> eigenvalues;
    Matz coefficients;
    diagonalize_localized_model(h, s, eigenvalues, coefficients, &workspace);
    return plan.project(kpoint_fractional, eigenvalues, coefficients);
}

LocalizedVelocityResult solve_localized_velocity(const LocalizedMatrix& hamiltonian,
                                                 const HeadwingAoOperators& operators,
                                                 const Vector3_Order<double>& kpoint_fractional,
                                                 const Matrix3& lattice_bohr)
{
    const int n = operators.dimension;
    if (n <= 0 || hamiltonian.empty() || operators.overlap.empty())
        throw std::invalid_argument("Localized velocity requires a nonempty square H/S model");
    const auto& k = kpoint_fractional;
    const auto& lattice = lattice_bohr;
    const std::array<double, 12> coordinates{k.x,         k.y,         k.z,         lattice.e11,
                                             lattice.e12, lattice.e13, lattice.e21, lattice.e22,
                                             lattice.e23, lattice.e31, lattice.e32, lattice.e33};
    for (const double value : coordinates)
        if (!std::isfinite(value))
            throw std::invalid_argument("Localized velocity requires finite k and lattice vectors");
    const Matz h = fourier(hamiltonian, k, n, lattice);
    const Matz s = complete_hermitian_upper(fourier(operators.overlap, k, n, lattice));
    std::vector<double> eigenvalues;
    Matz coefficients;
    diagonalize_localized_model(h, s, eigenvalues, coefficients);
    return compute_localized_velocity_in_frame(hamiltonian, operators, k, lattice, eigenvalues,
                                               coefficients);
}

QsgwHamiltonianCache::~QsgwHamiltonianCache() = default;

void QsgwHamiltonianCache::clear()
{
    reference_ptr = nullptr;
    operators_ptr = nullptr;
    n_spins = 0;
    n_bands = 0;
    nk = 0;
    kpoints.clear();
    centers_fractional.clear();
    preserve_native = false;
    has_centers = false;
    reference_metric_residual = 0.0;
    native_dft_reference_residual_ha = 0.0;
    native_dft_hermiticity_residual_ha = 0.0;
    overlap.clear();
    dual.clear();
    native_mesh.clear();
    residues.clear();
    center_row_groups.clear();
    bvk_images.clear();
    fft.reset();
}

static bool same_matrix3(const Matrix3& a, const Matrix3& b)
{
    return a.e11 == b.e11 && a.e12 == b.e12 && a.e13 == b.e13 &&
           a.e21 == b.e21 && a.e22 == b.e22 && a.e23 == b.e23 &&
           a.e31 == b.e31 && a.e32 == b.e32 && a.e33 == b.e33;
}

static bool same_vec3_list(const std::vector<Vector3_Order<double>>& a,
                           const std::vector<Vector3_Order<double>>& b)
{
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].x != b[i].x || a[i].y != b[i].y || a[i].z != b[i].z) return false;
    return true;
}

HamiltonianReconstructionResult reconstruct_qsgw_hamiltonian(
    const MeanField& reference, const SpinKMatrixMap& current_hamiltonian,
    const HeadwingAoOperators& operators, const std::vector<Vector3_Order<double>>& kpoints,
    const Vector3_Order<int>& period, const Matrix3& lattice,
    const std::vector<Vector3_Order<double>>& centers_fractional,
    QsgwHamiltonianCache* cache)
{
    const int n = reference.get_n_bands();
    const int nk = reference.get_n_kpoints();
    if (period.x <= 0 || period.y <= 0 || period.z <= 0 || nk != period.x * period.y * period.z ||
        static_cast<int>(kpoints.size()) != nk)
        throw std::invalid_argument(
            "QSGW Hamiltonian reconstruction requires a complete unshifted BvK mesh");
    if (operators.dimension != n || operators.overlap.empty())
        throw std::invalid_argument(
            "QSGW Hamiltonian reconstruction has inconsistent AO/reference dimensions");
    if (!centers_fractional.empty() && static_cast<int>(centers_fractional.size()) != n)
        throw std::invalid_argument("QSGW Hamiltonian reconstruction needs one center per AO row");
    const bool preserve_native = !operators.native_dft_hamiltonian.empty();
    if (preserve_native &&
        static_cast<int>(operators.native_dft_hamiltonian.size()) != reference.get_n_spins())
        throw std::invalid_argument("QSGW native DFT Hamiltonian spin-channel count differs");

    const bool cache_hit =
        cache != nullptr &&
        cache->reference_ptr == &reference &&
        cache->operators_ptr == &operators &&
        cache->n_spins == reference.get_n_spins() &&
        cache->n_bands == n &&
        cache->nk == nk &&
        cache->period == period &&
        same_matrix3(cache->lattice, lattice) &&
        same_vec3_list(cache->kpoints, kpoints) &&
        same_vec3_list(cache->centers_fractional, centers_fractional) &&
        cache->preserve_native == preserve_native &&
        cache->has_centers == !centers_fractional.empty() &&
        cache->fft != nullptr &&
        static_cast<int>(cache->dual.size()) == reference.get_n_spins();

    QsgwHamiltonianCache local_cache;
    QsgwHamiltonianCache& state = cache ? *cache : local_cache;

    if (!cache_hit)
    {
        state.clear();
        // All orbitals and spin components on one center must share image weights.
        // Grouping avoids a geometric search for every individual matrix element.
        std::map<std::array<double, 3>, std::vector<int>> center_rows;
        for (int row = 0; row < static_cast<int>(centers_fractional.size()); ++row)
        {
            const auto& center = centers_fractional[row];
            if (!std::isfinite(center.x) || !std::isfinite(center.y) || !std::isfinite(center.z))
                throw std::invalid_argument("QSGW AO centers must be finite");
            center_rows[{center.x, center.y, center.z}].push_back(row);
        }
        std::set<std::array<int, 3>> points;
        for (const auto& k : kpoints)
        {
            std::array<int, 3> index{};
            const std::array<double, 3> fractional{k.x, k.y, k.z};
            const std::array<int, 3> sizes{period.x, period.y, period.z};
            for (int a = 0; a < 3; ++a)
            {
                const double x = fractional[a] * sizes[a];
                if (std::abs(x - std::round(x)) > 1e-6)
                    throw std::invalid_argument(
                        "QSGW Hamiltonian reconstruction mesh is shifted or nonuniform");
                index[a] = (static_cast<int>(std::llround(x)) % sizes[a] + sizes[a]) % sizes[a];
            }
            if (!points.insert(index).second)
                throw std::invalid_argument(
                    "QSGW Hamiltonian reconstruction mesh contains duplicate points");
        }

        const localized_operator::FourierSum metric_sum(operators.overlap, n);
        state.overlap = forward_mesh(operators.overlap, kpoints, n);
        if (state.overlap.empty())
        {
            state.overlap.resize(nk);
#pragma omp parallel for schedule(static) if (nk > 1)
            for (int ik = 0; ik < nk; ++ik)
                state.overlap[ik] = metric_sum.evaluate(kpoints[ik], lattice);
        }
        for (auto& matrix : state.overlap) matrix = complete_hermitian_upper(matrix);

        state.dual.resize(reference.get_n_spins());
        if (preserve_native) state.native_mesh.resize(reference.get_n_spins());

        for (int spin = 0; spin < reference.get_n_spins(); ++spin)
        {
            std::optional<localized_operator::FourierSum> native_sum;
            std::vector<Matz> native_k;
            if (preserve_native)
            {
                const auto& native = operators.native_dft_hamiltonian[spin];
                native_sum.emplace(native, n);
                if (native.empty())
                    throw std::invalid_argument("QSGW native DFT Hamiltonian has an empty spin model");
                state.native_dft_hermiticity_residual_ha = std::max(
                    state.native_dft_hermiticity_residual_ha, localized_hermiticity_error(native, n));
                if (state.native_dft_hermiticity_residual_ha > 1e-9)
                    throw std::runtime_error("QSGW native DFT Hamiltonian violates H(R)=H(-R)^dagger");
                native_k = forward_mesh(native, kpoints, n);
                if (native_k.empty())
                {
                    native_k.resize(nk);
#pragma omp parallel for schedule(static) if (nk > 1)
                    for (int ik = 0; ik < nk; ++ik)
                        native_k[ik] = native_sum->evaluate(kpoints[ik], lattice);
                }
            }
            state.dual[spin].resize(nk);
            std::vector<double> metric_errs(nk, 0.0);
            std::vector<double> native_errs(nk, 0.0);
            std::exception_ptr first_err;
            int failed = 0;
#pragma omp parallel for schedule(static) if (nk > 1)
            for (int ik = 0; ik < nk; ++ik)
            {
                int stop = 0;
#pragma omp atomic read
                stop = failed;
                if (stop) continue;
                try
                {
                    const Matz u = ket_coefficients(reference, spin, ik);
                    const double merr = metric_error(u, state.overlap[ik]);
                    metric_errs[ik] = merr;
                    if (merr > 1e-6)
                        throw std::runtime_error(
                            "QSGW Hamiltonian reconstruction reference metric exceeds tolerance");
                    const Matz su = state.overlap[ik] * u;
                    const Matz metric = transpose(u, true) * su;
                    Matz metric_inverse = metric.copy();
                    metric_inverse.swap_to_row_major();
                    std::vector<int> pivots(n);
                    std::vector<cplxdb> work(n);
                    int info = 0;
                    LapackConnector::getrf(n, n, metric_inverse.ptr(), n, pivots.data(), info);
                    if (info != 0) throw std::runtime_error("QSGW reference metric factorization failed");
                    LapackConnector::getri(n, metric_inverse.ptr(), n, pivots.data(), work.data(), n, info);
                    if (info != 0) throw std::runtime_error("QSGW reference metric inversion failed");
                    state.dual[spin][ik] = su * metric_inverse;
                    if (preserve_native)
                    {
                        Matz frame_error = transpose(u, true) * native_k[ik] * u;
                        for (int band = 0; band < n; ++band)
                            frame_error(band, band) -= reference.get_eigenvals().at(spin)(ik, band);
                        native_errs[ik] = maximum_entry(frame_error);
                    }
                }
                catch (...)
                {
#pragma omp critical(qsgw_hr_cache_err)
                    {
                        if (!first_err) first_err = std::current_exception();
                    }
#pragma omp atomic write
                    failed = 1;
                }
            }
            if (first_err) std::rethrow_exception(first_err);
            for (int ik = 0; ik < nk; ++ik)
            {
                state.reference_metric_residual = std::max(state.reference_metric_residual, metric_errs[ik]);
                state.native_dft_reference_residual_ha =
                    std::max(state.native_dft_reference_residual_ha, native_errs[ik]);
            }
            if (preserve_native) state.native_mesh[spin] = std::move(native_k);
        }
        if (state.native_dft_reference_residual_ha > 1e-4 / HA2EV)
            throw std::runtime_error(
                "QSGW native DFT Hamiltonian does not match the immutable reference on the mesh");

        state.residues.reserve(nk);
        for (int ix = 0; ix < period.x; ++ix)
            for (int iy = 0; iy < period.y; ++iy)
                for (int iz = 0; iz < period.z; ++iz)
                    state.residues.emplace_back(ix, iy, iz);
        state.fft = std::make_shared<SpatialFFT>(
            SpatialFFT::Kind::q_to_r, period.to_array(), Matrix3::IDENTITY, kpoints);

        if (!center_rows.empty())
        {
            std::vector<Vector3_Order<double>> centers_unique;
            centers_unique.reserve(center_rows.size());
            state.center_row_groups.reserve(center_rows.size());
            for (auto& [coord, rows] : center_rows)
            {
                centers_unique.emplace_back(coord[0], coord[1], coord[2]);
                state.center_row_groups.push_back(std::move(rows));
            }
            const std::size_t ng = centers_unique.size();
            state.bvk_images.resize(nk);
#pragma omp parallel for schedule(static) if (nk > 1)
            for (int i = 0; i < nk; ++i)
            {
                auto& table = state.bvk_images[i];
                table.resize(ng * ng);
                for (std::size_t fi = 0; fi < ng; ++fi)
                    for (std::size_t ti = 0; ti < ng; ++ti)
                        table[fi * ng + ti] = find_nearest_bvk_cells(
                            centers_unique[fi], centers_unique[ti], state.residues[i], period, lattice);
            }
        }

        state.reference_ptr = &reference;
        state.operators_ptr = &operators;
        state.n_spins = reference.get_n_spins();
        state.n_bands = n;
        state.nk = nk;
        state.period = period;
        state.lattice = lattice;
        state.kpoints = kpoints;
        state.centers_fractional = centers_fractional;
        state.preserve_native = preserve_native;
        state.has_centers = !centers_fractional.empty();
    }

    HamiltonianReconstructionResult result;
    result.reference_metric_residual = state.reference_metric_residual;
    result.native_dft_reference_residual_ha = state.native_dft_reference_residual_ha;
    result.native_dft_hermiticity_residual_ha = state.native_dft_hermiticity_residual_ha;
    result.hamiltonian.resize(reference.get_n_spins());
    for (int spin = 0; spin < reference.get_n_spins(); ++spin)
    {
        auto& hr = result.hamiltonian[spin];
        if (preserve_native)
        {
            const auto& native = operators.native_dft_hamiltonian[spin];
            // Matz has shared ordinary-copy storage: own every output block.
            for (const auto& [r, block] : native)
            {
                Matz owned = block.copy();
                owned.swap_to_row_major();
                hr.emplace(r, std::move(owned));
            }
        }
        std::vector<Matz> h(nk);
        std::vector<Matz> correction(nk);
        const auto& spin_h_map = current_hamiltonian.at(spin);
#pragma omp parallel for schedule(static) if (nk > 1)
        for (int ik = 0; ik < nk; ++ik)
        {
            const auto& dual = state.dual[spin][ik];
            h[ik] = dual * spin_h_map.at(ik) * transpose(dual, true);
            if (preserve_native)
                correction[ik] = h[ik] - state.native_mesh[spin][ik];
        }

        // Keep h(k) for the independent forward check. The native correction
        // is disposable, so its blocks can be transformed in place.
        std::vector<SpatialFFT::QSource> src;
        std::vector<cplxdb*> dst;
        src.reserve(nk);
        dst.reserve(nk);
        for (int ik = 0; ik < nk; ++ik)
        {
            Matz &input = preserve_native ? correction[ik] : h[ik];
            input.swap_to_row_major();
            src.push_back({input.ptr(), false});
            if (!preserve_native) correction[ik] = zero_matrix(n);
            dst.push_back(correction[ik].ptr());
        }
        state.fft->q_to_r(state.residues, src, dst, h.front().size());
        const std::size_t ng = state.center_row_groups.size();
        for (int i = 0; i < nk; ++i)
        {
            const Vector3_Order<int> &r0 = state.residues[i];
            Matz &block = correction[i];
            if (ng > 0)
            {
                const auto& table = state.bvk_images[i];
                for (std::size_t fi = 0; fi < ng; ++fi)
                {
                    const auto& rows = state.center_row_groups[fi];
                    for (std::size_t ti = 0; ti < ng; ++ti)
                    {
                        const auto& cols = state.center_row_groups[ti];
                        const auto& imgs = table[fi * ng + ti];
                        const double weight = 1.0 / imgs.size();
                        for (const auto& r : imgs)
                        {
                            auto found = hr.find(r);
                            if (found == hr.end()) found = hr.emplace(r, zero_matrix(n)).first;
                            for (const int row : rows)
                                for (const int col : cols)
                                    found->second(row, col) += weight * block(row, col);
                        }
                    }
                }
                continue;
            }
            const std::vector<int> xs = images(r0.x, period.x);
            const std::vector<int> ys = images(r0.y, period.y);
            const std::vector<int> zs = images(r0.z, period.z);
            block *= 1. / (xs.size() * ys.size() * zs.size());
            for (const int x : xs)
                for (const int y : ys)
                    for (const int z : zs)
                    {
                        const Vector3_Order<int> r(x, y, z);
                        const std::map<Vector3_Order<int>, Matz>::iterator found = hr.find(r);
                        if (found == hr.end())
                            hr.emplace(r, x == xs.front() && y == ys.front() && z == zs.front()
                                              ? block : block.copy());
                        else
                            found->second += block;
                    }
        }
        correction.clear();
        const localized_operator::FourierSum roundtrip(hr, n);
        const auto recovered = forward_mesh(hr, kpoints, n);
        std::vector<double> rt_errs(nk, 0.0);
#pragma omp parallel for schedule(static) if (nk > 1)
        for (int ik = 0; ik < nk; ++ik)
        {
            const Matz reconstructed = recovered.empty()
                ? roundtrip.evaluate(kpoints[ik], lattice) : recovered[ik];
            rt_errs[ik] = maximum_entry(reconstructed - h[ik]);
        }
        for (int ik = 0; ik < nk; ++ik)
            result.fourier_roundtrip_residual_ha =
                std::max(result.fourier_roundtrip_residual_ha, rt_errs[ik]);
    }
    if (result.reference_metric_residual > 1e-6 || result.fourier_roundtrip_residual_ha > 1e-9)
    {
        std::ostringstream message;
        message << std::scientific
                << "QSGW Hamiltonian reconstruction check failed: reference_metric="
                << result.reference_metric_residual
                << " FT_Ha=" << result.fourier_roundtrip_residual_ha;
        throw std::runtime_error(message.str());
    }
    return result;
}

void share_live_velocity(LiveVelocityResult& result, const MpiCommHandler& comm)
{
    // A single owner supplies all components in the same live eigenframe.
    if (comm.nprocs == 1) return;
    const int nprocs = comm.nprocs;
    const int myid = comm.myid;
    constexpr std::size_t kMaxAllgatherBytes = 128ULL << 20;
    for (auto& spin : result.velocity)
    {
        const int nk = static_cast<int>(spin.size());
        if (nk == 0 || spin[0].empty()) continue;
        const std::size_t mat_elems = static_cast<std::size_t>(spin[0][0].size);
        const std::size_t k_elems = 3 * mat_elems;
        if (k_elems == 0) continue;
        const std::size_t max_k_by_int =
            static_cast<std::size_t>(std::numeric_limits<int>::max()) / k_elems;
        const std::size_t max_k_by_mem =
            std::max<std::size_t>(1, kMaxAllgatherBytes / (k_elems * sizeof(cplxdb)));
        const int k_chunk = static_cast<int>(
            std::max<std::size_t>(1, std::min<std::size_t>({static_cast<std::size_t>(nk), max_k_by_int, max_k_by_mem})));

        if (k_elems > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            for (int k = 0; k < nk; ++k)
                for (auto& matrix : spin[k])
                    comm.bcast_large(matrix.c, matrix.size, k % nprocs);
            continue;
        }

        for (int kb = 0; kb < nk; kb += k_chunk)
        {
            const int ke = std::min(nk, kb + k_chunk);
            std::vector<int> recvcounts(nprocs, 0);
            std::vector<int> displs(nprocs, 0);
            std::vector<std::vector<int>> ks_by_rank(nprocs);
            for (int k = kb; k < ke; ++k) ks_by_rank[k % nprocs].push_back(k);
            int total_recv = 0;
            for (int r = 0; r < nprocs; ++r)
            {
                displs[r] = total_recv;
                recvcounts[r] = static_cast<int>(ks_by_rank[r].size() * k_elems);
                total_recv += recvcounts[r];
            }
            const auto& my_ks = ks_by_rank[myid];
            std::vector<cplxdb> sendbuf(std::max<std::size_t>(1, my_ks.size() * k_elems));
            for (std::size_t idx = 0; idx < my_ks.size(); ++idx)
            {
                const int k = my_ks[idx];
                cplxdb* dst = sendbuf.data() + idx * k_elems;
                for (int a = 0; a < 3; ++a)
                    std::memcpy(dst + a * mat_elems, spin[k][a].c, mat_elems * sizeof(cplxdb));
            }
            std::vector<cplxdb> recvbuf(std::max<int>(1, total_recv));
            MPI_Allgatherv(sendbuf.data(), recvcounts[myid], MPI_CXX_DOUBLE_COMPLEX,
                           recvbuf.data(), recvcounts.data(), displs.data(),
                           MPI_CXX_DOUBLE_COMPLEX, comm.comm);
            for (int r = 0; r < nprocs; ++r)
            {
                if (r == myid) continue;
                const auto& r_ks = ks_by_rank[r];
                const cplxdb* base = recvbuf.data() + displs[r];
                for (std::size_t idx = 0; idx < r_ks.size(); ++idx)
                {
                    const int k = r_ks[idx];
                    const cplxdb* src = base + idx * k_elems;
                    for (int a = 0; a < 3; ++a)
                        std::memcpy(spin[k][a].c, src + a * mat_elems, mat_elems * sizeof(cplxdb));
                }
            }
        }
    }
    double residuals[7] = {
        result.reference_metric_residual,
        result.live_metric_residual,
        result.hamiltonian_frame_residual_ha,
        result.fourier_roundtrip_residual_ha,
        result.native_dft_reference_residual_ha,
        result.native_dft_hermiticity_residual_ha,
        result.velocity_upper_diagonal_imaginary_ha_bohr,
    };
    comm.allreduce(MPI_IN_PLACE, residuals, 7, MPI_MAX);
    result.reference_metric_residual = residuals[0];
    result.live_metric_residual = residuals[1];
    result.hamiltonian_frame_residual_ha = residuals[2];
    result.fourier_roundtrip_residual_ha = residuals[3];
    result.native_dft_reference_residual_ha = residuals[4];
    result.native_dft_hermiticity_residual_ha = residuals[5];
    result.velocity_upper_diagonal_imaginary_ha_bohr = residuals[6];
}

LiveVelocityResult compute_live_headwing_velocity(
    const MeanField& reference, const MeanField& live,
    const SpinKMatrixMap& current_hamiltonian, const HeadwingAoOperators& operators,
    const std::vector<Vector3_Order<double>>& kpoints, const Vector3_Order<int>& period,
    const Matrix3& lattice, HamiltonianReconstructionResult* prepared,
    const MpiCommHandler* owners, VelocityOperatorCache* operator_cache)
{
    const int n = reference.get_n_bands();
    const int nk = reference.get_n_kpoints();
    if (live.get_n_bands() != n || live.get_n_kpoints() != nk ||
        live.get_n_spins() != reference.get_n_spins() ||
        live.get_n_aos() != reference.get_n_aos() ||
        live.get_n_spinor() != reference.get_n_spinor())
        throw std::invalid_argument(
            "QSGW current-HR velocity has inconsistent AO/mean-field dimensions");
    auto reconstruction = prepared ? std::move(*prepared)
                                   : reconstruct_qsgw_hamiltonian(reference, current_hamiltonian,
                                                                   operators, kpoints, period, lattice);
    LiveVelocityResult result;
    result.hamiltonian = std::move(reconstruction.hamiltonian);
    result.reference_metric_residual = reconstruction.reference_metric_residual;
    result.fourier_roundtrip_residual_ha = reconstruction.fourier_roundtrip_residual_ha;
    result.native_dft_reference_residual_ha = reconstruction.native_dft_reference_residual_ha;
    result.native_dft_hermiticity_residual_ha = reconstruction.native_dft_hermiticity_residual_ha;
    result.velocity.resize(reference.get_n_spins());

    std::vector<int> owned_ks;
    owned_ks.reserve(nk);
    for (int ik = 0; ik < nk; ++ik)
        if (!owners || ik % owners->nprocs == owners->myid) owned_ks.push_back(ik);

    if (operator_cache &&
        (operator_cache->operators_ptr != &operators || operator_cache->dimension != n ||
         !same_matrix3(operator_cache->lattice, lattice) ||
         !same_vec3_list(operator_cache->kpoints, kpoints)))
    {
        operator_cache->clear();
        operator_cache->operators_ptr = &operators;
        operator_cache->dimension = n;
        operator_cache->lattice = lattice;
        operator_cache->kpoints = kpoints;
    }

    for (int spin = 0; spin < reference.get_n_spins(); ++spin)
    {
        const auto& hr = result.hamiltonian[spin];
        const LocalizedVelocityPlan plan(hr, operators, lattice);
        result.velocity[spin].resize(nk);
        for (int ik = 0; ik < nk; ++ik)
        {
            result.velocity[spin][ik].reserve(3);
            for (int a = 0; a < 3; ++a) result.velocity[spin][ik].emplace_back(n, n);
        }

        // Populate missing invariant S(k)/dS(k)/r(k) entries in parallel once per owned k.
        if (operator_cache)
        {
            std::vector<int> missing_ks;
            for (int ik : owned_ks)
                if (!operator_cache->by_k.count(ik)) missing_ks.push_back(ik);
            if (!missing_ks.empty())
            {
                std::vector<CachedKOperators> built(missing_ks.size());
                std::exception_ptr err;
                int failed = 0;
#pragma omp parallel for schedule(static) if (missing_ks.size() > 1)
                for (int idx = 0; idx < static_cast<int>(missing_ks.size()); ++idx)
                {
                    int stop = 0;
#pragma omp atomic read
                    stop = failed;
                    if (stop) continue;
                    try
                    {
                        built[idx] = plan.evaluate_invariant_operators(kpoints[missing_ks[idx]]);
                    }
                    catch (...)
                    {
#pragma omp critical(qsgw_vel_cache_err)
                        {
                            if (!err) err = std::current_exception();
                        }
#pragma omp atomic write
                        failed = 1;
                    }
                }
                if (err) std::rethrow_exception(err);
                for (std::size_t idx = 0; idx < missing_ks.size(); ++idx)
                    operator_cache->by_k.emplace(missing_ks[idx], std::move(built[idx]));
            }
        }

        std::vector<double> live_m_err(owned_ks.size(), 0.0);
        std::vector<double> h_frame_err(owned_ks.size(), 0.0);
        std::vector<double> v_imag_err(owned_ks.size(), 0.0);
        std::exception_ptr proj_err;
        int proj_failed = 0;
#pragma omp parallel for schedule(static) if (owned_ks.size() > 1)
        for (int idx = 0; idx < static_cast<int>(owned_ks.size()); ++idx)
        {
            int stop = 0;
#pragma omp atomic read
            stop = proj_failed;
            if (stop) continue;
            try
            {
                const int ik = owned_ks[idx];
                const Matz u = ket_coefficients(live, spin, ik);
                std::vector<double> eigenvalues(n);
                for (int i = 0; i < n; ++i) eigenvalues[i] = live.get_eigenvals().at(spin)(ik, i);
                const CachedKOperators* cached =
                    operator_cache ? &operator_cache->by_k.at(ik) : nullptr;
                const auto projected = plan.project(kpoints[ik], eigenvalues, u, cached);
                live_m_err[idx] = projected.metric_residual;
                h_frame_err[idx] = projected.hamiltonian_frame_residual_ha;
                v_imag_err[idx] = projected.velocity_upper_diagonal_imaginary_ha_bohr;
                for (int a = 0; a < 3; ++a)
                {
                    auto& v = result.velocity[spin][ik][a];
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j) v(i, j) = projected.velocity_ha_bohr[a](i, j);
                }
            }
            catch (...)
            {
#pragma omp critical(qsgw_vel_proj_err)
                {
                    if (!proj_err) proj_err = std::current_exception();
                }
#pragma omp atomic write
                proj_failed = 1;
            }
        }
        if (proj_err) std::rethrow_exception(proj_err);
        for (std::size_t idx = 0; idx < owned_ks.size(); ++idx)
        {
            result.live_metric_residual = std::max(result.live_metric_residual, live_m_err[idx]);
            result.hamiltonian_frame_residual_ha =
                std::max(result.hamiltonian_frame_residual_ha, h_frame_err[idx]);
            result.velocity_upper_diagonal_imaginary_ha_bohr =
                std::max(result.velocity_upper_diagonal_imaginary_ha_bohr, v_imag_err[idx]);
        }
    }
    if (result.reference_metric_residual > 1e-6 || result.live_metric_residual > 1e-6 ||
        result.hamiltonian_frame_residual_ha > 1e-4 / HA2EV ||
        result.fourier_roundtrip_residual_ha > 1e-9 ||
        result.velocity_upper_diagonal_imaginary_ha_bohr > 1e-8)
    {
        std::ostringstream message;
        message << std::scientific << "QSGW current-HR velocity check failed: reference_metric="
                << result.reference_metric_residual
                << " live_metric=" << result.live_metric_residual
                << " frame_Ha=" << result.hamiltonian_frame_residual_ha
                << " FT_Ha=" << result.fourier_roundtrip_residual_ha
                << " diagonal_imag_HaBohr=" << result.velocity_upper_diagonal_imaginary_ha_bohr;
        throw std::runtime_error(message.str());
    }
    return result;
}
}  // namespace librpa_int::qsgw
