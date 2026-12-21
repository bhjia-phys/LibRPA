#pragma once

// Only the periodic backend with conjugating X images can consume this plan.
#if defined(LIBRPA_USE_LIBGDLA) && __has_include(<gdla/contractions/detail/periodic_chi_stars.hpp>) && \
    __has_include(<gdla/contractions/detail/periodic_gw_stars.hpp>)
#define LIBRPA_HAS_SOC_X_STARS 1
#include "atomic_basis.h"
#include "gdla_backend.h"
#include "soc_time_reversal.h"
#include "symmetry_context.h"

#include <climits>
#include <limits>
#include <ostream>

namespace librpa_int::soc_x
{
using Z = std::complex<double>;
using Key = std::array<int, 5>;
using Cell = std::array<int, 3>;

// A single-channel contraction cannot restore a linear combination of spins.
// The second sign passed to chi0 is conjugated. Both signs can use the same
// axes only when the spin phase of the off-diagonal channel is real.
inline int channel_sign(std::array<Z, 4> u, bool anti)
{
    if (anti) u = {std::conj(u[2]), std::conj(u[3]), -std::conj(u[0]), -std::conj(u[1])};
    constexpr double eps = 1.e-13;
    if (!(std::abs(u[1]) <= eps && std::abs(u[2]) <= eps &&
          std::abs(std::abs(u[0]) - 1) <= eps && std::abs(std::abs(u[3]) - 1) <= eps))
        return 0;
    const auto phase = u[0] * std::conj(u[3]);
    const int sign = phase.real() < 0 ? -1 : 1;
    return std::abs(phase - double(sign)) <= eps ? sign : 0;
}

inline bool all(MPI_Comm comm, bool ok)
{
    int valid = ok;
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, comm);
    return valid != 0;
}

struct Action
{
    // Restrict to site-preserving involutions with diagonal real AO and
    // auxiliary axes. spin is the phase for 01 and 10, and zero disables.
    int operation = -1, spin = 0;
    bool anti = false;
    Cell period{};
    std::vector<std::vector<int>> ao, aux;
    std::vector<int> image;

    int index(int i, int j, Cell r) const
    {
        if (i < 0 || j < 0 || size_t(i) >= ao.size() || size_t(j) >= ao.size()) return -1;
        int k = i * int(ao.size()) + j;
        for (int d = 0; d != 3; ++d)
            k = k * period[d] + (r[d] % period[d] + period[d]) % period[d];
        return k;
    }

    Key key(int k) const
    {
        Key a{};
        for (int d = 2; d >= 0; --d)
        {
            int x = k % period[d];
            a[d + 2] = x <= (period[d] - 1) / 2 ? x : x - period[d];
            k /= period[d];
        }
        a[1] = k % int(ao.size());
        a[0] = k / int(ao.size());
        return a;
    }

    bool valid() const
    {
        if (spin == 0 || std::abs(spin) != 1 || ao.empty() || ao.size() != aux.size()) return false;
        int n = 1;
        for (int m : {int(ao.size()), int(ao.size()), period[0], period[1], period[2]})
        {
            if (m <= 0 || n > (1 << 20) / m) return false;
            n *= m;
        }
        if (n != int(image.size())) return false;
        for (auto *basis : {&ao, &aux})
            for (const auto &axis : *basis)
            {
                if (axis.empty() || axis.size() > INT_MAX) return false;
                for (int s : axis) if (s != 1 && s != -1) return false;
            }
        bool useful = false;
        for (int k = 0; k < n; ++k)
        {
            const int p = image[k];
            if (p < 0 || p >= n || image[p] != k) return false;
            if (k == p) continue;
            auto a = key(k), b = key(p);
            if (a[0] != b[0] || a[1] != b[1]) return false;
            useful = true;
        }
        return useful;
    }

    // Exact agreement before using keys for point-to-point transfers.
    bool consistent(MPI_Comm comm, double threshold) const
    {
        std::vector<int> info;
        int ok = valid() && std::isfinite(threshold) && threshold >= 0;
        try
        {
            info = {operation, spin, int(anti), period[0], period[1], period[2], int(ao.size())};
            for (auto *basis : {&ao, &aux})
                for (const auto &v : *basis)
                {
                    info.push_back(int(v.size()));
                    info.insert(info.end(), v.begin(), v.end());
                }
            info.insert(info.end(), image.begin(), image.end());
        }
        catch (const std::exception &) { ok = 0; }
        int n = info.size() <= INT_MAX ? int(info.size()) : -1;
        double cut = threshold;
        MPI_Bcast(&n, 1, MPI_INT, 0, comm);
        MPI_Bcast(&cut, 1, MPI_DOUBLE, 0, comm);
        if (!all(comm, ok && n >= 0 && size_t(n) == info.size() && cut == threshold)) return false;
        std::array<int, 4096> buffer;
        for (int offset = 0; offset < n;)
        {
            const int len = std::min(n - offset, int(buffer.size()));
            std::copy_n(info.data() + offset, len, buffer.data());
            MPI_Bcast(buffer.data(), len, MPI_INT, 0, comm);
            if (!std::equal(buffer.data(), buffer.data() + len, info.data() + offset)) ok = 0;
            offset += len;
        }
        return all(comm, ok);
    }

    GdlaXStars stars(int phase) const
    {
        GdlaXStars plan;
        std::vector<int> u, a;
        const auto axis = [&](const auto &v, int s) {
            return plan.add_axis(int(v.size()), [&](int i, int j) { return i == j ? double(s * v[i]) : 0.; });
        };
        for (const auto &v : ao) a.push_back(axis(v, 1));
        for (const auto &v : aux) u.push_back(axis(v, phase));
        for (int k = 0; k < int(image.size()); ++k)
            if (k < image[k])
            {
                const auto src = key(k);
                plan.add_image(key(image[k]), src, u[src[0]], a[src[1]], a[src[0]], anti);
            }
        return plan;
    }
};

inline std::vector<int> diagonal(const ComplexMatrix &m)
{
    // No approximate diagonalization. Only strip conversion roundoff.
    constexpr double eps = 512 * std::numeric_limits<double>::epsilon();
    if (m.nr <= 0 || m.nr != m.nc) return {};
    std::vector<int> signs(m.nr);
    for (int i = 0; i < m.nr; ++i)
    {
        signs[i] = m(i, i).real() < 0 ? -1 : 1;
        for (int j = 0; j < m.nc; ++j)
            if (!(std::abs(m(j, i) - (i == j ? double(signs[i]) : 0.)) <= eps)) return {};
    }
    return signs;
}

inline Action select(const SymmetryContext &ctx, const AtomicBasis &aux, const AtomicBasis &ao, Cell period)
{
    if (!ctx.available || !ctx.has_explicit_spin_operations || ctx.atom_to_type.empty() ||
        !ao.has_l_shells() || !aux.has_l_shells()) return {};
    const int atoms = int(ctx.atom_to_type.size());
    int n = 1;
    for (int m : {atoms, atoms, period[0], period[1], period[2]})
    {
        if (m <= 0 || n > (1 << 20) / m) return {};
        n *= m;
    }
    const auto a = ao.build_species_basis_layouts(ctx.atom_to_type);
    const auto u = aux.build_species_basis_layouts(ctx.atom_to_type);
    for (const auto &op : ctx.spin_operations)
    {
        Action result;
        result.period = period;
        result.anti = op.antiunitary;
        result.spin = channel_sign(op.spin_u, op.antiunitary);
        if (!result.spin || op.spatial_id >= ctx.rspace_operations.size()) continue;
        result.operation = int(op.spatial_id);
        const auto &g = ctx.rspace_operations[op.spatial_id];
        const auto map = get_space_group_atom_mapping(g, ctx.input_coord_frac, ctx.atom_to_type, 1.e-7);
        bool ok = true;
        for (int i = 0; i < atoms; ++i)
            if (map.atom_map.at(i) != atom_t(i)) ok = false;
        if (!ok) continue;
        // Require a homomorphism of the finite translation group, even on
        // anisotropic meshes. An arbitrary permutation of cell labels is unsafe.
        auto rotate = [&](Cell r) {
            const auto v = multiply_row_vector(Vector3_Order<double>(r[0], r[1], r[2]), g.rotation);
            Cell y{};
            int i = 0;
            for (double x : {v.x, v.y, v.z})
            {
                if (!(std::abs(x - std::round(x)) < 1.e-9 && std::abs(x) < INT_MAX / 4)) ok = false;
                else y[i] = int(std::round(x));
                ++i;
            }
            return y;
        };
        for (int d = 0; d != 3; ++d)
        {
            Cell r{};
            r[d] = period[d];
            auto y = rotate(r);
            for (int e = 0; e != 3; ++e) if (y[e] % period[e] != 0) ok = false;
        }
        if (!ok) continue;
        for (int i = 0; i < atoms; ++i)
        {
            int type = ctx.atom_to_type.at(i);
            result.ao.push_back(diagonal(ctx.get_rotation_matrix(a, type, result.operation)));
            result.aux.push_back(diagonal(ctx.get_rotation_matrix(u, type, result.operation)));
            if (result.ao.back().empty() || result.aux.back().empty()) { ok = false; break; }
        }
        if (!ok) continue;
        result.image.resize(n);
        for (int k = 0; k < n; ++k)
        {
            auto key = result.key(k);
            auto v = rotate({key[2], key[3], key[4]});
            const auto shift = map.return_lattice[key[1]] - map.return_lattice[key[0]];
            v[0] += shift.x;
            v[1] += shift.y;
            v[2] += shift.z;
            result.image[k] = result.index(key[0], key[1], v);
        }
        if (ok && result.valid()) return result;
    }
    return {};
}

// Inspect the actual screened tensors. No global copy of C or G is made.
// For a nonlocal pair, the owner of the larger key sends one tile to the
// other owner. The directory and traversal order are identical on all ranks.
// Duplicate periodic contributions require folding in the backend, so they
// always select a direct evaluation here.
template <typename T, typename Blocks>
soc_tr::Residual compare(MPI_Comm comm, const Action &op, const Blocks &blocks, double cutoff, int phase)
{
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, Z>);
    constexpr bool coeff = std::is_same_v<T, double>;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const int n = int(op.image.size());
    std::vector<int> owners;
    std::vector<const T *> local;
    bool valid = phase == 1 || phase == -1;
    const auto size = [&](int k) {
        const auto key = op.key(k);
        return op.ao[key[0]].size() * op.ao[key[1]].size() * (coeff ? op.aux[key[0]].size() : 1);
    };
    try
    {
        local.resize(n);
        owners.resize(2 * n);
        for (const auto &[i, row] : blocks)
            for (const auto &[jr, tile] : row)
            {
                const int k = op.index(i, jr.first, jr.second);
                if (k < 0 || owners[2 * k] || !tile.data || tile.data->size() != size(k) ||
                    tile.shape.size() != (coeff ? 3 : 2) ||
                    (coeff && tile.shape[0] != op.aux[i].size()) ||
                    tile.shape[coeff ? 1 : 0] != op.ao[i].size() ||
                    tile.shape[coeff ? 2 : 1] != op.ao[jr.first].size())
                {
                    valid = false;
                    continue;
                }
                owners[2 * k] = 1;
                if constexpr (coeff)
                {
                    double peak = 0;
                    for (auto x : *tile.data)
                    {
                        if (!std::isfinite(x)) valid = false;
                        peak = std::max(peak, std::abs(x));
                    }
                    if (peak <= cutoff) continue;
                }
                // At zero G cutoff an all-zero tile is still absent in
                // the backend. One tiny but nonzero partner must fall back.
                else if (std::all_of(tile.ptr(), tile.ptr() + tile.data->size(),
                                     [](auto v) { return v == Z{}; })) continue;
                local[k] = tile.ptr();
                owners[2 * k + 1] = rank + 1;
            }
    }
    catch (const std::exception &) { valid = false; }
    if (!all(comm, valid)) return {1., 0.};
    MPI_Allreduce(MPI_IN_PLACE, owners.data(), 2 * n, MPI_INT, MPI_SUM, comm);
    const auto owner = [&](int k) { return owners[2 * k + 1] - 1; };
    size_t max_buffer = 0;
    bool any = false, remote = false;
    for (int k = 0; k < n; ++k)
    {
        const int p = op.image[k];
        if (owners[2 * k] > 1 || (owner(k) < 0) != (owner(p) < 0)) return {1., 0.};
        if (owner(k) < 0) continue;
        any = true;
        if (size(k) > size_t(INT_MAX) / sizeof(T)) return {1., 0.};
        if (k < p && owner(k) != owner(p))
        {
            remote = true;
            if (rank == owner(k)) max_buffer = std::max(max_buffer, size(k));
        }
    }
    if (!any) return {1., 0.};
    std::vector<T> buffer;
    try { buffer.resize(max_buffer); }
    catch (const std::exception &) { valid = false; }
    if (!all(comm, valid)) return {1., 0.};
    MPI_Comm channel = MPI_COMM_NULL;
    if (remote) MPI_Comm_dup(comm, &channel);
    soc_tr::Residual residual;
    for (int k = 0; k < n; ++k)
    {
        const int p = op.image[k];
        if (k > p || owner(k) < 0 || (rank != owner(k) && rank != owner(p))) continue;
        const T *target = local[p];
        if (owner(p) != owner(k))
        {
            const int bytes = int(size(k) * sizeof(T));
            if (rank == owner(p))
            {
                MPI_Send(target, bytes, MPI_BYTE, owner(k), 0, channel);
                continue;
            }
            MPI_Recv(buffer.data(), bytes, MPI_BYTE, owner(p), 0, channel, MPI_STATUS_IGNORE);
            target = buffer.data();
        }
        // Complete the scheduled transfers even after a local mismatch.
        if (residual.error > soc_tr::Residual::absolute_limit) continue;
        const auto key = op.key(k);
        const auto &left = op.ao[key[0]], &right = op.ao[key[1]], &aux = op.aux[key[0]];
        const T *source = local[k];
        for (size_t m = 0; m < (coeff ? aux.size() : 1); ++m)
            for (int i : left)
            {
                const int s = phase * i * (coeff ? aux[m] : 1);
                for (int j : right)
                {
                    const auto value = *source++;
                    if constexpr (coeff)
                    {
                        const double error = std::abs(*target++ - (s * j) * value);
                        residual.error = std::max(residual.error, error);
                        residual.scale = std::max(residual.scale, std::abs(value));
                    }
                    else
                    {
                        const auto expected = double(s * j) * (op.anti ? std::conj(value) : value);
                        const auto diff = *target++ - expected;
                        if (!soc_tr::update_peak(diff, residual.error) ||
                            !soc_tr::update_peak(value, residual.scale)) residual.error = 1.;
                    }
                }
            }
    }
    if (remote) MPI_Comm_free(&channel);
    return residual;
}

// Lives for one solver invocation. Keep the previous plan only while it is
// valid for the new channel. Explicitly clear it on a failed comparison.
class Reuse
{
    Action op_;
    int installed_ = 0;

  public:
    explicit operator bool() const { return op_.spin != 0; }
    template<class Blocks>
    void prepare(MPI_Comm comm, bool eligible, const SymmetryContext &ctx, const AtomicBasis &aux,
                 const AtomicBasis &ao, Cell period, const Blocks &c, double cutoff, std::ostream &log)
    {
        const char *flag = std::getenv("LIBRPA_SOC_X_REUSE");
        if (!all(comm, eligible && flag && std::string_view(flag) == "1")) return;
        Action op;
        try { op = select(ctx, aux, ao, period); }
        catch (const std::exception &e) { log << "SOC X selection " << e.what() << '\n'; }
        if (!op.consistent(comm, cutoff))
        {
            log << "SOC X no common fixed-site action\n";
            return;
        }
        auto check = compare<double>(comm, op, c, cutoff, 1);
        // C is static and real. Demand near-roundoff agreement before
        // considering the time-dependent Green functions.
        bool ok = soc_tr::agree(comm, check) && all(comm, check.error <= 1.e-12);
        log << "SOC X C operation=" << op.operation << " anti=" << op.anti
            << " local_error=" << check.error << " valid=" << ok << '\n';
        if (ok) op_ = std::move(op);
    }

    template<class Solver, class Blocks>
    bool apply(MPI_Comm comm, Solver &solver, const Blocks &pos, const Blocks &neg,
               int bra, int ket, std::ostream &log)
    {
        if (!*this) return false;
        const int phase = bra == ket ? 1 : op_.spin;
        const auto a = compare<Z>(comm, op_, pos, 0., phase);
        const auto b = compare<Z>(comm, op_, neg, 0., phase);
        int next = soc_tr::agree(comm, a, b) ? phase : 0;
        if (installed_ != next)
        {
            GdlaXStars stars;
            bool ok = true;
            try { if (next) stars = op_.stars(next); }
            catch (const std::exception &) { ok = false; }
            if (!all(comm, ok)) { next = 0; stars = {}; }
            solver.set_x_stars(std::move(stars));
            installed_ = next;
        }
        log << "SOC X G bra=" << bra << " ket=" << ket << " local_pos=" << a.error
            << " local_neg=" << b.error << " phase=" << next << '\n';
        return next != 0;
    }
};
} // namespace librpa_int::soc_x
#endif
