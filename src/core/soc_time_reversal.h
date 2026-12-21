#pragma once

#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <string_view>
#include <new>
#include <vector>

namespace librpa_int::soc_tr
{

// Internal opt-in. An inconsistent setting must leave all ranks on the full path.
inline bool requested(MPI_Comm comm, bool eligible)
{
    const char *s = std::getenv("LIBRPA_SOC_TR_REUSE");
    int enabled = eligible && s && std::string_view(s) == "1";
    MPI_Allreduce(MPI_IN_PLACE, &enabled, 1, MPI_INT, MPI_MIN, comm);
    return enabled != 0;
}

// Check the actual local G(R,tau), not a spin label, degeneracy or a single
// sample. A different support/placement, a non-finite element or one broken
// partner on any rank invalidates the reuse for this pair of channels.
struct Residual
{
    static constexpr double absolute_limit = 1e-10;
    double error = 0;
    double scale = 0;

    void add(std::complex<double> a, std::complex<double> b)
    {
        const double diff = std::abs(a - b);
        if (!std::isfinite(diff)) error = 1;
        else error = std::max(error, diff);
        scale = std::max(scale, std::abs(a));
    }

    bool fits() const
    {
        return std::isfinite(scale) && error <= absolute_limit && error <= 1e-8 * scale;
    }
};

template<class Blocks>
Residual compare(const Blocks &upper, const Blocks &lower, double sign)
{
    if (upper.size() != lower.size()) return {1, 0};
    Residual r;
    for (const auto &[i, row] : upper)
    {
        const auto other = lower.find(i);
        if (other == lower.end() || other->second.size() != row.size()) return {1, 0};
        for (const auto &[jr, a] : row)
        {
            const auto it = other->second.find(jr);
            if (it == other->second.end()) return {1, 0};
            const auto &b = it->second;
            if (a.shape.size() != b.shape.size() ||
                !std::equal(a.shape.begin(), a.shape.end(), b.shape.begin()) ||
                !a.data || !b.data || a.data->size() != b.data->size()) return {1, 0};
            for (std::size_t k = 0; k < a.data->size(); ++k)
            {
                r.add((*b.data)[k], sign * std::conj((*a.data)[k]));
                if (r.error > Residual::absolute_limit) return r;
            }
        }
    }
    return r;
}

inline bool agree(MPI_Comm comm, Residual a, Residual b = {})
{
    std::array<double, 4> values{a.error, a.scale, b.error, b.scale};
    MPI_Allreduce(MPI_IN_PLACE, values.data(), 4, MPI_DOUBLE, MPI_MAX, comm);
    return Residual{values[0], values[1]}.fits() && Residual{values[2], values[3]}.fits();
}

// Skip hypot only when the triangle inequality proves the current peak
// cannot increase. The comparison near the screening cutoff still uses
// exactly the same complex modulus as the backend, including tiny values.
inline bool update_peak(std::complex<double> z, double &peak)
{
    const double x = std::abs(z.real()), y = std::abs(z.imag());
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    if (x + y < peak) return true;
    const double a = std::abs(z);
    if (!std::isfinite(a)) return false;
    peak = std::max(peak, a);
    return true;
}

// W must be real in the time and cell representation, before the frequency
// transform. An arbitrary complex screened interaction cannot be conjugated.
template<class Blocks>
bool real_interaction(MPI_Comm comm, const Blocks &w)
{
    Residual r;
    for (const auto &row : w)
        for (const auto &item : row.second)
        {
            const auto &tile = item.second;
            // An absolute failure is final. Relative failures must wait for
            // the global scale, including tiles on other ranks. In both cases
            // every rank takes part in exactly one agreement collective.
            if (!tile.data) return agree(comm, {1, 0});
            for (const auto &v : *tile.data)
            {
                if (std::abs(v.imag()) > Residual::absolute_limit || !update_peak(v, r.scale))
                    return agree(comm, {1, 0});
                r.error = std::max(r.error, std::abs(v.imag()));
            }
        }
    return agree(comm, r);
}

struct ScreenedReality
{
    Residual kept;
    bool unique;
    Residual raw{1, 0};
    int tiles = 0;
    int retained = 0;
};

// LibGDLA folds aliases and sums contributions *before* screening a W tile.
// Only a unique contributor per periodic key permits a local screening test.
// Scan both populations together. Unverified layouts use the raw route.
template<class Blocks>
ScreenedReality screened_reality(MPI_Comm comm, const Blocks &w, int atoms,
                                 const std::array<int, 3> &period, double threshold)
{
    // Bound temporary memory. Inconsistent layouts must not change collective counts.
    constexpr int limit = 1 << 20;
    int count = 1;
    for (int n : {atoms, atoms, period[0], period[1], period[2]})
    {
        if (n <= 0 || count > limit / n) { count = 0; break; }
        count *= n;
    }
    std::array<int, 5> layout{atoms, period[0], period[1], period[2], count};
    auto root = layout;
    MPI_Bcast(root.data(), 5, MPI_INT, 0, comm);
    double cutoff = threshold;
    MPI_Bcast(&cutoff, 1, MPI_DOUBLE, 0, comm);
    int ok = count && layout == root && cutoff == threshold && std::isfinite(cutoff) && cutoff > 0;
    std::vector<int> owners;
    if (ok)
    {
        try { owners.assign(count, 0); }
        catch (const std::bad_alloc &) { ok = 0; }
    }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    if (!ok) return {{1, 0}, false};

    Residual kept, raw;
    int valid = 1, tiles = 0, retained = 0;
    for (const auto &[i, row] : w)
        for (const auto &[jr, tile] : row)
        {
            if (i < 0 || i >= atoms || jr.first < 0 || jr.first >= atoms ||
                !tile.data || tile.data->size() == 0)
            {
                valid = 0;
                continue;
            }
            int index = i * atoms + jr.first;
            for (int d = 0; d < 3; ++d)
            {
                const int n = period[d];
                index = index * n + (jr.second[d] % n + n) % n;
            }
            if (owners[index]) valid = 0;
            owners[index] = 1;
            ++tiles;
            double magnitude = 0, imaginary = 0;
            for (const auto &v : *tile.data)
            {
                if (!update_peak(v, magnitude)) valid = 0;
                imaginary = std::max(imaginary, std::abs(v.imag()));
            }
            raw.error = std::max(raw.error, imaginary);
            raw.scale = std::max(raw.scale, magnitude);
            if (magnitude > cutoff)
            {
                ++retained;
                kept.error = std::max(kept.error, imaginary);
                kept.scale = std::max(kept.scale, magnitude);
            }
        }
    MPI_Allreduce(MPI_IN_PLACE, owners.data(), count, MPI_INT, MPI_SUM, comm);
    int counts[] = {1 - valid, tiles, retained};
    MPI_Allreduce(MPI_IN_PLACE, counts, 3, MPI_INT, MPI_SUM, comm);
    double values[] = {kept.error, kept.scale, raw.error, raw.scale};
    MPI_Allreduce(MPI_IN_PLACE, values, 4, MPI_DOUBLE, MPI_MAX, comm);
    const bool unique = !counts[0] && *std::max_element(owners.begin(), owners.end()) <= 1;
    return {{values[0], values[1]}, unique, {values[2], values[3]}, counts[1], counts[2]};
}

// Theta maps 00 to 11 with a plus and 01 to 10 with a minus. RI tensors
// share storage on copy. A separate buffer is needed for joint SU(2) restore.
template<class Blocks>
Blocks partner(const Blocks &source, double sign)
{
    Blocks result;
    for (const auto &[i, row] : source)
        for (const auto &[jr, a] : row)
        {
            auto &b = result[i].try_emplace(jr, a.shape).first->second;
            for (std::size_t k = 0; k < a.data->size(); ++k)
                (*b.data)[k] = sign * std::conj((*a.data)[k]);
        }
    return result;
}

template<class Blocks>
void sum_bubble_partners(Blocks &source)
{
    // Both G factors acquire the same sign. C is real, hence the partner
    // bubble is just the complex conjugate of this one, also for 01/10.
    for (auto &row : source)
        for (auto &item : row.second)
            for (auto &v : *item.second.data) v = 2.0 * v.real();
}

// A rank may own no blocks. Both channels must have exactly the same
// placement before we add locally, including on otherwise idle ranks.
template<class Blocks>
bool combine_bubbles(MPI_Comm comm, Blocks &first, const Blocks &second)
{
    const auto compatible = [&]() {
        if (first.size() != second.size()) return false;
        for (const auto &[i, row] : first)
        {
            const auto other = second.find(i);
            if (other == second.end() || other->second.size() != row.size()) return false;
            for (const auto &[jr, a] : row)
            {
                const auto it = other->second.find(jr);
                if (it == other->second.end()) return false;
                const auto &b = it->second;
                if (a.shape.size() != b.shape.size() ||
                    !std::equal(a.shape.begin(), a.shape.end(), b.shape.begin()) ||
                    !a.data || !b.data || a.data->size() != b.data->size()) return false;
            }
        }
        return true;
    };
    int ok = compatible();
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    if (!ok) return false;

    for (auto &[i, row] : first)
        for (auto &[jr, a] : row)
            a += second.at(i).at(jr);
    return true;
}

} // namespace librpa_int::soc_tr
