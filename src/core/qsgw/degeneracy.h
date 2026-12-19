#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace librpa_int
{
namespace qsgw
{

// Only roundoff in Hartree. Do not merge physically near-degenerate levels.
inline bool same_level(double left, double right)
{
    return std::abs(left - right) <= 64 * std::numeric_limits<double>::epsilon() *
                                         std::max({1.0, std::abs(left), std::abs(right)});
}

} // namespace qsgw
} // namespace librpa_int
