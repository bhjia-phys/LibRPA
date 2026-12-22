#ifndef LIBRPA_DRIVER_BZ_SAMPLING_UTILS_H
#define LIBRPA_DRIVER_BZ_SAMPLING_UTILS_H

#include <array>
#include <cstddef>
#include <vector>

namespace driver
{

// All indices are zero based. A compact export needs a complete set of
// representative numbers, since one low index may belong to either scheme.
std::vector<int> coulomb_scf_indices(std::size_t nk, const std::vector<int> &representatives,
                                     const std::vector<int> &file_indices);

struct CanonicalBzKvectors
{
    std::vector<double> kvectors;
    double maximum_reported_difference = 0.0;
};

CanonicalBzKvectors canonical_bz_kvectors_from_fractional(
    const std::vector<std::array<double, 3>> &fractional,
    const std::vector<double> &reported_cartesian,
    const std::array<double, 9> &reciprocal_cartesian, double consistency_tolerance);

}  // namespace driver

#endif
