#pragma once

#include "../math/spatial_fft.h"
#include "atom.h"

namespace librpa_int
{
// Serial LibRI builders normally stream one dense AO matrix at a time.
// Batch multiple requested R cells (including rank-local subsets on multi-rank runs)
// whenever the temporary matrices fit in 128 MiB.
inline std::vector<Vector3_Order<int>> batch_mean_field_cells(
    const std::map<Vector3_Order<int>, std::vector<atpair_t>> &requests,
    const std::vector<Vector3_Order<double>> &ks, int nao)
{
    constexpr std::size_t max_values = 128ULL * 1024ULL * 1024ULL / sizeof(std::complex<double>);
    if (ks.empty() || requests.size() <= 1 || nao <= 0)
        return {};
    const std::size_t nao_sz = static_cast<std::size_t>(nao);
    if (nao_sz > max_values / nao_sz || requests.size() > max_values / (nao_sz * nao_sz))
        return {};
    std::vector<Vector3_Order<int>> cells;
    cells.reserve(requests.size());
    for (const std::pair<const Vector3_Order<int>, std::vector<atpair_t>> &request : requests)
        cells.push_back(request.first);
    return cells;
}
}  // namespace librpa_int
