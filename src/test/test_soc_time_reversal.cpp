#include "../core/soc_time_reversal.h"
#include <RI/global/Tensor.h>
#include <cassert>
#include <cstdio>
#include <limits>
#include <map>

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    const auto comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    using namespace librpa_int::soc_tr;
    using Z = std::complex<double>;
    using Map = std::map<int, std::map<int, RI::Tensor<Z>>>;
    // Deliberately leave idle ranks in the collective.
    Map upper;
    if (rank == size - 1)
    {
        upper[3][7] = RI::Tensor<Z>({1, 2});
        upper[3][7].ptr()[0] = {1, 2};
        upper[3][7].ptr()[1] = {3, -4};
    }
    auto down = partner(upper, 1);
    auto cross = partner(upper, -1);
    assert(agree(comm, compare(upper, down, 1), compare(upper, cross, -1)));
    assert(!agree(comm, compare(upper, cross, 1)));
    if (!upper.empty())
    {
        assert(down[3][7].ptr()[0] == Z(1, -2));
        assert(cross[3][7].ptr()[1] == Z(-3, -4));
        cross[3][7].ptr()[1] += 1e-5;
    }
    assert(!agree(comm, compare(upper, down, 1), compare(upper, cross, -1)));
    assert(!real_interaction(comm, upper));
    sum_bubble_partners(down);
    assert(real_interaction(comm, down));
    if (!upper.empty())
    {
        assert(upper[3][7].ptr()[0] == Z(1, 2));
        assert(down[3][7].ptr()[1] == Z(6, 0));
        down[3][7].ptr()[0] = std::numeric_limits<double>::quiet_NaN();
    }
    assert(!real_interaction(comm, down));
    assert(!agree(comm, compare(upper, Map{}, -1)));
    if (!upper.empty()) down[3][7] = RI::Tensor<Z>({2, 1});
    assert(!agree(comm, compare(upper, down, 1)));
    setenv("LIBRPA_SOC_TR_REUSE", "1", 1);
    assert(requested(comm, true));
    if (!rank) unsetenv("LIBRPA_SOC_TR_REUSE");
    assert(!requested(comm, true));
    if (!rank) std::printf("SOC time reversal checks passed (%d ranks)\n", size);
    MPI_Finalize();
}
