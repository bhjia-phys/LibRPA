#include "../core/soc_time_reversal.h"
#include "../core/symmetry_context.h"
#include "../core/soc_sector_projection.h"
#include "../core/soc_x_stars.h"
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#include <set>
#include <RI/global/Tensor.h>
#include <cassert>
#include <cstdio>
#include <limits>
#include <map>

// Emulate two separate producers and request both blocks on every rank.
// This exercises the same additive redistribution used for the KS rotation.
static void test_adjoint_redistribution(MPI_Comm comm, int rank, int size)
{
    using namespace librpa_int;
    using Z = std::complex<double>;
    using Key = std::pair<int, std::array<int,3>>;
    using BlockMap = std::map<int, std::map<Key, RI::Tensor<Z>>>;
    const Key jr{1, {1,0,0}}, ir{0, {-1,0,0}};
    SpinorRSpaceBlocks part;
    if (rank == 0)
    {
        ComplexMatrix x(1,1);
        x(0,0) = Z(1,3);
        part[1][0][jr] = x;
    }
    if (rank == size - 1)
    {
        ComplexMatrix y(1,1);
        y(0,0) = Z(5,-7);
        part[2][1][ir] = y;
    }
    pair_spinor_rspace_adjoint(part, {3,1,1});
    const std::set<int> atoms{0,1};
    for (int ab : {1,2})
    {
        BlockMap local;
        for (const auto& [i, row] : part[ab])
            for (const auto& [key, value] : row)
            {
                RI::Tensor<Z> t({1,1});
                t.ptr()[0] = value(0,0);
                local[i][key] = t;
            }
        const auto total = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
            comm, local, atoms, atoms);
        assert(total.size() == 1);
        const auto& row = total.at(ab - 1);
        assert(row.size() == 1);
        assert(row.at(ab == 1 ? jr : ir).ptr()[0] == Z(3, ab == 1 ? 5 : -5));
    }
}

static void test_screened_reality(MPI_Comm comm, int rank, int size)
{
    using namespace librpa_int::soc_tr;
    using Z = std::complex<double>;
    using Key = std::pair<int, std::array<int, 3>>;
    std::map<int, std::map<Key, RI::Tensor<Z>>> w;
    const Key a{1, {-1, 0, 0}}, b{1, {0, 0, 0}}, alias{1, {2, 0, 0}};
    auto accepted = [&](int atoms = 2, double threshold = 1.e-4) {
        auto status = screened_reality(comm, w, atoms, {3, 2, 1}, threshold);
        return status.unique && status.kept.fits();
    };
    if (!rank)
    {
        w[0][a] = RI::Tensor<Z>({1, 2});
        w[0][a].ptr()[0] = {2.e-4, 0};
        w[0][a].ptr()[1] = {0, 0};
    }
    if (rank == size - 1)
    {
        w[0][b] = RI::Tensor<Z>({1, 2});
        w[0][b].ptr()[0] = {0, 1.e-4}; // strict threshold
        w[0][b].ptr()[1] = {0, 0};
    }
    assert(!real_interaction(comm, w) && accepted());
    const auto split = screened_reality(comm, w, 2, {3, 2, 1}, 1.e-4);
    assert(split.tiles == 2 && split.retained == 1 && split.unique);
    assert(split.raw.error == 1.e-4 && split.raw.scale == 2.e-4 && !split.raw.fits());
    assert(split.kept.error == 0 && split.kept.scale == split.raw.scale && split.kept.fits());
    double peak = 0, reference = 0;
    for (double scale : {1.e-300, 1.e-5, 1., 1.e200})
        for (int i = -100; i <= 100; ++i)
        {
            const Z z{scale * i, scale * (i % 17)};
            assert(update_peak(z, peak));
            reference = std::max(reference, std::abs(z));
            assert(peak == reference);
        }
    assert(!update_peak({std::numeric_limits<double>::infinity(), 0.}, peak));
    assert(!update_peak({0., std::numeric_limits<double>::quiet_NaN()}, peak));
    assert(!update_peak({std::numeric_limits<double>::max(), std::numeric_limits<double>::max()}, peak));
    assert(!accepted(0) && !accepted(1000000) && !accepted(2, -1));
    if (size > 1)
    {
        assert(!accepted(rank ? 3 : 2));
        assert(!accepted(2, rank ? 2.e-4 : 1.e-4));
    }
    if (rank == size - 1) w[0][alias] = w[0][b];
    assert(!accepted()); // folded locally or across owners
    if (rank == size - 1)
    {
        w[0].erase(alias);
        w[0][b].ptr()[1] = {1.1e-4, 0};
    }
    assert(!accepted()); // another element keeps the entire complex tile
    if (rank == size - 1) w[0][b].ptr()[0] = {0, 1.e-11};
    assert(!accepted()); // relative limit
    if (rank == size - 1) w[0][b].ptr()[0] = {0, 1.e-13};
    assert(accepted());
    if (rank == size - 1)
    {
        w[0][b].ptr()[0] = {0, std::numeric_limits<double>::quiet_NaN()};
        w[0][b].ptr()[1] = {0, 0};
    }
    assert(!accepted());
}

#ifdef LIBRPA_HAS_SOC_X_STARS
static void test_soc_x_stars(MPI_Comm comm, int rank, int size)
{
    using namespace librpa_int;
    using namespace soc_x;
    const Z i(0, 1);
    assert(channel_sign({0., i, i, 0.}, true) == -1);
    assert(channel_sign({0., i, i, 0.}, false) == 0);
    assert(channel_sign({1., 0., 0., i}, false) == 0);
    assert(channel_sign({1., 0., 0., 1.}, true) == 0);
    Action op;
    op.anti = true;
    op.spin = -1;
    op.period = {3, 1, 1};
    op.ao = {{1, -1}};
    op.aux = {{1}};
    op.image = {0, 2, 1};
    assert(op.consistent(comm, 1.e-4));
    auto plan = op.stars(-1);
    const auto *source = plan.source({0, 0, -1, 0, 0});
    assert(source && *source == op.key(1));
    if (size > 1)
    {
        auto other = op;
        if (rank == 0) other.anti = false;
        assert(!other.consistent(comm, 1.e-4));
    }
    using JR = std::pair<int, Cell>;
    std::map<int, std::map<JR, RI::Tensor<double>>> c;
    std::map<int, std::map<JR, RI::Tensor<Z>>> g;
    const JR a{0, {1, 0, 0}}, b{0, {-1, 0, 0}}, alias{0, {2, 0, 0}};
    if (!rank)
    {
        c[0][a] = RI::Tensor<double>({1, 2, 2});
        g[0][a] = RI::Tensor<Z>({2, 2});
        for (int k = 0; k < 4; ++k)
        {
            c[0][a].ptr()[k] = k + 1;
            g[0][a].ptr()[k] = Z(k, k + 1);
        }
    }
    if (rank == size - 1)
    {
        c[0][b] = RI::Tensor<double>({1, 2, 2});
        g[0][b] = RI::Tensor<Z>({2, 2});
        for (int k = 0; k < 4; ++k)
        {
            double p = k == 1 || k == 2 ? -1 : 1;
            c[0][b].ptr()[k] = p * (k + 1);
            g[0][b].ptr()[k] = -p * Z(k, -k - 1);
        }
    }
    const auto check_c = [&] { return soc_tr::agree(comm, compare<double>(comm, op, c, 1.e-4, 1)); };
    const auto check_g = [&](int s) { return soc_tr::agree(comm, compare<Z>(comm, op, g, 0., s)); };
    assert(check_c() && check_g(-1) && !check_g(1));
    op.anti = false;
    assert(!check_g(-1));
    op.anti = true;
    if (!rank) c[0][alias] = c[0][a];
    assert(!check_c());
    if (!rank) c[0].erase(alias);
    if (rank == size - 1)
    {
        c[0][b].ptr()[0] += 1.e-6;
        g[0][b].ptr()[2] = {0, std::numeric_limits<double>::quiet_NaN()};
    }
    assert(!check_c() && !check_g(-1));
    if (rank == size - 1) g[0].erase(b);
    assert(!check_g(-1));
    if (rank == size - 1)
    {
        g[0][b] = RI::Tensor<Z>({2, 2});
        std::fill_n(g[0][b].ptr(), 4, Z{});
    }
    if (!rank)
    {
        std::fill_n(g[0][a].ptr(), 4, Z(1.e-16));
        g[0][{0, {0, 0, 0}}] = RI::Tensor<Z>({2, 2});
        std::fill_n(g[0].at({0, {0, 0, 0}}).ptr(), 4, Z{});
        g[0].at({0, {0, 0, 0}}).ptr()[0] = Z(0., 1.);
    }
    assert(!check_g(-1)); // the zero tile is removed even at zero threshold
    op.image[1] = 1;
    assert(!op.consistent(comm, 1.e-4));
}
#endif

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    const auto comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    test_adjoint_redistribution(comm, rank, size);
    test_screened_reality(comm, rank, size);
#ifdef LIBRPA_HAS_SOC_X_STARS
    test_soc_x_stars(comm, rank, size);
#endif
    unsetenv("LIBRPA_SOC_SECTOR_PROJECTION");
    assert(!librpa_int::soc_sector_projection_requested(comm));
    setenv("LIBRPA_SOC_SECTOR_PROJECTION", "1", 1);
    assert(librpa_int::soc_sector_projection_requested(comm));
    if (rank == 0)
        setenv("LIBRPA_SOC_SECTOR_PROJECTION", size > 1 ? "0" : "invalid", 1);
    bool rejected = false;
    try { (void)librpa_int::soc_sector_projection_requested(comm); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    unsetenv("LIBRPA_SOC_SECTOR_PROJECTION");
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
    Map scaled;
    if (rank == 0)
    {
        scaled[0][0] = RI::Tensor<Z>({1, 1});
        scaled[0][0].ptr()[0] = {0, 1.e-11};
    }
    assert(!real_interaction(comm, scaled));
    if (rank == size - 1)
    {
        scaled[0][1] = RI::Tensor<Z>({1, 1});
        scaled[0][1].ptr()[0] = {1., 0};
    }
    assert(real_interaction(comm, scaled));
    if (rank == 0) scaled[0][0].ptr()[0] = {1., 1.01e-10};
    assert(!real_interaction(comm, scaled));
    if (rank == 0) scaled[0][0].ptr()[0] = {std::numeric_limits<double>::infinity(), 0};
    assert(!real_interaction(comm, scaled));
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
    // One incompatible owner must force the original two collects everywhere.
    Map a = partner(upper, 1), b = partner(upper, 1);
    Map wrong_shape = partner(upper, 1);
    if (rank == size - 1) wrong_shape[3][7] = RI::Tensor<Z>({2, 1});
    assert(!combine_bubbles(comm, a, wrong_shape));
    Map wrong_key = partner(upper, 1);
    if (rank == size - 1) { wrong_key[3][8] = wrong_key[3].at(7); wrong_key[3].erase(7); }
    assert(!combine_bubbles(comm, a, wrong_key));
    assert(combine_bubbles(comm, a, b));
    if (rank == size - 1)
    {
        assert(a[3][7].ptr()[0] == Z(2, -4));
        assert(a[3][7].ptr()[1] == Z(6, 8));
        assert(b[3][7].ptr()[1] == Z(3, 4));
    }
    assert(combine_bubbles(comm, a, b));
    if (rank == size - 1) assert(a[3][7].ptr()[0] == Z(3, -6));
    setenv("LIBRPA_SOC_TR_REUSE", "1", 1);
    assert(requested(comm, true));
    if (!rank) unsetenv("LIBRPA_SOC_TR_REUSE");
    assert(!requested(comm, true));
    if (!rank) std::printf("SOC time reversal checks passed (%d ranks)\n", size);
    MPI_Finalize();
}
