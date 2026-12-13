#include <cassert>
#include <iostream>
#include <valarray>

#include "../core/chi0_q_batch.h"

using namespace librpa_int;
using namespace librpa_int::chi0_q_batch;

namespace
{
double sample(int i, int j, int r, int a, int b)
{
    return (3 * i - 7 * j + r + 0.1 * a - 0.17 * b + 1.2) / (4 + a + b);
}

void check_fft()
{
    const std::array<int, 3> period{8, 8, 8};
    const Matrix3 lat(1, 1, 0, 1, 0, 1, 0, 1, 1);
    std::vector<Q> q;
    std::vector<Vector3_Order<int>> cells;
    constexpr int n = 512, ne = 37;
    std::vector<std::array<double, ne>> field(n);
    std::vector<double *> planes;
    for (int i = 0; i < n; ++i)
    {
        const int v = (311 * i + 85) % n;
        const double x = (v / 64 - 4) / 8., y = (v / 8 % 8 - 4) / 8., z = (v % 8 - 4) / 8.;
        q.emplace_back((x + y - z) / 2, (x + z - y) / 2, (y + z - x) / 2);
        cells.emplace_back(i % 8 - 4, i / 64 - 4, i / 8 % 8 - 4);
        for (int k = 0; k < ne; ++k) field[i][k] = std::sin(0.11 * i + 0.21 * k);
        planes.push_back(field[i].data());
    }
    const auto saved = field;
    RealFFTGrid plan(period, lat, q);
    assert(plan.available());
#ifdef LIBRPA_USE_FFTW
    assert(plan.uses_fftw());
#endif
    std::vector<double> scratch(2 * 2 * 32 * n);
    auto bad = cells;
    bad[0] = cells[1];
    assert(!plan.execute(bad, planes, ne, 2, 2., scratch.data()));
    assert(plan.execute(cells, planes, ne, 2, 2., scratch.data()));
    std::vector<Z> out(n * ne);
    plan.unpack(planes, ne, 0, n, ne, 2, out.data());
    for (int k = 0; k < n; ++k)
    {
        std::array<Z, ne> ref{};
        for (int i = 0; i < n; ++i)
        {
            const auto phase = std::polar(2., TWO_PI * (q[k] * (cells[i] * lat)));
            for (int e = 0; e < ne; ++e) ref[e] += saved[i][e] * phase;
        }
        for (int e = 0; e < ne; ++e) assert(std::abs(out[k * ne + e] - ref[e]) < 3.e-12);
    }
    q[1] = q[0];
    assert(!RealFFTGrid(period, lat, q).available());
    q[1].x += 0.00001;
    assert(!RealFFTGrid(period, lat, q).available());
}

void check(const BlacsCtxtHandler &grid, int spins, bool regular = false)
{
    AtomicBasis large(std::vector<std::size_t>{3, 2}), small(std::vector<std::size_t>{1, 2});
    const Matrix3 lat(1, 0.23, 0, 0.32, 1.2, 0, -0.1, 0.4, 1);
    std::vector<Q> qs{{.25, .13, .32}, {0, 0, 0},   {-.25, -.13, -.32}, {.4, .03, 0}, {.5, 0, 0},
                      {0, .3, .17},    {0, 0, .23}, {.13, -.11, .19},   {0, 0, -.23}};
    std::array<std::array<int, 3>, 3> cells{{{0, -2, 1}, {0, 0, 0}, {1, 0, 1}}};
    // One complete block and one sparse block in the same projection.
    // FFTW handles the odd-sized mesh, with a direct reference below.
    std::array<int, 3> period{};
    if (regular)
    {
        qs = {{0., 0., 1. / 3}, {0., 0., -1. / 3}, {0., 0., 0.}};
        cells = {{{0, 0, -1}, {0, 0, 0}, {0, 0, 1}}};
        period = {1, 1, 3};
#ifdef LIBRPA_USE_FFTW
        assert(RealFFTGrid(period, lat, qs).uses_fftw());
#endif
    }
    std::map<Q, ComplexMatrix> u;
    for (const auto &q : qs)
    {
        auto &x = u[q];
        x.create(3, 5);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 5; ++b)
                x(a, b) = Z(.06 * a - .14 * b + q.x, .13 * a + .12 * b - q.z);
    }
    RealBlocks input;
    std::vector<atpair_t> pairs;
    for (const auto &[i, j] : dispatch_upper_triangular_tasks(
             2, grid.myid, grid.nprows, grid.npcols, grid.myprow, grid.mypcol))
    {
        pairs.emplace_back(i, j);
        for (int r = 0; r < 3; ++r)
        {
            if (i == 1 || (j == 1 && r == 0)) continue;
            auto data = std::make_shared<std::valarray<double>>(large[i] * large[j]);
            for (int a = 0; a < int(large[i]); ++a)
                for (int b = 0; b < int(large[j]); ++b)
                    (*data)[a * large[j] + b] = sample(i, j, r, a, b);
            input[i][{j, cells[r]}] = RI::Tensor<double>({large[i], large[j]}, data);
        }
    }
    QBlocks out;
    // An insufficient workspace on just one rank must cause a collective fallback.
    assert(!transform(input, qs, pairs, lat, spins, u, large, small, grid, grid.myid == 0 ? 1 : 0,
                      out, period));
    assert(out.empty());
    {
        auto shared = input;
        assert(!transform(input, qs, pairs, lat, spins, u, large, small, grid, 0, out, period));
        assert(out.empty());
    }
    assert(transform(input, qs, pairs, lat, spins, u, large, small, grid, 0, out, period));
    assert(out.size() == (pairs.empty() ? 0 : qs.size()));
    for (const auto &q : qs)
    {
        Z full[5][5]{};
        for (int j = 0; j < 2; ++j)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < int(large[j]); ++b)
                {
                    auto &z = full[a][3 * j + b];
                    for (int r = j; r < 3; ++r)
                    {
                        const auto &v = cells[r];
                        const double phase = q.x * (v[0] + .32 * v[1] - .1 * v[2]) +
                                             q.y * (.23 * v[0] + 1.2 * v[1] + .4 * v[2]) +
                                             q.z * v[2];
                        z += 2. / spins * std::polar(1., TWO_PI * phase) * sample(0, j, r, a, b);
                    }
                    if (j) full[3 + b][a] = std::conj(z);
                }
        const auto &x = u.at(q);
        for (auto [i, j] : pairs)
        {
            const auto &got = out.at(q).at(i).at(j);
            assert(got.nr == int(small[i]) && got.nc == int(small[j]));
            for (int a = 0; a < got.nr; ++a)
                for (int b = 0; b < got.nc; ++b)
                {
                    Z expected{};
                    for (int k = 0; k < 5; ++k)
                        for (int h = 0; h < 5; ++h)
                            expected += x(i + a, k) * full[k][h] * std::conj(x(j + b, h));
                    assert(std::abs(got(a, b) - expected) < 2.e-12);
                }
        }
    }
}
}  // namespace
int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    {
        BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init();
        check_fft();
        grid.set_square_grid();
        check(grid, 1);
        check(grid, 1, true);
        grid.set_horizontal_grid();
        check(grid, 2);
        check(grid, 2, true);
        if (grid.myid == 0) std::cout << "test_chi0_q_batch passed\n";
    }
    MPI_Finalize();
}
