#include "fine_optics.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../math/lapack_connector.h"
#include "../../math/symmetry.h"
#include "../../utils/constants.h"
#include "../../utils/error.h"
#include "../dielecmodel.h"

namespace librpa_int::qsgw
{
namespace
{

using localized_operator::complete_hermitian_upper;
using localized_operator::phase;
using localized_operator::zero_matrix;

struct Int3Key
{
    std::array<std::int64_t, 3> c{{0, 0, 0}};

    bool operator<(const Int3Key& other) const noexcept { return c < other.c; }
    bool operator==(const Int3Key& other) const noexcept { return c == other.c; }
};

struct OpticalCell
{
    Int3Key idx{};
    int level = 0;
    double weight = 0.0;
    double unweighted_indicator = 0.0;
    bool evaluated = false;
};

struct GridSymOp
{
    // Exact integer matrix acting on row index vectors modulo M:
    //   idx_out[b] = (sum_a idx_in[a] * mat[a][b]) mod M[b]
    // Wait: we apply directly via apply_space_group_rotation_to_kpoint on exact
    // rational fractions so row/column conventions match SpaceGroupSymOp identically.
    SpaceGroupSymOp spatial;
    bool antiunitary = false;
};

inline std::int64_t wrap_mod(const std::int64_t value, const std::int64_t mod) noexcept
{
    const std::int64_t rem = value % mod;
    return rem < 0 ? rem + mod : rem;
}

bool try_map_index_under_op(const GridSymOp& op, const Int3Key& in,
                            const std::array<std::int64_t, 3>& grid, Int3Key& out)
{
    const Vector3_Order<double> k(
        static_cast<double>(in.c[0]) / static_cast<double>(grid[0]),
        static_cast<double>(in.c[1]) / static_cast<double>(grid[1]),
        static_cast<double>(in.c[2]) / static_cast<double>(grid[2]));
    auto k_rot = apply_space_group_rotation_to_kpoint(op.spatial, k);
    if (op.antiunitary) k_rot = Vector3_Order<double>(-k_rot.x, -k_rot.y, -k_rot.z);
    const std::array<double, 3> coords{k_rot.x, k_rot.y, k_rot.z};
    for (int a = 0; a < 3; ++a)
    {
        const double scaled = coords[a] * static_cast<double>(grid[a]);
        const double rounded = std::round(scaled);
        if (!std::isfinite(scaled) || std::abs(scaled - rounded) > 1.0e-5) return false;
        out.c[a] = wrap_mod(static_cast<std::int64_t>(std::llround(rounded)), grid[a]);
    }
    return true;
}

std::vector<GridSymOp> collect_grid_preserving_ops(
    const SymmetryContext* symmetry_context, const std::array<std::int64_t, 3>& grid)
{
    std::vector<GridSymOp> ops;
    if (symmetry_context == nullptr || !symmetry_context->available) return ops;

    auto maybe_add = [&](const SpaceGroupSymOp& spatial, const bool antiunitary)
    {
        GridSymOp candidate{spatial, antiunitary};
        // A linear map preserves the subgrid iff all 3 elementary subgrid basis
        // vectors map onto integer subgrid points.
        for (int a = 0; a < 3; ++a)
        {
            if (grid[a] <= 1) continue;
            Int3Key unit{};
            unit.c[a] = 1;
            Int3Key mapped{};
            if (!try_map_index_under_op(candidate, unit, grid, mapped)) return;
        }
        ops.push_back(candidate);
    };

    if (!symmetry_context->spin_operations.empty())
    {
        for (const auto& spin_op : symmetry_context->spin_operations)
        {
            if (spin_op.spatial_id < 0 ||
                spin_op.spatial_id >= static_cast<int>(symmetry_context->rspace_operations.size()))
                continue;
            maybe_add(symmetry_context->rspace_operations[static_cast<std::size_t>(spin_op.spatial_id)],
                      spin_op.antiunitary);
        }
    }
    else
    {
        for (const auto& spatial : symmetry_context->rspace_operations)
            maybe_add(spatial, false);
    }
    return ops;
}

std::vector<int> extract_insulating_occupations(const MeanField& live_mf,
                                                const PeriodicBoundaryData& pbc)
{
    const int n_spin = live_mf.get_n_spins();
    const int nk = live_mf.get_n_kpoints();
    const int n_states = live_mf.get_n_states();
    const int n_spinor = live_mf.get_n_spinor();
    if (n_spin <= 0 || nk <= 0 || n_states <= 1 || n_spinor <= 0)
        throw LIBRPA_INVALID_ARGUMENT(
            "QSGW fine-k H(R) optical refinement requires a valid initialized mean field");

    const double capacity_factor = 2.0 / static_cast<double>(n_spin * n_spinor);
    std::vector<int> n_occ(static_cast<std::size_t>(n_spin), -1);
    for (int spin = 0; spin < n_spin; ++spin)
    {
        const auto& wg = live_mf.get_weight().at(static_cast<std::size_t>(spin));
        for (int ik = 0; ik < nk; ++ik)
        {
            const double wk = (ik < static_cast<int>(pbc.weight_k.size()) && pbc.weight_k[ik] > 0.0)
                                  ? pbc.weight_k[ik]
                                  : (1.0 / static_cast<double>(nk));
            const double capacity = capacity_factor * wk;
            int occ_count = 0;
            bool seen_unocc = false;
            for (int ib = 0; ib < n_states; ++ib)
            {
                const double raw = wg(ik, ib);
                const double f = raw / capacity;
                if (!std::isfinite(f))
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW fine-k H(R) optical refinement found non-finite occupation weights");
                if (std::abs(f - 1.0) <= 1.0e-8)
                {
                    if (seen_unocc)
                        throw LIBRPA_INVALID_ARGUMENT(
                            "QSGW fine-k H(R) interband optical refinement requires contiguous "
                            "integer band occupancy at every k-point");
                    ++occ_count;
                }
                else if (std::abs(f) <= 1.0e-8)
                {
                    seen_unocc = true;
                }
                else
                {
                    throw LIBRPA_INVALID_ARGUMENT(
                        "QSGW fine-k H(R) interband optical refinement requires an insulating "
                        "entering state with uniform integer band filling across k-points");
                }
            }
            if (occ_count <= 0 || occ_count >= n_states)
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW fine-k H(R) optical refinement requires both occupied and unoccupied "
                    "bands");
            if (n_occ[static_cast<std::size_t>(spin)] < 0)
                n_occ[static_cast<std::size_t>(spin)] = occ_count;
            else if (n_occ[static_cast<std::size_t>(spin)] != occ_count)
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW fine-k H(R) interband optical refinement requires uniform integer band "
                    "filling across all k-points");
        }
    }
    return n_occ;
}

struct FastHSBlocks
{
    std::vector<std::pair<Vector3_Order<int>, const Matz*>> h_blocks;
    std::vector<std::pair<Vector3_Order<int>, const Matz*>> s_blocks;
    int dim = 0;
};

struct ThreadEigensolveWorkspace
{
    std::vector<cplxdb> work;
    std::vector<double> rwork;
    int dim = 0;

    void ensure(const int n, cplxdb* a_ptr, cplxdb* b_ptr, double* w_ptr)
    {
        if (dim == n && !work.empty()) return;
        dim = n;
        rwork.resize(static_cast<std::size_t>(std::max(1, 3 * n - 2)));
        const int itype = 1;
        const char jobz = 'V', uplo = 'U';
        int info = 0;
        int lwork = -1;
        cplxdb query{};
        int n_copy = n;
        zhegv_(&itype, &jobz, &uplo, &n_copy, a_ptr, &n_copy, b_ptr, &n_copy, w_ptr, &query,
               &lwork, rwork.data(), &info);
        if (info != 0)
            throw LIBRPA_RUNTIME_ERROR("Fine-k localized zhegv workspace query failed");
        const int opt = std::max(std::max(1, 2 * n - 1), static_cast<int>(std::ceil(query.real())));
        work.resize(static_cast<std::size_t>(opt));
    }
};

LocalizedVelocityResult solve_point_with_plan(const FastHSBlocks& hs,
                                              const LocalizedVelocityPlan& plan,
                                              const Vector3_Order<double>& k,
                                              ThreadEigensolveWorkspace& ws)
{
    const int n = hs.dim;
    Matz h = zero_matrix(n);
    for (const auto& [r, blk] : hs.h_blocks)
    {
        const cplxdb ph = phase(k, r);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) h(i, j) += ph * (*blk)(i, j);
    }
    Matz s = zero_matrix(n);
    for (const auto& [r, blk] : hs.s_blocks)
    {
        const cplxdb ph = phase(k, r);
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j) s(i, j) += ph * (*blk)(i, j);
    }
    s = complete_hermitian_upper(s);

    Matz coeffs = h.copy();
    coeffs.swap_to_col_major();
    Matz overlap = s.copy();
    overlap.swap_to_col_major();
    std::vector<double> evals(static_cast<std::size_t>(n), 0.0);

    ws.ensure(n, coeffs.ptr(), overlap.ptr(), evals.data());
    const int itype = 1;
    const char jobz = 'V', uplo = 'U';
    int n_copy = n;
    int lwork = static_cast<int>(ws.work.size());
    int info = 0;
    zhegv_(&itype, &jobz, &uplo, &n_copy, coeffs.ptr(), &n_copy, overlap.ptr(), &n_copy,
           evals.data(), ws.work.data(), &lwork, ws.rwork.data(), &info);
    if (info != 0)
    {
        std::ostringstream oss;
        oss << "QSGW fine-k localized generalized eigensolve failed (LAPACK info=" << info << ")";
        throw LIBRPA_RUNTIME_ERROR(oss.str());
    }
    coeffs.swap_to_row_major();
    return plan.project(k, evals, coeffs);
}

struct FinalQuadPoint
{
    Vector3_Order<double> kfrac{};
    double weight = 0.0;
};

struct SolvedPointForWing
{
    Vector3_Order<double> kfrac{};
    double weight = 0.0;
    // [spin][spinor] -> column-major (n_aos x n_states) WFC matching diele_func layout
    std::vector<std::vector<std::vector<cplxdb>>> wfc_col;
    // [spin] -> flattened (m * n_unocc + (n - n_occ)) pairs with egap2 and v(n, m)[3]
    std::vector<std::vector<double>> egap2;
    std::vector<std::vector<std::array<cplxdb, 3>>> vel_nm;
};

}  // namespace

RefinedOpticsResult evaluate_refined_qsgw_headwing(
    const MeanField& live_mf,
    const std::vector<LocalizedMatrix>& hr_hamiltonian,
    const HeadwingAoOperators& ao_operators,
    const PeriodicBoundaryData& pbc,
    const SymmetryContext* symmetry_context,
    const AtomicBasis& basis_wfc,
    const AtomicBasis& basis_aux,
    const Cs_LRI* headwing_cs,
    const std::vector<double>& frequencies_ha,
    const MpiCommHandler& comm,
    const bool need_wing,
    const RefinedOpticsSettings& settings)
{
    if (settings.base_factor < 1 || settings.base_factor > 16)
        throw LIBRPA_INVALID_ARGUMENT("qsgw_optics_k_base_factor must be in [1, 16]");
    if (settings.refine_depth < 0 || settings.refine_depth > 5)
        throw LIBRPA_INVALID_ARGUMENT("qsgw_optics_k_refine_depth must be in [0, 5]");
    if (!std::isfinite(settings.refine_tol) || settings.refine_tol < 0.0 ||
        (settings.refine_depth > 0 && settings.refine_tol <= 0.0))
        throw LIBRPA_INVALID_ARGUMENT(
            "qsgw_optics_k_refine_tol must be finite and positive when refine_depth > 0");
    if (frequencies_ha.empty())
        throw LIBRPA_INVALID_ARGUMENT("QSGW fine-k optical refinement requires frequency nodes");
    if (need_wing)
    {
#ifndef LIBRPA_USE_LIBRI
        throw LIBRPA_RUNTIME_ERROR(
            "QSGW fine-k analytic optical wing requires LibRI tensor support; build with "
            "LIBRPA_USE_LIBRI=ON");
#else
        if (headwing_cs == nullptr)
            throw LIBRPA_INVALID_ARGUMENT("QSGW fine-k optical wing requires RI coefficients Cs");
        if (!headwing_cs->use_libri)
            throw LIBRPA_INVALID_ARGUMENT(
                "QSGW fine-k analytic optical wing requires LibRI real-space Cs_data");
#endif
    }

    const int n_spin = live_mf.get_n_spins();
    const int n_states = live_mf.get_n_states();
    const int n_aos = live_mf.get_n_aos();
    const int n_spinor = live_mf.get_n_spinor();
    const bool use_soc = n_spinor > 1;
    const int n_dim = n_aos * n_spinor;
    if (static_cast<int>(hr_hamiltonian.size()) != n_spin || ao_operators.dimension != n_dim ||
        n_states != n_dim)
        throw LIBRPA_INVALID_ARGUMENT(
            "QSGW fine-k H(R) optical refinement requires complete square localized H/S/r");
    if (pbc.period.x <= 0 || pbc.period.y <= 0 || pbc.period.z <= 0)
        throw LIBRPA_INVALID_ARGUMENT("QSGW fine-k optical refinement requires positive mesh periods");

    const auto n_occ_per_spin = extract_insulating_occupations(live_mf, pbc);

    // Prepare LocalizedVelocityPlan and flat block lists once per spin.
    std::vector<LocalizedVelocityPlan> plans;
    std::vector<FastHSBlocks> hs_blocks(static_cast<std::size_t>(n_spin));
    plans.reserve(static_cast<std::size_t>(n_spin));
    for (int spin = 0; spin < n_spin; ++spin)
    {
        plans.emplace_back(hr_hamiltonian[static_cast<std::size_t>(spin)], ao_operators, pbc.latvec);
        auto& hs = hs_blocks[static_cast<std::size_t>(spin)];
        hs.dim = n_dim;
        hs.h_blocks.reserve(hr_hamiltonian[static_cast<std::size_t>(spin)].size());
        for (const auto& [r, blk] : hr_hamiltonian[static_cast<std::size_t>(spin)])
            hs.h_blocks.emplace_back(r, &blk);
        hs.s_blocks.reserve(ao_operators.overlap.size());
        for (const auto& [r, blk] : ao_operators.overlap) hs.s_blocks.emplace_back(r, &blk);
    }

    const std::array<int, 3> base_period{pbc.period.x, pbc.period.y, pbc.period.z};
    const std::array<bool, 3> active_axis{base_period[0] > 1, base_period[1] > 1,
                                          base_period[2] > 1};
    const std::array<std::int64_t, 3> sub_factor{active_axis[0] ? 3 : 1, active_axis[1] ? 3 : 1,
                                                  active_axis[2] ? 3 : 1};
    const std::int64_t children_per_parent = sub_factor[0] * sub_factor[1] * sub_factor[2];

    auto grid_at_level = [&](const int level) -> std::array<std::int64_t, 3>
    {
        std::array<std::int64_t, 3> m{};
        for (int a = 0; a < 3; ++a)
        {
            std::int64_t val =
                active_axis[a] ? static_cast<std::int64_t>(base_period[a]) * settings.base_factor : 1;
            for (int l = 0; l < level; ++l) val *= sub_factor[a];
            m[a] = val;
        }
        return m;
    };

    // Level 0 uniform grid.
    const auto grid0 = grid_at_level(0);
    const std::int64_t n0_total = grid0[0] * grid0[1] * grid0[2];
    const double w0 = 1.0 / static_cast<double>(n0_total);
    std::vector<OpticalCell> cells;
    cells.reserve(static_cast<std::size_t>(n0_total));
    for (std::int64_t ix = 0; ix < grid0[0]; ++ix)
        for (std::int64_t iy = 0; iy < grid0[1]; ++iy)
            for (std::int64_t iz = 0; iz < grid0[2]; ++iz)
                cells.push_back({Int3Key{{ix, iy, iz}}, 0, w0, 0.0, false});

    const double omega0 = frequencies_ha.front();
    const double omega0_sq = omega0 * omega0;
    constexpr double min_gap_guard_ha = 1.0e-6;

    // Adaptive refinement loop (runs only when settings.refine_depth > 0).
    int levels_executed = 0;
    for (int cur_level = 0; cur_level < settings.refine_depth; ++cur_level)
    {
        // Identify unevaluated cells to score at omega0.
        std::vector<std::size_t> to_eval;
        for (std::size_t i = 0; i < cells.size(); ++i)
            if (!cells[i].evaluated) to_eval.push_back(i);

        const std::size_t n_eval = to_eval.size();
        std::vector<double> eval_scores(n_eval, 0.0);
        std::atomic<int> local_err{0};
        std::string local_err_msg;

        if (n_eval > 0)
        {
            std::vector<std::size_t> my_indices;
            for (std::size_t u = static_cast<std::size_t>(comm.myid); u < n_eval;
                 u += static_cast<std::size_t>(comm.nprocs))
                my_indices.push_back(u);

#pragma omp parallel
            {
                ThreadEigensolveWorkspace ws;
#pragma omp for schedule(dynamic)
                for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(my_indices.size());
                     ++ii)
                {
                    if (local_err.load(std::memory_order_relaxed) != 0) continue;
                    const std::size_t u = my_indices[static_cast<std::size_t>(ii)];
                    const auto& cell = cells[to_eval[u]];
                    const auto g = grid_at_level(cell.level);
                    const Vector3_Order<double> k(
                        static_cast<double>(cell.idx.c[0]) / static_cast<double>(g[0]),
                        static_cast<double>(cell.idx.c[1]) / static_cast<double>(g[1]),
                        static_cast<double>(cell.idx.c[2]) / static_cast<double>(g[2]));
                    try
                    {
                        double trace_sum = 0.0;
                        for (int spin = 0; spin < n_spin; ++spin)
                        {
                            const auto solved = solve_point_with_plan(
                                hs_blocks[static_cast<std::size_t>(spin)],
                                plans[static_cast<std::size_t>(spin)], k, ws);
                            const int n_occ = n_occ_per_spin[static_cast<std::size_t>(spin)];
                            const double direct_gap =
                                solved.eigenvalues_ha[static_cast<std::size_t>(n_occ)] -
                                solved.eigenvalues_ha[static_cast<std::size_t>(n_occ - 1)];
                            if (!std::isfinite(direct_gap) || direct_gap <= min_gap_guard_ha)
                            {
                                throw LIBRPA_RUNTIME_ERROR(
                                    "QSGW fine-k optical refinement encountered a direct gap "
                                    "closure (<= 1e-6 Ha); analytic interband head/wing is "
                                    "ill-defined");
                            }
                            for (int m = 0; m < n_occ; ++m)
                            {
                                const double em = solved.eigenvalues_ha[static_cast<std::size_t>(m)];
                                for (int n = n_occ; n < n_states; ++n)
                                {
                                    const double de =
                                        solved.eigenvalues_ha[static_cast<std::size_t>(n)] - em;
                                    const double v2 =
                                        std::norm(solved.velocity_ha_bohr[0](n, m)) +
                                        std::norm(solved.velocity_ha_bohr[1](n, m)) +
                                        std::norm(solved.velocity_ha_bohr[2](n, m));
                                    trace_sum += 2.0 * v2 / (de * (de * de + omega0_sq));
                                }
                            }
                        }
                        eval_scores[u] = trace_sum;
                    }
                    catch (const std::exception& ex)
                    {
#pragma omp critical(fine_optics_eval_err)
                        {
                            if (local_err.load(std::memory_order_relaxed) == 0)
                            {
                                local_err.store(1, std::memory_order_relaxed);
                                local_err_msg = ex.what();
                            }
                        }
                    }
                }
            }
        }

        int local_err_flag = local_err.load(std::memory_order_relaxed);
        int global_err = 0;
        MPI_Allreduce(&local_err_flag, &global_err, 1, MPI_INT, MPI_MAX, comm.comm);
        if (global_err != 0)
        {
            throw LIBRPA_RUNTIME_ERROR(
                local_err_msg.empty()
                    ? "QSGW fine-k optical refinement failed on a participating MPI rank"
                    : local_err_msg);
        }

        if (n_eval > 0)
        {
            if (n_eval > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw LIBRPA_RUNTIME_ERROR("QSGW fine-k evaluation count exceeds MPI int limit");
            MPI_Allreduce(MPI_IN_PLACE, eval_scores.data(), static_cast<int>(n_eval), MPI_DOUBLE,
                          MPI_SUM, comm.comm);
            for (std::size_t u = 0; u < n_eval; ++u)
            {
                cells[to_eval[u]].unweighted_indicator = eval_scores[u];
                cells[to_eval[u]].evaluated = true;
            }
        }

        double total_indicator = 0.0;
        for (const auto& c : cells) total_indicator += c.weight * c.unweighted_indicator;
        if (!(total_indicator > 0.0) || !std::isfinite(total_indicator)) break;

        // Partition cur_level cells into exact symmetry orbits on grid_at_level(cur_level).
        const auto cur_grid = grid_at_level(cur_level);
        const auto sym_ops = collect_grid_preserving_ops(symmetry_context, cur_grid);
        std::map<Int3Key, std::size_t> key_to_cell;
        std::vector<std::size_t> level_cells;
        for (std::size_t i = 0; i < cells.size(); ++i)
        {
            if (cells[i].level == cur_level)
            {
                key_to_cell[cells[i].idx] = i;
                level_cells.push_back(i);
            }
        }
        if (level_cells.empty()) break;

        // Disjoint-set union over level_cells indices [0 .. level_cells.size()-1].
        std::map<std::size_t, std::size_t> cell_to_pos;
        for (std::size_t p = 0; p < level_cells.size(); ++p) cell_to_pos[level_cells[p]] = p;
        std::vector<std::size_t> dsu(level_cells.size());
        std::iota(dsu.begin(), dsu.end(), 0);
        auto find_root = [&](std::size_t x)
        {
            while (dsu[x] != x)
            {
                dsu[x] = dsu[dsu[x]];
                x = dsu[x];
            }
            return x;
        };
        auto unite = [&](std::size_t a, std::size_t b)
        {
            a = find_root(a);
            b = find_root(b);
            if (a != b) dsu[b] = a;
        };

        for (std::size_t p = 0; p < level_cells.size(); ++p)
        {
            const auto& cell = cells[level_cells[p]];
            for (const auto& op : sym_ops)
            {
                Int3Key mapped{};
                if (try_map_index_under_op(op, cell.idx, cur_grid, mapped))
                {
                    const auto it = key_to_cell.find(mapped);
                    if (it != key_to_cell.end()) unite(p, cell_to_pos.at(it->second));
                }
            }
        }

        std::map<std::size_t, std::vector<std::size_t>> orbit_map;
        for (std::size_t p = 0; p < level_cells.size(); ++p)
            orbit_map[find_root(p)].push_back(level_cells[p]);

        struct CandidateOrbit
        {
            double avg_indicator = 0.0;
            Int3Key min_key{};
            std::vector<std::size_t> members;
        };
        const double threshold = settings.refine_tol * total_indicator;
        std::vector<CandidateOrbit> candidates;
        for (auto& [root_id, members] : orbit_map)
        {
            (void)root_id;
            double sum_ind = 0.0;
            Int3Key min_key = cells[members.front()].idx;
            for (const std::size_t cid : members)
            {
                sum_ind += cells[cid].weight * cells[cid].unweighted_indicator;
                if (cells[cid].idx < min_key) min_key = cells[cid].idx;
            }
            const double avg_ind = sum_ind / static_cast<double>(members.size());
            if (avg_ind > threshold)
                candidates.push_back({avg_ind, min_key, std::move(members)});
        }
        if (candidates.empty()) break;

        std::sort(candidates.begin(), candidates.end(),
                  [](const CandidateOrbit& a, const CandidateOrbit& b)
                  {
                      if (std::abs(a.avg_indicator - b.avg_indicator) > 1.0e-12 *
                          std::max(1.0, std::max(a.avg_indicator, b.avg_indicator)))
                          return a.avg_indicator > b.avg_indicator;
                      return a.min_key < b.min_key;
                  });

        std::vector<std::size_t> parents_to_refine;
        const int budget = std::max(1, settings.max_refined_parents_per_level);
        for (const auto& orbit : candidates)
        {
            if (!parents_to_refine.empty() &&
                static_cast<int>(parents_to_refine.size() + orbit.members.size()) > budget)
                break;
            if (parents_to_refine.empty() && static_cast<int>(orbit.members.size()) > budget)
                break;
            parents_to_refine.insert(parents_to_refine.end(), orbit.members.begin(),
                                     orbit.members.end());
        }
        if (parents_to_refine.empty()) break;

        const auto next_grid = grid_at_level(cur_level + 1);
        const std::array<int, 3> lo{active_axis[0] ? -1 : 0, active_axis[1] ? -1 : 0,
                                    active_axis[2] ? -1 : 0};
        const std::array<int, 3> hi{active_axis[0] ? 1 : 0, active_axis[1] ? 1 : 0,
                                    active_axis[2] ? 1 : 0};

        std::vector<OpticalCell> new_children;
        new_children.reserve(parents_to_refine.size() *
                             static_cast<std::size_t>(children_per_parent - 1));
        for (const std::size_t pid : parents_to_refine)
        {
            auto& parent = cells[pid];
            const Int3Key base_idx = parent.idx;
            const double child_weight = parent.weight / static_cast<double>(children_per_parent);
            // Reuse parent evaluation for the central (0,0,0) child in place.
            parent.idx.c[0] = wrap_mod(base_idx.c[0] * sub_factor[0], next_grid[0]);
            parent.idx.c[1] = wrap_mod(base_idx.c[1] * sub_factor[1], next_grid[1]);
            parent.idx.c[2] = wrap_mod(base_idx.c[2] * sub_factor[2], next_grid[2]);
            parent.level = cur_level + 1;
            parent.weight = child_weight;
            // unweighted_indicator and evaluated remain exact for the central point!

            for (int dx = lo[0]; dx <= hi[0]; ++dx)
                for (int dy = lo[1]; dy <= hi[1]; ++dy)
                    for (int dz = lo[2]; dz <= hi[2]; ++dz)
                    {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        OpticalCell child;
                        child.idx.c[0] = wrap_mod(base_idx.c[0] * sub_factor[0] + dx, next_grid[0]);
                        child.idx.c[1] = wrap_mod(base_idx.c[1] * sub_factor[1] + dy, next_grid[1]);
                        child.idx.c[2] = wrap_mod(base_idx.c[2] * sub_factor[2] + dz, next_grid[2]);
                        child.level = cur_level + 1;
                        child.weight = child_weight;
                        child.evaluated = false;
                        new_children.push_back(child);
                    }
        }
        cells.insert(cells.end(), new_children.begin(), new_children.end());
        ++levels_executed;
    }

    // Lift all active cells onto the common finest integer grid M(levels_executed)
    // and apply exact group averaging over all grid-preserving symmetry operations.
    // For signed-permutation point groups (cubic, tetragonal, orthorhombic,
    // rhombohedral, Bi2Se3 C2h) this is an exact identity; for sheared groups
    // (e.g. hexagonal C6) it guarantees exact point-group invariance with sum(w) == 1.
    const auto final_grid = grid_at_level(levels_executed);
    const auto final_ops = collect_grid_preserving_ops(symmetry_context, final_grid);
    std::map<Int3Key, double> merged_weights;
    for (const auto& c : cells)
    {
        Int3Key fine_idx{};
        for (int a = 0; a < 3; ++a)
        {
            std::int64_t scale = 1;
            for (int l = c.level; l < levels_executed; ++l) scale *= sub_factor[a];
            fine_idx.c[a] = wrap_mod(c.idx.c[a] * scale, final_grid[a]);
        }
        if (final_ops.empty())
        {
            merged_weights[fine_idx] += c.weight;
        }
        else
        {
            const double share = c.weight / static_cast<double>(final_ops.size());
            for (const auto& op : final_ops)
            {
                Int3Key mapped{};
                if (try_map_index_under_op(op, fine_idx, final_grid, mapped))
                    merged_weights[mapped] += share;
                else
                    merged_weights[fine_idx] += share;
            }
        }
    }

    std::vector<FinalQuadPoint> quad_points;
    quad_points.reserve(merged_weights.size());
    double weight_sum = 0.0;
    for (const auto& [key, w] : merged_weights)
    {
        if (w <= 0.0) continue;
        weight_sum += w;
        quad_points.push_back(
            {Vector3_Order<double>(static_cast<double>(key.c[0]) / static_cast<double>(final_grid[0]),
                                   static_cast<double>(key.c[1]) / static_cast<double>(final_grid[1]),
                                   static_cast<double>(key.c[2]) / static_cast<double>(final_grid[2])),
             w});
    }
    if (quad_points.empty() || std::abs(weight_sum - 1.0) > 1.0e-10)
        throw LIBRPA_RUNTIME_ERROR(
            "QSGW fine-k optical quadrature failed weight conservation check");

    const std::size_t n_omega = frequencies_ha.size();
    const std::size_t n_ch = n_omega * 3;
    const std::size_t n_ao2 = static_cast<std::size_t>(n_aos) * static_cast<std::size_t>(n_aos);
    const int n_abf = static_cast<int>(basis_aux.nb_total);

    std::vector<cplxdb> head_accum(n_omega * 9, cplxdb{0.0, 0.0});
    std::vector<cplxdb> local_wing_mu;
    if (need_wing) local_wing_mu.assign(static_cast<std::size_t>(n_abf) * n_ch, cplxdb{0.0, 0.0});

    // If need_wing, gather global R-vector table from Cs_data across comm once.
    std::vector<Vector3_Order<int>> all_R;
#ifdef LIBRPA_USE_LIBRI
    struct OwnedCsBlock
    {
        int Mu;
        int J;
        std::size_t iR;
        const RI::Tensor<double>* tensor;
    };
    std::vector<OwnedCsBlock> owned_blocks;
    if (need_wing)
    {
        std::set<Vector3_Order<int>> local_R_set;
        for (const auto& [I, JR_map] : headwing_cs->data_libri)
            for (const auto& [JR, tensor] : JR_map)
                if (!tensor.empty())
                    local_R_set.insert(Vector3_Order<int>{JR.second[0], JR.second[1], JR.second[2]});
        std::vector<int> local_R_ints;
        local_R_ints.reserve(local_R_set.size() * 3);
        for (const auto& Rv : local_R_set)
        {
            local_R_ints.push_back(Rv.x);
            local_R_ints.push_back(Rv.y);
            local_R_ints.push_back(Rv.z);
        }
        const int local_r_ints = static_cast<int>(local_R_ints.size());
        std::vector<int> recv_counts(static_cast<std::size_t>(comm.nprocs), 0);
        MPI_Allgather(&local_r_ints, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm.comm);
        std::vector<int> displs(static_cast<std::size_t>(comm.nprocs), 0);
        int total_r_ints = 0;
        for (int r = 0; r < comm.nprocs; ++r)
        {
            displs[static_cast<std::size_t>(r)] = total_r_ints;
            total_r_ints += recv_counts[static_cast<std::size_t>(r)];
        }
        std::vector<int> all_r_ints(static_cast<std::size_t>(total_r_ints));
        MPI_Allgatherv(local_R_ints.data(), local_r_ints, MPI_INT, all_r_ints.data(),
                       recv_counts.data(), displs.data(), MPI_INT, comm.comm);
        std::set<Vector3_Order<int>> R_set;
        for (int pos = 0; pos < total_r_ints; pos += 3)
            R_set.insert(Vector3_Order<int>{all_r_ints[static_cast<std::size_t>(pos)],
                                            all_r_ints[static_cast<std::size_t>(pos + 1)],
                                            all_r_ints[static_cast<std::size_t>(pos + 2)]});
        all_R.assign(R_set.begin(), R_set.end());
        std::map<Vector3_Order<int>, std::size_t> R_to_idx;
        for (std::size_t i = 0; i < all_R.size(); ++i) R_to_idx[all_R[i]] = i;
        for (const auto& [Mu, JR_map] : headwing_cs->data_libri)
            for (const auto& [JR, tensor] : JR_map)
            {
                if (tensor.empty()) continue;
                const Vector3_Order<int> Rv{JR.second[0], JR.second[1], JR.second[2]};
                owned_blocks.push_back({Mu, JR.first, R_to_idx.at(Rv), &tensor});
            }
    }
#endif

    // Partition final quadrature points round-robin across MPI ranks.
    std::vector<std::size_t> my_quad_indices;
    for (std::size_t q = static_cast<std::size_t>(comm.myid); q < quad_points.size();
         q += static_cast<std::size_t>(comm.nprocs))
        my_quad_indices.push_back(q);

    constexpr std::size_t k_chunk_cap = 512;
    const std::size_t max_nk_loc =
        (quad_points.size() + static_cast<std::size_t>(comm.nprocs) - 1) /
        static_cast<std::size_t>(comm.nprocs);
    const std::size_t num_chunks =
        std::max<std::size_t>(1, (max_nk_loc + k_chunk_cap - 1) / k_chunk_cap);

    double local_min_direct_gap = std::numeric_limits<double>::infinity();
    double local_max_vbm = -std::numeric_limits<double>::infinity();
    double local_min_cbm = std::numeric_limits<double>::infinity();

    const std::size_t n_R = all_R.size();
#ifdef LIBRPA_USE_LIBRI
    // Tiling parameters for M_R (~128 MiB cap matching dielecmodel.cpp).
    constexpr std::size_t max_mr_elems = (128ULL << 20) / sizeof(cplxdb);
    std::size_t ch_block = 1;
    std::size_t r_block = std::max<std::size_t>(1, n_R);
    if (need_wing && n_R > 0)
    {
        if (n_R * n_ao2 <= max_mr_elems)
            ch_block = std::min(n_ch, std::max<std::size_t>(1, max_mr_elems / (n_R * n_ao2)));
        else
        {
            ch_block = 1;
            r_block = std::min(n_R, std::max<std::size_t>(1, max_mr_elems / n_ao2));
        }
    }

    const auto& wfc_part = basis_wfc.get_part_range();
    const auto& abf_part = basis_aux.get_part_range();
    const char transN = 'N';
    const char transC = 'C';
    const cplxdb z_one{1.0, 0.0};
    const cplxdb z_zero{0.0, 0.0};
    const double d_one = 1.0;
#endif

    for (std::size_t chunk = 0; chunk < num_chunks; ++chunk)
    {
        const std::size_t c_begin = std::min(my_quad_indices.size(), chunk * k_chunk_cap);
        const std::size_t c_end = std::min(my_quad_indices.size(), c_begin + k_chunk_cap);
        const std::size_t nk_chunk = c_end - c_begin;

        std::vector<SolvedPointForWing> solved_chunk;
        if (need_wing && n_R > 0) solved_chunk.resize(nk_chunk);

        std::atomic<int> local_err{0};
        std::string local_err_msg;

#pragma omp parallel
        {
            ThreadEigensolveWorkspace ws;
            std::vector<cplxdb> head_priv(n_omega * 9, cplxdb{0.0, 0.0});
            double priv_min_direct = std::numeric_limits<double>::infinity();
            double priv_max_vbm = -std::numeric_limits<double>::infinity();
            double priv_min_cbm = std::numeric_limits<double>::infinity();

#pragma omp for schedule(dynamic)
            for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t>(nk_chunk); ++idx)
            {
                if (local_err.load(std::memory_order_relaxed) != 0) continue;
                const auto& qp = quad_points[my_quad_indices[c_begin + static_cast<std::size_t>(idx)]];
                try
                {
                    SolvedPointForWing* store =
                        (need_wing && n_R > 0) ? &solved_chunk[static_cast<std::size_t>(idx)]
                                               : nullptr;
                    if (store)
                    {
                        store->kfrac = qp.kfrac;
                        store->weight = qp.weight;
                        store->wfc_col.resize(static_cast<std::size_t>(n_spin));
                        store->egap2.resize(static_cast<std::size_t>(n_spin));
                        store->vel_nm.resize(static_cast<std::size_t>(n_spin));
                    }

                    for (int spin = 0; spin < n_spin; ++spin)
                    {
                        const auto solved = solve_point_with_plan(
                            hs_blocks[static_cast<std::size_t>(spin)],
                            plans[static_cast<std::size_t>(spin)], qp.kfrac, ws);
                        const int n_occ = n_occ_per_spin[static_cast<std::size_t>(spin)];
                        const int n_unocc = n_states - n_occ;
                        const double vbm = solved.eigenvalues_ha[static_cast<std::size_t>(n_occ - 1)];
                        const double cbm = solved.eigenvalues_ha[static_cast<std::size_t>(n_occ)];
                        const double dgap = cbm - vbm;
                        if (!std::isfinite(dgap) || dgap <= min_gap_guard_ha)
                        {
                            throw LIBRPA_RUNTIME_ERROR(
                                "QSGW fine-k optical refinement encountered a direct gap closure "
                                "(<= 1e-6 Ha); analytic interband head/wing is ill-defined");
                        }
                        priv_min_direct = std::min(priv_min_direct, dgap);
                        priv_max_vbm = std::max(priv_max_vbm, vbm);
                        priv_min_cbm = std::min(priv_min_cbm, cbm);

                        if (store)
                        {
                            auto& sp_wfc = store->wfc_col[static_cast<std::size_t>(spin)];
                            sp_wfc.resize(static_cast<std::size_t>(n_spinor));
                            for (int is = 0; is < n_spinor; ++is)
                            {
                                auto& buf = sp_wfc[static_cast<std::size_t>(is)];
                                buf.resize(static_cast<std::size_t>(n_aos) *
                                           static_cast<std::size_t>(n_states));
                                for (int band = 0; band < n_states; ++band)
                                    for (int ao = 0; ao < n_aos; ++ao)
                                        buf[static_cast<std::size_t>(ao) +
                                            static_cast<std::size_t>(band) *
                                                static_cast<std::size_t>(n_aos)] =
                                            solved.ket_coefficients(ao * n_spinor + is, band);
                            }
                            store->egap2[static_cast<std::size_t>(spin)].resize(
                                static_cast<std::size_t>(n_occ) *
                                static_cast<std::size_t>(n_unocc));
                            store->vel_nm[static_cast<std::size_t>(spin)].resize(
                                static_cast<std::size_t>(n_occ) *
                                static_cast<std::size_t>(n_unocc));
                        }

                        for (int m = 0; m < n_occ; ++m)
                        {
                            const double em = solved.eigenvalues_ha[static_cast<std::size_t>(m)];
                            for (int n_rel = 0; n_rel < n_unocc; ++n_rel)
                            {
                                const int n = n_occ + n_rel;
                                const double de =
                                    solved.eigenvalues_ha[static_cast<std::size_t>(n)] - em;
                                const double de2 = de * de;
                                const std::array<cplxdb, 3> vnm{
                                    solved.velocity_ha_bohr[0](n, m),
                                    solved.velocity_ha_bohr[1](n, m),
                                    solved.velocity_ha_bohr[2](n, m)};
                                const std::array<cplxdb, 3> vmn{
                                    solved.velocity_ha_bohr[0](m, n),
                                    solved.velocity_ha_bohr[1](m, n),
                                    solved.velocity_ha_bohr[2](m, n)};
                                if (store)
                                {
                                    const std::size_t pidx =
                                        static_cast<std::size_t>(m) +
                                        static_cast<std::size_t>(n_rel) *
                                            static_cast<std::size_t>(n_occ);
                                    store->egap2[static_cast<std::size_t>(spin)][pidx] = de2;
                                    store->vel_nm[static_cast<std::size_t>(spin)][pidx] = vnm;
                                }
                                const double pre = 2.0 * qp.weight / de;
                                for (std::size_t iw = 0; iw < n_omega; ++iw)
                                {
                                    const double w = frequencies_ha[iw];
                                    const double c_iw = pre / (de2 + w * w);
                                    auto* hdst = head_priv.data() + iw * 9;
                                    for (int beta = 0; beta < 3; ++beta)
                                        for (int alpha = 0; alpha < 3; ++alpha)
                                            hdst[alpha + 3 * beta] +=
                                                c_iw * vnm[static_cast<std::size_t>(alpha)] *
                                                vmn[static_cast<std::size_t>(beta)];
                                }
                            }
                        }
                    }
                }
                catch (const std::exception& ex)
                {
#pragma omp critical(fine_optics_chunk_err)
                    {
                        if (local_err.load(std::memory_order_relaxed) == 0)
                        {
                            local_err.store(1, std::memory_order_relaxed);
                            local_err_msg = ex.what();
                        }
                    }
                }
            }

#pragma omp critical(fine_optics_head_reduce)
            {
                for (std::size_t i = 0; i < head_accum.size(); ++i) head_accum[i] += head_priv[i];
                local_min_direct_gap = std::min(local_min_direct_gap, priv_min_direct);
                local_max_vbm = std::max(local_max_vbm, priv_max_vbm);
                local_min_cbm = std::min(local_min_cbm, priv_min_cbm);
            }
        }

        int local_err_flag = local_err.load(std::memory_order_relaxed);
        int global_err = 0;
        MPI_Allreduce(&local_err_flag, &global_err, 1, MPI_INT, MPI_MAX, comm.comm);
        if (global_err != 0)
        {
            throw LIBRPA_RUNTIME_ERROR(
                local_err_msg.empty()
                    ? "QSGW fine-k optical accumulation failed on a participating MPI rank"
                    : local_err_msg);
        }

        if (!need_wing || n_R == 0) continue;

#ifdef LIBRPA_USE_LIBRI
        // Accumulate this chunk's wing contribution into M_R, globally reduce M_R,
        // and contract with owned Cs_data blocks (exact dielecmodel.cpp kernel).
        for (std::size_t r_begin = 0; r_begin < n_R; r_begin += r_block)
        {
            const std::size_t r_len = std::min(r_block, n_R - r_begin);
            std::vector<cplxdb> phases_col(nk_chunk * r_len);
            std::vector<cplxdb> phases_conj_col(nk_chunk * r_len);
            for (std::size_t ro = 0; ro < r_len; ++ro)
            {
                const auto& Rv = all_R[r_begin + ro];
                auto* ph_dst = phases_col.data() + ro * nk_chunk;
                auto* phc_dst = phases_conj_col.data() + ro * nk_chunk;
                for (std::size_t ik_loc = 0; ik_loc < nk_chunk; ++ik_loc)
                {
                    const auto& kf = solved_chunk[ik_loc].kfrac;
                    const double ang = (kf.x * Rv.x + kf.y * Rv.y + kf.z * Rv.z) * TWO_PI;
                    const cplxdb ph{std::cos(ang), std::sin(ang)};
                    ph_dst[ik_loc] = ph;
                    phc_dst[ik_loc] = std::conj(ph);
                }
            }

            const std::size_t k_tile_cap = std::max<std::size_t>(
                1, std::min<std::size_t>(
                       std::max<std::size_t>(1, nk_chunk),
                       (8ULL << 20) / std::max<std::size_t>(1, 2 * n_ao2 * sizeof(cplxdb))));

            std::vector<const OwnedCsBlock*> active_r_blocks;
            for (const auto& blk : owned_blocks)
                if (blk.iR >= r_begin && blk.iR < r_begin + r_len)
                    active_r_blocks.push_back(&blk);

            for (std::size_t ch_begin = 0; ch_begin < n_ch; ch_begin += ch_block)
            {
                const std::size_t ch_len = std::min(ch_block, n_ch - ch_begin);
                std::vector<cplxdb> M_R(ch_len * r_len * n_ao2, cplxdb{0.0, 0.0});
                const int ch_len_int = static_cast<int>(ch_len);
                const int m_ao2 = static_cast<int>(n_ao2);
                const int n_rlen = static_cast<int>(r_len);

                if (nk_chunk > 0)
                {
#pragma omp parallel
                    {
                        std::vector<cplxdb> P_sub;
                        std::vector<cplxdb> U_sub;
                        std::vector<cplxdb> M_tile(k_tile_cap * n_ao2);
                        std::vector<cplxdb> M_tile_T(k_tile_cap * n_ao2);
                        std::vector<cplxdb> ph_tile(k_tile_cap * r_len);
                        std::vector<cplxdb> phc_tile(k_tile_cap * r_len);

#pragma omp for schedule(static)
                        for (int c = 0; c < ch_len_int; ++c)
                        {
                            const std::size_t ch = ch_begin + static_cast<std::size_t>(c);
                            const std::size_t iomega = ch / 3;
                            const int alpha = static_cast<int>(ch % 3);
                            const double omega2 = frequencies_ha[iomega] * frequencies_ha[iomega];
                            auto* M_R_c = M_R.data() + static_cast<std::size_t>(c) * r_len * n_ao2;

                            std::size_t n_act = 0;
                            std::vector<std::size_t> act_k;
                            act_k.reserve(k_tile_cap);
                            auto flush_k_tile = [&]()
                            {
                                if (n_act == 0) return;
                                const int k_act = static_cast<int>(n_act);
                                for (std::size_t ro = 0; ro < r_len; ++ro)
                                {
                                    const auto* ph_src = phases_col.data() + ro * nk_chunk;
                                    const auto* phc_src = phases_conj_col.data() + ro * nk_chunk;
                                    auto* ph_dst = ph_tile.data() + ro * n_act;
                                    auto* phc_dst = phc_tile.data() + ro * n_act;
                                    for (std::size_t a = 0; a < n_act; ++a)
                                    {
                                        ph_dst[a] = ph_src[act_k[a]];
                                        phc_dst[a] = phc_src[act_k[a]];
                                    }
                                }
                                zgemm_(&transN, &transN, &m_ao2, &n_rlen, &k_act, &z_one,
                                       M_tile.data(), &m_ao2, ph_tile.data(), &k_act, &z_one,
                                       M_R_c, &m_ao2);
                                zgemm_(&transN, &transN, &m_ao2, &n_rlen, &k_act, &z_one,
                                       M_tile_T.data(), &m_ao2, phc_tile.data(), &k_act, &z_one,
                                       M_R_c, &m_ao2);
                                n_act = 0;
                                act_k.clear();
                            };

                            for (std::size_t ik_loc = 0; ik_loc < nk_chunk; ++ik_loc)
                            {
                                const auto& sp = solved_chunk[ik_loc];
                                auto* m_dst = M_tile.data() + n_act * n_ao2;
                                std::fill_n(m_dst, n_ao2, cplxdb{0.0, 0.0});
                                for (int spin = 0; spin < n_spin; ++spin)
                                {
                                    const int n_occ = n_occ_per_spin[static_cast<std::size_t>(spin)];
                                    const int n_unocc = n_states - n_occ;
                                    const std::size_t n_pairs =
                                        static_cast<std::size_t>(n_occ) *
                                        static_cast<std::size_t>(n_unocc);
                                    P_sub.resize(n_pairs);
                                    U_sub.resize(static_cast<std::size_t>(n_aos) *
                                                 static_cast<std::size_t>(n_unocc));
                                    const auto& e2 = sp.egap2[static_cast<std::size_t>(spin)];
                                    const auto& vnm = sp.vel_nm[static_cast<std::size_t>(spin)];
                                    for (std::size_t p = 0; p < n_pairs; ++p)
                                        P_sub[p] = (sp.weight / (omega2 + e2[p])) *
                                                   std::conj(vnm[p][static_cast<std::size_t>(alpha)]);

                                    for (int is = 0; is < n_spinor; ++is)
                                    {
                                        const auto& w =
                                            sp.wfc_col[static_cast<std::size_t>(spin)]
                                                      [static_cast<std::size_t>(is)];
                                        const cplxdb* w_occ = w.data();
                                        const cplxdb* w_unocc =
                                            w.data() + static_cast<std::size_t>(n_occ) *
                                                           static_cast<std::size_t>(n_aos);
                                        int m_a = n_aos;
                                        int n_u = n_unocc;
                                        int k_o = n_occ;
                                        zgemm_(&transN, &transN, &m_a, &n_u, &k_o, &z_one, w_occ,
                                               &m_a, P_sub.data(), &k_o, &z_zero, U_sub.data(),
                                               &m_a);
                                        zgemm_(&transN, &transC, &m_a, &m_a, &n_u, &z_one,
                                               U_sub.data(), &m_a, w_unocc, &m_a, &z_one, m_dst,
                                               &m_a);
                                    }
                                }
                                auto* mt_dst = M_tile_T.data() + n_act * n_ao2;
                                for (int i = 0; i < n_aos; ++i)
                                    for (int j = 0; j < n_aos; ++j)
                                        mt_dst[static_cast<std::size_t>(i) *
                                                   static_cast<std::size_t>(n_aos) +
                                               static_cast<std::size_t>(j)] =
                                            m_dst[static_cast<std::size_t>(j) *
                                                      static_cast<std::size_t>(n_aos) +
                                                  static_cast<std::size_t>(i)];
                                act_k.push_back(ik_loc);
                                ++n_act;
                                if (n_act == k_tile_cap) flush_k_tile();
                            }
                            flush_k_tile();
                        }
                    }
                }

                if (M_R.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                    throw LIBRPA_RUNTIME_ERROR("QSGW fine-k M_R tile exceeds MPI int limit");
                MPI_Allreduce(MPI_IN_PLACE, M_R.data(), static_cast<int>(M_R.size()),
                              MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm.comm);

                const std::size_t n_act_blk = active_r_blocks.size();
                if (n_act_blk > 0)
                {
#pragma omp parallel
                    {
                        std::vector<cplxdb> B_blk;
                        std::vector<cplxdb> wing_priv(static_cast<std::size_t>(n_abf) * ch_len,
                                                      cplxdb{0.0, 0.0});
                        const int m_d = static_cast<int>(2 * ch_len);
                        const int ldc_priv = m_d;
#pragma omp for schedule(dynamic)
                        for (std::ptrdiff_t ib = 0; ib < static_cast<std::ptrdiff_t>(n_act_blk);
                             ++ib)
                        {
                            const auto& blk = *active_r_blocks[static_cast<std::size_t>(ib)];
                            const std::size_t ro = blk.iR - r_begin;
                            const int n_abf_Mu = static_cast<int>(basis_aux.get_atom_nb(blk.Mu));
                            const int n_ao_Mu = static_cast<int>(basis_wfc.get_atom_nb(blk.Mu));
                            const int n_ao_J = static_cast<int>(basis_wfc.get_atom_nb(blk.J));
                            const int n_ij = n_ao_Mu * n_ao_J;
                            if (n_abf_Mu == 0 || n_ij == 0) continue;
                            const auto& tensor = *blk.tensor;
                            const int r0 = static_cast<int>(wfc_part[blk.Mu]);
                            const int c0 = static_cast<int>(wfc_part[blk.J]);
                            const std::size_t abf0 = abf_part[blk.Mu];

                            B_blk.resize(static_cast<std::size_t>(n_ij) * ch_len);
                            for (int ia = 0; ia < n_ao_Mu; ++ia)
                            {
                                for (int ja = 0; ja < n_ao_J; ++ja)
                                {
                                    const std::size_t ij =
                                        static_cast<std::size_t>(ia * n_ao_J + ja);
                                    const std::size_t glob_ij =
                                        static_cast<std::size_t>(r0 + ia) *
                                            static_cast<std::size_t>(n_aos) +
                                        static_cast<std::size_t>(c0 + ja);
                                    for (std::size_t c = 0; c < ch_len; ++c)
                                        B_blk[ij * ch_len + c] =
                                            M_R[(c * r_len + ro) * n_ao2 + glob_ij];
                                }
                            }
                            const int n_d = n_abf_Mu;
                            const int k_d = n_ij;
                            dgemm_(&transN, &transN, &m_d, &n_d, &k_d, &d_one,
                                   reinterpret_cast<const double*>(B_blk.data()), &m_d,
                                   tensor.ptr(), &k_d, &d_one,
                                   reinterpret_cast<double*>(wing_priv.data() + abf0 * ch_len),
                                   &ldc_priv);
                        }
#pragma omp critical(fine_optics_wing_reduce)
                        {
                            for (int mu = 0; mu < n_abf; ++mu)
                            {
                                auto* dst = local_wing_mu.data() +
                                            static_cast<std::size_t>(mu) * n_ch + ch_begin;
                                const auto* src =
                                    wing_priv.data() + static_cast<std::size_t>(mu) * ch_len;
                                for (std::size_t c = 0; c < ch_len; ++c) dst[c] += src[c];
                            }
                        }
                    }
                }
            }
        }
#endif
    }

    // Reduce head, gap diagnostics, and wing_mu across all MPI ranks.
    MPI_Allreduce(MPI_IN_PLACE, head_accum.data(), static_cast<int>(head_accum.size()),
                  MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm.comm);
    double global_min_direct_gap = local_min_direct_gap;
    double global_max_vbm = local_max_vbm;
    double global_min_cbm = local_min_cbm;
    MPI_Allreduce(&local_min_direct_gap, &global_min_direct_gap, 1, MPI_DOUBLE, MPI_MIN, comm.comm);
    MPI_Allreduce(&local_max_vbm, &global_max_vbm, 1, MPI_DOUBLE, MPI_MAX, comm.comm);
    MPI_Allreduce(&local_min_cbm, &global_min_cbm, 1, MPI_DOUBLE, MPI_MIN, comm.comm);

    const double cell_volume = std::abs(pbc.latvec.Det());
    if (!(cell_volume > 0.0) || !std::isfinite(cell_volume))
        throw LIBRPA_RUNTIME_ERROR("QSGW fine-k optical refinement requires positive cell volume");
    const double spin_pref = headwing_spin_prefactor(n_spin, use_soc);
    const double head_scale = (2.0 * TWO_PI / cell_volume) * spin_pref;
    const double wing_scale = -(2.0 * std::sqrt(2.0 * TWO_PI / cell_volume)) * spin_pref;

    RefinedOpticsResult result;
    result.total_points = quad_points.size();
    result.levels_executed = levels_executed;
    result.min_direct_gap_ha = global_min_direct_gap;
    result.indirect_gap_ha = global_min_cbm - global_max_vbm;
    result.weight_sum = weight_sum;

    result.head.resize(n_omega);
    for (std::size_t iw = 0; iw < n_omega; ++iw)
    {
        Matz hmat(3, 3, MAJOR::COL);
        const auto* src = head_accum.data() + iw * 9;
        for (int beta = 0; beta < 3; ++beta)
            for (int alpha = 0; alpha < 3; ++alpha)
            {
                cplxdb val = head_scale * src[alpha + 3 * beta];
                if (alpha == beta) val += cplxdb{1.0, 0.0};
                hmat(alpha, beta) = val;
            }
        result.head[iw] = std::move(hmat);
    }

    if (need_wing)
    {
        if (local_wing_mu.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw LIBRPA_RUNTIME_ERROR("QSGW fine-k wing_mu exceeds MPI int limit");
        MPI_Allreduce(MPI_IN_PLACE, local_wing_mu.data(), static_cast<int>(local_wing_mu.size()),
                      MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm.comm);
        result.wing_mu.resize(n_omega);
        for (std::size_t iw = 0; iw < n_omega; ++iw)
        {
            Matz wmat(n_abf, 3, MAJOR::COL);
            for (int alpha = 0; alpha < 3; ++alpha)
                for (int mu = 0; mu < n_abf; ++mu)
                {
                    const std::size_t idx =
                        static_cast<std::size_t>(mu) * n_ch + iw * 3 +
                        static_cast<std::size_t>(alpha);
                    wmat(mu, alpha) = wing_scale * local_wing_mu[idx];
                }
            result.wing_mu[iw] = std::move(wmat);
        }
    }

    return result;
}

}  // namespace librpa_int::qsgw
