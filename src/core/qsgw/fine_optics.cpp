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
    // Exact integer step matrix acting bijectively on Z_{M_0} x Z_{M_1} x Z_{M_2}:
    //   out[b] = (sum_a in[a] * step[a][b]) mod M[b]
    // where step[a][b] = (M[b] * T[a][b]) / M[a] is an exact integer for both T and T^{-1}.
    std::array<std::array<std::int64_t, 3>, 3> step{};
};

inline std::int64_t wrap_mod(const std::int64_t value, const std::int64_t mod) noexcept
{
    const std::int64_t rem = value % mod;
    return rem < 0 ? rem + mod : rem;
}

inline Int3Key map_index_under_op(const GridSymOp& op, const Int3Key& in,
                                  const std::array<std::int64_t, 3>& grid) noexcept
{
    Int3Key out{};
    for (int b = 0; b < 3; ++b)
    {
        std::int64_t acc = 0;
        for (int a = 0; a < 3; ++a)
            acc += wrap_mod(in.c[a], grid[a]) * op.step[a][b];
        out.c[b] = wrap_mod(acc, grid[b]);
    }
    return out;
}

bool try_build_grid_symop(const SpaceGroupSymOp& spatial, const bool antiunitary,
                          const std::array<std::int64_t, 3>& grid, GridSymOp& out)
{
    std::array<std::array<std::int64_t, 3>, 3> t{};
    for (int a = 0; a < 3; ++a)
    {
        Vector3_Order<double> basis(a == 0 ? 1.0 : 0.0, a == 1 ? 1.0 : 0.0, a == 2 ? 1.0 : 0.0);
        auto img = apply_space_group_rotation_to_kpoint(spatial, basis);
        if (antiunitary) img = Vector3_Order<double>(-img.x, -img.y, -img.z);
        const std::array<double, 3> coords{img.x, img.y, img.z};
        for (int b = 0; b < 3; ++b)
        {
            const double rounded = std::round(coords[b]);
            if (!std::isfinite(coords[b]) || std::abs(coords[b] - rounded) > 1.0e-6) return false;
            t[a][b] = static_cast<std::int64_t>(std::llround(rounded));
        }
    }

    const std::int64_t det =
        t[0][0] * (t[1][1] * t[2][2] - t[1][2] * t[2][1]) -
        t[0][1] * (t[1][0] * t[2][2] - t[1][2] * t[2][0]) +
        t[0][2] * (t[1][0] * t[2][1] - t[1][1] * t[2][0]);
    if (det != 1 && det != -1) return false;

    // Exact unimodular integer inverse T^{-1} = det * adj(T).
    std::array<std::array<std::int64_t, 3>, 3> inv{};
    inv[0][0] = det * (t[1][1] * t[2][2] - t[1][2] * t[2][1]);
    inv[0][1] = det * (t[0][2] * t[2][1] - t[0][1] * t[2][2]);
    inv[0][2] = det * (t[0][1] * t[1][2] - t[0][2] * t[1][1]);
    inv[1][0] = det * (t[1][2] * t[2][0] - t[1][0] * t[2][2]);
    inv[1][1] = det * (t[0][0] * t[2][2] - t[0][2] * t[2][0]);
    inv[1][2] = det * (t[0][2] * t[1][0] - t[0][0] * t[1][2]);
    inv[2][0] = det * (t[1][0] * t[2][1] - t[1][1] * t[2][0]);
    inv[2][1] = det * (t[0][1] * t[2][0] - t[0][0] * t[2][1]);
    inv[2][2] = det * (t[0][0] * t[1][1] - t[0][1] * t[1][0]);

    // Bijection on Z_{M_0} x Z_{M_1} x Z_{M_2} iff both T and T^{-1} satisfy
    // exact integer divisibility M_b * A_{ab} == 0 (mod M_a).
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            if (grid[a] <= 0 || grid[b] <= 0) return false;
            if ((grid[b] * t[a][b]) % grid[a] != 0) return false;
            if ((grid[b] * inv[a][b]) % grid[a] != 0) return false;
            out.step[a][b] = wrap_mod((grid[b] * t[a][b]) / grid[a], grid[b]);
        }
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
        GridSymOp candidate{};
        if (try_build_grid_symop(spatial, antiunitary, grid, candidate)) ops.push_back(candidate);
    };

    if (!symmetry_context->spin_operations.empty())
    {
        for (const auto& spin_op : symmetry_context->spin_operations)
        {
            if (spin_op.spatial_id < 0 ||
                spin_op.spatial_id >= static_cast<int>(symmetry_context->rspace_operations.size()))
                continue;
            maybe_add(
                symmetry_context->rspace_operations[static_cast<std::size_t>(spin_op.spatial_id)],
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
    bool has_any_transition_channel = false;
    bool has_any_occupied = false;
    bool has_any_unoccupied = false;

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
            if (n_occ[static_cast<std::size_t>(spin)] < 0)
                n_occ[static_cast<std::size_t>(spin)] = occ_count;
            else if (n_occ[static_cast<std::size_t>(spin)] != occ_count)
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW fine-k H(R) interband optical refinement requires uniform integer band "
                    "filling across all k-points within each spin channel");
        }
        const int occ = n_occ[static_cast<std::size_t>(spin)];
        if (occ > 0) has_any_occupied = true;
        if (occ < n_states) has_any_unoccupied = true;
        if (occ > 0 && occ < n_states) has_any_transition_channel = true;
    }

    if (!has_any_occupied || !has_any_unoccupied || !has_any_transition_channel)
        throw LIBRPA_INVALID_ARGUMENT(
            "QSGW fine-k H(R) optical refinement requires at least one spin channel with both "
            "occupied and unoccupied bands");
    return n_occ;
}

void check_collective_error(const MpiCommHandler& comm, int local_err,
                            const std::string& local_msg, const char* fallback_msg)
{
    int global_err = 0;
    MPI_Allreduce(&local_err, &global_err, 1, MPI_INT, MPI_MAX, comm.comm);
    if (global_err != 0)
    {
        const std::string msg = local_msg.empty() ? std::string(fallback_msg) : local_msg;
        throw LIBRPA_RUNTIME_ERROR(msg);
    }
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
    // Collective initial validation so no single-rank error ever strands MPI peers.
    std::vector<int> n_occ_per_spin;
    int init_err = 0;
    std::string init_err_msg;
    bool init_is_invalid_arg = false;
    try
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
        if (frequencies_ha.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) / 9U)
            throw LIBRPA_INVALID_ARGUMENT(
                "QSGW fine-k optical frequency count exceeds MPI int limit");

        const int n_spin = live_mf.get_n_spins();
        const int n_states = live_mf.get_n_states();
        const int n_aos = live_mf.get_n_aos();
        const int n_spinor = live_mf.get_n_spinor();
        const int n_dim = n_aos * n_spinor;
        if (n_aos <= 0 || n_spinor <= 0 ||
            static_cast<std::size_t>(n_aos) >
                static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                    static_cast<std::size_t>(n_aos))
            throw LIBRPA_INVALID_ARGUMENT("QSGW fine-k AO basis size exceeds BLAS/MPI int limit");
        if (static_cast<int>(hr_hamiltonian.size()) != n_spin || ao_operators.dimension != n_dim ||
            n_states != n_dim)
            throw LIBRPA_INVALID_ARGUMENT(
                "QSGW fine-k H(R) optical refinement requires complete square localized H/S/r");
        if (pbc.period.x <= 0 || pbc.period.y <= 0 || pbc.period.z <= 0)
            throw LIBRPA_INVALID_ARGUMENT(
                "QSGW fine-k optical refinement requires positive mesh periods");

        if (need_wing)
        {
#ifndef LIBRPA_USE_LIBRI
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW fine-k analytic optical wing requires LibRI tensor support; build with "
                "LIBRPA_USE_LIBRI=ON");
#else
            if (headwing_cs == nullptr)
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW fine-k optical wing requires RI coefficients Cs");
            // Follow PairDensityVertex: empty MPI owners may leave use_libri=false.
            if (!headwing_cs->data_IJR.empty() ||
                (!headwing_cs->data_libri.empty() && !headwing_cs->use_libri))
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW fine-k analytic optical wing requires LibRI real-space Cs_data");
            const std::size_t n_ch_check = frequencies_ha.size() * 3U;
            if (basis_aux.nb_total >
                static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                    std::max<std::size_t>(1, n_ch_check))
                throw LIBRPA_INVALID_ARGUMENT(
                    "QSGW fine-k wing_mu buffer exceeds MPI int limit");
#endif
        }

        n_occ_per_spin = extract_insulating_occupations(live_mf, pbc);
    }
    catch (const std::invalid_argument& ex)
    {
        init_err = 1;
        init_is_invalid_arg = true;
        init_err_msg = ex.what();
    }
    catch (const std::exception& ex)
    {
        init_err = 1;
        init_err_msg = ex.what();
    }
    int global_init_err = 0;
    MPI_Allreduce(&init_err, &global_init_err, 1, MPI_INT, MPI_MAX, comm.comm);
    if (global_init_err != 0)
    {
        int invalid_flag = init_is_invalid_arg ? 1 : 0;
        int global_invalid = 0;
        MPI_Allreduce(&invalid_flag, &global_invalid, 1, MPI_INT, MPI_MAX, comm.comm);
        const std::string msg =
            init_err_msg.empty()
                ? "QSGW fine-k optical refinement validation failed on a participating MPI rank"
                : init_err_msg;
        if (global_invalid != 0) throw LIBRPA_INVALID_ARGUMENT(msg);
        throw LIBRPA_RUNTIME_ERROR(msg);
    }

    const int n_spin = live_mf.get_n_spins();
    const int n_states = live_mf.get_n_states();
    const int n_aos = live_mf.get_n_aos();
    const int n_spinor = live_mf.get_n_spinor();
    const bool use_soc = n_spinor > 1;

    // Prepare LocalizedVelocityPlan once per spin.
    std::vector<LocalizedVelocityPlan> plans;
    plans.reserve(static_cast<std::size_t>(n_spin));
    for (int spin = 0; spin < n_spin; ++spin)
        plans.emplace_back(hr_hamiltonian[static_cast<std::size_t>(spin)], ao_operators, pbc.latvec);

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
                active_axis[a] ? static_cast<std::int64_t>(base_period[a]) * settings.base_factor
                               : 1;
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
        std::vector<std::size_t> to_eval;
        for (std::size_t i = 0; i < cells.size(); ++i)
            if (!cells[i].evaluated) to_eval.push_back(i);

        const std::size_t n_eval = to_eval.size();
        if (n_eval > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw LIBRPA_RUNTIME_ERROR("QSGW fine-k evaluation count exceeds MPI int limit");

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
                LocalizedVelocityWorkspace ws;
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
                            const int n_occ = n_occ_per_spin[static_cast<std::size_t>(spin)];
                            if (n_occ <= 0 || n_occ >= n_states) continue;
                            const auto solved = solve_localized_velocity(
                                hr_hamiltonian[static_cast<std::size_t>(spin)], ao_operators,
                                plans[static_cast<std::size_t>(spin)], k, pbc.latvec, ws);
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

        check_collective_error(
            comm, local_err.load(std::memory_order_relaxed), local_err_msg,
            "QSGW fine-k optical refinement failed on a participating MPI rank");

        if (n_eval > 0)
        {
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
                const Int3Key mapped = map_index_under_op(op, cell.idx, cur_grid);
                const auto it = key_to_cell.find(mapped);
                if (it != key_to_cell.end()) unite(p, cell_to_pos.at(it->second));
            }
        }

        std::map<std::size_t, std::vector<std::size_t>> orbit_map;
        for (std::size_t p = 0; p < level_cells.size(); ++p)
            orbit_map[find_root(p)].push_back(level_cells[p]);

        struct CandidateOrbit
        {
            std::int64_t score_bin = 0;
            Int3Key min_key{};
            std::vector<std::size_t> members;
        };
        const double threshold = settings.refine_tol * total_indicator;
        const double bin_unit = 1.0e-12 * total_indicator;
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
            {
                const double scaled = avg_ind / bin_unit;
                const std::int64_t bin =
                    (std::isfinite(scaled) && scaled < 9.0e18 && scaled > -9.0e18)
                        ? static_cast<std::int64_t>(std::llround(scaled))
                        : std::numeric_limits<std::int64_t>::max();
                candidates.push_back({bin, min_key, std::move(members)});
            }
        }
        if (candidates.empty()) break;

        // Exact strict weak ordering: quantized score bin descending, then min_key ascending.
        std::sort(candidates.begin(), candidates.end(),
                  [](const CandidateOrbit& a, const CandidateOrbit& b)
                  {
                      if (a.score_bin != b.score_bin) return a.score_bin > b.score_bin;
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
    // and apply exact bijective group averaging over all grid-preserving symmetry
    // automorphisms.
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
                const Int3Key mapped = map_index_under_op(op, fine_idx, final_grid);
                merged_weights[mapped] += share;
            }
        }
    }

    std::vector<FinalQuadPoint> quad_points;
    quad_points.reserve(merged_weights.size());
    double weight_sum = 0.0;
    double weight_comp = 0.0;
    for (const auto& [key, w] : merged_weights)
    {
        if (w <= 0.0) continue;
        // Neumaier compensated summation preserves machine accuracy on large grids.
        const double t = weight_sum + w;
        if (std::abs(weight_sum) >= std::abs(w))
            weight_comp += (weight_sum - t) + w;
        else
            weight_comp += (w - t) + weight_sum;
        weight_sum = t;
        quad_points.push_back(
            {Vector3_Order<double>(static_cast<double>(key.c[0]) / static_cast<double>(final_grid[0]),
                                   static_cast<double>(key.c[1]) / static_cast<double>(final_grid[1]),
                                   static_cast<double>(key.c[2]) / static_cast<double>(final_grid[2])),
             w});
    }
    weight_sum += weight_comp;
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

        int r_overflow =
            local_R_set.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 3U ? 1
                                                                                                : 0;
        check_collective_error(
            comm, r_overflow,
            r_overflow ? "QSGW fine-k local RI R-vector table exceeds MPI int limit" : "",
            "QSGW fine-k local RI R-vector table exceeds MPI int limit");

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
        std::int64_t total_r_ints64 = 0;
        for (int r = 0; r < comm.nprocs; ++r)
        {
            if (total_r_ints64 > static_cast<std::int64_t>(std::numeric_limits<int>::max()))
                throw LIBRPA_RUNTIME_ERROR(
                    "QSGW fine-k global RI R-vector gather exceeds MPI int limit");
            displs[static_cast<std::size_t>(r)] = static_cast<int>(total_r_ints64);
            total_r_ints64 += static_cast<std::int64_t>(recv_counts[static_cast<std::size_t>(r)]);
        }
        if (total_r_ints64 > static_cast<std::int64_t>(std::numeric_limits<int>::max()))
            throw LIBRPA_RUNTIME_ERROR(
                "QSGW fine-k global RI R-vector gather exceeds MPI int limit");
        const int total_r_ints = static_cast<int>(total_r_ints64);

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

        std::size_t flat_block_idx = 0;
        for (const auto& [Mu, JR_map] : headwing_cs->data_libri)
            for (const auto& [JR, tensor] : JR_map)
            {
                if (tensor.empty()) continue;
                const bool take_block =
                    !settings.cs_is_replicated ||
                    (flat_block_idx % static_cast<std::size_t>(comm.nprocs) ==
                     static_cast<std::size_t>(comm.myid));
                ++flat_block_idx;
                if (!take_block) continue;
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
        r_block = std::min<std::size_t>(
            r_block, static_cast<std::size_t>(std::numeric_limits<int>::max()));
        ch_block = std::min<std::size_t>(
            ch_block, static_cast<std::size_t>(std::numeric_limits<int>::max()) / 2U);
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
            LocalizedVelocityWorkspace ws;
            std::vector<cplxdb> head_priv(n_omega * 9, cplxdb{0.0, 0.0});
            double priv_min_direct = std::numeric_limits<double>::infinity();
            double priv_max_vbm = -std::numeric_limits<double>::infinity();
            double priv_min_cbm = std::numeric_limits<double>::infinity();

#pragma omp for schedule(dynamic)
            for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t>(nk_chunk); ++idx)
            {
                if (local_err.load(std::memory_order_relaxed) != 0) continue;
                const auto& qp =
                    quad_points[my_quad_indices[c_begin + static_cast<std::size_t>(idx)]];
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
                        const auto solved = solve_localized_velocity(
                            hr_hamiltonian[static_cast<std::size_t>(spin)], ao_operators,
                            plans[static_cast<std::size_t>(spin)], qp.kfrac, pbc.latvec, ws);
                        const int n_occ = n_occ_per_spin[static_cast<std::size_t>(spin)];
                        const int n_unocc = n_states - n_occ;
                        if (n_occ > 0)
                            priv_max_vbm = std::max(
                                priv_max_vbm,
                                solved.eigenvalues_ha[static_cast<std::size_t>(n_occ - 1)]);
                        if (n_unocc > 0)
                            priv_min_cbm = std::min(
                                priv_min_cbm,
                                solved.eigenvalues_ha[static_cast<std::size_t>(n_occ)]);
                        if (n_occ == 0 || n_unocc == 0) continue;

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

        check_collective_error(
            comm, local_err.load(std::memory_order_relaxed), local_err_msg,
            "QSGW fine-k optical accumulation failed on a participating MPI rank");

        if (!need_wing || n_R == 0) continue;

#ifdef LIBRPA_USE_LIBRI
        // Accumulate this chunk's wing contribution into M_R, globally reduce M_R,
        // and contract with owned unwrapped Cs_data blocks (exact dielecmodel.cpp kernel).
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
                                    if (n_occ == 0 || n_unocc == 0) continue;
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

    const double indirect_gap_ha = global_min_cbm - global_max_vbm;
    if (!std::isfinite(indirect_gap_ha) || indirect_gap_ha <= min_gap_guard_ha)
        throw LIBRPA_RUNTIME_ERROR(
            "QSGW fine-k optical refinement encountered a fine-mesh indirect gap closure "
            "(<= 1e-6 Ha); analytic interband head/wing requires an insulating entering state");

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
    result.indirect_gap_ha = indirect_gap_ha;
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
