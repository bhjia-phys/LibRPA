#include "pairing_screening.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "../io/global_io.h"
#include "../math/lapack_connector.h"
#include "../math/scalapack_connector.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "../utils/profiler.h"

namespace librpa_int
{
namespace
{

using Complex = std::complex<double>;

bool is_gamma_vec(const PeriodicBoundaryData &pbc, const Vector3_Order<double> &q)
{
    if (std::abs(q.x) < 1e-8 && std::abs(q.y) < 1e-8 && std::abs(q.z) < 1e-8) return true;
    const Vector3_Order<double> qf{pbc.latvec * q};
    return same_fractional_kpoint(qf, Vector3_Order<double>{0.0, 0.0, 0.0}, 1e-6);
}

int find_kpoint_index(const std::vector<Vector3_Order<double>> &kfrac_list,
                      const Vector3_Order<double> &target_frac)
{
    for (std::size_t ik = 0; ik < kfrac_list.size(); ++ik)
    {
        if (same_fractional_kpoint(kfrac_list[ik], target_frac, 1e-6))
            return static_cast<int>(ik);
    }
    return -1;
}

std::vector<int> build_k_plus_q_permutation(const std::vector<Vector3_Order<double>> &kfrac_list,
                                            const Vector3_Order<double> &qfrac)
{
    const std::size_t nk = kfrac_list.size();
    std::vector<int> perm(nk, -1);
    std::vector<char> seen(nk, 0);
    for (std::size_t ik = 0; ik < nk; ++ik)
    {
        const Vector3_Order<double> target{kfrac_list[ik].x + qfrac.x,
                                           kfrac_list[ik].y + qfrac.y,
                                           kfrac_list[ik].z + qfrac.z};
        const int idx = find_kpoint_index(kfrac_list, target);
        if (idx < 0 || seen[static_cast<std::size_t>(idx)])
        {
            throw LIBRPA_RUNTIME_ERROR(
                "Cooper pairing: k + q does not form a bijection on the loaded BvK k-mesh");
        }
        perm[ik] = idx;
        seen[static_cast<std::size_t>(idx)] = 1;
    }
    return perm;
}

auto find_wc_q_entry(const std::map<Vector3_Order<double>, Matz> &wc_q_map,
                     const PeriodicBoundaryData &pbc,
                     const Vector3_Order<double> &q)
{
    auto exact = wc_q_map.find(q);
    if (exact != wc_q_map.end()) return exact;
    const Vector3_Order<double> qf{pbc.latvec * q};
    return std::find_if(wc_q_map.begin(), wc_q_map.end(), [&](const auto &item) {
        return same_fractional_kpoint(Vector3_Order<double>{pbc.latvec * item.first}, qf, 1e-6);
    });
}

//! Assemble dense column-major Hermitian bare Coulomb V_wc(q) on writer_rank from distributed
//! upper-triangle atom-pair storage, handling direct q or time-reversal -q transparently.
bool assemble_bare_coulomb_col_on_root(
    const MpiCommHandler &comm_h,
    const int writer_rank,
    const atpair_k_cplx_mat_t &coul_wc,
    const PeriodicBoundaryData &pbc,
    const AtomicBasis &basis_aux,
    const Vector3_Order<double> &q,
    std::vector<Complex> &v_col_root)
{
    const int n_atoms = static_cast<int>(basis_aux.n_atoms);
    const int n_aux = static_cast<int>(basis_aux.nb_total);
    const Vector3_Order<double> qf{pbc.latvec * q};
    const Vector3_Order<double> minus_qf{-qf.x, -qf.y, -qf.z};

    // Match (I, J) blocks at +q or -q (conjugating if stored at -q).
    struct LocalBlock
    {
        const ComplexMatrix *mat = nullptr;
        bool conjugate_q = false;
    };
    std::vector<LocalBlock> local_blocks(static_cast<std::size_t>(n_atoms) * n_atoms);
    std::vector<int> owners(static_cast<std::size_t>(n_atoms) * n_atoms, comm_h.nprocs);

    for (const auto &[I, j_map] : coul_wc)
    {
        for (const auto &[J, q_map] : j_map)
        {
            if (I >= as_size(n_atoms) || J >= as_size(n_atoms)) continue;
            auto it = q_map.find(q);
            bool conj_q = false;
            if (it == q_map.end())
            {
                it = std::find_if(q_map.begin(), q_map.end(), [&](const auto &entry) {
                    return same_fractional_kpoint(
                        Vector3_Order<double>{pbc.latvec * entry.first}, qf, 1e-6);
                });
            }
            if (it == q_map.end())
            {
                it = std::find_if(q_map.begin(), q_map.end(), [&](const auto &entry) {
                    return same_fractional_kpoint(
                        Vector3_Order<double>{pbc.latvec * entry.first}, minus_qf, 1e-6);
                });
                if (it != q_map.end()) conj_q = true;
            }
            if (it != q_map.end() && it->second != nullptr)
            {
                const std::size_t idx = I * as_size(n_atoms) + J;
                local_blocks[idx] = {it->second.get(), conj_q};
                owners[idx] = comm_h.myid;
            }
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, owners.data(), static_cast<int>(owners.size()),
                  MPI_INT, MPI_MIN, comm_h.comm);

    // Check every upper-triangle pair has an owner (or lower-triangle partner).
    int missing = 0;
    for (int I = 0; I < n_atoms; ++I)
    {
        for (int J = I; J < n_atoms; ++J)
        {
            const bool has_ij = owners[static_cast<std::size_t>(I) * n_atoms + J] < comm_h.nprocs;
            const bool has_ji = owners[static_cast<std::size_t>(J) * n_atoms + I] < comm_h.nprocs;
            if (!has_ij && !has_ji) missing = 1;
        }
    }
    if (missing) return false;

    std::vector<Complex> v_col_local(static_cast<std::size_t>(n_aux) * n_aux, Complex{0.0, 0.0});
    for (int I = 0; I < n_atoms; ++I)
    {
        const int ni = static_cast<int>(basis_aux[I]);
        const int off_i = static_cast<int>(basis_aux.get_part_range()[I]);
        for (int J = I; J < n_atoms; ++J)
        {
            const int nj = static_cast<int>(basis_aux[J]);
            const int off_j = static_cast<int>(basis_aux.get_part_range()[J]);
            const std::size_t idx_ij = static_cast<std::size_t>(I) * n_atoms + J;
            const std::size_t idx_ji = static_cast<std::size_t>(J) * n_atoms + I;
            if (owners[idx_ij] == comm_h.myid)
            {
                const auto &blk = local_blocks[idx_ij];
                const ComplexMatrix &m = *blk.mat;
                for (int r = 0; r < ni; ++r)
                {
                    for (int c = 0; c < nj; ++c)
                    {
                        Complex val = m(r, c);
                        if (blk.conjugate_q) val = std::conj(val);
                        const int gr = off_i + r;
                        const int gc = off_j + c;
                        v_col_local[static_cast<std::size_t>(gc) * n_aux + gr] = val;
                        if (I != J)
                            v_col_local[static_cast<std::size_t>(gr) * n_aux + gc] = std::conj(val);
                    }
                }
            }
            else if (I != J && owners[idx_ij] >= comm_h.nprocs && owners[idx_ji] == comm_h.myid)
            {
                const auto &blk = local_blocks[idx_ji];
                const ComplexMatrix &m = *blk.mat;
                for (int r = 0; r < nj; ++r)
                {
                    for (int c = 0; c < ni; ++c)
                    {
                        Complex val = m(r, c);
                        if (blk.conjugate_q) val = std::conj(val);
                        const int gr = off_j + r;
                        const int gc = off_i + c;
                        v_col_local[static_cast<std::size_t>(gc) * n_aux + gr] = val;
                        v_col_local[static_cast<std::size_t>(gr) * n_aux + gc] = std::conj(val);
                    }
                }
            }
        }
    }

    if (comm_h.myid == writer_rank)
        v_col_root.resize(static_cast<std::size_t>(n_aux) * n_aux);

    MPI_Reduce(v_col_local.data(),
               comm_h.myid == writer_rank ? v_col_root.data() : nullptr,
               n_aux * n_aux, MPI_C_DOUBLE_COMPLEX, MPI_SUM, writer_rank, comm_h.comm);

    if (comm_h.myid == writer_rank)
    {
        for (int c = 0; c < n_aux; ++c)
        {
            v_col_root[static_cast<std::size_t>(c) * n_aux + c] =
                Complex{v_col_root[static_cast<std::size_t>(c) * n_aux + c].real(), 0.0};
            for (int r = 0; r < c; ++r)
            {
                const Complex avg = 0.5 * (v_col_root[static_cast<std::size_t>(c) * n_aux + r] +
                                           std::conj(v_col_root[static_cast<std::size_t>(r) * n_aux + c]));
                v_col_root[static_cast<std::size_t>(c) * n_aux + r] = avg;
                v_col_root[static_cast<std::size_t>(r) * n_aux + c] = std::conj(avg);
            }
        }
    }
    return true;
}

//! Project column-major Hermitian bare Coulomb V (n x n) onto eigenvalues > max(noise, floor_ha).
void project_positive_hermitian_col(std::vector<Complex> &v_col, const int n, const double floor_ha)
{
    if (n <= 0) return;
    double max_abs = 0.0;
    for (const auto &z : v_col) max_abs = std::max(max_abs, std::abs(z));
    if (max_abs == 0.0) return;

    std::vector<double> evals(static_cast<std::size_t>(n), 0.0);
    Complex work_query{0.0, 0.0};
    double rwork_query = 0.0;
    int iwork_query = 0;
    int info = 0;
    LapackConnector::heevd_f('V', 'U', n, v_col.data(), n, evals.data(),
                             &work_query, -1, &rwork_query, -1, &iwork_query, -1, info);
    if (info != 0)
        throw LIBRPA_RUNTIME_ERROR("Cooper pairing: zheevd workspace query failed");

    const int lwork = std::max(1, static_cast<int>(work_query.real()));
    const int lrwork = std::max(1, static_cast<int>(rwork_query));
    const int liwork = std::max(1, iwork_query);
    std::vector<Complex> work(static_cast<std::size_t>(lwork));
    std::vector<double> rwork(static_cast<std::size_t>(lrwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));

    LapackConnector::heevd_f('V', 'U', n, v_col.data(), n, evals.data(),
                             work.data(), lwork, rwork.data(), lrwork,
                             iwork.data(), liwork, info);
    if (info != 0)
        throw LIBRPA_RUNTIME_ERROR("Cooper pairing: zheevd diagonalization failed with info=" +
                                   std::to_string(info));

    const double noise = 32.0 * std::numeric_limits<double>::epsilon() *
                         static_cast<double>(std::max(1, n)) * max_abs;
    const double cutoff = std::max(noise, std::max(0.0, floor_ha));

    std::vector<int> kept;
    kept.reserve(static_cast<std::size_t>(n));
    for (int p = 0; p < n; ++p)
        if (evals[static_cast<std::size_t>(p)] > cutoff) kept.push_back(p);

    if (kept.empty())
    {
        std::fill(v_col.begin(), v_col.end(), Complex{0.0, 0.0});
        return;
    }

    const int n_pos = static_cast<int>(kept.size());
    std::vector<Complex> u_scaled(static_cast<std::size_t>(n) * n_pos);
    for (int j = 0; j < n_pos; ++j)
    {
        const int p = kept[static_cast<std::size_t>(j)];
        const double s = std::sqrt(evals[static_cast<std::size_t>(p)]);
        const Complex *src = v_col.data() + static_cast<std::size_t>(p) * n;
        Complex *dst = u_scaled.data() + static_cast<std::size_t>(j) * n;
        for (int i = 0; i < n; ++i) dst[i] = src[i] * s;
    }
    LapackConnector::gemm_f('N', 'C', n, n, n_pos, C_ONE,
                            u_scaled.data(), n, u_scaled.data(), n,
                            C_ZERO, v_col.data(), n);
}

//! Deduplicated real-space Cs block owned uniquely across MPI ranks.
struct LocalCsKey
{
    int I = 0;
    int J = 0;
    int rx = 0;
    int ry = 0;
    int rz = 0;
    bool operator<(const LocalCsKey &o) const
    {
        return std::tie(I, J, rx, ry, rz) < std::tie(o.I, o.J, o.rx, o.ry, o.rz);
    }
};

struct LocalCsBlockRef
{
    int I = 0;
    int J = 0;
    std::array<int, 3> R{0, 0, 0};
    bool is_libri_layout = true;  // true: (n_mu, n_i, n_j); false: (n_i*n_j, n_mu)
    const double *data = nullptr;
};

//! Deduplicate Cs blocks across MPI ranks so each (I, J, R) is contracted exactly once,
//! whether Cs is atom-pair distributed, R-distributed, or replicated across ranks.
std::vector<LocalCsBlockRef> collect_unique_local_cs_blocks(const MpiCommHandler &comm_h,
                                                            const Cs_LRI &cs_data)
{
    std::map<LocalCsKey, LocalCsBlockRef> local_map;
    if (cs_data.use_libri)
    {
        for (const auto &[I, jr_map] : cs_data.data_libri)
        {
            for (const auto &[jr, tensor] : jr_map)
            {
                if (!tensor.data || tensor.data->size() == 0) continue;
                const int J = jr.first;
                const auto &R = jr.second;
                LocalCsKey key{I, J, R[0], R[1], R[2]};
                local_map[key] = LocalCsBlockRef{I, J, {R[0], R[1], R[2]}, true,
                                                 std::begin(*tensor.data)};
            }
        }
    }
    else
    {
        for (const auto &[I, j_map] : cs_data.data_IJR)
        {
            for (const auto &[J, r_map] : j_map)
            {
                for (const auto &[R, mat_ptr] : r_map)
                {
                    if (!mat_ptr || !mat_ptr->c || mat_ptr->size == 0) continue;
                    LocalCsKey key{static_cast<int>(I), static_cast<int>(J), R.x, R.y, R.z};
                    local_map[key] = LocalCsBlockRef{static_cast<int>(I), static_cast<int>(J),
                                                     {R.x, R.y, R.z}, false, mat_ptr->c};
                }
            }
        }
    }

    if (comm_h.nprocs == 1)
    {
        std::vector<LocalCsBlockRef> out;
        out.reserve(local_map.size());
        for (const auto &[k, ref] : local_map) out.push_back(ref);
        return out;
    }

    // Exchange 5-int keys across ranks; the lowest rank holding a key owns it.
    std::vector<int> local_keys;
    local_keys.reserve(local_map.size() * 5);
    for (const auto &[k, ref] : local_map)
    {
        local_keys.push_back(k.I);
        local_keys.push_back(k.J);
        local_keys.push_back(k.rx);
        local_keys.push_back(k.ry);
        local_keys.push_back(k.rz);
    }
    const int local_count = static_cast<int>(local_keys.size());
    std::vector<int> counts(static_cast<std::size_t>(comm_h.nprocs), 0);
    MPI_Allgather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, comm_h.comm);
    std::vector<int> displs(static_cast<std::size_t>(comm_h.nprocs), 0);
    int total_ints = 0;
    for (int r = 0; r < comm_h.nprocs; ++r)
    {
        displs[static_cast<std::size_t>(r)] = total_ints;
        total_ints += counts[static_cast<std::size_t>(r)];
    }
    std::vector<int> all_keys(static_cast<std::size_t>(std::max(1, total_ints)), 0);
    MPI_Allgatherv(local_keys.data(), local_count, MPI_INT,
                   all_keys.data(), counts.data(), displs.data(), MPI_INT, comm_h.comm);

    std::map<LocalCsKey, int> min_owner;
    for (int r = 0; r < comm_h.nprocs; ++r)
    {
        const int begin = displs[static_cast<std::size_t>(r)];
        const int end = begin + counts[static_cast<std::size_t>(r)];
        for (int pos = begin; pos < end; pos += 5)
        {
            LocalCsKey key{all_keys[pos], all_keys[pos + 1], all_keys[pos + 2],
                           all_keys[pos + 3], all_keys[pos + 4]};
            auto it = min_owner.find(key);
            if (it == min_owner.end() || r < it->second) min_owner[key] = r;
        }
    }

    std::vector<LocalCsBlockRef> owned;
    for (const auto &[k, ref] : local_map)
    {
        if (min_owner.at(k) == comm_h.myid) owned.push_back(ref);
    }
    return owned;
}

//! Flattened per-k tensor X(k): concatenates atoms I=0..N_at-1, each block has shape
//! (n_ao(I), n_act(k) * n_aux(I)) stored row-major as [i_local][m_act * n_mu(I) + mu_local].
struct PackedXkMeta
{
    int n_atoms = 0;
    std::vector<int> atom_n_ao;
    std::vector<int> atom_n_aux;
    std::vector<std::size_t> atom_stride_per_band;  //!< n_ao(I) * n_aux(I)
    std::size_t total_per_band = 0;                 //!< sum_I n_ao(I) * n_aux(I)
    std::vector<std::size_t> atom_offset_unit;      //!< prefix sum of n_ao(I) * n_aux(I)
};

PackedXkMeta make_packed_xk_meta(const AtomicBasis &basis_wfc, const AtomicBasis &basis_aux)
{
    PackedXkMeta meta;
    meta.n_atoms = static_cast<int>(basis_wfc.n_atoms);
    meta.atom_n_ao.resize(static_cast<std::size_t>(meta.n_atoms));
    meta.atom_n_aux.resize(static_cast<std::size_t>(meta.n_atoms));
    meta.atom_stride_per_band.resize(static_cast<std::size_t>(meta.n_atoms));
    meta.atom_offset_unit.resize(static_cast<std::size_t>(meta.n_atoms));
    std::size_t off = 0;
    for (int I = 0; I < meta.n_atoms; ++I)
    {
        const int ni = static_cast<int>(basis_wfc[I]);
        const int nmu = static_cast<int>(basis_aux[I]);
        meta.atom_n_ao[static_cast<std::size_t>(I)] = ni;
        meta.atom_n_aux[static_cast<std::size_t>(I)] = nmu;
        meta.atom_stride_per_band[static_cast<std::size_t>(I)] =
            static_cast<std::size_t>(ni) * static_cast<std::size_t>(nmu);
        meta.atom_offset_unit[static_cast<std::size_t>(I)] = off;
        off += meta.atom_stride_per_band[static_cast<std::size_t>(I)];
    }
    meta.total_per_band = off;
    return meta;
}

inline std::size_t xk_atom_offset(const PackedXkMeta &meta, const int I, const int n_act)
{
    return meta.atom_offset_unit[static_cast<std::size_t>(I)] * static_cast<std::size_t>(n_act);
}

inline std::size_t xk_total_size(const PackedXkMeta &meta, const int n_act)
{
    return meta.total_per_band * static_cast<std::size_t>(n_act);
}

}  // namespace

CooperPairingResult compute_cooper_pairing_w(
    const MpiCommHandler &comm_h,
    const ArrayDesc &desc_abf,
    const MeanField &mf,
    const PeriodicBoundaryData &pbc,
    const AtomicBasis &basis_wfc,
    const AtomicBasis &basis_aux,
    const Cs_LRI &cs_data,
    const atpair_k_cplx_mat_t &coul_wc,
    const std::map<Vector3_Order<double>, Matz> &wc_q_map,
    const std::vector<Vector3_Order<double>> &qpoints,
    const std::vector<int> &q_star_weights,
    const CooperPairingConfig &config)
{
    comm_h.check_initialized();
    global::ScopedTimer timer("cooper_pairing_w", "Compute Cooper-channel W(E, E')");

    // 1. Validate inputs collectively.
    if (mf.get_n_spins() != 1 || mf.get_n_spinor() != 1)
        throw LIBRPA_RUNTIME_ERROR(
            "Cooper pairing W(E, E') currently supports scalar nonmagnetic (n_spins=1, n_spinor=1) states");
    const int n_k = pbc.get_n_cells_bvk();
    if (n_k <= 0 || mf.get_n_kpoints() != n_k ||
        static_cast<int>(pbc.kfrac_list.size()) != n_k ||
        static_cast<int>(pbc.klist_full.size()) != n_k)
        throw LIBRPA_RUNTIME_ERROR(
            "Cooper pairing W(E, E') requires replicated full-BZ SCF states on a complete BvK mesh");
    if (basis_wfc.n_atoms == 0 || basis_wfc.n_atoms != basis_aux.n_atoms)
        throw LIBRPA_RUNTIME_ERROR("Cooper pairing W(E, E') requires matching AO and auxiliary atom counts");
    const int n_aux = static_cast<int>(basis_aux.nb_total);
    if (desc_abf.m() != n_aux || desc_abf.n() != n_aux)
        throw LIBRPA_RUNTIME_ERROR("Cooper pairing W(E, E') requires full auxiliary basis (disable use_shrink_abfs)");
    if (qpoints.empty() || qpoints.size() != q_star_weights.size())
        throw LIBRPA_RUNTIME_ERROR("Cooper pairing W(E, E') received invalid q-point list");
    const int total_q_weight = std::accumulate(q_star_weights.begin(), q_star_weights.end(), 0);
    if (total_q_weight != n_k)
        throw LIBRPA_RUNTIME_ERROR(
            "Cooper pairing q-star weights sum to " + std::to_string(total_q_weight) +
            ", expected full mesh size " + std::to_string(n_k));

    const auto &grid = config.energy_grid_ha;
    if (grid.size() < 2 || !std::isfinite(config.energy_broadening_ha) ||
        config.energy_broadening_ha <= 0.0 || !std::isfinite(config.dos_floor_per_ha) ||
        config.dos_floor_per_ha <= 0.0 || !std::isfinite(config.fermi_ha))
        throw LIBRPA_RUNTIME_ERROR("Cooper pairing received invalid energy grid or broadening");
    for (std::size_t i = 0; i < grid.size(); ++i)
    {
        if (!std::isfinite(grid[i]) || (i > 0 && grid[i] <= grid[i - 1]))
            throw LIBRPA_RUNTIME_ERROR("Cooper pairing energy grid must be finite and strictly ascending");
    }
    if (!(grid.front() < 0.0 && grid.back() > 0.0))
        throw LIBRPA_RUNTIME_ERROR("Cooper pairing energy grid must straddle the Fermi level (0 eV)");

    const int n_e = static_cast<int>(grid.size());
    const int n_bands = mf.get_n_bands();
    const int n_atoms = static_cast<int>(basis_wfc.n_atoms);
    const double wk = 1.0 / static_cast<double>(n_k);
    const double inv_sigma = 1.0 / config.energy_broadening_ha;
    const double gauss_norm = wk / (std::sqrt(PI) * config.energy_broadening_ha);

    // 2. Compute DOS(E), normalized shell weights, Fermi shell, and active band sets.
    const auto &evals = mf.get_eigenvals().at(0);
    std::vector<double> dos(static_cast<std::size_t>(n_e), 0.0);
    double fermi_dos = 0.0;
    const double e_low_cut = grid.front() - 9.0 * config.energy_broadening_ha;
    const double e_high_cut = grid.back() + 9.0 * config.energy_broadening_ha;

    std::vector<std::vector<int>> active_bands(static_cast<std::size_t>(n_k));
    for (int ik = 0; ik < n_k; ++ik)
    {
        for (int nb = 0; nb < n_bands; ++nb)
        {
            const double xi = evals(ik, nb) - config.fermi_ha;
            const double x0 = xi * inv_sigma;
            const double gf = gauss_norm * std::exp(-x0 * x0);
            fermi_dos += gf;
            bool is_active = (xi >= e_low_cut && xi <= e_high_cut) || (gf > 1e-35);
            for (int ie = 0; ie < n_e; ++ie)
            {
                const double x = (xi - grid[static_cast<std::size_t>(ie)]) * inv_sigma;
                dos[static_cast<std::size_t>(ie)] += gauss_norm * std::exp(-x * x);
            }
            if (is_active) active_bands[static_cast<std::size_t>(ik)].push_back(nb);
        }
    }

    for (int ie = 0; ie < n_e; ++ie)
    {
        if (!std::isfinite(dos[static_cast<std::size_t>(ie)]) ||
            dos[static_cast<std::size_t>(ie)] < config.dos_floor_per_ha)
        {
            std::ostringstream oss;
            oss << "Cooper pairing DOS at E=" << grid[static_cast<std::size_t>(ie)] * HA2EV
                << " eV (" << dos[static_cast<std::size_t>(ie)] / HA2EV
                << " eV^-1) falls below dos_floor (" << config.dos_floor_per_ha / HA2EV << " eV^-1)";
            throw LIBRPA_RUNTIME_ERROR(oss.str());
        }
    }

    // Normalized shell weights for active bands: norm_shells[ik] is row-major (n_act(ik) x n_e).
    std::vector<std::vector<double>> norm_shells(static_cast<std::size_t>(n_k));
    std::vector<std::vector<double>> fermi_shells(static_cast<std::size_t>(n_k));
    const bool has_fermi_shell = fermi_dos >= config.dos_floor_per_ha;
    int act_min = n_bands, act_max = 0;
    double act_sum = 0.0;
    for (int ik = 0; ik < n_k; ++ik)
    {
        const auto &acts = active_bands[static_cast<std::size_t>(ik)];
        const int na = static_cast<int>(acts.size());
        act_min = std::min(act_min, na);
        act_max = std::max(act_max, na);
        act_sum += static_cast<double>(na);
        norm_shells[static_cast<std::size_t>(ik)].resize(static_cast<std::size_t>(na) * n_e);
        fermi_shells[static_cast<std::size_t>(ik)].resize(static_cast<std::size_t>(na), 0.0);
        for (int a = 0; a < na; ++a)
        {
            const double xi = evals(ik, acts[static_cast<std::size_t>(a)]) - config.fermi_ha;
            if (has_fermi_shell)
            {
                const double x0 = xi * inv_sigma;
                fermi_shells[static_cast<std::size_t>(ik)][static_cast<std::size_t>(a)] =
                    (gauss_norm * std::exp(-x0 * x0)) / fermi_dos;
            }
            for (int ie = 0; ie < n_e; ++ie)
            {
                const double x = (xi - grid[static_cast<std::size_t>(ie)]) * inv_sigma;
                norm_shells[static_cast<std::size_t>(ik)][static_cast<std::size_t>(a) * n_e + ie] =
                    (gauss_norm * std::exp(-x * x)) / dos[static_cast<std::size_t>(ie)];
            }
        }
    }
    const double act_avg = act_sum / static_cast<double>(n_k);
    printf_comm_root(
        comm_h,
        "Cooper pairing W(E, E'): n_k=%d, n_q=%zu (sum_w=%d), n_aux=%d, n_E=%d, "
        "active bands min/avg/max = %d / %.1f / %d (of %d)\n",
        n_k, qpoints.size(), total_q_weight, n_aux, n_e, act_min, act_avg, act_max, n_bands);

    // 3. Build MPI-distributed single-k contracted LRI tensors X_I(k), owner(ik) = ik % nprocs.
    global::profiler.start("cooper_build_xk", "Build distributed single-k LRI tensors X(k)");
    const PackedXkMeta xmeta = make_packed_xk_meta(basis_wfc, basis_aux);
    const auto owned_cs = collect_unique_local_cs_blocks(comm_h, cs_data);

    // Group owned Cs blocks by (I, J) so each (I, J) Fourier sum is formed once across all R.
    std::map<std::pair<int, int>, std::vector<LocalCsBlockRef>> cs_by_ij;
    for (const auto &blk : owned_cs) cs_by_ij[{blk.I, blk.J}].push_back(blk);

    // Pre-extract active wavefunction slices c_k(J) for fast ZGEMM.
    // owner(ik) = ik % comm_h.nprocs.
    std::map<int, std::vector<Complex>> x_local;
    for (int ik = 0; ik < n_k; ++ik)
    {
        if (ik % comm_h.nprocs == comm_h.myid)
        {
            const int na = static_cast<int>(active_bands[static_cast<std::size_t>(ik)].size());
            x_local[ik].assign(xk_total_size(xmeta, na), Complex{0.0, 0.0});
        }
    }

    // Stream one k-point at a time for partial X(k) -> MPI_Reduce to owner(k).
    // That bounds peak scratch per rank to ONE X(k) + ONE (I, J) Fourier block!
    for (int ik = 0; ik < n_k; ++ik)
    {
        const auto &acts = active_bands[static_cast<std::size_t>(ik)];
        const int na = static_cast<int>(acts.size());
        if (na == 0) continue;

        const ComplexMatrix *wfc_k = mf.find_wfc(0, 0, ik);
        if (wfc_k == nullptr)
            throw LIBRPA_RUNTIME_ERROR("Cooper pairing missing SCF eigenvector at ik=" +
                                       std::to_string(ik));

        std::vector<Complex> partial_xk(xk_total_size(xmeta, na), Complex{0.0, 0.0});
        const auto &kf = pbc.kfrac_list[static_cast<std::size_t>(ik)];

        for (const auto &[ij, r_blocks] : cs_by_ij)
        {
            const int I = ij.first;
            const int J = ij.second;
            const int ni = xmeta.atom_n_ao[static_cast<std::size_t>(I)];
            const int nj = xmeta.atom_n_ao[static_cast<std::size_t>(J)];
            const int nmu = xmeta.atom_n_aux[static_cast<std::size_t>(I)];
            const int j_off = static_cast<int>(basis_wfc.get_part_range()[J]);
            if (ni == 0 || nj == 0 || nmu == 0) continue;

            // Assemble forward(k; I, J)[(mu, i), j] = sum_R exp(+2*pi*i * kf . R) * Cs(I, J, R).
            std::vector<Complex> fwd(static_cast<std::size_t>(nmu) * ni * nj, Complex{0.0, 0.0});
            const std::size_t n_ij = static_cast<std::size_t>(ni) * nj;
            for (const auto &blk : r_blocks)
            {
                const double angle = TWO_PI * (kf.x * blk.R[0] + kf.y * blk.R[1] + kf.z * blk.R[2]);
                const Complex phase(std::cos(angle), std::sin(angle));
                if (blk.is_libri_layout)
                {
                    const std::size_t total = static_cast<std::size_t>(nmu) * n_ij;
                    for (std::size_t p = 0; p < total; ++p)
                        fwd[p] += phase * blk.data[p];
                }
                else
                {
                    // data_IJR layout: row-major (ni * nj, nmu)
                    for (int ij_idx = 0; ij_idx < ni * nj; ++ij_idx)
                    {
                        for (int mu = 0; mu < nmu; ++mu)
                        {
                            fwd[static_cast<std::size_t>(mu) * n_ij + ij_idx] +=
                                phase * blk.data[static_cast<std::size_t>(ij_idx) * nmu + mu];
                        }
                    }
                }
            }

            // Pack active ket wavefunction slice C_J(k) of shape (nj, na), row-major.
            std::vector<Complex> c_j(static_cast<std::size_t>(nj) * na);
            for (int j = 0; j < nj; ++j)
                for (int a = 0; a < na; ++a)
                    c_j[static_cast<std::size_t>(j) * na + a] =
                        (*wfc_k)(acts[static_cast<std::size_t>(a)], j_off + j);

            // ZGEMM: (nmu * ni, nj) * (nj, na) -> (nmu * ni, na), row-major.
            std::vector<Complex> prod(static_cast<std::size_t>(nmu) * ni * na, Complex{0.0, 0.0});
            LapackConnector::gemm('N', 'N', nmu * ni, na, nj, C_ONE,
                                  fwd.data(), nj, c_j.data(), na, C_ZERO, prod.data(), na);

            // Scatter-add into partial_xk[I]: shape (ni, na * nmu) -> [i][a * nmu + mu].
            Complex *dst_I = partial_xk.data() + xk_atom_offset(xmeta, I, na);
            for (int mu = 0; mu < nmu; ++mu)
            {
                for (int i = 0; i < ni; ++i)
                {
                    const Complex *src_row =
                        prod.data() + (static_cast<std::size_t>(mu) * ni + i) * na;
                    Complex *dst_row =
                        dst_I + static_cast<std::size_t>(i) * (static_cast<std::size_t>(na) * nmu);
                    for (int a = 0; a < na; ++a)
                        dst_row[static_cast<std::size_t>(a) * nmu + mu] += src_row[a];
                }
            }
        }

        const int owner = ik % comm_h.nprocs;
        const std::size_t total_elems = partial_xk.size();
        // Chunked MPI_Reduce for large buffers (each chunk <= 64M complex elements).
        constexpr std::size_t max_chunk = 1ULL << 25;
        for (std::size_t offset = 0; offset < total_elems; offset += max_chunk)
        {
            const int chunk = static_cast<int>(std::min(max_chunk, total_elems - offset));
            if (comm_h.nprocs == 1)
            {
                std::copy_n(partial_xk.data() + offset, chunk, x_local[ik].data() + offset);
            }
            else
            {
                MPI_Reduce(partial_xk.data() + offset,
                           comm_h.myid == owner ? x_local[ik].data() + offset : nullptr,
                           chunk, MPI_C_DOUBLE_COMPLEX, MPI_SUM, owner, comm_h.comm);
            }
        }
    }
    global::profiler.stop("cooper_build_xk");

    // 4. Prepare BLACS root descriptor for gathering one Wc(q) at a time.
    ArrayDesc desc_root(desc_abf.ictxt());
    desc_root.init(n_aux, n_aux, n_aux, n_aux, 0, 0);
    const bool is_blacs_root = (desc_root.m_loc() == n_aux && desc_root.n_loc() == n_aux);
    int local_root_id = is_blacs_root ? comm_h.myid : -1;
    int writer_rank = -1;
    MPI_Allreduce(&local_root_id, &writer_rank, 1, MPI_INT, MPI_MAX, comm_h.comm);
    if (writer_rank < 0)
        throw LIBRPA_RUNTIME_ERROR("Cooper pairing could not identify BLACS root rank");

    const std::size_t aux2 = static_cast<std::size_t>(n_aux) * n_aux;
    std::vector<Complex> wc_col_root(is_blacs_root ? aux2 : 1, Complex{0.0, 0.0});
    std::vector<Complex> v_col_root;
    std::vector<Complex> w_row(aux2, Complex{0.0, 0.0});
    std::vector<Complex> dummy_local(1, Complex{0.0, 0.0});

    std::vector<double> weep_acc(static_cast<std::size_t>(n_e) * n_e, 0.0);
    double fermi_weep_acc = 0.0;
    double gamma_fermi_weep_acc = 0.0;

    // Helper to contract one (ik_bra, ik_ket) pair with current broadcast W(q, 0).
    auto contract_pair = [&](const int ik_bra, const int ik_ket,
                             const std::vector<Complex> &x_bra,
                             const std::vector<Complex> &x_ket,
                             const double q_mult,
                             const bool is_gamma) {
        const auto &acts_bra = active_bands[static_cast<std::size_t>(ik_bra)];
        const auto &acts_ket = active_bands[static_cast<std::size_t>(ik_ket)];
        const int na_b = static_cast<int>(acts_bra.size());
        const int na_k = static_cast<int>(acts_ket.size());
        if (na_b == 0 || na_k == 0) return;

        const ComplexMatrix *wfc_bra = mf.find_wfc(0, 0, ik_bra);
        const ComplexMatrix *wfc_ket = mf.find_wfc(0, 0, ik_ket);
        const int n_pairs = na_b * na_k;
        std::vector<Complex> D(static_cast<std::size_t>(n_pairs) * n_aux, Complex{0.0, 0.0});

        // Assemble D[(n, m), mu] atom-by-atom via two fast ZGEMMs per atom I.
        for (int I = 0; I < n_atoms; ++I)
        {
            const int ni = xmeta.atom_n_ao[static_cast<std::size_t>(I)];
            const int nmu = xmeta.atom_n_aux[static_cast<std::size_t>(I)];
            if (ni == 0 || nmu == 0) continue;
            const int ao_off = static_cast<int>(basis_wfc.get_part_range()[I]);
            const int aux_off = static_cast<int>(basis_aux.get_part_range()[I]);

            // Term 1: conj(c_bra_I) [na_b x ni] * X_I(ket) [ni x (na_k * nmu)]
            std::vector<Complex> c_bra_conj(static_cast<std::size_t>(na_b) * ni);
            for (int n = 0; n < na_b; ++n)
                for (int i = 0; i < ni; ++i)
                    c_bra_conj[static_cast<std::size_t>(n) * ni + i] =
                        std::conj((*wfc_bra)(acts_bra[static_cast<std::size_t>(n)], ao_off + i));

            std::vector<Complex> term1(static_cast<std::size_t>(na_b) * na_k * nmu, Complex{0.0, 0.0});
            const Complex *x_ket_I = x_ket.data() + xk_atom_offset(xmeta, I, na_k);
            LapackConnector::gemm('N', 'N', na_b, na_k * nmu, ni, C_ONE,
                                  c_bra_conj.data(), ni, x_ket_I, na_k * nmu,
                                  C_ZERO, term1.data(), na_k * nmu);

            // Term 2: c_ket_I [na_k x ni] * conj(X_I(bra)) [ni x (na_b * nmu)]
            std::vector<Complex> c_ket(static_cast<std::size_t>(na_k) * ni);
            for (int m = 0; m < na_k; ++m)
                for (int i = 0; i < ni; ++i)
                    c_ket[static_cast<std::size_t>(m) * ni + i] =
                        (*wfc_ket)(acts_ket[static_cast<std::size_t>(m)], ao_off + i);

            const std::size_t x_bra_I_size = static_cast<std::size_t>(ni) * na_b * nmu;
            const Complex *x_bra_I_raw = x_bra.data() + xk_atom_offset(xmeta, I, na_b);
            std::vector<Complex> x_bra_I_conj(x_bra_I_size);
            for (std::size_t p = 0; p < x_bra_I_size; ++p)
                x_bra_I_conj[p] = std::conj(x_bra_I_raw[p]);

            std::vector<Complex> term2(static_cast<std::size_t>(na_k) * na_b * nmu, Complex{0.0, 0.0});
            LapackConnector::gemm('N', 'N', na_k, na_b * nmu, ni, C_ONE,
                                  c_ket.data(), ni, x_bra_I_conj.data(), na_b * nmu,
                                  C_ZERO, term2.data(), na_b * nmu);

            for (int n = 0; n < na_b; ++n)
            {
                for (int m = 0; m < na_k; ++m)
                {
                    Complex *dst = D.data() +
                                   static_cast<std::size_t>(n * na_k + m) * n_aux + aux_off;
                    const Complex *t1 =
                        term1.data() + static_cast<std::size_t>(n * na_k + m) * nmu;
                    const Complex *t2 =
                        term2.data() + static_cast<std::size_t>(m * na_b + n) * nmu;
                    for (int mu = 0; mu < nmu; ++mu) dst[mu] = t1[mu] + t2[mu];
                }
            }
        }

        // Contract WD[t, mu] = sum_nu D[t, nu] * W[mu, nu] = (D * W^T)[t, mu],
        // so Re(sum_mu conj(D[t, mu]) * WD[t, mu]) = D_t^dagger * W * D_t.
        std::vector<Complex> WD(static_cast<std::size_t>(n_pairs) * n_aux, Complex{0.0, 0.0});
        LapackConnector::gemm('N', 'T', n_pairs, n_aux, n_aux, C_ONE,
                              D.data(), n_aux, w_row.data(), n_aux, C_ZERO, WD.data(), n_aux);

        std::vector<double> w_pair(static_cast<std::size_t>(n_pairs), 0.0);
        for (int t = 0; t < n_pairs; ++t)
        {
            const Complex *d_row = D.data() + static_cast<std::size_t>(t) * n_aux;
            const Complex *wd_row = WD.data() + static_cast<std::size_t>(t) * n_aux;
            double sum = 0.0;
            for (int mu = 0; mu < n_aux; ++mu)
                sum += d_row[mu].real() * wd_row[mu].real() +
                       d_row[mu].imag() * wd_row[mu].imag();
            w_pair[static_cast<std::size_t>(t)] = sum;
        }

        // Accumulate W(E_i, E_j) += q_mult * G_bra^T [n_e x na_b] * w_pair [na_b x na_k] * G_ket [na_k x n_e]
        const double *g_bra = norm_shells[static_cast<std::size_t>(ik_bra)].data();
        const double *g_ket = norm_shells[static_cast<std::size_t>(ik_ket)].data();
        std::vector<double> tmp(static_cast<std::size_t>(n_e) * na_k, 0.0);
        LapackConnector::gemm('T', 'N', n_e, na_k, na_b, 1.0,
                              g_bra, n_e, w_pair.data(), na_k, 0.0, tmp.data(), na_k);
        LapackConnector::gemm('N', 'N', n_e, n_e, na_k, q_mult,
                              tmp.data(), na_k, g_ket, n_e, 1.0, weep_acc.data(), n_e);

        if (has_fermi_shell)
        {
            const auto &fb = fermi_shells[static_cast<std::size_t>(ik_bra)];
            const auto &fk = fermi_shells[static_cast<std::size_t>(ik_ket)];
            double f_contrib = 0.0;
            for (int n = 0; n < na_b; ++n)
            {
                const double fn = fb[static_cast<std::size_t>(n)];
                if (fn == 0.0) continue;
                const double *row = w_pair.data() + static_cast<std::size_t>(n) * na_k;
                double row_sum = 0.0;
                for (int m = 0; m < na_k; ++m) row_sum += row[m] * fk[static_cast<std::size_t>(m)];
                f_contrib += fn * row_sum;
            }
            fermi_weep_acc += q_mult * f_contrib;
            if (is_gamma) gamma_fermi_weep_acc += q_mult * f_contrib;
        }
    };

    // 5. Loop over active q-points, form W(q, 0) = V_{wc,+}(q) + Wc(q, 0), and contract.
    global::profiler.start("cooper_contract_q", "Contract W(q, 0) into Cooper W(E, E')");
    for (std::size_t iq = 0; iq < qpoints.size(); ++iq)
    {
        const auto &q = qpoints[iq];
        const double q_mult = static_cast<double>(q_star_weights[iq]);
        const bool is_gamma = is_gamma_vec(pbc, q);

        // 5a. Gather Wc(q) from BLACS onto writer_rank (column-major).
        const auto wc_it = find_wc_q_entry(wc_q_map, pbc, q);
        if (wc_it == wc_q_map.end())
            throw LIBRPA_RUNTIME_ERROR("Cooper pairing missing Wc(q) for active q-point");
        Matz wc_tile = wc_it->second.copy();
        if (wc_tile.is_row_major()) wc_tile.swap_to_col_major();
        const Complex *src_ptr = wc_tile.size() ? wc_tile.ptr() : dummy_local.data();
        ScalapackConnector::pgemr2d_f(n_aux, n_aux, src_ptr, 1, 1, desc_abf.desc,
                                      wc_col_root.data(), 1, 1, desc_root.desc, desc_abf.ictxt());

        // 5b. Assemble V_wc(q) on writer_rank, project positive eigenspace, add Wc(q), symmetrize.
        const bool ok_v = assemble_bare_coulomb_col_on_root(
            comm_h, writer_rank, coul_wc, pbc, basis_aux, q, v_col_root);
        if (!ok_v)
            throw LIBRPA_RUNTIME_ERROR(
                "Cooper pairing could not assemble bare Coulomb V_wc(q); ensure qpoints are covered by coul_wc");

        if (comm_h.myid == writer_rank)
        {
            project_positive_hermitian_col(v_col_root, n_aux, config.bare_mode_floor_ha);
            for (std::size_t p = 0; p < aux2; ++p) v_col_root[p] += wc_col_root[p];
            // Convert to Hermitian row-major W_row(r, c) = 0.5 * (W_col(r,c) + conj(W_col(c,r))).
            for (int r = 0; r < n_aux; ++r)
            {
                w_row[static_cast<std::size_t>(r) * n_aux + r] =
                    Complex{v_col_root[static_cast<std::size_t>(r) * n_aux + r].real(), 0.0};
                for (int c = r + 1; c < n_aux; ++c)
                {
                    const Complex avg = 0.5 * (v_col_root[static_cast<std::size_t>(c) * n_aux + r] +
                                               std::conj(v_col_root[static_cast<std::size_t>(r) * n_aux + c]));
                    w_row[static_cast<std::size_t>(r) * n_aux + c] = avg;
                    w_row[static_cast<std::size_t>(c) * n_aux + r] = std::conj(avg);
                }
            }
        }

        // Broadcast W(q, 0) to all ranks (chunked for MPI int count safety).
        constexpr std::size_t bcast_chunk = 1ULL << 25;
        for (std::size_t offset = 0; offset < aux2; offset += bcast_chunk)
        {
            const int chunk = static_cast<int>(std::min(bcast_chunk, aux2 - offset));
            MPI_Bcast(w_row.data() + offset, chunk, MPI_C_DOUBLE_COMPLEX, writer_rank, comm_h.comm);
        }

        // 5c. Build k -> k' = k + q bijection and contract across MPI ranks with bounded 1-X buffer.
        const Vector3_Order<double> qf{pbc.latvec * q};
        const auto kp = build_k_plus_q_permutation(pbc.kfrac_list, qf);
        std::vector<int> inv_kp(static_cast<std::size_t>(n_k), -1);
        for (int ik = 0; ik < n_k; ++ik) inv_kp[static_cast<std::size_t>(kp[ik])] = ik;

        // Phase 0: local pairs where both ik and kp[ik] belong to myid.
        for (int ik = comm_h.myid; ik < n_k; ik += comm_h.nprocs)
        {
            const int ik_ket = kp[static_cast<std::size_t>(ik)];
            if (ik_ket % comm_h.nprocs == comm_h.myid)
            {
                contract_pair(ik, ik_ket, x_local.at(ik), x_local.at(ik_ket), q_mult, is_gamma);
            }
        }

        // Phases 1 .. nprocs-1: ring-matched nonblocking exchange of X(k').
        for (int phase = 1; phase < comm_h.nprocs; ++phase)
        {
            const int partner_recv = (comm_h.myid + phase) % comm_h.nprocs;
            const int partner_send = (comm_h.myid - phase + comm_h.nprocs) % comm_h.nprocs;

            // recv_list: bra ik owned by myid whose ket kp[ik] is owned by partner_recv.
            std::vector<int> recv_bra;
            for (int ik = comm_h.myid; ik < n_k; ik += comm_h.nprocs)
            {
                if (kp[static_cast<std::size_t>(ik)] % comm_h.nprocs == partner_recv)
                    recv_bra.push_back(ik);
            }

            // send_list: bra ik_dst owned by partner_send whose ket kp[ik_dst] is owned by myid.
            // Iterating ik_dst in ascending order guarantees exact 1-to-1 order with partner_send's recv_bra!
            std::vector<int> send_ket;
            for (int ik_dst = partner_send; ik_dst < n_k; ik_dst += comm_h.nprocs)
            {
                const int ik_ket = kp[static_cast<std::size_t>(ik_dst)];
                if (ik_ket % comm_h.nprocs == comm_h.myid)
                    send_ket.push_back(ik_ket);
            }

            int local_steps = static_cast<int>(std::max(recv_bra.size(), send_ket.size()));
            int max_steps = 0;
            MPI_Allreduce(&local_steps, &max_steps, 1, MPI_INT, MPI_MAX, comm_h.comm);

            for (int s = 0; s < max_steps; ++s)
            {
                const bool do_recv = s < static_cast<int>(recv_bra.size());
                const bool do_send = s < static_cast<int>(send_ket.size());
                std::vector<Complex> recv_buf;
                MPI_Request reqs[2];
                int n_reqs = 0;

                if (do_recv)
                {
                    const int ik_ket = kp[static_cast<std::size_t>(recv_bra[static_cast<std::size_t>(s)])];
                    const int na_k = static_cast<int>(active_bands[static_cast<std::size_t>(ik_ket)].size());
                    const std::size_t sz = xk_total_size(xmeta, na_k);
                    recv_buf.resize(sz);
                    if (sz > 0)
                    {
                        MPI_Irecv(recv_buf.data(), static_cast<int>(sz), MPI_C_DOUBLE_COMPLEX,
                                  partner_recv, s, comm_h.comm, &reqs[n_reqs++]);
                    }
                }
                if (do_send)
                {
                    const int ik_ket = send_ket[static_cast<std::size_t>(s)];
                    const auto &send_vec = x_local.at(ik_ket);
                    if (!send_vec.empty())
                    {
                        MPI_Isend(send_vec.data(), static_cast<int>(send_vec.size()),
                                  MPI_C_DOUBLE_COMPLEX, partner_send, s, comm_h.comm,
                                  &reqs[n_reqs++]);
                    }
                }
                if (n_reqs > 0) MPI_Waitall(n_reqs, reqs, MPI_STATUSES_IGNORE);

                if (do_recv)
                {
                    const int ik_bra = recv_bra[static_cast<std::size_t>(s)];
                    const int ik_ket = kp[static_cast<std::size_t>(ik_bra)];
                    contract_pair(ik_bra, ik_ket, x_local.at(ik_bra), recv_buf, q_mult, is_gamma);
                }
            }
        }
    }
    global::profiler.stop("cooper_contract_q");

    // 6. Reduce W(E, E') and Fermi diagnostics across all MPI ranks.
    MPI_Allreduce(MPI_IN_PLACE, weep_acc.data(), n_e * n_e, MPI_DOUBLE, MPI_SUM, comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, &fermi_weep_acc, 1, MPI_DOUBLE, MPI_SUM, comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, &gamma_fermi_weep_acc, 1, MPI_DOUBLE, MPI_SUM, comm_h.comm);

    double max_abs_w = 0.0;
    double max_recip_err = 0.0;
    for (int i = 0; i < n_e; ++i)
    {
        for (int j = 0; j < n_e; ++j)
        {
            const double wij = weep_acc[static_cast<std::size_t>(i) * n_e + j];
            const double wji = weep_acc[static_cast<std::size_t>(j) * n_e + i];
            if (!std::isfinite(wij))
                throw LIBRPA_RUNTIME_ERROR("Cooper pairing W(E, E') contains non-finite values");
            max_abs_w = std::max(max_abs_w, std::abs(wij));
            max_recip_err = std::max(max_recip_err, std::abs(wij - wji));
        }
    }
    const double scale = std::max(max_abs_w, 1e-30);
    if (config.check_reciprocity && max_recip_err > 1e-8 * scale)
    {
        std::ostringstream oss;
        oss << "Cooper pairing W(E, E') violates reciprocity: max |W - W^T| = "
            << max_recip_err * HA2EV << " eV (scale " << scale * HA2EV << " eV)";
        throw LIBRPA_RUNTIME_ERROR(oss.str());
    }

    std::vector<double> weep_sym(static_cast<std::size_t>(n_e) * n_e, 0.0);
    for (int i = 0; i < n_e; ++i)
    {
        for (int j = 0; j < n_e; ++j)
        {
            weep_sym[static_cast<std::size_t>(i) * n_e + j] =
                0.5 * (weep_acc[static_cast<std::size_t>(i) * n_e + j] +
                       weep_acc[static_cast<std::size_t>(j) * n_e + i]);
        }
    }

    CooperPairingResult out;
    out.energy_grid_ha = grid;
    out.dos_per_ha = std::move(dos);
    out.weep_ha = std::move(weep_sym);
    out.fermi_dos_per_ha = fermi_dos;
    out.fermi_weep_ha = fermi_weep_acc;
    out.gamma_fermi_weep_ha = gamma_fermi_weep_acc;
    out.max_reciprocity_error_ha = max_recip_err;
    out.n_q_evaluated = static_cast<int>(qpoints.size());
    out.n_q_full = n_k;
    out.active_bands_min = act_min;
    out.active_bands_max = act_max;
    out.active_bands_avg = act_avg;
    return out;
}

}  // namespace librpa_int
