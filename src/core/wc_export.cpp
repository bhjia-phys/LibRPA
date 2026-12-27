#include "wc_export.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "../io/fs.h"
#include "../io/global_io.h"
#include "../io/npz_writer.h"
#include "../math/scalapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/error.h"
#include "../utils/profiler.h"
#include "epsilon.h"

namespace librpa_int
{
namespace
{

auto find_frequency_entry(const DenseWcQMap &wc, const double target)
{
    auto found = wc.lower_bound(target);
    const double tol = 1e-12 * std::max(1.0, std::abs(target));
    if (found != wc.end() && std::abs(found->first - target) <= tol) return found;
    if (found != wc.begin())
    {
        --found;
        if (std::abs(found->first - target) <= tol) return found;
    }
    return wc.end();
}

auto find_q_entry(const std::map<Vector3_Order<double>, Matz> &q_map,
                  const PeriodicBoundaryData &pbc,
                  const Vector3_Order<double> &q_target)
{
    auto exact = q_map.find(q_target);
    if (exact != q_map.end()) return exact;
    const Vector3_Order<double> target_frac{pbc.latvec * q_target};
    return std::find_if(q_map.begin(), q_map.end(), [&](const auto &item) {
        return same_fractional_kpoint(Vector3_Order<double>{pbc.latvec * item.first},
                                      target_frac, 1e-6);
    });
}

int find_full_q_index(const PeriodicBoundaryData &pbc, const Vector3_Order<double> &q)
{
    const int direct = pbc.get_k_index_full(q);
    if (direct >= 0) return direct;
    const Vector3_Order<double> qf{pbc.latvec * q};
    for (std::size_t iq = 0; iq < pbc.klist_full.size(); ++iq)
    {
        if (same_fractional_kpoint(Vector3_Order<double>{pbc.latvec * pbc.klist_full[iq]},
                                   qf, 1e-6))
            return static_cast<int>(iq);
    }
    return -1;
}

void check_collective_error(const MpiCommHandler &comm_h, const std::string &local_error)
{
    int local_failed = local_error.empty() ? 0 : 1;
    int any_failed = 0;
    MPI_Allreduce(&local_failed, &any_failed, 1, MPI_INT, MPI_MAX, comm_h.comm);
    if (any_failed)
    {
        const std::string msg =
            local_error.empty() ? std::string("Wc export failed on another MPI rank") : local_error;
        throw LIBRPA_RUNTIME_ERROR(msg);
    }
}

Matz conjugate_tile(const Matz &src)
{
    Matz out(src.nr(), src.nc(), src.major());
    for (std::size_t i = 0; i < src.size(); ++i) out.ptr()[i] = std::conj(src.ptr()[i]);
    return out;
}

}  // namespace

int checked_wc_ifreq_end(const int start, const int end, const int n_freq)
{
    if (n_freq <= 0)
        throw LIBRPA_RUNTIME_ERROR("Wc frequency grid is empty");
    if (start < 0)
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_start must be non-negative");
    if (start >= n_freq)
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_start is outside the Wc frequency grid");
    if (end >= 0 && end <= start)
        throw LIBRPA_RUNTIME_ERROR(
            "ifreq_output_wc_end must be negative or greater than ifreq_output_wc_start");
    const int checked_end = end < 0 ? n_freq : end;
    if (checked_end > n_freq)
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_end is outside the Wc frequency grid");
    return checked_end;
}

PeriodicBoundaryData make_full_grid_pbc(const PeriodicBoundaryData &pbc)
{
    PeriodicBoundaryData full = pbc;
    full.klist_coul = pbc.klist_full;
    full.map_irk_ks.clear();
    for (const auto &q : pbc.klist_full)
        full.map_irk_ks[q] = {q};
    return full;
}

PreparedWcSlice prepare_wc_freq_q_slice(
    const MpiCommHandler &comm_h,
    const DenseWcQMap &source_wc_freq_q,
    const PeriodicBoundaryData &pbc,
    const TFGrids &tfg,
    const int ifreq_start,
    const int ifreq_end,
    const ArrayDesc &input_desc,
    const ArrayDesc &output_desc,
    const AtomicBasis &full_basis,
    const bool restore_full_q,
    const std::map<Vector3_Order<double>, ComplexMatrix> *sinvS,
    const SymmetryQPointView *qpoints,
    const SymmetryContext *symmetry)
{
    comm_h.check_initialized();
    const int checked_end = checked_wc_ifreq_end(ifreq_start, ifreq_end, tfg.get_n_grids());

    const bool full_crystal_restore =
        qpoints != nullptr && qpoints->restore_mode == SymmetryQPointRestoreMode::FULL_CRYSTAL;
    const bool source_is_full_bz = !full_crystal_restore &&
        !source_wc_freq_q.empty() &&
        find_frequency_entry(source_wc_freq_q, tfg.get_freq_nodes()[ifreq_start]) != source_wc_freq_q.end() &&
        find_frequency_entry(source_wc_freq_q, tfg.get_freq_nodes()[ifreq_start])->second.size() ==
            pbc.klist_full.size();

    const std::vector<Vector3_Order<double>> &input_q =
        full_crystal_restore ? qpoints->representatives
                             : (source_is_full_bz ? pbc.klist_full : pbc.klist_coul);

    if (!input_desc.initialized() || !output_desc.initialized())
        throw LIBRPA_RUNTIME_ERROR("Wc preparation requires initialized BLACS descriptors");
    if (!sinvS && (input_desc.m() != output_desc.m() || input_desc.mb() != output_desc.mb()))
        throw LIBRPA_RUNTIME_ERROR("Wc auxiliary basis change requires sinvS");
    if (full_crystal_restore && restore_full_q &&
        (!symmetry || !symmetry->available || !full_basis.has_l_shells() ||
         static_cast<int>(full_basis.nb_total) != output_desc.m()))
        throw LIBRPA_RUNTIME_ERROR(
            "Wc crystal q-symmetry restoration requires the original ABF shell basis");

    ArrayDesc u_desc(input_desc.ictxt());
    if (sinvS != nullptr)
        u_desc.init(input_desc.m(), output_desc.m(), input_desc.mb(), output_desc.nb(), 0, 0);

    PreparedWcSlice result;
    if (restore_full_q || source_is_full_bz)
    {
        result.qpoints = pbc.klist_full;
        result.q_star_weights.assign(pbc.klist_full.size(), 1);
        result.is_full_bz = true;
    }
    else if (full_crystal_restore)
    {
        result.qpoints = qpoints->representatives;
        result.q_star_weights.reserve(result.qpoints.size());
        for (const auto &q_rep : result.qpoints)
            result.q_star_weights.push_back(static_cast<int>(qpoints->members.at(q_rep).size()));
        result.is_full_bz = (result.qpoints.size() == pbc.klist_full.size());
    }
    else
    {
        result.qpoints = pbc.klist_coul;
        result.q_star_weights.reserve(result.qpoints.size());
        for (const auto &q_rep : result.qpoints)
            result.q_star_weights.push_back(static_cast<int>(pbc.map_irk_ks.at(q_rep).size()));
        result.is_full_bz = (result.qpoints.size() == pbc.klist_full.size());
    }

    const auto &freq_nodes = tfg.get_freq_nodes();
    for (int ifreq = ifreq_start; ifreq != checked_end; ++ifreq)
    {
        const double freq = freq_nodes[static_cast<std::size_t>(ifreq)];
        const auto row_it = find_frequency_entry(source_wc_freq_q, freq);
        if (row_it == source_wc_freq_q.end())
            throw LIBRPA_RUNTIME_ERROR("Wc slice missing frequency index " + std::to_string(ifreq));
        const auto &row = row_it->second;

        std::map<Vector3_Order<double>, Matz> unfolded_row;
        for (const auto &q : input_q)
        {
            const auto q_it = find_q_entry(row, pbc, q);
            if (q_it == row.end())
                throw LIBRPA_RUNTIME_ERROR("Wc slice missing required q-point");
            Matz w = q_it->second.copy();
            if (w.is_row_major()) w.swap_to_col_major();
            Matz unfolded;
            if (sinvS != nullptr)
            {
                const auto u_it = sinvS->find(q);
                if (u_it == sinvS->end() || u_it->second.nr != input_desc.m() ||
                    u_it->second.nc != output_desc.m() || !u_it->second.c)
                    throw LIBRPA_RUNTIME_ERROR("Wc unfold missing sinvS or invalid shape");
                auto u = init_local_mat<cplxdb>(u_desc, MAJOR::COL);
                const auto &global_u = u_it->second;
                for (int i = 0; i < u_desc.m_loc(); ++i)
                    for (int j = 0; j < u_desc.n_loc(); ++j)
                        u(i, j) = global_u(u_desc.indx_l2g_r(i), u_desc.indx_l2g_c(j));
                auto wu = init_local_mat<cplxdb>(u_desc, MAJOR::COL);
                unfolded = init_local_mat<cplxdb>(output_desc, MAJOR::COL);
                const cplxdb c_one{1.0, 0.0};
                const cplxdb c_zero{0.0, 0.0};
                ScalapackConnector::pgemm_f(
                    'N', 'N', input_desc.m(), output_desc.m(), input_desc.m(), c_one, w.ptr(), 1, 1,
                    input_desc.desc, u.ptr(), 1, 1, u_desc.desc, c_zero, wu.ptr(), 1, 1, u_desc.desc);
                ScalapackConnector::pgemm_f(
                    'C', 'N', output_desc.m(), output_desc.m(), input_desc.m(), c_one, u.ptr(), 1, 1,
                    u_desc.desc, wu.ptr(), 1, 1, u_desc.desc, c_zero, unfolded.ptr(), 1, 1,
                    output_desc.desc);
            }
            else
            {
                unfolded = std::move(w);
            }
            unfolded_row.emplace(q, std::move(unfolded));
        }

        if (restore_full_q && !source_is_full_bz)
        {
            if (full_crystal_restore)
            {
                auto restored = restore_symmetry_dense_wq_map(
                    unfolded_row, pbc, *qpoints, *symmetry, full_basis, output_desc);
                std::map<Vector3_Order<double>, Matz> canonical_full;
                for (const auto &q_full : pbc.klist_full)
                {
                    const auto it = find_q_entry(restored, pbc, q_full);
                    if (it == restored.end())
                        throw LIBRPA_RUNTIME_ERROR(
                            "Wc q-symmetry restore did not cover full BvK mesh");
                    canonical_full.emplace(q_full, std::move(it->second));
                }
                result.wc_freq_q.emplace(freq, std::move(canonical_full));
            }
            else
            {
                std::map<Vector3_Order<double>, Matz> canonical_full;
                for (const auto &q_rep : pbc.klist_coul)
                {
                    const auto &mat_rep = unfolded_row.at(q_rep);
                    for (const auto &q_fbz : pbc.map_irk_ks.at(q_rep))
                    {
                        if (q_fbz == q_rep)
                            canonical_full.emplace(q_fbz, mat_rep.copy());
                        else
                            canonical_full.emplace(q_fbz, conjugate_tile(mat_rep));
                    }
                }
                if (canonical_full.size() != pbc.klist_full.size())
                    throw LIBRPA_RUNTIME_ERROR(
                        "Wc time-reversal expansion did not cover full BvK mesh");
                result.wc_freq_q.emplace(freq, std::move(canonical_full));
            }
        }
        else
        {
            result.wc_freq_q.emplace(freq, std::move(unfolded_row));
        }
    }
    return result;
}

void export_dense_wc_rspace_mtx(
    const MpiCommHandler &comm_h,
    const DenseWcQMap &full_bz_wc_freq_q,
    const PeriodicBoundaryData &pbc,
    const TFGrids &tfg,
    const int ifreq_start,
    const int ifreq_end,
    const bool output_atom_pair,
    const std::string &output_dir,
    const ArrayDesc &ad_Wc,
    const AtomicBasis &atbasis_Wc)
{
    comm_h.check_initialized();
    const int checked_end = checked_wc_ifreq_end(ifreq_start, ifreq_end, tfg.get_n_grids());
    if (output_atom_pair && !atbasis_Wc.initialized())
        throw LIBRPA_RUNTIME_ERROR("output_wc_rf_atom_pair requires an initialized auxiliary basis");

    DenseWcQMap subset;
    MAJOR major_orig = MAJOR::COL;
    bool have_major = false;
    const auto &freq_nodes = tfg.get_freq_nodes();
    for (int ifreq = ifreq_start; ifreq != checked_end; ++ifreq)
    {
        const double freq = freq_nodes[static_cast<std::size_t>(ifreq)];
        const auto row_it = find_frequency_entry(full_bz_wc_freq_q, freq);
        if (row_it == full_bz_wc_freq_q.end())
            throw LIBRPA_RUNTIME_ERROR(
                "export_dense_wc_rspace_mtx missing frequency index " + std::to_string(ifreq));
        auto &dst_row = subset[freq];
        for (const auto &q_full : pbc.klist_full)
        {
            const auto q_it = find_q_entry(row_it->second, pbc, q_full);
            if (q_it == row_it->second.end())
                throw LIBRPA_RUNTIME_ERROR(
                    "export_dense_wc_rspace_mtx requires full-BZ Wc(q, iw)");
            if (!have_major)
            {
                major_orig = q_it->second.major();
                have_major = true;
            }
            dst_row.emplace(q_full, q_it->second.copy());
        }
    }

    const PeriodicBoundaryData full_pbc = make_full_grid_pbc(pbc);
    auto wc_freq_R = FT_Wc_freq_q(
        comm_h, subset, full_pbc, true, nullptr, nullptr, &atbasis_Wc, &ad_Wc);

    export_dense_Wc_freq_R_complex(
        wc_freq_R, full_pbc, tfg, major_orig, ifreq_start, checked_end,
        output_atom_pair, output_dir, ad_Wc, &atbasis_Wc);
    comm_h.barrier();
}

void export_dense_wc_qspace_npz(
    const MpiCommHandler &comm_h,
    const DenseWcQMap &wc_freq_q,
    const std::vector<Vector3_Order<double>> &qlist,
    const std::vector<int> &q_star_weights,
    const PeriodicBoundaryData &pbc,
    const TFGrids &tfg,
    const int ifreq_start,
    const int ifreq_end,
    const bool is_ibz_representative,
    const std::string &output_dir,
    const ArrayDesc &ad_Wc,
    const AtomicBasis &atbasis_Wc)
{
    comm_h.check_initialized();
    const int checked_end = checked_wc_ifreq_end(ifreq_start, ifreq_end, tfg.get_n_grids());
    if (qlist.empty() || qlist.size() != q_star_weights.size())
        throw LIBRPA_RUNTIME_ERROR("Wc q-space NPZ export requires non-empty qlist and matching weights");

    const int n_aux = ad_Wc.m();
    if (n_aux <= 0 || ad_Wc.n() != n_aux || static_cast<int>(atbasis_Wc.nb_total) != n_aux)
        throw LIBRPA_RUNTIME_ERROR("Wc q-space NPZ export has inconsistent auxiliary basis size");

    ArrayDesc desc_root(ad_Wc.ictxt());
    desc_root.init(n_aux, n_aux, n_aux, n_aux, 0, 0);
    const bool is_blacs_root = (desc_root.m_loc() == n_aux && desc_root.n_loc() == n_aux);
    int local_root_id = is_blacs_root ? comm_h.myid : -1;
    int writer_rank = -1;
    MPI_Allreduce(&local_root_id, &writer_rank, 1, MPI_INT, MPI_MAX, comm_h.comm);
    if (writer_rank < 0)
        throw LIBRPA_RUNTIME_ERROR("Wc q-space NPZ export could not identify BLACS root rank");

    std::vector<std::int32_t> atom_n_aux(atbasis_Wc.n_atoms);
    for (int ia = 0; ia < static_cast<int>(atbasis_Wc.n_atoms); ++ia)
        atom_n_aux[static_cast<std::size_t>(ia)] = static_cast<std::int32_t>(atbasis_Wc[ia]);

    std::vector<double> q_frac_flat(3 * qlist.size(), 0.0);
    std::vector<std::int32_t> q_indices_full(qlist.size(), -1);
    std::vector<std::int32_t> q_weights_i32(qlist.size(), 1);
    for (std::size_t iq = 0; iq < qlist.size(); ++iq)
    {
        const Vector3_Order<double> qf{pbc.latvec * qlist[iq]};
        q_frac_flat[3 * iq + 0] = qf.x;
        q_frac_flat[3 * iq + 1] = qf.y;
        q_frac_flat[3 * iq + 2] = qf.z;
        q_indices_full[iq] = static_cast<std::int32_t>(find_full_q_index(pbc, qlist[iq]));
        q_weights_i32[iq] = static_cast<std::int32_t>(q_star_weights[iq]);
    }

    const std::size_t dense_elems = static_cast<std::size_t>(n_aux) * static_cast<std::size_t>(n_aux);
    std::vector<cplxdb> root_col(is_blacs_root ? dense_elems : 1, cplxdb{0.0, 0.0});
    std::vector<cplxdb> root_row(is_blacs_root ? dense_elems : 0, cplxdb{0.0, 0.0});
    std::vector<cplxdb> dummy_local(1, cplxdb{0.0, 0.0});

    global::profiler.start("write_Wc_freq_q_npz", "Export Wc(q,w) to compact NPZ");
    const auto &freq_nodes = tfg.get_freq_nodes();
    for (int ifreq = ifreq_start; ifreq != checked_end; ++ifreq)
    {
        const double freq = freq_nodes[static_cast<std::size_t>(ifreq)];
        const auto row_it = find_frequency_entry(wc_freq_q, freq);
        if (row_it == wc_freq_q.end())
            throw LIBRPA_RUNTIME_ERROR(
                "Wc q-space NPZ export missing frequency index " + std::to_string(ifreq));

        std::string io_error;
        std::unique_ptr<NpzWriter> writer;
        const std::string filename =
            path_as_directory(output_dir) + "wc_q_ifreq_" + std::to_string(ifreq) + ".npz";
        if (comm_h.myid == writer_rank)
        {
            try
            {
                std::filesystem::create_directories(output_dir);
                writer = std::make_unique<NpzWriter>(filename);
                const double omega_arr[1] = {freq};
                const std::int32_t ifreq_arr[1] = {ifreq};
                const std::int32_t naux_arr[1] = {n_aux};
                const std::int32_t ibz_arr[1] = {is_ibz_representative ? 1 : 0};
                const std::int32_t period_arr[3] = {pbc.period.x, pbc.period.y, pbc.period.z};
                writer->array("omega_ha", "<f8", {1}, omega_arr, sizeof(double));
                writer->array("ifreq", "<i4", {1}, ifreq_arr, sizeof(std::int32_t));
                writer->array("n_aux", "<i4", {1}, naux_arr, sizeof(std::int32_t));
                writer->array("atom_n_aux", "<i4", {atom_n_aux.size()}, atom_n_aux.data(),
                              sizeof(std::int32_t));
                writer->array("period", "<i4", {3}, period_arr, sizeof(std::int32_t));
                writer->array("is_ibz_representative", "<i4", {1}, ibz_arr, sizeof(std::int32_t));
                writer->array("q_frac", "<f8", {qlist.size(), 3}, q_frac_flat.data(), sizeof(double));
                writer->array("q_indices_full", "<i4", {q_indices_full.size()},
                              q_indices_full.data(), sizeof(std::int32_t));
                writer->array("q_star_weights", "<i4", {q_weights_i32.size()},
                              q_weights_i32.data(), sizeof(std::int32_t));
            }
            catch (const std::exception &e)
            {
                io_error = std::string("Wc NPZ header write failed: ") + e.what();
            }
        }
        check_collective_error(comm_h, io_error);

        for (std::size_t iq = 0; iq < qlist.size(); ++iq)
        {
            const auto q_it = find_q_entry(row_it->second, pbc, qlist[iq]);
            if (q_it == row_it->second.end())
                throw LIBRPA_RUNTIME_ERROR("Wc q-space NPZ export missing q block");
            Matz col_tile = q_it->second.copy();
            if (col_tile.is_row_major()) col_tile.swap_to_col_major();
            const cplxdb *src_ptr = col_tile.size() ? col_tile.ptr() : dummy_local.data();
            ScalapackConnector::pgemr2d_f(
                n_aux, n_aux, src_ptr, 1, 1, ad_Wc.desc,
                root_col.data(), 1, 1, desc_root.desc, ad_Wc.ictxt());
            if (comm_h.myid == writer_rank)
            {
                try
                {
                    // Convert Fortran column-major to C row-major for NumPy ('fortran_order': False).
                    for (int row = 0; row < n_aux; ++row)
                        for (int col = 0; col < n_aux; ++col)
                            root_row[static_cast<std::size_t>(row) * n_aux + col] =
                                root_col[static_cast<std::size_t>(col) * n_aux + row];
                    writer->array("wc_q_" + std::to_string(iq), "<c16",
                                  {static_cast<std::size_t>(n_aux), static_cast<std::size_t>(n_aux)},
                                  root_row.data(), sizeof(cplxdb));
                }
                catch (const std::exception &e)
                {
                    io_error = std::string("Wc NPZ matrix write failed: ") + e.what();
                }
            }
            check_collective_error(comm_h, io_error);
        }

        if (comm_h.myid == writer_rank)
        {
            try
            {
                std::ostringstream meta;
                meta << std::setprecision(17)
                     << "{\n"
                     << "  \"format\": \"LIBRPA_WC_Q_NPZ_V1\",\n"
                     << "  \"ifreq\": " << ifreq << ",\n"
                     << "  \"omega_ha\": " << freq << ",\n"
                     << "  \"n_aux\": " << n_aux << ",\n"
                     << "  \"n_atoms\": " << atbasis_Wc.n_atoms << ",\n"
                     << "  \"n_q_stored\": " << qlist.size() << ",\n"
                     << "  \"n_q_full\": " << pbc.klist_full.size() << ",\n"
                     << "  \"is_ibz_representative\": " << (is_ibz_representative ? "true" : "false") << ",\n"
                     << "  \"period\": [" << pbc.period.x << ", " << pbc.period.y << ", " << pbc.period.z << "],\n"
                     << "  \"beta_ha_inv\": " << tfg.get_finite_beta_ha_inv() << "\n"
                     << "}\n";
                writer->text("metadata.json", meta.str());
                writer->finish();
                writer.reset();
            }
            catch (const std::exception &e)
            {
                io_error = std::string("Wc NPZ finalize failed: ") + e.what();
            }
        }
        check_collective_error(comm_h, io_error);
        printf_comm_root(
            comm_h,
            "Exported Wc(q, iw) compact NPZ (ifreq=%d, omega=%.16e Ha, n_q=%zu, ibz_only=%d) to %s\n",
            ifreq, freq, qlist.size(), is_ibz_representative ? 1 : 0, filename.c_str());
    }
    global::profiler.stop("write_Wc_freq_q_npz");
    comm_h.barrier();
}

}  // namespace librpa_int
