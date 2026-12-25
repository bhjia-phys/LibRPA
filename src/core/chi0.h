/*!
 @file chi0.h
 @brief Utlities to compute the independent response function
 */
#pragma once
#include <array>
#include <complex>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include "../math/vector3_order.h"
#include "../math/matrix_m.h"
#include "../mpi/base_blacs.h"
#include "../mpi/kpoint_blacs_parallel_context.h"
#include "atom.h"
#include "atomic_basis.h"
#include "symmetry_context.h"
#include "meanfield.h"
#include "pbc.h"
#include "qpoint_view.h"
#include "ri.h"
#include "timefreq.h"

namespace librpa_int {

bool rspace_symmetry_has_complete_band_space(const MeanField &mf, int n_bands);

//! Throw on all ranks when the error message of any rank is not empty
void check_chi0_collective_error(const MpiCommHandler &comm, const std::string &error);

using Chi0QMap =
    std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>>;
using ResponseObserver = std::function<void(const Chi0QMap&)>;

//! Bounded collective cache for unconjugated G(R, +/-tau) tensors built by Chi0
//! and consumed immediately by G0W0 when band spaces and symmetry settings match.
struct GreenFunctionCache
{
    using Key = std::tuple<double, int, int, int>; // (tau, ispin, ispinor_bra, ispinor_ket)
    template <typename T>
    using TensorMap = std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<T>>>;

    bool enabled = false;
    std::size_t max_bytes = 0;
    std::size_t cached_bytes = 0;
    std::size_t hits = 0;
    std::size_t misses = 0;
    std::map<Key, std::pair<TensorMap<double>, TensorMap<double>>> real_pairs;
    std::map<Key, std::pair<TensorMap<std::complex<double>>, TensorMap<std::complex<double>>>> cplx_pairs;

    void enable(std::size_t max_bytes_in)
    {
        clear();
        enabled = max_bytes_in > 0;
        max_bytes = max_bytes_in;
    }

    void clear()
    {
        real_pairs.clear();
        cplx_pairs.clear();
        cached_bytes = 0;
        enabled = false;
        max_bytes = 0;
    }

    template <typename T>
    static std::size_t map_bytes(const TensorMap<T> &m)
    {
        std::size_t bytes = 0;
        for (const auto &[I, jmap] : m)
            for (const auto &[JR, tensor] : jmap)
                if (tensor.data) bytes += tensor.data->size() * sizeof(T);
        return bytes;
    }

    template <typename T>
    static TensorMap<T> deep_copy_map(const TensorMap<T> &src)
    {
        TensorMap<T> dst;
        for (const auto &[I, jmap] : src)
            for (const auto &[JR, tensor] : jmap)
            {
                if (tensor.data)
                {
                    auto copy = std::make_shared<std::valarray<T>>(*tensor.data);
                    dst[I][JR] = RI::Tensor<T>(tensor.shape, std::move(copy));
                }
                else
                    dst[I][JR] = tensor;
            }
        return dst;
    }

    template <typename T>
    bool store(const MpiCommHandler &comm, double tau, int ispin, int bra, int ket,
               const TensorMap<T> &pos, const TensorMap<T> &neg)
    {
        if (!enabled) return false;
        const Key key{tau, ispin, bra, ket};
        if constexpr (std::is_same_v<T, double>)
        {
            if (real_pairs.count(key)) return true;
        }
        else
        {
            if (cplx_pairs.count(key)) return true;
        }
        const std::size_t entry_bytes = map_bytes(pos) + map_bytes(neg);
        int can_store = (cached_bytes + entry_bytes <= max_bytes) ? 1 : 0;
        if (comm.nprocs > 1)
            MPI_Allreduce(MPI_IN_PLACE, &can_store, 1, MPI_INT, MPI_MIN, comm.comm);
        if (!can_store) return false;
        if constexpr (std::is_same_v<T, double>)
        {
            // Real tensors are never mutated in place by Chi0 or G0W0.
            real_pairs[key] = {pos, neg};
        }
        else
        {
            // Chi0 conjugates gf_ne_libri in place; retain an unconjugated copy for G0W0.
            cplx_pairs[key] = {pos, deep_copy_map(neg)};
        }
        cached_bytes += entry_bytes;
        return true;
    }

    template <typename T>
    bool take(double tau, int ispin, int bra, int ket, TensorMap<T> &pos, TensorMap<T> &neg)
    {
        const Key key{tau, ispin, bra, ket};
        if constexpr (std::is_same_v<T, double>)
        {
            auto it = real_pairs.find(key);
            if (it == real_pairs.end()) { ++misses; return false; }
            const std::size_t b = map_bytes(it->second.first) + map_bytes(it->second.second);
            pos = std::move(it->second.first);
            neg = std::move(it->second.second);
            real_pairs.erase(it);
            cached_bytes = cached_bytes >= b ? cached_bytes - b : 0;
            ++hits;
            return true;
        }
        else
        {
            auto it = cplx_pairs.find(key);
            if (it == cplx_pairs.end()) { ++misses; return false; }
            const std::size_t b = map_bytes(it->second.first) + map_bytes(it->second.second);
            pos = std::move(it->second.first);
            neg = std::move(it->second.second);
            cplx_pairs.erase(it);
            cached_bytes = cached_bytes >= b ? cached_bytes - b : 0;
            ++hits;
            return true;
        }
    }
};

//! Object to handle calculation of independent repsonse function (\f$\chi_0\f$)
class Chi0
{
public:
    //! Original-KS endpoint probabilities in [0,1], [spin][k][loaded band].
    using BandSelection = std::vector<std::vector<std::vector<double>>>;

private:
    BandSelection band_selection_;
    bool is_mf_eigvec_k_distributed_;
    bool auto_gpu_q_batch_ = false;
    std::size_t gf_save = 0;
    std::size_t gf_discard = 0;
    //! space-time Green's function in occupied space, [ispin][isoc1][isoc2][I][J][R][tau]
    /*!
     * @note: tau (index) less than zero correspond to occupied GF,
     *        and larger than zero correspond to unoccpued GF.
     * @note: May need to use ComplexMatrix for GF.
     */
    std::map<int,
        std::map<int, std::map<int, atom_mapping<std::map<Vector3_Order<int>, std::map<double, matrix>>>::pair_t_old>>>
        gf_is_R_tau;

    //! Band selection used by every response Green-function route.
    std::vector<bool> band_mask;

    //! R on which the space-time GF are created, used for atom-pair and rtau routings
    std::vector<Vector3_Order<int>> Rlist_gf;

    //! Indices of G_{IJ}(R) to build, local to process, used for LibRI routing
    std::vector<std::pair<atpair_t, Vector3_Order<int>>> IJRs_gf_local;

    //! chi0 data in frequency domain and reciprocal space, [omega][q]
    Chi0QMap chi0_q;
    std::map<double, ap_n_map<Matd>> real_gamma_chi0_;
    SymmetryQPointView qpoint_view_;
    GreenFunctionCache gf_cache_;

    void build_gf_Rt(Vector3_Order<int> R, double tau);

    // Free the intermeidate Green's functions
    void free_gf_Rt();

    void build_impl(LibrpaParallelRouting routing, LibrpaMethod method, const Cs_LRI &Cs,
                    const std::vector<atpair_t> &pairs, const AtomicBasis &abf_Cs,
                    std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
                    const BlacsCtxtHandler &blacs, bool use_gpu, bool store_real_gamma,
                    bool ordered);

    //! Internal procedure to compute chi0_q by space-time method
    /*
     * @todo add threshold parameter. Maybe in the class level?
     */
    void build_chi0_q_space_time(const LibrpaParallelRouting routing, const Cs_LRI &Cs,
                                 const std::vector<atpair_t> &atpairs_ABF,
                                 const AtomicBasis &abf_Cs,
                                 std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
                                 const BlacsCtxtHandler &blacs_ctxt_h, bool use_gpu,
                                 bool store_real_gamma);

    void build_chi0_q_space_time(LibrpaParallelRouting routing, const Cs_LRI &Cs,
                                 const std::vector<atpair_t> &pairs);
    template <typename Tdata>
    void build_chi0_q_space_time_LibRI_routing(const Cs_LRI &Cs,
                                               const std::vector<atpair_t> &atpairs_ABF,
                                               const AtomicBasis &abf_Cs,
                                               std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
                                               const BlacsCtxtHandler &blacs_ctxt_h, bool request_gdla,
                                               bool use_gpu, bool store_real_gamma, bool ordered = false);

    //! Internal procedure to compute chi0_q in the conventional method, i.e. in frequency domain and reciprocal space
    void build_chi0_q_conventional(LibrpaParallelRouting routing, const Cs_LRI &Cs,
                                   const std::vector<atpair_t> &atpairs_ABF);

    // A serial finite-q band-pair cross-check for the space-time LRI response.
    // It is enabled only through an explicit diagnostic environment variable.
    void run_direct_bandpair_chi0_diagnostic(
        const Cs_LRI &Cs, const AtomicBasis &abf_Cs,
        const std::map<Vector3_Order<double>, ComplexMatrix> &sinvS);

    // A complete fixed-q band-pair tetrahedron reference.  This is deliberately
    // serial and unreduced; it is an oracle for validating the real-space path.
    void run_direct_bandpair_chi0_tetrahedron_reference(
        const Cs_LRI &Cs, const AtomicBasis &abf_Cs,
        const std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
        const std::vector<atpair_t> &atpairs_ABF);
    /*!
     * s_alpha and s_beta are the spin component of unoccupied Green's function, G_{alpha, beta}(tau)
     * correspondingly, occupied GF G_{beta, alpha}(-tau) will be used. itau must be positive.
     */
    matrix compute_chi0_s_munu_tau_R(const atpair_R_mat_t &Cs_IJR,
                                     int spin_channel, int isoc1, int isoc2,
                                     atom_t mu, atom_t nu, double tau, Vector3_Order<int> R);
    // copy some reshape method inside chi0, test performance
    /* matrix reshape_Cs(const size_t n1, const size_t n2, const size_t n3, const std::shared_ptr<matrix> &Cs); */
    /* matrix reshape_dim_Cs(const size_t n1, const size_t n2, const size_t n3, const std::shared_ptr<matrix> &Cs);//(n1*n2,n3) -> (n1,n2*n3) */
    /* matrix reshape_mat(const size_t n1, const size_t n2, const size_t n3, const matrix &mat); */
    /* matrix reshape_mat_21(const size_t n1, const size_t n2, const size_t n3, const matrix &mat); //(n1,n2*n3) -> (n1*n2,n3) */

public:
    const MeanField &mf;
    //! Array descriptor of wave functions saved in the MeanField object
    const ArrayDesc &desc_wfc;
    const AtomicBasis &atbasis_wfc;
    const AtomicBasis &atbasis_abf;
    const PeriodicBoundaryData &pbc;
    const SymmetryContext &symmetry_context;
    const bool use_symmetry_context;
    const TFGrids &tfg;
    const MpiCommHandler &comm_h;
    const KPointBlacsParallelContext &kblacs_ctxt;
    //! SCF distribution state initialized from use_kpara_scf_eigvec.
    bool is_mf_eigvec_k_distributed() const noexcept { return is_mf_eigvec_k_distributed_; }

    // The Wc expansion helper is constructed separately from the response builder.
    void configure_q_batch(LibrpaParallelRouting routing, bool use_gpu);
    bool gpu_q_batch() const;
    bool wc_q_batch() const;

    //! Reduce response q sampling only; retain original full-k GF and full real-space contractions.
    //! cRPA uses this route so the original endpoint mask is never lost in k-star restoration.
    bool qstar_only_symmetry = false;

    double libri_threshold_C;
    double libri_threshold_G;
    int n_bands_exclude = 0;
    double gf_threshold;
    //! Saved and discarded local atom-pair blocks in the most recent space-time build.
    std::pair<std::size_t, std::size_t> gf_block_counts() const noexcept
    {
        return {gf_save, gf_discard};
    }

    int libri_collect_s0_chunk;
    long long libri_collect_max_bytes;

    int nbands_G;

    Chi0(const MeanField &mf_in, const AtomicBasis &atbasis_wfc_in,
         const AtomicBasis &atbasis_abf_in, const PeriodicBoundaryData &pbc_in,
         const SymmetryContext &symmetry_context_in,
         const TFGrids &tfg_in, const KPointBlacsParallelContext &kblacs_ctxt_in,
         const ArrayDesc &desc_wfc_in, bool is_mf_eigvec_k_distributed,
         bool use_symmetry_context_in = true);
    ~Chi0() {};
    //! Build the independent response function in q-omega domain for ABFs on the atom pairs atpair_ABF and q-vectors in qlist
    //! The unset and auto methods select the space-time method for grids with time nodes,
    //! and the conventional method otherwise.
    void build(LibrpaParallelRouting routing,
               LibrpaMethod method,
               const Cs_LRI &Cs,
               const std::vector<atpair_t> &atpair_ABF,
               const AtomicBasis &abf_Cs,
               std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
               const BlacsCtxtHandler &blacs_ctxt_h, bool use_gpu = false,
               bool store_real_gamma = false);
    // Full-grid spinor response with independent IJ and JI. Return the data
    // separately so that a Hermitian W solver cannot consume it by mistake.
    Chi0QMap build_ordered_soc(LibrpaParallelRouting routing, const Cs_LRI &Cs,
                               const AtomicBasis &abf_Cs,
                               std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
                               const BlacsCtxtHandler &blacs, bool use_gpu = false);

    //! The optional real Gamma storage is for a consuming Wc calculation.
    //! Other builds keep the complex map contract used by RPA and cRPA.
    const Chi0QMap &get_chi0_q() const { return chi0_q; }
    const std::map<double, ap_n_map<Matd>> &get_real_gamma_chi0() const { return real_gamma_chi0_; }
    void promote_real_gamma_chi0(double freq);
    //! Collective setter. An empty outer table disables selection; an all-zero
    //! table builds zero response. Endpoint weights in [0,1] multiply both f and (1-f).
    void set_band_selection(const BandSelection &selection);
    const BandSelection &get_band_selection() const noexcept { return band_selection_; }
    //! Restore a previously validated selector without collectives or allocation.
    //! New masks must enter through the collective set_band_selection method.
    void swap_band_selection(BandSelection &selection) noexcept { band_selection_.swap(selection); }
    void clear_band_selection() { set_band_selection({}); }
    //! Transfer local map ownership without copying distributed blocks.
    Chi0QMap take_chi0_q() noexcept;
    void swap_chi0_q(Chi0QMap &other) noexcept;
    //! Collectively validate and replace resident Pd by full-Pd, preserving
    //! sparse zero blocks and the common atom-pair distribution of two builds.
    void replace_chi0_q_by_difference(const Chi0QMap &full);
    const SymmetryQPointView &qpoint_view() const { return qpoint_view_; }
    const std::vector<Vector3_Order<double>> &active_qpoints() const { return qpoint_view_.representatives; }
    double q_weight(const Vector3_Order<double> &q) const { return qpoint_view_.weights.at(q); }
    void free_chi0_q(const double freq, const Vector3_Order<double> q);
    void enable_gf_cache_for_g0w0(std::size_t max_bytes) { gf_cache_.enable(max_bytes); }
    GreenFunctionCache &gf_cache() noexcept { return gf_cache_; }
    const GreenFunctionCache &gf_cache() const noexcept { return gf_cache_; }
    void clear_cached_gf() noexcept { gf_cache_.clear(); }

    void unfold_abfs_Wc(
        std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
        std::map<double, atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old> &Wc,
        const std::vector<Vector3_Order<double>> &qlist, const AtomicBasis &abf_unfold,
        const BlacsCtxtHandler &blacs_ctxt_h);
    void unfold_abfs_Wc_q(
        std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
        atom_mapping<std::map<Vector3_Order<double>, matrix_m<complex<double>>>>::pair_t_old &Wc_q,
        const std::vector<Vector3_Order<double>> &qlist, const AtomicBasis &abf_unfold,
        const BlacsCtxtHandler &blacs_ctxt_h);
};

}
