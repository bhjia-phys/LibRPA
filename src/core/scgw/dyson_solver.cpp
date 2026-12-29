#include "dyson_solver.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <exception>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "../../interface/blas_lapack/blas_lapack.h"
#include "../../math/lapack_connector.h"
#include "../../utils/constants.h"
#include "../../utils/error.h"
#include "../analycont.h"
#include "../gw_qp.h"
#include "../qpe_solver.h"

#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
extern "C"
{
    int openblas_get_num_threads(void) __attribute__((weak));
    void openblas_set_num_threads(int num_threads) __attribute__((weak));
}
#endif

namespace librpa_int::scgw
{
namespace
{

class ScopedSingleThreadOpenBlas
{
public:
    ScopedSingleThreadOpenBlas() noexcept
    {
#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
        if (openblas_get_num_threads && openblas_set_num_threads)
        {
            prev_ = openblas_get_num_threads();
            if (prev_ > 1)
            {
                openblas_set_num_threads(1);
                changed_ = true;
            }
        }
#endif
    }

    ~ScopedSingleThreadOpenBlas() noexcept
    {
#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
        if (changed_ && openblas_set_num_threads) openblas_set_num_threads(prev_);
#endif
    }

    ScopedSingleThreadOpenBlas(const ScopedSingleThreadOpenBlas&) = delete;
    ScopedSingleThreadOpenBlas& operator=(const ScopedSingleThreadOpenBlas&) = delete;

private:
    int prev_ = 1;
    bool changed_ = false;
};

bool is_finite_complex(const cplxdb z) noexcept
{
    return std::isfinite(z.real()) && std::isfinite(z.imag());
}

ComplexMatrix matz_to_complexmatrix(const Matz& src)
{
    ComplexMatrix dst(src.nr(), src.nc());
    for (int r = 0; r < src.nr(); ++r)
        for (int c = 0; c < src.nc(); ++c)
            dst(r, c) = src(r, c);
    return dst;
}

ComplexMatrix matz_to_complexmatrix_padded(const Matz& src, const int full_dim)
{
    ComplexMatrix dst(full_dim, full_dim);
    dst.zero_out();
    const int nr = std::min(full_dim, src.nr());
    const int nc = std::min(full_dim, src.nc());
    for (int r = 0; r < nr; ++r)
        for (int c = 0; c < nc; ++c)
            dst(r, c) = src(r, c);
    return dst;
}

ComplexMatrix unpack_compact_gf_block(const ComplexMatrix& block,
                                      const std::vector<cplxdb>* tail,
                                      const int n_states)
{
    if (block.nr == n_states && block.nc == n_states) return block;
    ComplexMatrix full(n_states, n_states);
    full.zero_out();
    const int act = block.nr;
    for (int r = 0; r < act; ++r)
        for (int c = 0; c < act; ++c)
            full(r, c) = block(r, c);
    if (tail != nullptr)
    {
        const int tail_n = std::min(n_states - act, static_cast<int>(tail->size()));
        for (int i = 0; i < tail_n; ++i)
            full(act + i, act + i) = (*tail)[static_cast<std::size_t>(i)];
    }
    return full;
}

Matz complexmatrix_to_matz(const ComplexMatrix& src)
{
    Matz dst(src.nr, src.nc, MAJOR::ROW);
    for (int r = 0; r < src.nr; ++r)
        for (int c = 0; c < src.nc; ++c)
            dst(r, c) = src(r, c);
    return dst;
}

void invert_complex_matrix_inplace(const ComplexMatrix& a,
                                   ComplexMatrix& inv,
                                   std::vector<cplxdb>& a_col,
                                   std::vector<cplxdb>& b_col,
                                   std::vector<int>& ipiv)
{
    const int n = a.nr;
    if (n <= 0 || a.nc != n)
        throw LIBRPA_RUNTIME_ERROR("Dyson matrix inversion requires a non-empty square matrix");

    const std::size_t nn = static_cast<std::size_t>(n) * n;
    a_col.resize(nn);
    b_col.assign(nn, cplxdb(0.0, 0.0));
    ipiv.assign(static_cast<std::size_t>(n), 0);
    for (int c = 0; c < n; ++c)
    {
        b_col[static_cast<std::size_t>(c) + static_cast<std::size_t>(n) * c] = cplxdb(1.0, 0.0);
        for (int r = 0; r < n; ++r)
        {
            const cplxdb val = a(r, c);
            if (!is_finite_complex(val))
                throw LIBRPA_RUNTIME_ERROR("Dyson matrix contains non-finite entries");
            a_col[static_cast<std::size_t>(r) + static_cast<std::size_t>(n) * c] = val;
        }
    }

    int info = 0;
    LapackConnector::gesv_f(n, n, a_col.data(), n, ipiv.data(), b_col.data(), n, info);
    if (info != 0)
        throw LIBRPA_RUNTIME_ERROR("Dyson matrix inversion failed in zgesv with info=" +
                                   std::to_string(info));

    if (inv.nr != n || inv.nc != n) inv.create(n, n);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
        {
            const cplxdb val = b_col[static_cast<std::size_t>(r) + static_cast<std::size_t>(n) * c];
            if (!is_finite_complex(val))
                throw LIBRPA_RUNTIME_ERROR("Dyson inverted matrix contains non-finite entries");
            inv(r, c) = val;
        }
}

ComplexMatrix invert_complex_matrix(const ComplexMatrix& a)
{
    ComplexMatrix inv;
    std::vector<cplxdb> a_col;
    std::vector<cplxdb> b_col;
    std::vector<int> ipiv;
    invert_complex_matrix_inplace(a, inv, a_col, b_col, ipiv);
    return inv;
}

void diagonalize_hermitian(const ComplexMatrix& h,
                           std::vector<double>& evals,
                           ComplexMatrix& evecs)
{
    const int n = h.nr;
    if (n <= 0 || h.nc != n)
        throw LIBRPA_RUNTIME_ERROR("Hermitian eigensolver requires a non-empty square matrix");

    std::vector<cplxdb> a_col(static_cast<std::size_t>(n) * n);
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r)
            a_col[static_cast<std::size_t>(r) + static_cast<std::size_t>(n) * c] =
                0.5 * (h(r, c) + std::conj(h(c, r)));

    evals.assign(static_cast<std::size_t>(n), 0.0);
    std::vector<double> rwork(static_cast<std::size_t>(std::max(1, 3 * n - 2)));
    cplxdb wkopt{0.0, 0.0};
    const char jobz = 'V';
    const char uplo = 'U';
    int lwork = -1;
    int info = 0;
    zheev_(&jobz, &uplo, &n, a_col.data(), &n, evals.data(), &wkopt, &lwork, rwork.data(), &info);
    if (info != 0)
        throw LIBRPA_RUNTIME_ERROR("zheev workspace query failed with info=" + std::to_string(info));

    lwork = std::max(1, static_cast<int>(wkopt.real()) + 1);
    std::vector<cplxdb> work(static_cast<std::size_t>(lwork));
    zheev_(&jobz, &uplo, &n, a_col.data(), &n, evals.data(), work.data(), &lwork, rwork.data(), &info);
    if (info != 0)
        throw LIBRPA_RUNTIME_ERROR("zheev diagonalization failed with info=" + std::to_string(info));

    evecs.create(n, n);
    for (int r = 0; r < n; ++r)
        for (int alpha = 0; alpha < n; ++alpha)
            evecs(r, alpha) =
                a_col[static_cast<std::size_t>(r) + static_cast<std::size_t>(n) * alpha];
}

// Reconstruct U * diag(vals) * U^H in row-major ComplexMatrix
ComplexMatrix reconstruct_from_eigenbasis(const ComplexMatrix& u,
                                          const std::vector<cplxdb>& vals)
{
    const int n = u.nr;
    ComplexMatrix scaled_uh(n, n);
    for (int alpha = 0; alpha < n; ++alpha)
    {
        const cplxdb v = vals[static_cast<std::size_t>(alpha)];
        for (int c = 0; c < n; ++c)
            scaled_uh(alpha, c) = v * std::conj(u(c, alpha));
    }
    ComplexMatrix out(n, n);
    LapackConnector::gemm('N', 'N', n, n, n, cplxdb(1.0, 0.0), u.c, n, scaled_uh.c, n,
                          cplxdb(0.0, 0.0), out.c, n);
    return out;
}

// Compute regularized SVD pseudoinverse A^+ (K x M) of an M x K real matrix A
matrix svd_regularized_pinv(const matrix& a_mat, double reg_ratio)
{
    const int m = a_mat.nr;
    const int k = a_mat.nc;
    const int r = std::min(m, k);
    if (m <= 0 || k <= 0)
        throw LIBRPA_RUNTIME_ERROR("SVD pseudoinverse received empty matrix");

    std::vector<double> a_col(static_cast<std::size_t>(m) * k);
    double max_abs_a = 0.0;
    for (int col = 0; col < k; ++col)
        for (int row = 0; row < m; ++row)
        {
            const double val = a_mat(row, col);
            max_abs_a = std::max(max_abs_a, std::abs(val));
            a_col[static_cast<std::size_t>(row) + static_cast<std::size_t>(m) * col] = val;
        }

    std::vector<double> s(static_cast<std::size_t>(r), 0.0);
    std::vector<double> u_col(static_cast<std::size_t>(m) * r, 0.0);
    std::vector<double> vt_col(static_cast<std::size_t>(r) * k, 0.0);
    const char jobu = 'S';
    const char jobvt = 'S';
    int lwork = -1;
    int info = 0;
    double wkopt = 0.0;
    dgesvd_(&jobu, &jobvt, &m, &k, a_col.data(), &m, s.data(), u_col.data(), &m,
            vt_col.data(), &r, &wkopt, &lwork, &info);
    if (info != 0)
        throw LIBRPA_RUNTIME_ERROR("dgesvd workspace query failed with info=" + std::to_string(info));

    lwork = std::max(1, static_cast<int>(wkopt) + 1);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dgesvd_(&jobu, &jobvt, &m, &k, a_col.data(), &m, s.data(), u_col.data(), &m,
            vt_col.data(), &r, work.data(), &lwork, &info);
    if (info != 0)
        throw LIBRPA_RUNTIME_ERROR("dgesvd failed with info=" + std::to_string(info));

    // Verify SVD decomposition accuracy
    for (int row = 0; row < m; ++row)
        for (int col = 0; col < k; ++col)
        {
            double recon = 0.0;
            for (int p = 0; p < r; ++p)
                recon += u_col[static_cast<std::size_t>(row) + static_cast<std::size_t>(m) * p] *
                         s[static_cast<std::size_t>(p)] *
                         vt_col[static_cast<std::size_t>(p) + static_cast<std::size_t>(r) * col];
            if (std::abs(recon - a_mat(row, col)) > 1.0e-10 * std::max(1.0, max_abs_a))
                throw LIBRPA_RUNTIME_ERROR("PoleFitTransform internal SVD reconstruction check failed");
        }

    matrix pinv(k, m);
    pinv.zero_out();
    const double s0 = s.empty() ? 0.0 : s[0];
    if (s0 <= 0.0) return pinv;
    const double reg2 = (reg_ratio * s0) * (reg_ratio * s0);

    for (int col_p = 0; col_p < k; ++col_p)
        for (int row_w = 0; row_w < m; ++row_w)
        {
            double sum = 0.0;
            for (int p = 0; p < r; ++p)
            {
                const double sp = s[static_cast<std::size_t>(p)];
                if (sp <= 1.0e-14 * s0) continue;
                const double filt = sp / (sp * sp + reg2);
                sum += vt_col[static_cast<std::size_t>(p) + static_cast<std::size_t>(r) * col_p] *
                       filt *
                       u_col[static_cast<std::size_t>(row_w) + static_cast<std::size_t>(m) * p];
            }
            pinv(col_p, row_w) = sum;
        }
    return pinv;
}

struct ReferenceSpectrum
{
    ComplexMatrix u;
    std::vector<double> xi;
    ComplexMatrix p_ref;
    std::vector<ComplexMatrix> g_ref_iw;
    std::vector<ComplexMatrix> g_ref_pos_tau;
    std::vector<ComplexMatrix> g_ref_neg_tau;
};

ReferenceSpectrum build_clamped_reference_from_eigen(
    const ComplexMatrix& u,
    const std::vector<double>& evals,
    double ref_mu_ha,
    double xi_safe_ha,
    double omega_tail_ha,
    const std::vector<double>& freq_nodes,
    const std::vector<double>& time_nodes,
    bool compute_tau)
{
    ReferenceSpectrum ref;
    ref.u = u;
    const int nb = u.nr;
    const double omega2 = omega_tail_ha * omega_tail_ha;
    ref.xi.resize(static_cast<std::size_t>(nb));
    std::vector<cplxdb> occ_vals(static_cast<std::size_t>(nb));
    for (int alpha = 0; alpha < nb; ++alpha)
    {
        const double raw_xi = evals[static_cast<std::size_t>(alpha)] - ref_mu_ha;
        ref.xi[static_cast<std::size_t>(alpha)] = raw_xi;
        if (std::abs(raw_xi) >= xi_safe_ha)
            occ_vals[static_cast<std::size_t>(alpha)] =
                (raw_xi < 0.0) ? cplxdb(1.0, 0.0) : cplxdb(0.0, 0.0);
        else
            occ_vals[static_cast<std::size_t>(alpha)] =
                cplxdb(0.5 - raw_xi / (2.0 * omega_tail_ha), 0.0);
    }
    ref.p_ref = reconstruct_from_eigenbasis(ref.u, occ_vals);

    ref.g_ref_iw.resize(freq_nodes.size());
    std::vector<cplxdb> diag_vals(static_cast<std::size_t>(nb));
    for (std::size_t iw = 0; iw < freq_nodes.size(); ++iw)
    {
        const double w = freq_nodes[iw];
        const double denom_smooth = w * w + omega2;
        for (int alpha = 0; alpha < nb; ++alpha)
        {
            const double x = ref.xi[static_cast<std::size_t>(alpha)];
            if (std::abs(x) >= xi_safe_ha)
                diag_vals[static_cast<std::size_t>(alpha)] =
                    cplxdb(1.0, 0.0) / cplxdb(-x, w);
            else
                diag_vals[static_cast<std::size_t>(alpha)] =
                    cplxdb(-x / denom_smooth, -w / denom_smooth);
        }
        ref.g_ref_iw[iw] = reconstruct_from_eigenbasis(ref.u, diag_vals);
    }

    if (compute_tau)
    {
        ref.g_ref_pos_tau.resize(time_nodes.size());
        ref.g_ref_neg_tau.resize(time_nodes.size());
        std::vector<cplxdb> pos_vals(static_cast<std::size_t>(nb));
        std::vector<cplxdb> neg_vals(static_cast<std::size_t>(nb));
        for (std::size_t it = 0; it < time_nodes.size(); ++it)
        {
            const double tau = time_nodes[it];
            const double exp_om = std::exp(-std::min(700.0, tau * omega_tail_ha));
            for (int alpha = 0; alpha < nb; ++alpha)
            {
                const double x = ref.xi[static_cast<std::size_t>(alpha)];
                if (std::abs(x) >= xi_safe_ha)
                {
                    if (x > 0.0)
                    {
                        pos_vals[static_cast<std::size_t>(alpha)] =
                            cplxdb(-std::exp(-std::min(700.0, tau * x)), 0.0);
                        neg_vals[static_cast<std::size_t>(alpha)] = cplxdb(0.0, 0.0);
                    }
                    else
                    {
                        pos_vals[static_cast<std::size_t>(alpha)] = cplxdb(0.0, 0.0);
                        neg_vals[static_cast<std::size_t>(alpha)] =
                            cplxdb(std::exp(-std::min(700.0, tau * (-x))), 0.0);
                    }
                }
                else
                {
                    const double r = x / omega_tail_ha;
                    pos_vals[static_cast<std::size_t>(alpha)] =
                        cplxdb(-0.5 * (1.0 + r) * exp_om, 0.0);
                    neg_vals[static_cast<std::size_t>(alpha)] =
                        cplxdb(+0.5 * (1.0 - r) * exp_om, 0.0);
                }
            }
            ref.g_ref_pos_tau[it] = reconstruct_from_eigenbasis(ref.u, pos_vals);
            ref.g_ref_neg_tau[it] = reconstruct_from_eigenbasis(ref.u, neg_vals);
        }
    }
    return ref;
}

}  // namespace

PoleFitTransform::PoleFitTransform(const TFGrids& tfg, const int n_poles, const double svd_reg)
{
    if (!tfg.has_time_grids())
        throw LIBRPA_INVALID_ARGUMENT("PoleFitTransform requires TFGrids with time nodes");
    const auto freqs = tfg.get_freq_nodes();
    const auto fweights = tfg.get_freq_weights();
    const auto times = tfg.get_time_nodes();
    *this = PoleFitTransform(freqs, fweights, times, n_poles, svd_reg);

    // When TFGrids provides authentic Remez minimax inverse cosine and sine transforms
    // (cos: f2t * t2f = I, sin: f2t * t2f = I) and O(1/w^4)-exact minimax quadrature weights,
    // use those exact dual operators directly. Note GreenX's t2f carries the factor 2 from
    // int_{-inf}^{inf} = 2 int_0^{inf}, mapping exp(-xi*tau) -> 2*xi/(xi^2+w^2) and 2*w/(xi^2+w^2),
    // so f2t maps G^(+)(w) = -xi/(xi^2+w^2) -> 0.5*(G(+tau)+G(-tau)) and
    // G^(-)(w) = -w/(xi^2+w^2) -> 0.5*(G(+tau)-G(-tau)) directly with unit factor 1.0!
    const auto& cos_f2t = tfg.get_costrans_f2t();
    const auto& sin_f2t = tfg.get_sintrans_f2t();
    const int nw = static_cast<int>(freq_nodes_.size());
    const int nt = static_cast<int>(time_nodes_.size());
    if (n_poles <= 0 && cos_f2t.nr == nt && cos_f2t.nc == nw && sin_f2t.nr == nt &&
        sin_f2t.nc == nw && cos_f2t.size == nt * nw && sin_f2t.size == nt * nw)
    {
        double cos_norm = 0.0;
        double sin_norm = 0.0;
        for (int i = 0; i < cos_f2t.size; ++i)
        {
            cos_norm = std::max(cos_norm, std::abs(cos_f2t.c[i]));
            sin_norm = std::max(sin_norm, std::abs(sin_f2t.c[i]));
        }
        if (cos_norm > 0.0 && sin_norm > 0.0)
        {
            for (int j = 0; j < nt; ++j)
                for (int l = 0; l < nw; ++l)
                {
                    even_f2t_(j, l) = cos_f2t(j, l);
                    odd_f2t_(j, l) = sin_f2t(j, l);
                }
            even_f2p_ = quad_f2p_;
        }
    }
}

PoleFitTransform::PoleFitTransform(const std::vector<double>& freq_nodes,
                                   const std::vector<double>& freq_weights,
                                   const std::vector<double>& time_nodes,
                                   const int n_poles,
                                   const double svd_reg)
    : freq_nodes_(freq_nodes), freq_weights_(freq_weights), time_nodes_(time_nodes)
{
    if (freq_nodes_.empty() || time_nodes_.empty())
        throw LIBRPA_INVALID_ARGUMENT("PoleFitTransform requires non-empty frequency and time grids");
    if (freq_weights_.size() != freq_nodes_.size())
        throw LIBRPA_INVALID_ARGUMENT("PoleFitTransform frequency weights size mismatch");

    double w_min = std::numeric_limits<double>::max();
    double w_max = 0.0;
    for (double w : freq_nodes_)
    {
        if (!std::isfinite(w) || w <= 0.0)
            throw LIBRPA_INVALID_ARGUMENT("PoleFitTransform requires positive imaginary frequency nodes");
        w_min = std::min(w_min, w);
        w_max = std::max(w_max, w);
    }
    for (double t : time_nodes_)
    {
        if (!std::isfinite(t) || t <= 0.0)
            throw LIBRPA_INVALID_ARGUMENT("PoleFitTransform requires positive imaginary time nodes");
    }

    const int nw = static_cast<int>(freq_nodes_.size());
    const int nt = static_cast<int>(time_nodes_.size());
    const int np = n_poles > 0 ? n_poles : std::max(4 * nw, 64);
    const double p_min = 0.35 * w_min;
    const double p_max = std::max(2.5 * w_max, p_min * 10.0);

    poles_.resize(static_cast<std::size_t>(np));
    if (np == 1)
    {
        poles_[0] = std::sqrt(p_min * p_max);
    }
    else
    {
        const double log_ratio = std::log(p_max / p_min);
        for (int m = 0; m < np; ++m)
            poles_[static_cast<std::size_t>(m)] =
                p_min * std::exp(log_ratio * static_cast<double>(m) / static_cast<double>(np - 1));
    }

    // Scale-invariant row-weighted design matrices:
    //   A_even(l, m) = w_l * p_m / (p_m^2 + w_l^2)
    //   A_odd_raw(l, m) = w_l * (-w_l) / (p_m^2 + w_l^2)
    // with zero-jump orthogonal projection Q = I - (1/np) 1 1^T on A_odd = A_odd_raw * Q.
    matrix a_even(nw, np);
    matrix a_odd_raw(nw, np);
    for (int l = 0; l < nw; ++l)
    {
        const double w = freq_nodes_[static_cast<std::size_t>(l)];
        const double w2 = w * w;
        for (int m = 0; m < np; ++m)
        {
            const double p = poles_[static_cast<std::size_t>(m)];
            const double denom = p * p + w2;
            a_even(l, m) = (w * p) / denom;
            a_odd_raw(l, m) = (-w2) / denom;
        }
    }

    matrix a_odd(nw, np);
    for (int l = 0; l < nw; ++l)
    {
        double row_mean = 0.0;
        for (int m = 0; m < np; ++m) row_mean += a_odd_raw(l, m);
        row_mean /= static_cast<double>(np);
        for (int m = 0; m < np; ++m) a_odd(l, m) = a_odd_raw(l, m) - row_mean;
    }

    const matrix pinv_even = svd_regularized_pinv(a_even, svd_reg);  // (np, nw)
    const matrix pinv_odd_raw = svd_regularized_pinv(a_odd, svd_reg);  // (np, nw)

    // Apply Q = I - (1/np) 1 1^T to columns of pinv_odd_raw so sum_m c^{(-)}_m == 0 identically
    matrix pinv_odd(np, nw);
    for (int l = 0; l < nw; ++l)
    {
        double col_mean = 0.0;
        for (int m = 0; m < np; ++m) col_mean += pinv_odd_raw(m, l);
        col_mean /= static_cast<double>(np);
        for (int m = 0; m < np; ++m) pinv_odd(m, l) = pinv_odd_raw(m, l) - col_mean;
    }

    // Build final f2t and f2p linear operators (incorporating row weight w_l)
    even_f2t_.create(nt, nw);
    odd_f2t_.create(nt, nw);
    even_f2p_.assign(static_cast<std::size_t>(nw), 0.0);
    quad_f2p_.assign(static_cast<std::size_t>(nw), 0.0);

    for (int l = 0; l < nw; ++l)
    {
        const double w = freq_nodes_[static_cast<std::size_t>(l)];
        quad_f2p_[static_cast<std::size_t>(l)] =
            freq_weights_[static_cast<std::size_t>(l)] / PI;

        double p_weight = 0.0;
        for (int m = 0; m < np; ++m)
            p_weight += 0.5 * pinv_even(m, l) * w;
        even_f2p_[static_cast<std::size_t>(l)] = p_weight;

        for (int j = 0; j < nt; ++j)
        {
            const double tau = time_nodes_[static_cast<std::size_t>(j)];
            double e_sum = 0.0;
            double o_sum = 0.0;
            for (int m = 0; m < np; ++m)
            {
                const double exp_pt =
                    0.5 * std::exp(-std::min(700.0, poles_[static_cast<std::size_t>(m)] * tau));
                e_sum += exp_pt * pinv_even(m, l) * w;
                o_sum += (-exp_pt) * pinv_odd(m, l) * w;
            }
            even_f2t_(j, l) = e_sum;
            odd_f2t_(j, l) = o_sum;
        }
    }
}

void PoleFitTransform::transform_difference_to_time(
    const std::vector<ComplexMatrix>& delta_g_iw,
    std::vector<ComplexMatrix>& delta_g_pos_tau,
    std::vector<ComplexMatrix>& delta_g_neg_tau,
    ComplexMatrix& delta_dmat,
    double* out_quad_diff,
    const bool compute_tau) const
{
    const std::size_t nw = freq_nodes_.size();
    const std::size_t nt = time_nodes_.size();
    if (delta_g_iw.size() != nw || nw == 0)
        throw LIBRPA_INVALID_ARGUMENT("transform_difference_to_time frequency count mismatch");

    const int nb = delta_g_iw[0].nr;
    if (nb <= 0 || delta_g_iw[0].nc != nb)
        throw LIBRPA_INVALID_ARGUMENT("transform_difference_to_time matrix must be square");

    // Decompose into complex-Hermitian even and odd frequency components:
    //   Delta G(+)(w_l) = 0.5 * [Delta G(iw_l) + Delta G(iw_l)^H]
    //   Delta G(-)(w_l) = (1/(2i)) * [Delta G(iw_l) - Delta G(iw_l)^H]
    std::vector<ComplexMatrix> g_even(nw, ComplexMatrix(nb, nb));
    std::vector<ComplexMatrix> g_odd;
    if (compute_tau) g_odd.assign(nw, ComplexMatrix(nb, nb));
    const cplxdb inv_2i(0.0, -0.5);
    for (std::size_t l = 0; l < nw; ++l)
    {
        const auto& g = delta_g_iw[l];
        if (g.nr != nb || g.nc != nb)
            throw LIBRPA_INVALID_ARGUMENT("Inconsistent matrix size in transform_difference_to_time");
        for (int r = 0; r < nb; ++r)
            for (int c = 0; c < nb; ++c)
            {
                const cplxdb grc = g(r, c);
                const cplxdb gcr_conj = std::conj(g(c, r));
                g_even[l](r, c) = 0.5 * (grc + gcr_conj);
                if (compute_tau) g_odd[l](r, c) = inv_2i * (grc - gcr_conj);
            }
    }

    delta_dmat.create(nb, nb);
    delta_dmat.zero_out();
    ComplexMatrix delta_dmat_quad(nb, nb);
    delta_dmat_quad.zero_out();

    for (std::size_t l = 0; l < nw; ++l)
    {
        const double wp = even_f2p_[l];
        const double wq = quad_f2p_[l];
        for (int idx = 0; idx < delta_dmat.size; ++idx)
        {
            delta_dmat.c[idx] += wp * g_even[l].c[idx];
            delta_dmat_quad.c[idx] += wq * g_even[l].c[idx];
        }
    }

    if (out_quad_diff != nullptr)
    {
        double max_diff = 0.0;
        for (int idx = 0; idx < delta_dmat.size; ++idx)
            max_diff = std::max(max_diff, std::abs(delta_dmat.c[idx] - delta_dmat_quad.c[idx]));
        *out_quad_diff = max_diff;
    }

    if (!compute_tau)
    {
        delta_g_pos_tau.clear();
        delta_g_neg_tau.clear();
        return;
    }

    delta_g_pos_tau.assign(nt, ComplexMatrix(nb, nb));
    delta_g_neg_tau.assign(nt, ComplexMatrix(nb, nb));
    for (std::size_t j = 0; j < nt; ++j)
    {
        delta_g_pos_tau[j].zero_out();
        delta_g_neg_tau[j].zero_out();
        for (std::size_t l = 0; l < nw; ++l)
        {
            const double ce = even_f2t_(static_cast<int>(j), static_cast<int>(l));
            const double co = odd_f2t_(static_cast<int>(j), static_cast<int>(l));
            for (int idx = 0; idx < nb * nb; ++idx)
            {
                const cplxdb ev = ce * g_even[l].c[idx];
                const cplxdb od = co * g_odd[l].c[idx];
                delta_g_pos_tau[j].c[idx] += ev + od;
                delta_g_neg_tau[j].c[idx] += ev - od;
            }
        }
    }
}

double PoleFitTransform::test_ft_on_meanfield(const MeanField& mf,
                                              const double chemical_potential_ha) const
{
    if (!initialized() || !mf.initialized()) return 0.0;
    const int ns = mf.get_n_spins();
    const int nk = std::min(mf.get_n_kpoints(), 4);
    const int nb = mf.get_n_bands();
    const double xi_floor = std::max(freq_nodes_.front(), 0.02);
    // Test a genuine 2-pole Lehmann splitting (weight w1=0.85, w2=0.15) with identical first moment
    // w1*xi_1 + w2*xi_2 == xi_ref so Delta G(iw) = O(1/w^3) and Re Delta G(iw) = O(1/w^4),
    // matching the exact high-frequency asymptotics of Dyson's equation!
    const double w1 = 0.85;
    const double w2 = 0.15;
    double max_err = 0.0;

    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            std::vector<ComplexMatrix> delta_iw(freq_nodes_.size(), ComplexMatrix(nb, nb));
            for (auto& m : delta_iw) m.zero_out();

            std::vector<double> xi_ref(static_cast<std::size_t>(nb));
            std::vector<double> xi_1(static_cast<std::size_t>(nb));
            std::vector<double> xi_2(static_cast<std::size_t>(nb));
            for (int b = 0; b < nb; ++b)
            {
                double xr = mf.get_eigenvals()[s](k, b) - chemical_potential_ha;
                if (std::abs(xr) < xi_floor) xr = (xr < 0.0) ? -xi_floor : xi_floor;
                // Keep both split poles on the same side of mu with identical first moment xr
                const double split = 0.12 * std::abs(xr);
                const double sgn = (xr >= 0.0) ? 1.0 : -1.0;
                xi_ref[static_cast<std::size_t>(b)] = xr;
                xi_1[static_cast<std::size_t>(b)] = xr - sgn * split;
                xi_2[static_cast<std::size_t>(b)] = xr + sgn * (w1 / w2) * split;
            }

            for (std::size_t l = 0; l < freq_nodes_.size(); ++l)
            {
                const double w = freq_nodes_[l];
                for (int b = 0; b < nb; ++b)
                {
                    const cplxdb g_true =
                        w1 / (cplxdb(0.0, w) - xi_1[static_cast<std::size_t>(b)]) +
                        w2 / (cplxdb(0.0, w) - xi_2[static_cast<std::size_t>(b)]);
                    const cplxdb g_ref =
                        cplxdb(1.0, 0.0) / (cplxdb(0.0, w) - xi_ref[static_cast<std::size_t>(b)]);
                    delta_iw[l](b, b) = g_true - g_ref;
                }
            }

            std::vector<ComplexMatrix> dpos, dneg;
            ComplexMatrix dp;
            transform_difference_to_time(delta_iw, dpos, dneg, dp);

            for (int b = 0; b < nb; ++b)
            {
                const double x1 = xi_1[static_cast<std::size_t>(b)];
                const double x2 = xi_2[static_cast<std::size_t>(b)];
                const double xr = xi_ref[static_cast<std::size_t>(b)];
                const double p_true = (x1 < 0.0 ? w1 : 0.0) + (x2 < 0.0 ? w2 : 0.0);
                const double p_ref = xr < 0.0 ? 1.0 : 0.0;
                max_err = std::max(max_err, std::abs(dp(b, b) - (p_true - p_ref)));
                for (std::size_t j = 0; j < time_nodes_.size(); ++j)
                {
                    const double tau = time_nodes_[j];
                    const double gp_true =
                        (x1 > 0.0 ? -w1 * std::exp(-std::min(700.0, tau * x1)) : 0.0) +
                        (x2 > 0.0 ? -w2 * std::exp(-std::min(700.0, tau * x2)) : 0.0);
                    const double gp_ref = xr > 0.0 ? -std::exp(-std::min(700.0, tau * xr)) : 0.0;
                    const double gn_true =
                        (x1 < 0.0 ? w1 * std::exp(-std::min(700.0, -tau * x1)) : 0.0) +
                        (x2 < 0.0 ? w2 * std::exp(-std::min(700.0, -tau * x2)) : 0.0);
                    const double gn_ref = xr < 0.0 ? std::exp(-std::min(700.0, -tau * xr)) : 0.0;
                    max_err = std::max(max_err, std::abs(dpos[j](b, b) - (gp_true - gp_ref)));
                    max_err = std::max(max_err, std::abs(dneg[j](b, b) - (gn_true - gn_ref)));
                }
            }
        }
    return max_err;
}

ComplexMatrix DysonPropagatorState::get_dmat_ks(const int ispin,
                                                const int /*ispinor_bra*/,
                                                const int /*ispinor_ket*/,
                                                const int ikpt) const
{
    if (ispin < 0 || ispin >= n_spins || ikpt < 0 || ikpt >= n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("DysonPropagatorState::get_dmat_ks index out of range");
    return dmat_ks[static_cast<std::size_t>(ispin)][static_cast<std::size_t>(ikpt)];
}

ComplexMatrix DysonPropagatorState::get_gf_ks_imagtime(const int ispin,
                                                       const int ispinor_bra,
                                                       const int ispinor_ket,
                                                       const int ikpt,
                                                       const double tau) const
{
    if (ispin < 0 || ispin >= n_spins || ikpt < 0 || ikpt >= n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("DysonPropagatorState::get_gf_ks_imagtime index out of range");
    if (std::abs(tau) <= 1.0e-14)
        return get_dmat_ks(ispin, ispinor_bra, ispinor_ket, ikpt);

    const double abs_tau = std::abs(tau);
    std::size_t best_idx = time_nodes.size();
    double best_diff = std::numeric_limits<double>::max();
    for (std::size_t j = 0; j < time_nodes.size(); ++j)
    {
        const double diff = std::abs(time_nodes[j] - abs_tau);
        if (diff < best_diff)
        {
            best_diff = diff;
            best_idx = j;
        }
    }
    if (best_idx >= time_nodes.size() || best_diff > 1.0e-9 * std::max(1.0, abs_tau))
        throw LIBRPA_RUNTIME_ERROR("Requested imaginary time tau=" + std::to_string(tau) +
                                   " is not present in DysonPropagatorState time_nodes");

    const std::size_t is = static_cast<std::size_t>(ispin);
    const std::size_t ik = static_cast<std::size_t>(ikpt);
    if (tau > 0.0)
    {
        const auto& blk = gf_pos_tau_ks[is][ik][best_idx];
        const std::vector<cplxdb>* tail =
            (is < gf_pos_tail_ks.size() && ik < gf_pos_tail_ks[is].size() &&
             best_idx < gf_pos_tail_ks[is][ik].size())
                ? &gf_pos_tail_ks[is][ik][best_idx]
                : nullptr;
        return unpack_compact_gf_block(blk, tail, n_states);
    }
    const auto& blk = gf_neg_tau_ks[is][ik][best_idx];
    const std::vector<cplxdb>* tail =
        (is < gf_neg_tail_ks.size() && ik < gf_neg_tail_ks[is].size() &&
         best_idx < gf_neg_tail_ks[is][ik].size())
            ? &gf_neg_tail_ks[is][ik][best_idx]
            : nullptr;
    return unpack_compact_gf_block(blk, tail, n_states);
}

double DysonPropagatorState::get_kpoint_weight(const int ikpt, const int n_kpoints_in) const
{
    if (ikpt >= 0 && static_cast<std::size_t>(ikpt) < kpoint_weights.size())
        return kpoint_weights[static_cast<std::size_t>(ikpt)];
    return n_kpoints_in > 0 ? 1.0 / static_cast<double>(n_kpoints_in) : 0.0;
}

std::shared_ptr<DysonPropagatorState> DysonPropagatorState::clone() const
{
    return std::make_shared<DysonPropagatorState>(*this);
}

std::shared_ptr<DysonPropagatorState> build_noninteracting_propagator(
    const MeanField& reference,
    const std::vector<double>& kpoint_weights,
    const std::vector<double>& time_nodes)
{
    if (!reference.initialized())
        throw LIBRPA_INVALID_ARGUMENT("build_noninteracting_propagator requires initialized MeanField");

    auto state = std::make_shared<DysonPropagatorState>();
    state->n_spins = reference.get_n_spins();
    state->n_spinor = reference.get_n_spinor();
    state->n_kpoints = reference.get_n_kpoints();
    state->n_states = reference.get_n_bands();
    state->chemical_potential_ha = reference.get_efermi();
    state->kpoint_weights = kpoint_weights;
    state->time_nodes = time_nodes;

    const int ns = state->n_spins;
    const int nk = state->n_kpoints;
    const int nb = state->n_states;
    const std::size_t nt = time_nodes.size();
    const double scale_spin = 0.5 * ns * state->n_spinor;
    const double capacity = 2.0 / static_cast<double>(ns * state->n_spinor);

    state->dmat_ks.assign(static_cast<std::size_t>(ns),
                          std::vector<ComplexMatrix>(static_cast<std::size_t>(nk)));
    state->gf_pos_tau_ks.assign(
        static_cast<std::size_t>(ns),
        std::vector<std::vector<ComplexMatrix>>(static_cast<std::size_t>(nk)));
    state->gf_neg_tau_ks.assign(
        static_cast<std::size_t>(ns),
        std::vector<std::vector<ComplexMatrix>>(static_cast<std::size_t>(nk)));
    state->gf_pos_tail_ks.assign(
        static_cast<std::size_t>(ns),
        std::vector<std::vector<std::vector<cplxdb>>>(static_cast<std::size_t>(nk)));
    state->gf_neg_tail_ks.assign(
        static_cast<std::size_t>(ns),
        std::vector<std::vector<std::vector<cplxdb>>>(static_cast<std::size_t>(nk)));

    long double total_electrons = 0.0L;
    for (int s = 0; s < ns; ++s)
    {
        for (int k = 0; k < nk; ++k)
        {
            const double kw = kpoint_weights.at(static_cast<std::size_t>(k));
            ComplexMatrix p(nb, nb);
            p.zero_out();
            auto& gpos = state->gf_pos_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
            auto& gneg = state->gf_neg_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
            auto& tpos = state->gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
            auto& tneg = state->gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
            // Non-interacting propagator is strictly diagonal in KS basis: store act=0 + nb tail!
            gpos.assign(nt, ComplexMatrix(0, 0));
            gneg.assign(nt, ComplexMatrix(0, 0));
            tpos.assign(nt, std::vector<cplxdb>(static_cast<std::size_t>(nb), cplxdb(0.0, 0.0)));
            tneg.assign(nt, std::vector<cplxdb>(static_cast<std::size_t>(nb), cplxdb(0.0, 0.0)));

            for (int b = 0; b < nb; ++b)
            {
                const double occ =
                    kw > 0.0 ? (reference.get_weight()[s](k, b) * scale_spin) / kw : 0.0;
                const double f_clamped = std::clamp(occ, 0.0, 1.0);
                p(b, b) = cplxdb(f_clamped, 0.0);
                total_electrons += capacity * kw * f_clamped;
                const double xi = reference.get_eigenvals()[s](k, b) - state->chemical_potential_ha;
                for (std::size_t j = 0; j < nt; ++j)
                {
                    const double tau = time_nodes[j];
                    const double pos_phase = std::min(0.0, -tau * xi);
                    const double neg_phase = std::min(0.0, tau * xi);
                    tpos[j][static_cast<std::size_t>(b)] =
                        cplxdb(-std::max(0.0, 1.0 - f_clamped) * std::exp(pos_phase), 0.0);
                    tneg[j][static_cast<std::size_t>(b)] =
                        cplxdb(f_clamped * std::exp(neg_phase), 0.0);
                }
            }
            state->dmat_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)] = std::move(p);
        }
    }
    state->electron_count = static_cast<double>(total_electrons);
    return state;
}

SpinKMatrixMap assemble_static_hf_hamiltonian(
    const SpinKMatrixMap& reference_hamiltonian,
    const SpinKMatrixMap& dft_vxc,
    const SpinKMatrixMap& exchange,
    const SpinKMatrixMap* delta_hartree,
    double* out_max_skew_ha)
{
    SpinKMatrixMap result;
    double max_skew = 0.0;
    for (const auto& [spin, by_k] : reference_hamiltonian)
    {
        for (const auto& [k, h0] : by_k)
        {
            const int nb = h0.nr();
            const auto& vxc = dft_vxc.at(spin).at(k);
            const auto& sigx = exchange.at(spin).at(k);
            const Matz* dvh = delta_hartree ? &delta_hartree->at(spin).at(k) : nullptr;
            if (vxc.nr() != nb || vxc.nc() != nb || sigx.nr() != nb || sigx.nc() != nb ||
                (dvh && (dvh->nr() != nb || dvh->nc() != nb)))
                throw LIBRPA_INVALID_ARGUMENT("assemble_static_hf_hamiltonian matrix shape mismatch");

            Matz raw(nb, nb, MAJOR::ROW);
            for (int r = 0; r < nb; ++r)
                for (int c = 0; c < nb; ++c)
                    raw(r, c) = h0(r, c) - vxc(r, c) + sigx(r, c) + (dvh ? (*dvh)(r, c) : cplxdb(0.0, 0.0));

            Matz herm(nb, nb, MAJOR::ROW);
            for (int r = 0; r < nb; ++r)
                for (int c = 0; c < nb; ++c)
                {
                    const cplxdb skew = raw(r, c) - std::conj(raw(c, r));
                    max_skew = std::max(max_skew, std::abs(skew));
                    herm(r, c) = 0.5 * (raw(r, c) + std::conj(raw(c, r)));
                }
            result[spin].emplace(k, std::move(herm));
        }
    }
    if (out_max_skew_ha != nullptr) *out_max_skew_ha = max_skew;
    return result;
}

// Invert a complex matrix that is strictly diagonal outside its leading [0, active_dim) block.
// Exact to machine precision while reducing O(nb^3) -> O(active_dim^3) under scgw_cut_mode = 1.
void invert_dyson_block_inplace(const ComplexMatrix& g_inv,
                                ComplexMatrix& g_out,
                                const int active_dim,
                                std::vector<cplxdb>& a_col,
                                std::vector<cplxdb>& b_col,
                                std::vector<int>& ipiv)
{
    const int nb = g_inv.nr;
    if (active_dim >= nb)
    {
        invert_complex_matrix_inplace(g_inv, g_out, a_col, b_col, ipiv);
        return;
    }
    if (g_out.nr != nb || g_out.nc != nb) g_out.create(nb, nb, false);
    g_out.zero_out();
    if (active_dim > 0)
    {
        const std::size_t n2 = static_cast<std::size_t>(active_dim) * active_dim;
        if (a_col.size() < n2) a_col.resize(n2);
        if (b_col.size() < n2) b_col.resize(n2);
        if (static_cast<int>(ipiv.size()) < active_dim) ipiv.resize(static_cast<std::size_t>(active_dim));
        for (int r = 0; r < active_dim; ++r)
            for (int c = 0; c < active_dim; ++c)
                a_col[static_cast<std::size_t>(c) * active_dim + r] = g_inv(r, c);
        std::fill_n(b_col.begin(), n2, cplxdb(0.0, 0.0));
        for (int i = 0; i < active_dim; ++i)
            b_col[static_cast<std::size_t>(i) * active_dim + i] = cplxdb(1.0, 0.0);
        int info = 0;
        LapackConnector::gesv_f(active_dim, active_dim, a_col.data(), active_dim, ipiv.data(),
                                b_col.data(), active_dim, info);
        if (info != 0)
            throw LIBRPA_RUNTIME_ERROR("Dyson active-block matrix inversion failed with zgesv info=" +
                                       std::to_string(info));
        for (int r = 0; r < active_dim; ++r)
            for (int c = 0; c < active_dim; ++c)
                g_out(r, c) = b_col[static_cast<std::size_t>(c) * active_dim + r];
    }
    for (int b = active_dim; b < nb; ++b)
    {
        const cplxdb d = g_inv(b, b);
        if (std::abs(d) <= 1.0e-300)
            throw LIBRPA_RUNTIME_ERROR("Dyson frozen diagonal inversion encountered zero pivot");
        g_out(b, b) = cplxdb(1.0, 0.0) / d;
    }
}

int detect_dyson_active_dim(const ComplexMatrix& h_mat,
                            const std::vector<const Matz*>& s_mats)
{
    const int nb = h_mat.nr;
    int act = nb;
    while (act > 0)
    {
        const int idx = act - 1;
        bool decoupled = true;
        for (int r = 0; r < nb && decoupled; ++r)
        {
            if (r == idx) continue;
            if (h_mat(r, idx) != cplxdb(0.0, 0.0) || h_mat(idx, r) != cplxdb(0.0, 0.0))
                decoupled = false;
        }
        for (std::size_t l = 0; l < s_mats.size() && decoupled; ++l)
        {
            const Matz& sm = *s_mats[l];
            if (idx >= sm.nr()) continue;
            const int slim = sm.nr();
            for (int r = 0; r < slim; ++r)
            {
                if (sm(r, idx) != cplxdb(0.0, 0.0) || sm(idx, r) != cplxdb(0.0, 0.0))
                {
                    decoupled = false;
                    break;
                }
            }
        }
        if (!decoupled) break;
        --act;
    }
    return act;
}

// Compute mu_c * I + Z_half * (H_0 - mu_c * I) * Z_half in row-major ComplexMatrix
ComplexMatrix renormalize_qp_hamiltonian(const ComplexMatrix& z_half,
                                         const ComplexMatrix& h0,
                                         const double mu_c)
{
    const int n = h0.nr;
    ComplexMatrix shifted = h0;
    for (int d = 0; d < n; ++d) shifted(d, d) -= cplxdb(mu_c, 0.0);
    ComplexMatrix tmp(n, n);
    LapackConnector::gemm('N', 'N', n, n, n, cplxdb(1.0, 0.0), shifted.c, n, z_half.c, n,
                          cplxdb(0.0, 0.0), tmp.c, n);
    ComplexMatrix out(n, n);
    LapackConnector::gemm('N', 'N', n, n, n, cplxdb(1.0, 0.0), z_half.c, n, tmp.c, n,
                          cplxdb(0.0, 0.0), out.c, n);
    for (int d = 0; d < n; ++d) out(d, d) += cplxdb(mu_c, 0.0);
    return out;
}

DysonStepResult solve_dyson_step(
    const SpinKMatrixMap& h_hf,
    const SpinKFrequencyMatrixMap& sigma_c,
    const PoleFitTransform& transform,
    const std::vector<double>& kpoint_weights,
    const double capacity_factor,
    const double target_electrons,
    const double initial_mu_ha,
    const bool fix_mu,
    const double mu_tolerance,
    const bool allow_subspace_trace_restore,
    const bool compute_tau)
{
    if (!transform.initialized())
        throw LIBRPA_INVALID_ARGUMENT("solve_dyson_step requires an initialized PoleFitTransform");
    if (h_hf.empty())
        throw LIBRPA_INVALID_ARGUMENT("solve_dyson_step received empty H_HF");

    const int ns = static_cast<int>(h_hf.size());
    const int nk = static_cast<int>(h_hf.begin()->second.size());
    const int nb = h_hf.begin()->second.begin()->second.nr();
    if (static_cast<int>(kpoint_weights.size()) != nk)
        throw LIBRPA_INVALID_ARGUMENT("solve_dyson_step k-point weights count mismatch");

    const auto& freqs = transform.freq_nodes();
    const auto& times = transform.time_nodes();
    const std::size_t nw = freqs.size();
    const double xi_safe = std::max(1.0e-4, 3.0 * freqs.front());

    // Pre-convert H_HF and Sigma^c into contiguous row-major ComplexMatrix arrays,
    // pre-diagonalize H_HF for exact O(1/w^4) reference subtraction, and build the
    // initial-guess-independent Z_0-renormalized quasiparticle Hamiltonian
    //   H_QP(mu_c) = mu_c I + Z_0^{1/2} (H_0 - mu_c I) Z_0^{1/2}
    // so zero-temperature gapped plateaus are detected and centered inside the true QP gap.
    ScopedSingleThreadOpenBlas blas_guard;
    const int n_sk = ns * nk;
    const double w0 = freqs[0];
    std::vector<ComplexMatrix> h_hf_vec(static_cast<std::size_t>(n_sk));
    std::vector<ComplexMatrix> h0_u_vec(static_cast<std::size_t>(n_sk));
    std::vector<ComplexMatrix> dh0_vec(static_cast<std::size_t>(n_sk));
    std::vector<double> tr_dh0_vec(static_cast<std::size_t>(n_sk), 0.0);
    std::vector<ComplexMatrix> h0_vec(static_cast<std::size_t>(n_sk));
    std::vector<ComplexMatrix> z_half_vec(static_cast<std::size_t>(n_sk));
    std::vector<std::vector<double>> h0_evals_vec(static_cast<std::size_t>(n_sk));
    std::vector<std::vector<double>> eff_evals_vec(static_cast<std::size_t>(n_sk));
    std::vector<std::vector<const Matz*>> sigc_ptrs(
        static_cast<std::size_t>(n_sk), std::vector<const Matz*>(nw, nullptr));
    std::vector<int> active_dim_vec(static_cast<std::size_t>(n_sk), nb);
    const double omega_tail =
        std::clamp(std::sqrt(std::max(1.0e-8, freqs.front() * freqs.back())), 0.5, 4.0);
    const double omega_tail2 = omega_tail * omega_tail;
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            const std::size_t isk = static_cast<std::size_t>(s * nk + k);
            h_hf_vec[isk] = matz_to_complexmatrix(h_hf.at(s).at(k));
            const auto& by_f = sigma_c.at(s).at(k);
            for (std::size_t l = 0; l < nw; ++l)
                sigc_ptrs[isk][l] = &by_f.at(freqs[l]);
        }

    {
        std::vector<std::exception_ptr> errors(static_cast<std::size_t>(n_sk));
#pragma omp parallel for schedule(static) if (n_sk > 1)
        for (int isk = 0; isk < n_sk; ++isk)
        {
            try
            {
                const std::size_t idx = static_cast<std::size_t>(isk);
                const auto& h_mat = h_hf_vec[idx];
                const Matz& s0 = *sigc_ptrs[idx][0];
                const int s0_dim = s0.nr();
                active_dim_vec[idx] = detect_dyson_active_dim(h_mat, sigc_ptrs[idx]);

                ComplexMatrix h0(nb, nb);
                ComplexMatrix dh0(nb, nb);
                ComplexMatrix z_inv(nb, nb);
                const cplxdb inv_2iw0 = cplxdb(1.0, 0.0) / cplxdb(0.0, 2.0 * w0);
                double tr_dh0 = 0.0;
                for (int r = 0; r < nb; ++r)
                    for (int c = 0; c < nb; ++c)
                    {
                        const bool in_s0 = (r < s0_dim && c < s0_dim);
                        const cplxdb s0_rc = in_s0 ? s0(r, c) : cplxdb(0.0, 0.0);
                        const cplxdb s0_cr = in_s0 ? s0(c, r) : cplxdb(0.0, 0.0);
                        const cplxdb re_s0 = 0.5 * (s0_rc + std::conj(s0_cr));
                        h0(r, c) = h_mat(r, c) + re_s0;
                        dh0(r, c) = -re_s0;  // H_HF - H_0 (Hermitian)
                        if (r == c) tr_dh0 += dh0(r, c).real();
                        z_inv(r, c) = (r == c ? cplxdb(1.0, 0.0) : cplxdb(0.0, 0.0)) -
                                      (s0_rc - std::conj(s0_cr)) * inv_2iw0;
                    }
                diagonalize_hermitian(h0, h0_evals_vec[idx], h0_u_vec[idx]);
                h0_vec[idx] = std::move(h0);
                dh0_vec[idx] = std::move(dh0);
                tr_dh0_vec[idx] = tr_dh0;

                std::vector<double> z_inv_evals;
                ComplexMatrix z_vecs;
                diagonalize_hermitian(z_inv, z_inv_evals, z_vecs);
                std::vector<cplxdb> z_half_vals(static_cast<std::size_t>(nb));
                for (int a = 0; a < nb; ++a)
                {
                    const double zeta = std::clamp(z_inv_evals[static_cast<std::size_t>(a)], 1.0, 10.0);
                    z_half_vals[static_cast<std::size_t>(a)] = cplxdb(1.0 / std::sqrt(zeta), 0.0);
                }
                z_half_vec[idx] = reconstruct_from_eigenbasis(z_vecs, z_half_vals);
            }
            catch (...)
            {
                errors[static_cast<std::size_t>(isk)] = std::current_exception();
            }
        }
        for (const auto& err : errors)
            if (err) std::rethrow_exception(err);
    }

    const auto find_gap_plateau = [&](const std::vector<std::vector<double>>& evals_by_sk,
                                      double& out_gap, double& out_mu_mid) -> bool
    {
        std::vector<std::pair<double, double>> levels;
        levels.reserve(static_cast<std::size_t>(n_sk * nb));
        for (int isk = 0; isk < n_sk; ++isk)
        {
            const int k = isk % nk;
            const double w_state = capacity_factor * kpoint_weights[static_cast<std::size_t>(k)];
            for (double e : evals_by_sk[static_cast<std::size_t>(isk)])
                levels.emplace_back(e, w_state);
        }
        std::sort(levels.begin(), levels.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        double cum_w = 0.0;
        const double fill_tol = 1.0e-7 * std::max(1.0, target_electrons);
        for (std::size_t m = 0; m + 1 < levels.size(); ++m)
        {
            cum_w += levels[m].second;
            if (std::abs(cum_w - target_electrons) <= fill_tol)
            {
                const double gap = levels[m + 1].first - levels[m].first;
                if (gap > 5.0e-4)
                {
                    out_gap = gap;
                    out_mu_mid = 0.5 * (levels[m].first + levels[m + 1].first);
                    return true;
                }
                return false;
            }
            if (cum_w > target_electrons + fill_tol) break;
        }
        return false;
    };

    const auto compute_qp_evals_at = [&](const double mu_center)
    {
        std::vector<std::exception_ptr> errors(static_cast<std::size_t>(n_sk));
#pragma omp parallel for schedule(static) if (n_sk > 1)
        for (int isk = 0; isk < n_sk; ++isk)
        {
            try
            {
                const std::size_t idx = static_cast<std::size_t>(isk);
                const ComplexMatrix h_qp =
                    renormalize_qp_hamiltonian(z_half_vec[idx], h0_vec[idx], mu_center);
                ComplexMatrix qp_vecs;
                diagonalize_hermitian(h_qp, eff_evals_vec[idx], qp_vecs);
            }
            catch (...)
            {
                errors[static_cast<std::size_t>(isk)] = std::current_exception();
            }
        }
        for (const auto& err : errors)
            if (err) std::rethrow_exception(err);
    };

    // Detect whether target_electrons sits across a Z_0-renormalized quasiparticle gap plateau
    // starting solely from H_0 mid-gap so the canonical mid-gap is independent of initial_mu_ha.
    double eff_gap_candidate = 0.0;
    double eff_mu_mid = initial_mu_ha;
    bool has_eff_gap = find_gap_plateau(h0_evals_vec, eff_gap_candidate, eff_mu_mid);
    if (has_eff_gap)
    {
        for (int iter_qp = 0; iter_qp < 3; ++iter_qp)
        {
            compute_qp_evals_at(eff_mu_mid);
            double qp_gap = 0.0;
            double qp_mid = eff_mu_mid;
            if (find_gap_plateau(eff_evals_vec, qp_gap, qp_mid))
            {
                eff_gap_candidate = qp_gap;
                eff_mu_mid = qp_mid;
            }
            else
            {
                has_eff_gap = false;
                break;
            }
        }
        if (has_eff_gap) compute_qp_evals_at(eff_mu_mid);
    }
    else
    {
        compute_qp_evals_at(initial_mu_ha);
    }

    const auto& wp_vec = transform.even_f2p_weights();
    const auto& wq_vec = transform.quad_f2p_weights();

    const auto evaluate_electron_count = [&](const double trial_mu) -> double
    {
        std::vector<double> sk_electrons(static_cast<std::size_t>(n_sk), 0.0);
        std::vector<std::exception_ptr> errors(static_cast<std::size_t>(n_sk));
#pragma omp parallel if (n_sk > 1)
        {
            std::vector<cplxdb> a_col;
            std::vector<cplxdb> b_col;
            std::vector<int> ipiv;
            std::vector<double> xi(static_cast<std::size_t>(nb), 0.0);
            ComplexMatrix g_inv(nb, nb);
            ComplexMatrix g_mat(nb, nb);

#pragma omp for schedule(static)
            for (int isk = 0; isk < n_sk; ++isk)
            {
                try
                {
                    const int k = isk % nk;
                    const auto& h_mat = h_hf_vec[static_cast<std::size_t>(isk)];
                    const auto& s_mats = sigc_ptrs[static_cast<std::size_t>(isk)];
                    const auto& evals = h0_evals_vec[static_cast<std::size_t>(isk)];
                    const double tr_dh0 = tr_dh0_vec[static_cast<std::size_t>(isk)];

                    // Exact unitary trace identity using the correlated static H_0 reference plus
                    // smooth high-frequency Lorentzian tail match L(iw) = -(H_HF - H_0)/(w^2+Omega^2)
                    // and smooth Fermi-crossing reference g_smooth(iw; x) = (-iw - x)/(w^2+Omega^2)
                    // whenever |x| < xi_safe:
                    //   - Zero spurious poles inside correlated insulating gaps AND zero discontinuity
                    //     at metallic Fermi crossings
                    //   - Exact O(1/w^4) even tail cancellation matching H_HF
                    double n_occ_ref = 0.0;
                    for (int alpha = 0; alpha < nb; ++alpha)
                    {
                        const double raw_xi = evals[static_cast<std::size_t>(alpha)] - trial_mu;
                        xi[static_cast<std::size_t>(alpha)] = raw_xi;
                        if (std::abs(raw_xi) >= xi_safe)
                        {
                            if (raw_xi < 0.0) n_occ_ref += 1.0;
                        }
                        else
                        {
                            n_occ_ref += 0.5 - raw_xi / (2.0 * omega_tail);
                        }
                    }

                    const int act = active_dim_vec[static_cast<std::size_t>(isk)];
                    double tr_delta_p = -tr_dh0 / (2.0 * omega_tail);
                    for (std::size_t l = 0; l < nw; ++l)
                    {
                        const double w = freqs[l];
                        const double w2 = w * w;
                        const cplxdb z(trial_mu, w);
                        const Matz& sl = *s_mats[l];
                        const int s_dim = sl.nr();
                        for (int r = 0; r < act; ++r)
                            for (int c = 0; c < act; ++c)
                                g_inv(r, c) =
                                    (r == c ? z : cplxdb(0.0, 0.0)) - h_mat(r, c) -
                                    ((r < s_dim && c < s_dim) ? sl(r, c) : cplxdb(0.0, 0.0));
                        for (int b = act; b < nb; ++b)
                            g_inv(b, b) = z - h_mat(b, b);
                        invert_dyson_block_inplace(g_inv, g_mat, act, a_col, b_col, ipiv);

                        double tr_g_re = 0.0;
                        for (int b = 0; b < nb; ++b) tr_g_re += g_mat(b, b).real();
                        double tr_neg_gref_re = tr_dh0 / (w2 + omega_tail2);
                        for (int alpha = 0; alpha < nb; ++alpha)
                        {
                            const double x = xi[static_cast<std::size_t>(alpha)];
                            tr_neg_gref_re +=
                                (std::abs(x) >= xi_safe) ? (x / (x * x + w2))
                                                         : (x / (w2 + omega_tail2));
                        }
                        tr_delta_p += wp_vec[l] * (tr_g_re + tr_neg_gref_re);
                    }

                    const double tr_p = n_occ_ref + tr_delta_p;
                    sk_electrons[static_cast<std::size_t>(isk)] =
                        capacity_factor * kpoint_weights[static_cast<std::size_t>(k)] * tr_p;
                }
                catch (...)
                {
                    errors[static_cast<std::size_t>(isk)] = std::current_exception();
                }
            }
        }
        for (const auto& err : errors)
            if (err) std::rethrow_exception(err);

        long double sum = 0.0L;
        for (double val : sk_electrons) sum += val;
        return static_cast<double>(sum);
    };

    double mu = initial_mu_ha;
    int mu_iters = 0;
    bool restore_subspace_trace = false;
    if (!fix_mu)
    {
        bool pinned_midgap = false;
        double f0 = 0.0;
        if (has_eff_gap)
        {
            const double f_mid = evaluate_electron_count(eff_mu_mid) - target_electrons;
            ++mu_iters;
            const double scale_ne = std::max(1.0, target_electrons);
            const double plateau_tol = std::max(mu_tolerance, 5.0e-3 * scale_ne);
            const double subspace_deficit_tol = std::max(plateau_tol, 3.5e-2 * scale_ne);
            if (std::abs(f_mid) <= plateau_tol)
            {
                const double dmu = std::min(0.05 * eff_gap_candidate, 0.005);
                const double f_minus =
                    evaluate_electron_count(eff_mu_mid - dmu) - target_electrons;
                const double f_plus =
                    evaluate_electron_count(eff_mu_mid + dmu) - target_electrons;
                mu_iters += 2;
                if (std::max(std::abs(f_minus), std::abs(f_plus)) <= plateau_tol)
                {
                    mu = eff_mu_mid;
                    pinned_midgap = true;
                    if (allow_subspace_trace_restore && std::abs(f_mid) > 1.0e-7 * scale_ne)
                    {
                        restore_subspace_trace = true;
                    }
                }
            }
            if (!pinned_midgap && allow_subspace_trace_restore &&
                std::abs(f_mid) <= subspace_deficit_tol)
            {
                // When active-subspace truncation (scgw_cut_mode = 1) zeroes Sigma^c on excluded
                // high virtual states while keeping full-space screening/self-energy on active
                // states, occupied states retain high-band correlation depletion while excluded
                // virtual states carry zero hole-satellite weight, shifting the flat insulating
                // plateau N(mu) slightly below target_electrons. Because Sigma^c(iw_l) is stored
                // relative to the previous mu, shifting trial_mu alone induces a small smooth
                // O(dmu) pole-distance drift without crossing any spectral weight. Verify both
                // tiny local compressibility and absence of any band-edge jump across the gap.
                const double dmu_local = std::min(0.05 * eff_gap_candidate, 2.5e-3);
                const double dmu_wide = std::min(0.18 * eff_gap_candidate, 0.020);
                const double f_loc_m =
                    evaluate_electron_count(eff_mu_mid - dmu_local) - target_electrons;
                const double f_loc_p =
                    evaluate_electron_count(eff_mu_mid + dmu_local) - target_electrons;
                const double f_wid_m =
                    evaluate_electron_count(eff_mu_mid - dmu_wide) - target_electrons;
                const double f_wid_p =
                    evaluate_electron_count(eff_mu_mid + dmu_wide) - target_electrons;
                mu_iters += 4;
                const double local_slope_tol =
                    std::max(mu_tolerance, 0.12 * scale_ne * (2.0 * dmu_local));
                const double wide_jump_tol = std::max(mu_tolerance, 1.0e-2 * scale_ne);
                if (std::abs(f_loc_p - f_loc_m) <= local_slope_tol &&
                    std::max(std::abs(f_wid_m - f_mid), std::abs(f_wid_p - f_mid)) <=
                        wide_jump_tol &&
                    std::max(std::abs(f_wid_m), std::abs(f_wid_p)) <= subspace_deficit_tol)
                {
                    mu = eff_mu_mid;
                    pinned_midgap = true;
                    restore_subspace_trace = true;
                }
            }
            if (!pinned_midgap)
            {
                mu = eff_mu_mid;
                f0 = f_mid;
            }
        }
        else
        {
            f0 = evaluate_electron_count(mu) - target_electrons;
            ++mu_iters;
        }

        if (!pinned_midgap && std::abs(f0) > mu_tolerance)
        {
            double step = (f0 < 0.0) ? 0.05 : -0.05;
            double mu_a = mu;
            double fa = f0;
            double mu_b = mu + step;
            double fb = evaluate_electron_count(mu_b) - target_electrons;
            ++mu_iters;

            int expand = 0;
            while (fa * fb > 0.0 && expand < 20)
            {
                step *= 1.8;
                mu_a = mu_b;
                fa = fb;
                mu_b += step;
                fb = evaluate_electron_count(mu_b) - target_electrons;
                ++mu_iters;
                ++expand;
            }
            if (fa * fb > 0.0)
                throw LIBRPA_RUNTIME_ERROR(
                    "Dyson chemical-potential search could not bracket target electron count " +
                    std::to_string(target_electrons) + " (got N=" +
                    std::to_string(fb + target_electrons) + " at mu=" + std::to_string(mu_b) + ")");

            if (mu_a > mu_b)
            {
                std::swap(mu_a, mu_b);
                std::swap(fa, fb);
            }

            // Hybrid Illinois-secant / bisection root finder
            double best_mu = (std::abs(fa) < std::abs(fb)) ? mu_a : mu_b;
            double best_f = (std::abs(fa) < std::abs(fb)) ? fa : fb;
            for (int iter = 0; iter < 50 && std::abs(best_f) > mu_tolerance; ++iter)
            {
                double next_mu = 0.5 * (mu_a + mu_b);
                if (std::abs(fb - fa) > 1.0e-14)
                {
                    const double secant = mu_b - fb * (mu_b - mu_a) / (fb - fa);
                    const double margin = 0.05 * (mu_b - mu_a);
                    if (secant > mu_a + margin && secant < mu_b - margin)
                        next_mu = secant;
                }
                const double fn = evaluate_electron_count(next_mu) - target_electrons;
                ++mu_iters;
                if (std::abs(fn) < std::abs(best_f))
                {
                    best_mu = next_mu;
                    best_f = fn;
                }
                if (std::abs(fn) <= mu_tolerance || std::abs(mu_b - mu_a) <= 1.0e-13)
                {
                    best_mu = next_mu;
                    best_f = fn;
                    break;
                }
                if (fa * fn <= 0.0)
                {
                    mu_b = next_mu;
                    fb = fn;
                }
                else
                {
                    mu_a = next_mu;
                    fa = fn;
                }
            }
            mu = best_mu;
        }
    }

    // Final Dyson evaluation and time transform with reference spectrum re-centered at final mu
    auto prop = std::make_shared<DysonPropagatorState>();
    prop->n_spins = ns;
    prop->n_spinor = (capacity_factor < 1.5 && ns == 1) ? 2 : 1;
    prop->n_kpoints = nk;
    prop->n_states = nb;
    prop->chemical_potential_ha = mu;
    prop->kpoint_weights = kpoint_weights;
    prop->time_nodes = times;
    prop->dmat_ks.assign(static_cast<std::size_t>(ns),
                         std::vector<ComplexMatrix>(static_cast<std::size_t>(nk)));
    prop->gf_pos_tau_ks.assign(
        static_cast<std::size_t>(ns),
        std::vector<std::vector<ComplexMatrix>>(static_cast<std::size_t>(nk)));
    prop->gf_neg_tau_ks.assign(
        static_cast<std::size_t>(ns),
        std::vector<std::vector<ComplexMatrix>>(static_cast<std::size_t>(nk)));
    prop->gf_pos_tail_ks.assign(
        static_cast<std::size_t>(ns),
        std::vector<std::vector<std::vector<cplxdb>>>(static_cast<std::size_t>(nk)));
    prop->gf_neg_tail_ks.assign(
        static_cast<std::size_t>(ns),
        std::vector<std::vector<std::vector<cplxdb>>>(static_cast<std::size_t>(nk)));

    std::vector<double> sk_electrons(static_cast<std::size_t>(n_sk), 0.0);
    std::vector<double> sk_quad_diff(static_cast<std::size_t>(n_sk), 0.0);
    std::vector<double> sk_herm_err(static_cast<std::size_t>(n_sk), 0.0);
    std::vector<double> sk_min_occ(static_cast<std::size_t>(n_sk), 1.0);
    std::vector<double> sk_max_occ(static_cast<std::size_t>(n_sk), 0.0);
    std::vector<double> sk_vbm(static_cast<std::size_t>(n_sk),
                               -std::numeric_limits<double>::infinity());
    std::vector<double> sk_cbm(static_cast<std::size_t>(n_sk),
                               std::numeric_limits<double>::infinity());
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(n_sk));

#pragma omp parallel if (n_sk > 1)
    {
        std::vector<cplxdb> a_col;
        std::vector<cplxdb> b_col;
        std::vector<int> ipiv;

#pragma omp for schedule(static)
        for (int isk = 0; isk < n_sk; ++isk)
        {
            try
            {
                const int s = isk / nk;
                const int k = isk % nk;
                const auto& h_mat = h_hf_vec[static_cast<std::size_t>(isk)];
                const auto& s_mats = sigc_ptrs[static_cast<std::size_t>(isk)];
                const auto& dh0_mat = dh0_vec[static_cast<std::size_t>(isk)];
                const int act = active_dim_vec[static_cast<std::size_t>(isk)];

                ComplexMatrix p_raw(nb, nb);
                p_raw.zero_out();
                double n_occ_ref = 0.0;
                std::vector<ComplexMatrix> out_pos_local;
                std::vector<ComplexMatrix> out_neg_local;
                std::vector<std::vector<cplxdb>> out_pos_tail_local;
                std::vector<std::vector<cplxdb>> out_neg_tail_local;

                if (compute_tau)
                {
                    if (act == nb)
                    {
                        ReferenceSpectrum ref = build_clamped_reference_from_eigen(
                            h0_u_vec[static_cast<std::size_t>(isk)],
                            h0_evals_vec[static_cast<std::size_t>(isk)], mu, xi_safe, omega_tail,
                            freqs, times, true);
                        for (int b = 0; b < nb; ++b) n_occ_ref += ref.p_ref(b, b).real();

                        std::vector<ComplexMatrix> delta_iw(nw);
                        ComplexMatrix g_inv(nb, nb);
                        ComplexMatrix g_mat(nb, nb);
                        for (std::size_t l = 0; l < nw; ++l)
                        {
                            const double w = freqs[l];
                            const cplxdb z(mu, w);
                            const Matz& sl = *s_mats[l];
                            const int s_dim = sl.nr();
                            for (int r = 0; r < nb; ++r)
                                for (int c = 0; c < nb; ++c)
                                    g_inv(r, c) =
                                        (r == c ? z : cplxdb(0.0, 0.0)) - h_mat(r, c) -
                                        ((r < s_dim && c < s_dim) ? sl(r, c) : cplxdb(0.0, 0.0));
                            invert_dyson_block_inplace(g_inv, g_mat, nb, a_col, b_col, ipiv);
                            const double inv_lor = 1.0 / (w * w + omega_tail2);
                            ComplexMatrix diff = g_mat - ref.g_ref_iw[l];
                            for (int idx_e = 0; idx_e < diff.size; ++idx_e)
                                diff.c[idx_e] += inv_lor * dh0_mat.c[idx_e];
                            delta_iw[l] = std::move(diff);
                        }

                        std::vector<ComplexMatrix> dpos, dneg;
                        ComplexMatrix dp;
                        double quad_diff = 0.0;
                        transform.transform_difference_to_time(delta_iw, dpos, dneg, dp,
                                                               &quad_diff, true);
                        sk_quad_diff[static_cast<std::size_t>(isk)] = quad_diff;
                        p_raw = ref.p_ref + dp;
                        const double inv_2om = -0.5 / omega_tail;
                        for (int idx_e = 0; idx_e < p_raw.size; ++idx_e)
                            p_raw.c[idx_e] += inv_2om * dh0_mat.c[idx_e];
                        out_pos_local.resize(times.size());
                        out_neg_local.resize(times.size());
                        for (std::size_t j = 0; j < times.size(); ++j)
                        {
                            const double tail_tau =
                                inv_2om * std::exp(-std::min(700.0, omega_tail * times[j]));
                            out_pos_local[j] = ref.g_ref_pos_tau[j] + dpos[j];
                            out_neg_local[j] = ref.g_ref_neg_tau[j] + dneg[j];
                            for (int idx_e = 0; idx_e < out_pos_local[j].size; ++idx_e)
                            {
                                out_pos_local[j].c[idx_e] += tail_tau * dh0_mat.c[idx_e];
                                out_neg_local[j].c[idx_e] += tail_tau * dh0_mat.c[idx_e];
                            }
                        }
                    }
                    else
                    {
                        // Exact active-block time transform + exact analytic diagonal tail for b >= act.
                        // Cuts peak DysonPropagatorState RAM and PoleFit work by (nb / act)^2 (~3x)!
                        out_pos_local.assign(times.size(), ComplexMatrix(act, act));
                        out_neg_local.assign(times.size(), ComplexMatrix(act, act));
                        out_pos_tail_local.assign(
                            times.size(),
                            std::vector<cplxdb>(static_cast<std::size_t>(nb - act),
                                                cplxdb(0.0, 0.0)));
                        out_neg_tail_local.assign(
                            times.size(),
                            std::vector<cplxdb>(static_cast<std::size_t>(nb - act),
                                                cplxdb(0.0, 0.0)));

                        if (act > 0)
                        {
                            ComplexMatrix h0_act(act, act);
                            ComplexMatrix dh0_act(act, act);
                            for (int r = 0; r < act; ++r)
                                for (int c = 0; c < act; ++c)
                                {
                                    h0_act(r, c) = h0_vec[static_cast<std::size_t>(isk)](r, c);
                                    dh0_act(r, c) = dh0_mat(r, c);
                                }
                            std::vector<double> evals_act;
                            ComplexMatrix u_act;
                            diagonalize_hermitian(h0_act, evals_act, u_act);
                            ReferenceSpectrum ref_act = build_clamped_reference_from_eigen(
                                u_act, evals_act, mu, xi_safe, omega_tail, freqs, times, true);
                            for (int b = 0; b < act; ++b) n_occ_ref += ref_act.p_ref(b, b).real();

                            std::vector<ComplexMatrix> delta_iw_act(nw);
                            ComplexMatrix g_inv_act(act, act);
                            ComplexMatrix g_mat_act(act, act);
                            for (std::size_t l = 0; l < nw; ++l)
                            {
                                const double w = freqs[l];
                                const cplxdb z(mu, w);
                                const Matz& sl = *s_mats[l];
                                const int s_dim = sl.nr();
                                for (int r = 0; r < act; ++r)
                                    for (int c = 0; c < act; ++c)
                                        g_inv_act(r, c) =
                                            (r == c ? z : cplxdb(0.0, 0.0)) - h_mat(r, c) -
                                            ((r < s_dim && c < s_dim) ? sl(r, c)
                                                                      : cplxdb(0.0, 0.0));
                                invert_complex_matrix_inplace(g_inv_act, g_mat_act, a_col, b_col,
                                                              ipiv);
                                const double inv_lor = 1.0 / (w * w + omega_tail2);
                                ComplexMatrix diff = g_mat_act - ref_act.g_ref_iw[l];
                                for (int idx_e = 0; idx_e < diff.size; ++idx_e)
                                    diff.c[idx_e] += inv_lor * dh0_act.c[idx_e];
                                delta_iw_act[l] = std::move(diff);
                            }

                            std::vector<ComplexMatrix> dpos_act, dneg_act;
                            ComplexMatrix dp_act;
                            double quad_diff = 0.0;
                            transform.transform_difference_to_time(delta_iw_act, dpos_act, dneg_act,
                                                                   dp_act, &quad_diff, true);
                            sk_quad_diff[static_cast<std::size_t>(isk)] = quad_diff;
                            const double inv_2om = -0.5 / omega_tail;
                            for (int r = 0; r < act; ++r)
                                for (int c = 0; c < act; ++c)
                                    p_raw(r, c) = ref_act.p_ref(r, c) + dp_act(r, c) +
                                                  inv_2om * dh0_act(r, c);
                            for (std::size_t j = 0; j < times.size(); ++j)
                            {
                                const double tail_tau =
                                    inv_2om * std::exp(-std::min(700.0, omega_tail * times[j]));
                                out_pos_local[j] = ref_act.g_ref_pos_tau[j] + dpos_act[j];
                                out_neg_local[j] = ref_act.g_ref_neg_tau[j] + dneg_act[j];
                                for (int idx_e = 0; idx_e < out_pos_local[j].size; ++idx_e)
                                {
                                    out_pos_local[j].c[idx_e] += tail_tau * dh0_act.c[idx_e];
                                    out_neg_local[j].c[idx_e] += tail_tau * dh0_act.c[idx_e];
                                }
                            }
                        }

                        for (int b = act; b < nb; ++b)
                        {
                            const double xi_b = h_mat(b, b).real() - mu;
                            const double occ_b = (xi_b < 0.0) ? 1.0 : 0.0;
                            p_raw(b, b) = cplxdb(occ_b, 0.0);
                            n_occ_ref += occ_b;
                            const std::size_t ti = static_cast<std::size_t>(b - act);
                            for (std::size_t j = 0; j < times.size(); ++j)
                            {
                                const double tau = times[j];
                                out_pos_tail_local[j][ti] =
                                    (xi_b > 0.0)
                                        ? cplxdb(-std::exp(-std::min(700.0, tau * xi_b)), 0.0)
                                        : cplxdb(0.0, 0.0);
                                out_neg_tail_local[j][ti] =
                                    (xi_b < 0.0)
                                        ? cplxdb(std::exp(-std::min(700.0, -tau * xi_b)), 0.0)
                                        : cplxdb(0.0, 0.0);
                            }
                        }
                    }
                }
                else
                {
                    // Density-only fast path for inner static equilibration using correlated H_0
                    // plus smooth O(1/w^2) tail-matched Lorentzian reference.
                    const auto& evals = h0_evals_vec[static_cast<std::size_t>(isk)];
                    std::vector<double> xi(static_cast<std::size_t>(nb), 0.0);
                    for (int alpha = 0; alpha < nb; ++alpha)
                    {
                        const double raw_xi = evals[static_cast<std::size_t>(alpha)] - mu;
                        xi[static_cast<std::size_t>(alpha)] = raw_xi;
                        if (std::abs(raw_xi) >= xi_safe)
                        {
                            if (raw_xi < 0.0) n_occ_ref += 1.0;
                        }
                        else
                        {
                            n_occ_ref += 0.5 - raw_xi / (2.0 * omega_tail);
                        }
                    }

                    ComplexMatrix g_even_p(nb, nb);
                    ComplexMatrix g_even_diff_pq(nb, nb);
                    g_even_p.zero_out();
                    g_even_diff_pq.zero_out();
                    ComplexMatrix g_inv(nb, nb);
                    ComplexMatrix g_mat(nb, nb);
                    double sum_wp_lor = 0.0;
                    double sum_dw_lor = 0.0;
                    for (std::size_t l = 0; l < nw; ++l)
                    {
                        const double w = freqs[l];
                        const cplxdb z(mu, w);
                        const Matz& sl = *s_mats[l];
                        const int s_dim = sl.nr();
                        for (int r = 0; r < act; ++r)
                            for (int c = 0; c < act; ++c)
                                g_inv(r, c) =
                                    (r == c ? z : cplxdb(0.0, 0.0)) - h_mat(r, c) -
                                    ((r < s_dim && c < s_dim) ? sl(r, c) : cplxdb(0.0, 0.0));
                        for (int b = act; b < nb; ++b)
                            g_inv(b, b) = z - h_mat(b, b);
                        invert_dyson_block_inplace(g_inv, g_mat, act, a_col, b_col, ipiv);
                        const double wp = wp_vec[l];
                        const double dw = wp - wq_vec[l];
                        const double inv_lor = 1.0 / (w * w + omega_tail2);
                        sum_wp_lor += wp * inv_lor;
                        sum_dw_lor += dw * inv_lor;
                        for (int r = 0; r < nb; ++r)
                            for (int c = 0; c < nb; ++c)
                            {
                                const cplxdb ge = 0.5 * (g_mat(r, c) + std::conj(g_mat(c, r)));
                                g_even_p(r, c) += wp * ge;
                                g_even_diff_pq(r, c) += dw * ge;
                            }
                    }

                    std::vector<cplxdb> ref_corr_vals(static_cast<std::size_t>(nb));
                    std::vector<cplxdb> ref_diff_vals(static_cast<std::size_t>(nb));
                    bool nonzero_dw = std::abs(sum_dw_lor) > 0.0;
                    for (int alpha = 0; alpha < nb; ++alpha)
                    {
                        const double x = xi[static_cast<std::size_t>(alpha)];
                        const bool sharp = std::abs(x) >= xi_safe;
                        const double x2 = x * x;
                        double sum_wp = 0.0;
                        double sum_dw = 0.0;
                        for (std::size_t l = 0; l < nw; ++l)
                        {
                            const double w2 = freqs[l] * freqs[l];
                            const double f = sharp ? (x / (x2 + w2)) : (x / (w2 + omega_tail2));
                            sum_wp += wp_vec[l] * f;
                            sum_dw += (wp_vec[l] - wq_vec[l]) * f;
                        }
                        const double p0_alpha =
                            sharp ? (x < 0.0 ? 1.0 : 0.0) : (0.5 - x / (2.0 * omega_tail));
                        ref_corr_vals[static_cast<std::size_t>(alpha)] =
                            cplxdb(p0_alpha + sum_wp, 0.0);
                        ref_diff_vals[static_cast<std::size_t>(alpha)] = cplxdb(sum_dw, 0.0);
                        if (std::abs(sum_dw) > 0.0) nonzero_dw = true;
                    }

                    p_raw = reconstruct_from_eigenbasis(h0_u_vec[static_cast<std::size_t>(isk)],
                                                        ref_corr_vals) +
                            g_even_p;
                    const double dh0_p_coeff = -0.5 / omega_tail + sum_wp_lor;
                    for (int idx_e = 0; idx_e < p_raw.size; ++idx_e)
                        p_raw.c[idx_e] += dh0_p_coeff * dh0_mat.c[idx_e];
                    if (nonzero_dw)
                    {
                        ComplexMatrix diff_mat =
                            reconstruct_from_eigenbasis(h0_u_vec[static_cast<std::size_t>(isk)],
                                                        ref_diff_vals) +
                            g_even_diff_pq;
                        for (int idx_e = 0; idx_e < diff_mat.size; ++idx_e)
                            diff_mat.c[idx_e] += sum_dw_lor * dh0_mat.c[idx_e];
                        double max_diff = 0.0;
                        for (int idx_e = 0; idx_e < diff_mat.size; ++idx_e)
                            max_diff = std::max(max_diff, std::abs(diff_mat.c[idx_e]));
                        sk_quad_diff[static_cast<std::size_t>(isk)] = max_diff;
                    }
                    else
                    {
                        double max_diff = 0.0;
                        for (int idx = 0; idx < g_even_diff_pq.size; ++idx)
                            max_diff = std::max(max_diff, std::abs(g_even_diff_pq.c[idx]));
                        sk_quad_diff[static_cast<std::size_t>(isk)] = max_diff;
                    }
                }

                ComplexMatrix p_herm(nb, nb);
                double herm_err = 0.0;
                for (int r = 0; r < nb; ++r)
                    for (int c = 0; c < nb; ++c)
                    {
                        herm_err =
                            std::max(herm_err, std::abs(p_raw(r, c) - std::conj(p_raw(c, r))));
                        p_herm(r, c) = 0.5 * (p_raw(r, c) + std::conj(p_raw(c, r)));
                    }
                sk_herm_err[static_cast<std::size_t>(isk)] = herm_err;

                std::vector<double> occ_eigs;
                ComplexMatrix occ_vecs;
                diagonalize_hermitian(p_herm, occ_eigs, occ_vecs);
                if (restore_subspace_trace)
                {
                    const int n_occ = static_cast<int>(std::llround(n_occ_ref));
                    if (n_occ > 0 && n_occ < nb)
                    {
                        const int virt_end = nb - n_occ;
                        double s_virt = 0.0;
                        double s_occ = 0.0;
                        for (int a = 0; a < virt_end; ++a)
                        {
                            occ_eigs[static_cast<std::size_t>(a)] =
                                std::clamp(occ_eigs[static_cast<std::size_t>(a)], 0.0, 1.0);
                            s_virt += occ_eigs[static_cast<std::size_t>(a)];
                        }
                        for (int a = virt_end; a < nb; ++a)
                        {
                            occ_eigs[static_cast<std::size_t>(a)] =
                                std::clamp(occ_eigs[static_cast<std::size_t>(a)], 0.0, 1.0);
                            s_occ += occ_eigs[static_cast<std::size_t>(a)];
                        }
                        const double target_occ = static_cast<double>(n_occ) - s_virt;
                        if (target_occ >= s_occ && static_cast<double>(n_occ) > s_occ + 1.0e-15)
                        {
                            const double eta = std::clamp(
                                (target_occ - s_occ) / (static_cast<double>(n_occ) - s_occ), 0.0,
                                1.0);
                            for (int a = virt_end; a < nb; ++a)
                                occ_eigs[static_cast<std::size_t>(a)] +=
                                    eta * (1.0 - occ_eigs[static_cast<std::size_t>(a)]);
                        }
                        else if (target_occ < s_occ && s_occ > 1.0e-15)
                        {
                            const double scale = std::clamp(target_occ / s_occ, 0.0, 1.0);
                            for (int a = virt_end; a < nb; ++a)
                                occ_eigs[static_cast<std::size_t>(a)] *= scale;
                        }
                        std::vector<cplxdb> occ_vals(static_cast<std::size_t>(nb));
                        for (int a = 0; a < nb; ++a)
                            occ_vals[static_cast<std::size_t>(a)] =
                                cplxdb(occ_eigs[static_cast<std::size_t>(a)], 0.0);
                        p_herm = reconstruct_from_eigenbasis(occ_vecs, occ_vals);
                    }
                }
                sk_min_occ[static_cast<std::size_t>(isk)] = occ_eigs.front();
                sk_max_occ[static_cast<std::size_t>(isk)] = occ_eigs.back();

                for (double e : eff_evals_vec[static_cast<std::size_t>(isk)])
                {
                    if (e <= mu)
                        sk_vbm[static_cast<std::size_t>(isk)] =
                            std::max(sk_vbm[static_cast<std::size_t>(isk)], e);
                    else
                        sk_cbm[static_cast<std::size_t>(isk)] =
                            std::min(sk_cbm[static_cast<std::size_t>(isk)], e);
                }

                double tr_p = 0.0;
                for (int b = 0; b < nb; ++b) tr_p += p_herm(b, b).real();
                sk_electrons[static_cast<std::size_t>(isk)] =
                    capacity_factor * kpoint_weights[static_cast<std::size_t>(k)] * tr_p;

                if (compute_tau)
                {
                    prop->gf_pos_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)] =
                        std::move(out_pos_local);
                    prop->gf_neg_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)] =
                        std::move(out_neg_local);
                    prop->gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)] =
                        std::move(out_pos_tail_local);
                    prop->gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)] =
                        std::move(out_neg_tail_local);
                }
                prop->dmat_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)] =
                    std::move(p_herm);
            }
            catch (...)
            {
                errors[static_cast<std::size_t>(isk)] = std::current_exception();
            }
        }
    }
    for (const auto& err : errors)
        if (err) std::rethrow_exception(err);

    DysonStepResult out;
    long double total_ne = 0.0L;
    double vbm = -std::numeric_limits<double>::infinity();
    double cbm = std::numeric_limits<double>::infinity();
    out.diagnostics.min_occupation_eig = 1.0;
    out.diagnostics.max_occupation_eig = 0.0;
    for (int isk = 0; isk < n_sk; ++isk)
    {
        const std::size_t idx = static_cast<std::size_t>(isk);
        total_ne += sk_electrons[idx];
        out.diagnostics.max_p_pole_vs_quad_diff =
            std::max(out.diagnostics.max_p_pole_vs_quad_diff, sk_quad_diff[idx]);
        out.diagnostics.max_dmat_hermiticity_error =
            std::max(out.diagnostics.max_dmat_hermiticity_error, sk_herm_err[idx]);
        out.diagnostics.min_occupation_eig =
            std::min(out.diagnostics.min_occupation_eig, sk_min_occ[idx]);
        out.diagnostics.max_occupation_eig =
            std::max(out.diagnostics.max_occupation_eig, sk_max_occ[idx]);
        vbm = std::max(vbm, sk_vbm[idx]);
        cbm = std::min(cbm, sk_cbm[idx]);
    }
    prop->electron_count = static_cast<double>(total_ne);

    out.propagator = std::move(prop);
    for (const auto& [s, by_k] : h_hf)
        for (const auto& [k, mat] : by_k)
            out.h_hf[s].emplace(k, mat.copy());
    out.diagnostics.chemical_potential_ha = mu;
    out.diagnostics.electron_count = static_cast<double>(total_ne);
    out.diagnostics.electron_error = static_cast<double>(total_ne) - target_electrons;
    out.diagnostics.vbm_ha = std::isfinite(vbm) ? vbm : mu;
    out.diagnostics.cbm_ha = std::isfinite(cbm) ? cbm : mu;
    out.diagnostics.effective_gap_ha =
        (std::isfinite(vbm) && std::isfinite(cbm) && cbm > vbm) ? (cbm - vbm) : 0.0;
    out.diagnostics.mu_iterations = mu_iters;
    return out;
}

PropagatorResidual measure_propagator_residual(
    const DysonPropagatorState& previous,
    const DysonPropagatorState& candidate,
    const std::vector<double>& time_weights)
{
    if (previous.n_spins != candidate.n_spins || previous.n_kpoints != candidate.n_kpoints ||
        previous.n_states != candidate.n_states ||
        previous.time_nodes.size() != candidate.time_nodes.size() ||
        time_weights.size() != previous.time_nodes.size())
        throw LIBRPA_INVALID_ARGUMENT("measure_propagator_residual layout mismatch");

    PropagatorResidual res;
    long double weighted_sum = 0.0L;
    long double total_tw = 0.0L;
    for (double tw : time_weights) total_tw += 2.0 * std::max(0.0, tw);
    if (total_tw <= 0.0L) total_tw = 1.0L;

    for (int s = 0; s < previous.n_spins; ++s)
    {
        for (int k = 0; k < previous.n_kpoints; ++k)
        {
            const double kw = previous.kpoint_weights.at(static_cast<std::size_t>(k));
            const auto& p0 = previous.dmat_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
            const auto& p1 = candidate.dmat_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
            for (int idx = 0; idx < p0.size; ++idx)
                res.max_abs_p = std::max(res.max_abs_p, std::abs(p1.c[idx] - p0.c[idx]));

            for (std::size_t j = 0; j < time_weights.size(); ++j)
            {
                const double tw = std::max(0.0, time_weights[j]);
                const auto& gp0 =
                    previous.gf_pos_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j];
                const auto& gp1 =
                    candidate.gf_pos_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j];
                const auto& gn0 =
                    previous.gf_neg_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j];
                const auto& gn1 =
                    candidate.gf_neg_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j];
                const std::vector<cplxdb>* tp0 =
                    (static_cast<std::size_t>(s) < previous.gf_pos_tail_ks.size() &&
                     static_cast<std::size_t>(k) < previous.gf_pos_tail_ks[static_cast<std::size_t>(s)].size() &&
                     j < previous.gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)].size())
                        ? &previous.gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j]
                        : nullptr;
                const std::vector<cplxdb>* tp1 =
                    (static_cast<std::size_t>(s) < candidate.gf_pos_tail_ks.size() &&
                     static_cast<std::size_t>(k) < candidate.gf_pos_tail_ks[static_cast<std::size_t>(s)].size() &&
                     j < candidate.gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)].size())
                        ? &candidate.gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j]
                        : nullptr;
                const std::vector<cplxdb>* tn0 =
                    (static_cast<std::size_t>(s) < previous.gf_neg_tail_ks.size() &&
                     static_cast<std::size_t>(k) < previous.gf_neg_tail_ks[static_cast<std::size_t>(s)].size() &&
                     j < previous.gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)].size())
                        ? &previous.gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j]
                        : nullptr;
                const std::vector<cplxdb>* tn1 =
                    (static_cast<std::size_t>(s) < candidate.gf_neg_tail_ks.size() &&
                     static_cast<std::size_t>(k) < candidate.gf_neg_tail_ks[static_cast<std::size_t>(s)].size() &&
                     j < candidate.gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)].size())
                        ? &candidate.gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j]
                        : nullptr;
                const int act0 = gp0.nr;
                const int act1 = gp1.nr;
                if (act0 == act1)
                {
                    for (int idx = 0; idx < gp0.size; ++idx)
                    {
                        const double dp = std::abs(gp1.c[idx] - gp0.c[idx]);
                        const double dn = std::abs(gn1.c[idx] - gn0.c[idx]);
                        res.max_abs_g = std::max({res.max_abs_g, dp, dn});
                        weighted_sum += kw * tw * (dp * dp + dn * dn);
                    }
                    const int tail_n = previous.n_states - act0;
                    for (int ti = 0; ti < tail_n; ++ti)
                    {
                        const cplxdb vp0 = (tp0 && static_cast<std::size_t>(ti) < tp0->size())
                                               ? (*tp0)[static_cast<std::size_t>(ti)]
                                               : cplxdb(0.0, 0.0);
                        const cplxdb vp1 = (tp1 && static_cast<std::size_t>(ti) < tp1->size())
                                               ? (*tp1)[static_cast<std::size_t>(ti)]
                                               : cplxdb(0.0, 0.0);
                        const cplxdb vn0 = (tn0 && static_cast<std::size_t>(ti) < tn0->size())
                                               ? (*tn0)[static_cast<std::size_t>(ti)]
                                               : cplxdb(0.0, 0.0);
                        const cplxdb vn1 = (tn1 && static_cast<std::size_t>(ti) < tn1->size())
                                               ? (*tn1)[static_cast<std::size_t>(ti)]
                                               : cplxdb(0.0, 0.0);
                        const double dp = std::abs(vp1 - vp0);
                        const double dn = std::abs(vn1 - vn0);
                        res.max_abs_g = std::max({res.max_abs_g, dp, dn});
                        weighted_sum += kw * tw * (dp * dp + dn * dn);
                    }
                }
                else
                {
                    const int nb_full = previous.n_states;
                    const ComplexMatrix fp0 = unpack_compact_gf_block(gp0, tp0, nb_full);
                    const ComplexMatrix fp1 = unpack_compact_gf_block(gp1, tp1, nb_full);
                    const ComplexMatrix fn0 = unpack_compact_gf_block(gn0, tn0, nb_full);
                    const ComplexMatrix fn1 = unpack_compact_gf_block(gn1, tn1, nb_full);
                    for (int idx = 0; idx < fp0.size; ++idx)
                    {
                        const double dp = std::abs(fp1.c[idx] - fp0.c[idx]);
                        const double dn = std::abs(fn1.c[idx] - fn0.c[idx]);
                        res.max_abs_g = std::max({res.max_abs_g, dp, dn});
                        weighted_sum += kw * tw * (dp * dp + dn * dn);
                    }
                }
            }
        }
    }
    const double norm_denom =
        static_cast<double>(previous.n_spins * previous.n_states) * static_cast<double>(total_tw);
    res.tau_weighted_l2 = std::sqrt(static_cast<double>(weighted_sum) / std::max(1.0e-30, norm_denom));
    return res;
}

SelfEnergyResidual measure_self_energy_residual(
    const SpinKMatrixMap& prev_h_hf,
    const SpinKFrequencyMatrixMap& prev_sigma_c,
    const SpinKMatrixMap& next_h_hf,
    const SpinKFrequencyMatrixMap& next_sigma_c)
{
    SelfEnergyResidual res;
    long double sum2 = 0.0L;
    std::size_t count = 0;

    for (const auto& [s, by_k] : next_h_hf)
    {
        for (const auto& [k, h_next] : by_k)
        {
            const auto& h_prev = prev_h_hf.at(s).at(k);
            for (int r = 0; r < h_next.nr(); ++r)
                for (int c = 0; c < h_next.nc(); ++c)
                {
                    const double d = std::abs(h_next(r, c) - h_prev(r, c));
                    res.max_static_ha = std::max(res.max_static_ha, d);
                    sum2 += static_cast<long double>(d) * d;
                    ++count;
                }

            const auto& sc_next_k = next_sigma_c.at(s).at(k);
            const auto& sc_prev_k = prev_sigma_c.at(s).at(k);
            for (const auto& [freq, m_next] : sc_next_k)
            {
                const auto& m_prev = sc_prev_k.at(freq);
                const int n_max = std::max(m_next.nr(), m_prev.nr());
                for (int r = 0; r < n_max; ++r)
                    for (int c = 0; c < n_max; ++c)
                    {
                        const cplxdb vn =
                            (r < m_next.nr() && c < m_next.nc()) ? m_next(r, c) : cplxdb(0.0, 0.0);
                        const cplxdb vp =
                            (r < m_prev.nr() && c < m_prev.nc()) ? m_prev(r, c) : cplxdb(0.0, 0.0);
                        const double d = std::abs(vn - vp);
                        res.max_dynamic_ha = std::max(res.max_dynamic_ha, d);
                        sum2 += static_cast<long double>(d) * d;
                        ++count;
                    }
            }
        }
    }
    res.max_total_ha = std::max(res.max_static_ha, res.max_dynamic_ha);
    res.rms_total_ha = count > 0 ? std::sqrt(static_cast<double>(sum2 / count)) : 0.0;
    return res;
}

std::shared_ptr<DysonPropagatorState> mix_propagator_linear(
    const DysonPropagatorState& previous,
    const DysonPropagatorState& candidate,
    const double beta)
{
    auto mixed = candidate.clone();
    const double alpha = 1.0 - beta;
    const double dmu = candidate.chemical_potential_ha - previous.chemical_potential_ha;
    for (int s = 0; s < mixed->n_spins; ++s)
    {
        for (int k = 0; k < mixed->n_kpoints; ++k)
        {
            auto& p = mixed->dmat_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
            const auto& p0 = previous.dmat_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)];
            for (int idx = 0; idx < p.size; ++idx)
                p.c[idx] = alpha * p0.c[idx] + beta * p.c[idx];

            for (std::size_t j = 0; j < mixed->time_nodes.size(); ++j)
            {
                const double shift = std::clamp(mixed->time_nodes[j] * dmu, -20.0, 20.0);
                const double gauge_pos = std::exp(shift);
                const double gauge_neg = std::exp(-shift);
                auto& gp =
                    mixed->gf_pos_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j];
                const auto& gp0 =
                    previous.gf_pos_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j];
                auto& gn =
                    mixed->gf_neg_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j];
                const auto& gn0 =
                    previous.gf_neg_tau_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j];
                const std::vector<cplxdb>* tp0 =
                    (static_cast<std::size_t>(s) < previous.gf_pos_tail_ks.size() &&
                     static_cast<std::size_t>(k) < previous.gf_pos_tail_ks[static_cast<std::size_t>(s)].size() &&
                     j < previous.gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)].size())
                        ? &previous.gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j]
                        : nullptr;
                const std::vector<cplxdb>* tn0 =
                    (static_cast<std::size_t>(s) < previous.gf_neg_tail_ks.size() &&
                     static_cast<std::size_t>(k) < previous.gf_neg_tail_ks[static_cast<std::size_t>(s)].size() &&
                     j < previous.gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)].size())
                        ? &previous.gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j]
                        : nullptr;
                const int act_out = std::max(gp.nr, gp0.nr);
                if (gp.nr == act_out && gp0.nr == act_out)
                {
                    for (int idx = 0; idx < gp.size; ++idx)
                    {
                        gp.c[idx] = (alpha * gauge_pos) * gp0.c[idx] + beta * gp.c[idx];
                        gn.c[idx] = (alpha * gauge_neg) * gn0.c[idx] + beta * gn.c[idx];
                    }
                    if (act_out < mixed->n_states)
                    {
                        auto& tp = mixed->gf_pos_tail_ks[static_cast<std::size_t>(s)]
                                                        [static_cast<std::size_t>(k)][j];
                        auto& tn = mixed->gf_neg_tail_ks[static_cast<std::size_t>(s)]
                                                        [static_cast<std::size_t>(k)][j];
                        for (std::size_t ti = 0; ti < tp.size(); ++ti)
                        {
                            const cplxdb v0p = (tp0 && ti < tp0->size()) ? (*tp0)[ti] : cplxdb(0.0, 0.0);
                            const cplxdb v0n = (tn0 && ti < tn0->size()) ? (*tn0)[ti] : cplxdb(0.0, 0.0);
                            tp[ti] = (alpha * gauge_pos) * v0p + beta * tp[ti];
                            tn[ti] = (alpha * gauge_neg) * v0n + beta * tn[ti];
                        }
                    }
                }
                else
                {
                    const int nb_full = mixed->n_states;
                    const std::vector<cplxdb>* tp1 =
                        (static_cast<std::size_t>(s) < mixed->gf_pos_tail_ks.size() &&
                         static_cast<std::size_t>(k) < mixed->gf_pos_tail_ks[static_cast<std::size_t>(s)].size() &&
                         j < mixed->gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)].size())
                            ? &mixed->gf_pos_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j]
                            : nullptr;
                    const std::vector<cplxdb>* tn1 =
                        (static_cast<std::size_t>(s) < mixed->gf_neg_tail_ks.size() &&
                         static_cast<std::size_t>(k) < mixed->gf_neg_tail_ks[static_cast<std::size_t>(s)].size() &&
                         j < mixed->gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)].size())
                            ? &mixed->gf_neg_tail_ks[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)][j]
                            : nullptr;
                    const ComplexMatrix fp0 = unpack_compact_gf_block(gp0, tp0, nb_full);
                    const ComplexMatrix fp1 = unpack_compact_gf_block(gp, tp1, nb_full);
                    const ComplexMatrix fn0 = unpack_compact_gf_block(gn0, tn0, nb_full);
                    const ComplexMatrix fn1 = unpack_compact_gf_block(gn, tn1, nb_full);
                    ComplexMatrix mp(act_out, act_out);
                    ComplexMatrix mn(act_out, act_out);
                    for (int r = 0; r < act_out; ++r)
                        for (int c = 0; c < act_out; ++c)
                        {
                            mp(r, c) = (alpha * gauge_pos) * fp0(r, c) + beta * fp1(r, c);
                            mn(r, c) = (alpha * gauge_neg) * fn0(r, c) + beta * fn1(r, c);
                        }
                    gp = std::move(mp);
                    gn = std::move(mn);
                    if (act_out < nb_full)
                    {
                        if (mixed->gf_pos_tail_ks.empty())
                        {
                            mixed->gf_pos_tail_ks.assign(
                                static_cast<std::size_t>(mixed->n_spins),
                                std::vector<std::vector<std::vector<cplxdb>>>(
                                    static_cast<std::size_t>(mixed->n_kpoints),
                                    std::vector<std::vector<cplxdb>>(mixed->time_nodes.size())));
                            mixed->gf_neg_tail_ks.assign(
                                static_cast<std::size_t>(mixed->n_spins),
                                std::vector<std::vector<std::vector<cplxdb>>>(
                                    static_cast<std::size_t>(mixed->n_kpoints),
                                    std::vector<std::vector<cplxdb>>(mixed->time_nodes.size())));
                        }
                        auto& tp = mixed->gf_pos_tail_ks[static_cast<std::size_t>(s)]
                                                        [static_cast<std::size_t>(k)][j];
                        auto& tn = mixed->gf_neg_tail_ks[static_cast<std::size_t>(s)]
                                                        [static_cast<std::size_t>(k)][j];
                        tp.resize(static_cast<std::size_t>(nb_full - act_out));
                        tn.resize(static_cast<std::size_t>(nb_full - act_out));
                        for (int b = act_out; b < nb_full; ++b)
                        {
                            tp[static_cast<std::size_t>(b - act_out)] =
                                (alpha * gauge_pos) * fp0(b, b) + beta * fp1(b, b);
                            tn[static_cast<std::size_t>(b - act_out)] =
                                (alpha * gauge_neg) * fn0(b, b) + beta * fn1(b, b);
                        }
                    }
                }
            }
        }
    }
    mixed->chemical_potential_ha = candidate.chemical_potential_ha;
    mixed->electron_count = alpha * previous.electron_count + beta * candidate.electron_count;
    return mixed;
}

void mix_self_energy_linear(
    const SpinKMatrixMap& prev_h_hf,
    const SpinKFrequencyMatrixMap& prev_sigma_c,
    const SpinKMatrixMap& raw_h_hf,
    const SpinKFrequencyMatrixMap& raw_sigma_c,
    const double beta,
    SpinKMatrixMap& mixed_h_hf,
    SpinKFrequencyMatrixMap& mixed_sigma_c)
{
    mixed_h_hf.clear();
    mixed_sigma_c.clear();
    const double alpha = 1.0 - beta;
    for (const auto& [s, by_k] : raw_h_hf)
    {
        for (const auto& [k, h_raw] : by_k)
        {
            const auto& h_prev = prev_h_hf.at(s).at(k);
            Matz hm(h_raw.nr(), h_raw.nc(), MAJOR::ROW);
            for (int r = 0; r < hm.nr(); ++r)
                for (int c = 0; c < hm.nc(); ++c)
                    hm(r, c) = alpha * h_prev(r, c) + beta * h_raw(r, c);
            mixed_h_hf[s].emplace(k, std::move(hm));

            for (const auto& [freq, sc_raw] : raw_sigma_c.at(s).at(k))
            {
                const auto& sc_prev = prev_sigma_c.at(s).at(k).at(freq);
                const int n_out = std::max(sc_raw.nr(), sc_prev.nr());
                Matz sm(n_out, n_out, MAJOR::ROW);
                for (int r = 0; r < n_out; ++r)
                    for (int c = 0; c < n_out; ++c)
                    {
                        const cplxdb vp = (r < sc_prev.nr() && c < sc_prev.nc())
                                              ? sc_prev(r, c)
                                              : cplxdb(0.0, 0.0);
                        const cplxdb vr = (r < sc_raw.nr() && c < sc_raw.nc())
                                              ? sc_raw(r, c)
                                              : cplxdb(0.0, 0.0);
                        sm(r, c) = alpha * vp + beta * vr;
                    }
                mixed_sigma_c[s][k].emplace(freq, std::move(sm));
            }
        }
    }
}

ScgwSelfEnergyPulayMixer::ScgwSelfEnergyPulayMixer(const double beta,
                                                   const std::size_t max_history)
    : beta_(beta), max_history_(std::max<std::size_t>(2, max_history))
{
}

void ScgwSelfEnergyPulayMixer::reset()
{
    samples_.clear();
    gram_.clear();
    last_weights_.clear();
}

std::vector<double> ScgwSelfEnergyPulayMixer::solve_weights() const
{
    const int n = static_cast<int>(samples_.size());
    std::vector<double> fallback(static_cast<std::size_t>(n), 0.0);
    if (n == 0) return fallback;
    fallback.back() = 1.0;
    if (n == 1) return fallback;

    for (int m = n; m >= 2; --m)
    {
        const int shift = n - m;
        std::vector<double> g(static_cast<std::size_t>(m * m), 0.0);
        std::vector<double> c(static_cast<std::size_t>(m), 1.0);
        double scale = 1.0e-30;
        for (int i = 0; i < m; ++i)
            scale = std::max(scale, gram_[static_cast<std::size_t>(shift + i)]
                                         [static_cast<std::size_t>(shift + i)]);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                g[static_cast<std::size_t>(i + m * j)] =
                    gram_[static_cast<std::size_t>(shift + i)][static_cast<std::size_t>(shift + j)] /
                        scale +
                    (i == j ? 1.0e-12 : 0.0);

        std::vector<int> pivots(static_cast<std::size_t>(m), 0);
        int info = 0;
        LapackConnector::gesv_f(m, 1, g.data(), m, pivots.data(), c.data(), m, info);
        const double sum = std::accumulate(c.begin(), c.end(), 0.0);
        if (info != 0 || !std::isfinite(sum) || sum <= 0.0) continue;

        bool valid = true;
        for (double& x : c)
        {
            x /= sum;
            if (!std::isfinite(x) || std::abs(x) > 15.0)
            {
                valid = false;
                break;
            }
        }
        if (valid)
        {
            std::vector<double> full(static_cast<std::size_t>(n), 0.0);
            for (int i = 0; i < m; ++i)
                full[static_cast<std::size_t>(shift + i)] = c[static_cast<std::size_t>(i)];
            return full;
        }
    }
    return fallback;
}

void ScgwSelfEnergyPulayMixer::advance(
    const SpinKMatrixMap& prev_h_hf,
    const SpinKFrequencyMatrixMap& prev_sigma_c,
    const SpinKMatrixMap& raw_h_hf,
    const SpinKFrequencyMatrixMap& raw_sigma_c,
    const std::vector<double>& freq_nodes,
    SpinKMatrixMap& out_h_hf,
    SpinKFrequencyMatrixMap& out_sigma_c,
    const SpinKMatrixMap* prev_band_h_hf,
    const SpinKFrequencyMatrixMap* prev_band_sigma_c,
    const SpinKMatrixMap* raw_band_h_hf,
    const SpinKFrequencyMatrixMap* raw_band_sigma_c,
    SpinKMatrixMap* out_band_h_hf,
    SpinKFrequencyMatrixMap* out_band_sigma_c)
{
    Sample next;
    const double alpha = 1.0 - beta_;
    std::size_t total_sigc_elems = 0;
    for (const auto& [s, by_k] : raw_h_hf)
        for (const auto& [k, _h] : by_k)
            for (double freq : freq_nodes)
                total_sigc_elems += raw_sigma_c.at(s).at(k).at(freq).size();
    const bool use_float_sigc = (total_sigc_elems > 4000000ULL);
    next.compact_float_sigc = use_float_sigc;
    if (use_float_sigc)
    {
        next.res_sigc_f.reserve(total_sigc_elems);
        next.damped_sigc_f.reserve(total_sigc_elems);
    }

    for (const auto& [s, by_k] : raw_h_hf)
    {
        for (const auto& [k, h_raw] : by_k)
        {
            const auto& h_prev = prev_h_hf.at(s).at(k);
            Matz rh(h_raw.nr(), h_raw.nc(), MAJOR::ROW);
            Matz dh(h_raw.nr(), h_raw.nc(), MAJOR::ROW);
            for (int r = 0; r < rh.nr(); ++r)
                for (int c = 0; c < rh.nc(); ++c)
                {
                    const cplxdb diff = h_raw(r, c) - h_prev(r, c);
                    rh(r, c) = diff;
                    dh(r, c) = alpha * h_prev(r, c) + beta_ * h_raw(r, c);
                }
            next.res_h[s].emplace(k, std::move(rh));
            next.damped_h[s].emplace(k, std::move(dh));

            for (double freq : freq_nodes)
            {
                const auto& sc_raw = raw_sigma_c.at(s).at(k).at(freq);
                const auto& sc_prev = prev_sigma_c.at(s).at(k).at(freq);
                const int nr = sc_raw.nr();
                const int nc = sc_raw.nc();
                if (use_float_sigc)
                {
                    for (int r = 0; r < nr; ++r)
                        for (int c = 0; c < nc; ++c)
                        {
                            const cplxdb vp = (r < sc_prev.nr() && c < sc_prev.nc())
                                                  ? sc_prev(r, c)
                                                  : cplxdb(0.0, 0.0);
                            const cplxdb vr = sc_raw(r, c);
                            const cplxdb diff = vr - vp;
                            const cplxdb damp = alpha * vp + beta_ * vr;
                            next.res_sigc_f.emplace_back(static_cast<float>(diff.real()),
                                                         static_cast<float>(diff.imag()));
                            next.damped_sigc_f.emplace_back(static_cast<float>(damp.real()),
                                                            static_cast<float>(damp.imag()));
                        }
                }
                else
                {
                    Matz rs(nr, nc, MAJOR::ROW);
                    Matz ds(nr, nc, MAJOR::ROW);
                    for (int r = 0; r < nr; ++r)
                        for (int c = 0; c < nc; ++c)
                        {
                            const cplxdb vp = (r < sc_prev.nr() && c < sc_prev.nc())
                                                  ? sc_prev(r, c)
                                                  : cplxdb(0.0, 0.0);
                            const cplxdb vr = sc_raw(r, c);
                            rs(r, c) = vr - vp;
                            ds(r, c) = alpha * vp + beta_ * vr;
                        }
                    next.res_sigc[s][k].emplace(freq, std::move(rs));
                    next.damped_sigc[s][k].emplace(freq, std::move(ds));
                }
            }
        }
    }

    const bool has_band = prev_band_h_hf && prev_band_sigma_c && raw_band_h_hf &&
                          raw_band_sigma_c && out_band_h_hf && out_band_sigma_c;
    next.has_band = has_band;
    if (has_band)
    {
        for (const auto& [s, by_k] : *raw_band_h_hf)
        {
            for (const auto& [k, h_raw] : by_k)
            {
                const auto& h_prev = prev_band_h_hf->at(s).at(k);
                Matz dh(h_raw.nr(), h_raw.nc(), MAJOR::ROW);
                for (int r = 0; r < dh.nr(); ++r)
                    for (int c = 0; c < dh.nc(); ++c)
                        dh(r, c) = alpha * h_prev(r, c) + beta_ * h_raw(r, c);
                next.damped_band_h[s].emplace(k, std::move(dh));

                for (double freq : freq_nodes)
                {
                    const auto& sc_raw = raw_band_sigma_c->at(s).at(k).at(freq);
                    const auto& sc_prev = prev_band_sigma_c->at(s).at(k).at(freq);
                    Matz ds(sc_raw.nr(), sc_raw.nc(), MAJOR::ROW);
                    for (int r = 0; r < ds.nr(); ++r)
                        for (int c = 0; c < ds.nc(); ++c)
                            ds(r, c) = alpha * sc_prev(r, c) + beta_ * sc_raw(r, c);
                    next.damped_band_sigc[s][k].emplace(freq, std::move(ds));
                }
            }
        }
    }

    const auto inner_product = [&](const Sample& a, const Sample& b) -> double
    {
        long double sum = 0.0L;
        const double w_dyn = freq_nodes.empty() ? 1.0 : 1.0 / static_cast<double>(freq_nodes.size());
        for (const auto& [s, by_k] : a.res_h)
        {
            for (const auto& [k, ah] : by_k)
            {
                const auto& bh = b.res_h.at(s).at(k);
                for (std::size_t idx = 0; idx < ah.size(); ++idx)
                    sum += std::real(std::conj(ah.ptr()[idx]) * bh.ptr()[idx]);
            }
        }
        if (a.compact_float_sigc && b.compact_float_sigc)
        {
            const std::size_t n = std::min(a.res_sigc_f.size(), b.res_sigc_f.size());
            long double dyn_sum = 0.0L;
            for (std::size_t idx = 0; idx < n; ++idx)
            {
                const auto va = a.res_sigc_f[idx];
                const auto vb = b.res_sigc_f[idx];
                dyn_sum += static_cast<long double>(va.real()) * vb.real() +
                           static_cast<long double>(va.imag()) * vb.imag();
            }
            sum += w_dyn * dyn_sum;
        }
        else if (!a.compact_float_sigc && !b.compact_float_sigc)
        {
            for (const auto& [s, by_k] : a.res_h)
                for (const auto& [k, _ah] : by_k)
                    for (double freq : freq_nodes)
                    {
                        const auto& as = a.res_sigc.at(s).at(k).at(freq);
                        const auto& bs = b.res_sigc.at(s).at(k).at(freq);
                        for (std::size_t idx = 0; idx < as.size(); ++idx)
                            sum += w_dyn * std::real(std::conj(as.ptr()[idx]) * bs.ptr()[idx]);
                    }
        }
        return static_cast<double>(sum);
    };

    const double norm2 = inner_product(next, next);
    if (!gram_.empty())
    {
        const double prev_norm2 = gram_.back().back();
        if (norm2 > 16.0 * prev_norm2)
        {
            samples_.clear();
            gram_.clear();
        }
        else if (norm2 > 2.25 * prev_norm2 && samples_.size() > 2)
        {
            samples_.pop_front();
            gram_.pop_front();
            for (auto& row : gram_) row.pop_front();
        }
    }
    if (samples_.size() >= max_history_)
    {
        samples_.pop_front();
        gram_.pop_front();
        for (auto& row : gram_) row.pop_front();
    }

    std::deque<double> row;
    for (std::size_t i = 0; i < samples_.size(); ++i)
    {
        const double val = inner_product(next, samples_[i]);
        row.push_back(val);
        gram_[i].push_back(val);
    }
    row.push_back(norm2);
    gram_.push_back(std::move(row));
    samples_.push_back(std::move(next));

    last_weights_ = solve_weights();

    out_h_hf.clear();
    out_sigma_c.clear();
    std::size_t flat_offset = 0;
    for (const auto& [s, by_k] : raw_h_hf)
    {
        for (const auto& [k, h_raw] : by_k)
        {
            Matz hm(h_raw.nr(), h_raw.nc(), MAJOR::ROW);
            for (std::size_t i = 0; i < samples_.size(); ++i)
            {
                const double ci = last_weights_[i];
                if (ci == 0.0) continue;
                const auto& dh = samples_[i].damped_h.at(s).at(k);
                for (std::size_t idx = 0; idx < hm.size(); ++idx)
                    hm.ptr()[idx] += ci * dh.ptr()[idx];
            }
            out_h_hf[s].emplace(k, std::move(hm));

            for (double freq : freq_nodes)
            {
                const auto& sc_raw = raw_sigma_c.at(s).at(k).at(freq);
                Matz sm(sc_raw.nr(), sc_raw.nc(), MAJOR::ROW);
                const std::size_t n_elem = sm.size();
                for (std::size_t i = 0; i < samples_.size(); ++i)
                {
                    const double ci = last_weights_[i];
                    if (ci == 0.0) continue;
                    if (samples_[i].compact_float_sigc)
                    {
                        const auto* src = samples_[i].damped_sigc_f.data() + flat_offset;
                        for (std::size_t idx = 0; idx < n_elem; ++idx)
                            sm.ptr()[idx] +=
                                ci * cplxdb(static_cast<double>(src[idx].real()),
                                            static_cast<double>(src[idx].imag()));
                    }
                    else
                    {
                        const auto& ds = samples_[i].damped_sigc.at(s).at(k).at(freq);
                        for (std::size_t idx = 0; idx < n_elem; ++idx)
                            sm.ptr()[idx] += ci * ds.ptr()[idx];
                    }
                }
                flat_offset += n_elem;
                out_sigma_c[s][k].emplace(freq, std::move(sm));
            }
        }
    }

    if (has_band)
    {
        out_band_h_hf->clear();
        out_band_sigma_c->clear();
        for (const auto& [s, by_k] : *raw_band_h_hf)
        {
            for (const auto& [k, h_raw] : by_k)
            {
                Matz hm(h_raw.nr(), h_raw.nc(), MAJOR::ROW);
                for (std::size_t i = 0; i < samples_.size(); ++i)
                {
                    const double ci = last_weights_[i];
                    if (ci == 0.0) continue;
                    const auto& dh = samples_[i].damped_band_h.at(s).at(k);
                    for (std::size_t idx = 0; idx < hm.size(); ++idx)
                        hm.ptr()[idx] += ci * dh.ptr()[idx];
                }
                (*out_band_h_hf)[s].emplace(k, std::move(hm));

                for (double freq : freq_nodes)
                {
                    const auto& sc_raw = raw_band_sigma_c->at(s).at(k).at(freq);
                    Matz sm(sc_raw.nr(), sc_raw.nc(), MAJOR::ROW);
                    for (std::size_t i = 0; i < samples_.size(); ++i)
                    {
                        const double ci = last_weights_[i];
                        if (ci == 0.0) continue;
                        const auto& ds = samples_[i].damped_band_sigc.at(s).at(k).at(freq);
                        for (std::size_t idx = 0; idx < sm.size(); ++idx)
                            sm.ptr()[idx] += ci * ds.ptr()[idx];
                    }
                    (*out_band_sigma_c)[s][k].emplace(freq, std::move(sm));
                }
            }
        }
    }
}

RealAxisDysonResult evaluate_real_axis_dyson(
    const MeanField& reference_mf,
    const SpinKMatrixMap& h_hf,
    const SpinKFrequencyMatrixMap& sigma_c,
    const TFGrids& tfg,
    const LibrpaOptions& opts,
    const std::vector<double>& kpoint_weights,
    const double capacity_factor,
    const double chemical_potential_ha,
    const int i_state_low,
    const int i_state_high,
    const bool compute_spectrum,
    const double spec_omega_min_ha,
    const double spec_omega_max_ha,
    const double spec_omega_step_ha,
    const double spec_eta_ha)
{
    RealAxisDysonResult result;
    const int ns = reference_mf.get_n_spins();
    const int nk = reference_mf.get_n_kpoints();
    const int nb = reference_mf.get_n_bands();
    const int low = std::max(0, i_state_low);
    const int high = std::min(nb, i_state_high);
    if (high <= low) return result;

    const auto freq_nodes = tfg.get_freq_nodes();
    const auto imagfreqs = gw_qp::make_imagfreqs(freq_nodes);
    const auto anacon_grid = gw_qp::make_gw_anacon_grid(opts, reference_mf, tfg, freq_nodes);
    const int n_params_anacon =
        opts.n_params_anacon > 0 ? opts.n_params_anacon : static_cast<int>(anacon_grid.imagfreqs.size());
    const int n_params_resample = gw_qp::gw_anacon_resample_n_params(opts);
    // For full-matrix real-axis spectral inversion, default to nfreq/2 Pade poles (matching
    // FHI-aims solve_dyson_equation_re_v2) unless n_params_anacon is explicitly configured.
    const int n_params_matrix_spec =
        opts.n_params_anacon > 0 ? opts.n_params_anacon
                                 : std::max(4, static_cast<int>(freq_nodes.size()) / 2);

    if (compute_spectrum && spec_omega_step_ha > 0.0 && spec_omega_max_ha >= spec_omega_min_ha)
    {
        const int n_om =
            static_cast<int>(std::floor((spec_omega_max_ha - spec_omega_min_ha) / spec_omega_step_ha +
                                        0.5)) +
            1;
        result.omega_grid_ha.resize(static_cast<std::size_t>(n_om));
        for (int i = 0; i < n_om; ++i)
            result.omega_grid_ha[static_cast<std::size_t>(i)] =
                spec_omega_min_ha + i * spec_omega_step_ha;
        result.dos_spectrum.assign(static_cast<std::size_t>(n_om), 0.0);
        result.k_trace_spectrum.assign(
            static_cast<std::size_t>(ns),
            std::vector<std::vector<double>>(static_cast<std::size_t>(nk),
                                             std::vector<double>(static_cast<std::size_t>(n_om), 0.0)));
    }

    ScopedSingleThreadOpenBlas blas_guard;
    const int n_sk = ns * nk;
    const int n_calc = high - low;
    result.qp_rows.resize(static_cast<std::size_t>(n_sk * n_calc));

    std::vector<double> sk_qp_vbm(static_cast<std::size_t>(n_sk),
                                  -std::numeric_limits<double>::infinity());
    std::vector<double> sk_qp_cbm(static_cast<std::size_t>(n_sk),
                                  std::numeric_limits<double>::infinity());
    std::vector<double> sk_hqp_vbm(static_cast<std::size_t>(n_sk),
                                   -std::numeric_limits<double>::infinity());
    std::vector<double> sk_hqp_cbm(static_cast<std::size_t>(n_sk),
                                   std::numeric_limits<double>::infinity());
    std::vector<double> sk_hf_vbm(static_cast<std::size_t>(n_sk),
                                  -std::numeric_limits<double>::infinity());
    std::vector<double> sk_hf_cbm(static_cast<std::size_t>(n_sk),
                                  std::numeric_limits<double>::infinity());
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(n_sk));
    const double scale_spin = 0.5 * ns * reference_mf.get_n_spinor();
    const double w0 = freq_nodes.empty() ? 1.0 : freq_nodes.front();

#pragma omp parallel for schedule(dynamic) if (n_sk > 1)
    for (int isk = 0; isk < n_sk; ++isk)
    {
        try
        {
            const int s = isk / nk;
            const int k = isk % nk;
            const double kw =
                k < static_cast<int>(kpoint_weights.size()) && kpoint_weights[static_cast<std::size_t>(k)] > 0.0
                    ? kpoint_weights[static_cast<std::size_t>(k)]
                    : (1.0 / static_cast<double>(nk));

            const ComplexMatrix h_mat = matz_to_complexmatrix(h_hf.at(s).at(k));
            std::vector<double> hf_evals;
            ComplexMatrix u_hf;
            diagonalize_hermitian(h_mat, hf_evals, u_hf);

            // Full-matrix Z_0-renormalized linearized quasiparticle Hamiltonian:
            //   H_QP(k) = mu I + Z_0^{1/2} (H_0(k) - mu I) Z_0^{1/2}
            // retaining full off-diagonal Sigma^c(k, iw_0) hybridization across bands
            // (critical for band-inverted topological materials away from TRIM points).
            std::vector<double> hqp_evals = hf_evals;
            if (!freq_nodes.empty())
            {
                const Matz& s0 = sigma_c.at(s).at(k).at(freq_nodes[0]);
                const int s0_dim = s0.nr();
                ComplexMatrix h0(nb, nb);
                ComplexMatrix z_inv(nb, nb);
                const cplxdb inv_2iw0 = cplxdb(1.0, 0.0) / cplxdb(0.0, 2.0 * w0);
                for (int r = 0; r < nb; ++r)
                    for (int c = 0; c < nb; ++c)
                    {
                        const bool in_s0 = (r < s0_dim && c < s0_dim);
                        const cplxdb s0_rc = in_s0 ? s0(r, c) : cplxdb(0.0, 0.0);
                        const cplxdb s0_cr = in_s0 ? s0(c, r) : cplxdb(0.0, 0.0);
                        h0(r, c) = h_mat(r, c) + 0.5 * (s0_rc + std::conj(s0_cr));
                        z_inv(r, c) = (r == c ? cplxdb(1.0, 0.0) : cplxdb(0.0, 0.0)) -
                                      (s0_rc - std::conj(s0_cr)) * inv_2iw0;
                    }
                std::vector<double> z_inv_evals;
                ComplexMatrix z_vecs;
                diagonalize_hermitian(z_inv, z_inv_evals, z_vecs);
                std::vector<cplxdb> z_half_vals(static_cast<std::size_t>(nb));
                for (int a = 0; a < nb; ++a)
                {
                    const double zeta = std::clamp(z_inv_evals[static_cast<std::size_t>(a)], 1.0, 10.0);
                    z_half_vals[static_cast<std::size_t>(a)] = cplxdb(1.0 / std::sqrt(zeta), 0.0);
                }
                const ComplexMatrix z_half = reconstruct_from_eigenbasis(z_vecs, z_half_vals);
                const ComplexMatrix h_qp = renormalize_qp_hamiltonian(z_half, h0, chemical_potential_ha);
                ComplexMatrix hqp_vecs;
                diagonalize_hermitian(h_qp, hqp_evals, hqp_vecs);
            }

            std::vector<ComplexMatrix> sigc_hf(freq_nodes.size(), ComplexMatrix(nb, nb));
            const ComplexMatrix u_hf_dag = transpose(u_hf, true);
            for (std::size_t l = 0; l < freq_nodes.size(); ++l)
            {
                const ComplexMatrix sc_ks =
                    matz_to_complexmatrix_padded(sigma_c.at(s).at(k).at(freq_nodes[l]), nb);
                sigc_hf[l] = u_hf_dag * sc_ks * u_hf;
            }

            // 1. Solve QP equation in the exact H_HF eigenbasis and compute Z_{nk}
            for (int b = low; b < high; ++b)
            {
                std::vector<cplxdb> sigc_diag_iw(freq_nodes.size());
                for (std::size_t l = 0; l < freq_nodes.size(); ++l)
                    sigc_diag_iw[l] = sigc_hf[l](b, b);

                const double occ =
                    std::clamp((reference_mf.get_weight()[s](k, b) * scale_spin) / kw, 0.0, 1.0);
                const double e_dft = reference_mf.get_eigenvals()[s](k, b);
                const double e_hf = hf_evals[static_cast<std::size_t>(b)];
                if (occ > 0.5)
                    sk_hf_vbm[static_cast<std::size_t>(isk)] =
                        std::max(sk_hf_vbm[static_cast<std::size_t>(isk)], e_hf);
                else
                    sk_hf_cbm[static_cast<std::size_t>(isk)] =
                        std::min(sk_hf_cbm[static_cast<std::size_t>(isk)], e_hf);

                ScgwQuasiparticleRow row;
                row.spin = s;
                row.kpoint = k;
                row.band = b;
                row.occupation = occ * capacity_factor;
                row.e_dft_ha = e_dft;
                row.e_hf_ha = e_hf;
                row.e_qp_ha = e_hf;
                row.e_hqp_ha = hqp_evals[static_cast<std::size_t>(b)];
                row.spectral_peak_ha = e_hf;

                try
                {
                    const auto ac = gw_qp::make_gw_anacon(
                        opts, n_params_anacon, n_params_resample, imagfreqs, sigc_diag_iw,
                        anacon_grid);
                    double eqp = e_hf;
                    cplxdb sigc_val{0.0, 0.0};
                    // Note: H_HF already contains e_KS - V_xc + Delta V_H + Sigma^x, so pass
                    // e_ks = e_hf, v_xc = 0, v_exx = 0, efermi = chemical_potential_ha!
                    int info = 1;
                    const bool adaptive_damp = (opts.use_qpe_adaptive_damp == LIBRPA_SWITCH_ON);
                    const bool legacy_update = (opts.use_qpe_legacy_update == LIBRPA_SWITCH_ON);
                    if (opts.option_qpe_solver == 1)
                    {
                        info = qpe_solver_pade_quasi_newton(
                            *ac, e_hf, chemical_potential_ha, 0.0, 0.0, eqp, sigc_val, 0.0,
                            opts.qpe_solver_thres, opts.qpe_solver_n_iter_max,
                            opts.qpe_solver_damp_factor, adaptive_damp);
                    }
                    else if (opts.option_qpe_solver == 2)
                    {
                        cplxdb sigc_deriv_tmp{0.0, 0.0};
                        double qp_weight_tmp = 1.0;
                        info = qpe_solver_pade_perturbative(*ac, e_hf, chemical_potential_ha, 0.0,
                                                            0.0, eqp, sigc_val, sigc_deriv_tmp,
                                                            qp_weight_tmp);
                    }
                    if (info != 0 && opts.option_qpe_solver != 2)
                    {
                        info = qpe_solver_pade_self_consistent(
                            *ac, e_hf, chemical_potential_ha, 0.0, 0.0, eqp, sigc_val, 1.0e-3,
                            opts.qpe_solver_thres, opts.qpe_solver_n_iter_max,
                            opts.qpe_solver_damp_factor, adaptive_damp, legacy_update);
                    }
                    row.solver_info = info;
                    bool accept_nonlinear_root =
                        (info == 0 || opts.override_qpe_solver_nan == LIBRPA_SWITCH_ON) &&
                        std::isfinite(eqp) && is_finite_complex(sigc_val);
                    double z_cand = 1.0;
                    if (accept_nonlinear_root)
                    {
                        const cplxdb deriv =
                            ac->get_derivative(cplxdb(eqp - chemical_potential_ha, 0.0));
                        const double denom = 1.0 - deriv.real();
                        if (std::isfinite(denom) && std::abs(denom) > 1.0e-4)
                            z_cand = 1.0 / denom;
                        else
                            accept_nonlinear_root = false;

                        // Guard high-energy continuum states against spurious Pade pole jumps
                        // across the chemical potential or unphysical residue weight Z.
                        const bool crossed_gap_down =
                            (occ < 0.5 && e_hf > chemical_potential_ha + 0.05 &&
                             eqp < chemical_potential_ha - 0.05);
                        const bool crossed_gap_up =
                            (occ > 0.5 && e_hf < chemical_potential_ha - 0.05 &&
                             eqp > chemical_potential_ha + 0.05);
                        const bool unphysical_z = (z_cand < 0.05 || z_cand > 1.25);
                        if (crossed_gap_down || crossed_gap_up || unphysical_z)
                        {
                            accept_nonlinear_root = false;
                            if (row.solver_info == 0) row.solver_info = 2;
                        }
                    }
                    if (accept_nonlinear_root)
                    {
                        row.e_qp_ha = eqp;
                        row.re_sigc_qp_ha = sigc_val.real();
                        row.im_sigc_qp_ha = sigc_val.imag();
                        row.z_factor = z_cand;
                    }
                    else
                    {
                        // Smooth pole-free static-frequency fallback for high continuum states
                        // where rational analytic continuation encounters spurious poles.
                        row.re_sigc_qp_ha = sigc_diag_iw[0].real();
                        row.im_sigc_qp_ha = 0.0;
                        row.e_qp_ha = e_hf + row.re_sigc_qp_ha;
                        row.z_factor = 1.0;
                    }
                }
                catch (...)
                {
                    row.solver_info = -1;
                }

                if (occ > 0.5)
                {
                    sk_qp_vbm[static_cast<std::size_t>(isk)] =
                        std::max(sk_qp_vbm[static_cast<std::size_t>(isk)], row.e_qp_ha);
                    sk_hqp_vbm[static_cast<std::size_t>(isk)] =
                        std::max(sk_hqp_vbm[static_cast<std::size_t>(isk)], row.e_hqp_ha);
                }
                else
                {
                    sk_qp_cbm[static_cast<std::size_t>(isk)] =
                        std::min(sk_qp_cbm[static_cast<std::size_t>(isk)], row.e_qp_ha);
                    sk_hqp_cbm[static_cast<std::size_t>(isk)] =
                        std::min(sk_hqp_cbm[static_cast<std::size_t>(isk)], row.e_hqp_ha);
                }

                result.qp_rows[static_cast<std::size_t>(isk * n_calc + (b - low))] = row;
            }

            // 2. Full-matrix real-frequency Dyson inversion (FHI-aims solve_dyson_equation_re_v2)
            //    Executed in the H_HF eigenbasis (unitarily equivalent to initial KS basis, so
            //    Tr G^R(k, w) is strictly invariant while state-resolved diagonal peaks directly
            //    track each band's spectral peak & satellite structure!).
            if (!result.omega_grid_ha.empty())
            {
                std::vector<std::unique_ptr<AnalyCont>> entry_ac(
                    static_cast<std::size_t>(nb * nb));
                std::vector<cplxdb> samples(freq_nodes.size());
                for (int r = 0; r < nb; ++r)
                {
                    for (int c = 0; c < nb; ++c)
                    {
                        double max_mag = 0.0;
                        for (std::size_t l = 0; l < freq_nodes.size(); ++l)
                        {
                            samples[l] = sigc_hf[l](r, c);
                            max_mag = std::max(max_mag, std::abs(samples[l]));
                        }
                        if (max_mag < 1.0e-11) continue;
                        try
                        {
                            entry_ac[static_cast<std::size_t>(r * nb + c)] = make_analycont(
                                opts.anacon_method, n_params_matrix_spec, imagfreqs, samples,
                                opts.anacon_ridge_lambda, opts.anacon_ridge_den_weight,
                                opts.anacon_aaa_tolerance);
                        }
                        catch (...)
                        {
                            try
                            {
                                entry_ac[static_cast<std::size_t>(r * nb + c)] =
                                    std::make_unique<AnalyContRidge>(
                                        std::min(6, static_cast<int>(freq_nodes.size())),
                                        imagfreqs, samples, 1.0e-8, 10.0);
                            }
                            catch (...)
                            {
                                entry_ac[static_cast<std::size_t>(r * nb + c)].reset();
                            }
                        }
                    }
                }

                std::vector<double> best_peak_h(static_cast<std::size_t>(n_calc), -1.0);
                std::vector<double> best_peak_e(static_cast<std::size_t>(n_calc), 0.0);
                ComplexMatrix g_inv_re(nb, nb);
                const double eta = std::max(1.0e-4, spec_eta_ha);

                for (std::size_t io = 0; io < result.omega_grid_ha.size(); ++io)
                {
                    const double omega_rel = result.omega_grid_ha[io];
                    const cplxdb z_sigc(omega_rel, std::max(0.0, opts.sf_sigc_omega_shift));
                    const cplxdb z_gf(omega_rel, eta);

                    g_inv_re.zero_out();
                    for (int r = 0; r < nb; ++r)
                    {
                        g_inv_re(r, r) = z_gf - (hf_evals[static_cast<std::size_t>(r)] -
                                                 chemical_potential_ha);
                        for (int c = 0; c < nb; ++c)
                        {
                            const auto* ac_ptr =
                                entry_ac[static_cast<std::size_t>(r * nb + c)].get();
                            if (!ac_ptr) continue;
                            try
                            {
                                const cplxdb sc_val = ac_ptr->get(z_sigc);
                                if (is_finite_complex(sc_val)) g_inv_re(r, c) -= sc_val;
                            }
                            catch (...)
                            {
                            }
                        }
                    }

                    // Causal safeguard on anti-Hermitian part of Sigma^c(w) so spurious
                    // off-axis Pade poles never produce negative spectral density A(k, w) < 0:
                    // G^{-1} = H_herm + i * Gamma, require eigenvalues of Gamma >= eta/2.
                    try
                    {
                        const double gamma_floor = 0.5 * eta;
                        bool gershgorin_risk = false;
                        for (int r = 0; r < nb && !gershgorin_risk; ++r)
                        {
                            const double diag_im = g_inv_re(r, r).imag();
                            double off_sum = 0.0;
                            for (int c = 0; c < nb; ++c)
                            {
                                if (c == r) continue;
                                const cplxdb gamma_rc =
                                    cplxdb(0.0, -0.5) * (g_inv_re(r, c) - std::conj(g_inv_re(c, r)));
                                off_sum += std::abs(gamma_rc);
                            }
                            if (diag_im - off_sum < gamma_floor) gershgorin_risk = true;
                        }
                        if (gershgorin_risk)
                        {
                            ComplexMatrix gamma_mat(nb, nb);
                            for (int r = 0; r < nb; ++r)
                                for (int c = 0; c < nb; ++c)
                                    gamma_mat(r, c) = cplxdb(0.0, -0.5) *
                                                      (g_inv_re(r, c) - std::conj(g_inv_re(c, r)));
                            std::vector<double> gamma_evals;
                            ComplexMatrix gamma_evecs;
                            diagonalize_hermitian(gamma_mat, gamma_evals, gamma_evecs);
                            if (gamma_evals.front() < gamma_floor)
                            {
                                std::vector<cplxdb> clamped(static_cast<std::size_t>(nb));
                                for (int a = 0; a < nb; ++a)
                                    clamped[static_cast<std::size_t>(a)] =
                                        cplxdb(std::max(gamma_evals[static_cast<std::size_t>(a)],
                                                        gamma_floor),
                                               0.0);
                                const ComplexMatrix gamma_psd =
                                    reconstruct_from_eigenbasis(gamma_evecs, clamped);
                                ComplexMatrix h_herm(nb, nb);
                                for (int r = 0; r < nb; ++r)
                                    for (int c = 0; c < nb; ++c)
                                        h_herm(r, c) = 0.5 * (g_inv_re(r, c) + std::conj(g_inv_re(c, r)));
                                for (int r = 0; r < nb; ++r)
                                    for (int c = 0; c < nb; ++c)
                                        g_inv_re(r, c) = h_herm(r, c) + cplxdb(0.0, 1.0) * gamma_psd(r, c);
                            }
                        }

                        const ComplexMatrix g_re = invert_complex_matrix(g_inv_re);
                        double trace_a = 0.0;
                        for (int b = 0; b < nb; ++b)
                        {
                            const double a_b = -(1.0 / PI) * g_re(b, b).imag();
                            trace_a += a_b;
                            if (b >= low && b < high && a_b > best_peak_h[static_cast<std::size_t>(b - low)])
                            {
                                best_peak_h[static_cast<std::size_t>(b - low)] = a_b;
                                best_peak_e[static_cast<std::size_t>(b - low)] =
                                    chemical_potential_ha + omega_rel;
                            }
                        }
                        result.k_trace_spectrum[static_cast<std::size_t>(s)]
                                               [static_cast<std::size_t>(k)][io] = trace_a;
                    }
                    catch (...)
                    {
                        result.k_trace_spectrum[static_cast<std::size_t>(s)]
                                               [static_cast<std::size_t>(k)][io] = 0.0;
                    }
                }

                for (int b = low; b < high; ++b)
                {
                    if (best_peak_h[static_cast<std::size_t>(b - low)] > 0.0)
                    {
                        auto& row =
                            result.qp_rows[static_cast<std::size_t>(isk * n_calc + (b - low))];
                        row.spectral_peak_ha = best_peak_e[static_cast<std::size_t>(b - low)];
                        row.spectral_peak_height = best_peak_h[static_cast<std::size_t>(b - low)];
                    }
                }
            }
        }
        catch (...)
        {
            errors[static_cast<std::size_t>(isk)] = std::current_exception();
        }
    }
    for (const auto& err : errors)
        if (err) std::rethrow_exception(err);

    double qp_vbm = -std::numeric_limits<double>::infinity();
    double qp_cbm = std::numeric_limits<double>::infinity();
    double hqp_vbm = -std::numeric_limits<double>::infinity();
    double hqp_cbm = std::numeric_limits<double>::infinity();
    double hf_vbm = -std::numeric_limits<double>::infinity();
    double hf_cbm = std::numeric_limits<double>::infinity();
    for (int isk = 0; isk < n_sk; ++isk)
    {
        qp_vbm = std::max(qp_vbm, sk_qp_vbm[static_cast<std::size_t>(isk)]);
        qp_cbm = std::min(qp_cbm, sk_qp_cbm[static_cast<std::size_t>(isk)]);
        hqp_vbm = std::max(hqp_vbm, sk_hqp_vbm[static_cast<std::size_t>(isk)]);
        hqp_cbm = std::min(hqp_cbm, sk_hqp_cbm[static_cast<std::size_t>(isk)]);
        hf_vbm = std::max(hf_vbm, sk_hf_vbm[static_cast<std::size_t>(isk)]);
        hf_cbm = std::min(hf_cbm, sk_hf_cbm[static_cast<std::size_t>(isk)]);
    }
    result.qp_vbm_ha = std::isfinite(qp_vbm) ? qp_vbm : chemical_potential_ha;
    result.qp_cbm_ha = std::isfinite(qp_cbm) ? qp_cbm : chemical_potential_ha;
    result.qp_gap_ha =
        (std::isfinite(qp_vbm) && std::isfinite(qp_cbm) && qp_cbm > qp_vbm) ? (qp_cbm - qp_vbm) : 0.0;
    result.hqp_vbm_ha = std::isfinite(hqp_vbm) ? hqp_vbm : chemical_potential_ha;
    result.hqp_cbm_ha = std::isfinite(hqp_cbm) ? hqp_cbm : chemical_potential_ha;
    result.hqp_gap_ha =
        (std::isfinite(hqp_vbm) && std::isfinite(hqp_cbm) && hqp_cbm > hqp_vbm)
            ? (hqp_cbm - hqp_vbm)
            : 0.0;
    result.hf_gap_ha =
        (std::isfinite(hf_vbm) && std::isfinite(hf_cbm) && hf_cbm > hf_vbm) ? (hf_cbm - hf_vbm) : 0.0;

    if (!result.omega_grid_ha.empty())
    {
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nk; ++k)
            {
                const double kw =
                    k < static_cast<int>(kpoint_weights.size()) &&
                            kpoint_weights[static_cast<std::size_t>(k)] > 0.0
                        ? kpoint_weights[static_cast<std::size_t>(k)]
                        : (1.0 / static_cast<double>(nk));
                for (std::size_t io = 0; io < result.omega_grid_ha.size(); ++io)
                    result.dos_spectrum[io] +=
                        capacity_factor * kw *
                        result.k_trace_spectrum[static_cast<std::size_t>(s)]
                                               [static_cast<std::size_t>(k)][io];
            }
    }
    return result;
}

void write_scgw_band_spin_tables(
    std::ostream& ks_output,
    std::ostream& hf_output,
    std::ostream& scgw_output,
    const MeanField& band_reference,
    const std::vector<Vector3_Order<double>>& kpoints,
    const RealAxisDysonResult& dyson_band,
    const int spin,
    std::ostream* hqp_output)
{
    const int nk = band_reference.get_n_kpoints();
    const int nb = band_reference.get_n_bands();

    std::vector<std::vector<const ScgwQuasiparticleRow*>> rows_by_kb(
        static_cast<std::size_t>(nk), std::vector<const ScgwQuasiparticleRow*>(static_cast<std::size_t>(nb), nullptr));
    for (const auto& r : dyson_band.qp_rows)
        if (r.spin == spin && r.kpoint >= 0 && r.kpoint < nk && r.band >= 0 && r.band < nb)
            rows_by_kb[static_cast<std::size_t>(r.kpoint)][static_cast<std::size_t>(r.band)] = &r;

    const auto write_table = [&](std::ostream& out, int mode)
    {
        out << std::fixed;
        for (int k = 0; k < nk; ++k)
        {
            const auto& kv = kpoints.at(static_cast<std::size_t>(k));
            out << std::setw(5) << (k + 1)
                << std::setw(12) << std::setprecision(7) << kv.x
                << std::setw(12) << std::setprecision(7) << kv.y
                << std::setw(12) << std::setprecision(7) << kv.z;
            for (int b = 0; b < nb; ++b)
            {
                const auto* row = rows_by_kb[static_cast<std::size_t>(k)][static_cast<std::size_t>(b)];
                const double occ = row ? row->occupation
                                       : band_reference.get_weight()[spin](k, b) * nk;
                double e_ev = band_reference.get_eigenvals()[spin](k, b) * HA2EV;
                if (row)
                {
                    if (mode == 1) e_ev = row->e_hf_ha * HA2EV;
                    else if (mode == 2) e_ev = row->e_qp_ha * HA2EV;
                    else if (mode == 3) e_ev = row->e_hqp_ha * HA2EV;
                }
                out << std::setw(9) << std::setprecision(3) << occ
                    << std::setw(14) << std::setprecision(6) << e_ev;
            }
            out << '\n';
        }
    };

    write_table(ks_output, 0);
    write_table(hf_output, 1);
    write_table(scgw_output, 2);
    if (hqp_output != nullptr) write_table(*hqp_output, 3);
}

}  // namespace librpa_int::scgw
