#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../api/hartree_input.h"
#include "../api/instance_manager.h"
#include "../core/hartree.h"
#include "../core/qsgw/fixed_basis.h"
#include "../core/qsgw/hartree_scf.h"
#include "../io/global_io.h"
#include "../mpi/global_mpi.h"
#include "librpa_compute.h"

using namespace librpa_int;

namespace
{
constexpr double two_pi = 6.283185307179586476925286766559;
constexpr int nk = 3, nao = 3, naux = 3;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

double matrix_error(const Matz& a, const Matz& b)
{
    double error = 0.0;
    for (int i = 0; i != a.nr(); ++i)
        for (int j = 0; j != a.nc(); ++j) error = std::max(error, std::abs(a(i, j) - b(i, j)));
    return error;
}

struct Fixture
{
    AtomicBasis ao{std::vector<std::size_t>{2, 1}};
    AtomicBasis aux{std::vector<std::size_t>{1, 2}};
    PeriodicBoundaryData pbc;
    Cs_LRI all_cs;
    Matz metric{naux, naux, MAJOR::COL};
    std::vector<Matz> density;

    explicit Fixture(double shift)
    {
        pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
        std::vector<double> kvecs;
        for (int k = 0; k != nk; ++k)
        {
            kvecs.push_back(two_pi * static_cast<double>(k) / nk);
            kvecs.push_back(0.0);
            kvecs.push_back(0.0);
        }
        pbc.set_kgrids_kvec(nk, 1, 1, kvecs);
        // The general PBC setter currently accepts only an unshifted mesh.
        // Supply the shifted fractional coordinates directly to exercise the
        // core adapter's twist handling without changing that public setter.
        for (auto& k : pbc.kfrac_list) k.x += shift;
        // Nonseparable, unequal atom dimensions and raw R outside the BvK box
        // distinguish endpoint transposes, phase signs and periodic image sums.
        for (int i = 0; i != 2; ++i)
            for (int j = 0; j != 2; ++j)
                for (int r = -4; r <= 4; ++r)
                {
                    RI::Tensor<double> block(
                        {aux.get_atom_nb(i), ao.get_atom_nb(i), ao.get_atom_nb(j)});
                    for (std::size_t p = 0; p != block.shape[0]; ++p)
                        for (std::size_t a = 0; a != block.shape[1]; ++a)
                            for (std::size_t b = 0; b != block.shape[2]; ++b)
                                block(p, a, b) = 0.12 *
                                                 std::sin(0.41 + 0.73 * i + 0.31 * j + 0.57 * p +
                                                          0.23 * a + 0.87 * b + 0.46 * r) /
                                                 (1.0 + r * r);
                    all_cs.data_libri[i][{j, {r, 0, 0}}] = std::move(block);
                }
        for (int p = 0; p != naux; ++p)
            for (int q = 0; q != naux; ++q)
                metric(p, q) = (p == q ? 1.3 + 0.4 * p : 0.11 * (1 + p + q));
        const double weights[nk] = {0.2, 0.3, 0.5};
        for (int k = 0; k != nk; ++k)
        {
            Matz d(nao, nao, MAJOR::COL);
            // Trace-zero signed density differences with nonzero complex
            // offdiagonal entries at every k; no time-reversal assumption.
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                {
                    const cplxdb u = std::polar(1.0 / std::sqrt(3.0), 0.39 * (k + 1) * (a - b));
                    const cplxdb v = std::polar(1.0 / std::sqrt(3.0), 0.71 * (k + 2) * (a - b));
                    d(a, b) = weights[k] * (u - v);
                }
            density.push_back(std::move(d));
        }
    }

    Cs_LRI distributed_cs(const MpiCommHandler& comm) const
    {
        Cs_LRI cs;
        int block = 0;
        for (const auto& i : all_cs.data_libri)
            for (const auto& jr : i.second)
            {
                if (block % comm.nprocs == comm.myid) cs.data_libri[i.first][jr.first] = jr.second;
                ++block;
            }
        return cs;
    }
};

// Independent finite-supercell AO oracle.  Explicitly builds an AO-pair
// product tensor, a dense four-AO ERI, contracts the real-space density, then
// Bloch-transforms the resulting operator.  No LibRI Fourier/contraction helper
// is used.  The prescribed RI C/V model is the input: this checks exact RI
// algebra and normalization, not the physical accuracy of a fitted RI basis.
std::vector<Matz> finite_supercell_reference(const Fixture& f)
{
    constexpr int n = nao * nk, m = naux * nk;
    const auto pair_index = [](int p, int a, int b) { return (p * n + a) * n + b; };
    std::vector<cplxdb> product(m * n * n, 0.0);
    const double shift = f.pbc.kfrac_list[0].x;
    for (const auto& i : f.all_cs.data_libri)
        for (const auto& jr : i.second)
        {
            const int j = jr.first.first, r = jr.first.second[0];
            const auto& c = jr.second;
            for (int cell = 0; cell != nk; ++cell)
            {
                const int other = ((cell + r) % nk + nk) % nk;
                // Finite twisted boundary condition for a shifted mesh.
                const cplxdb winding = std::polar(1.0, two_pi * shift * (r - other + cell));
                for (std::size_t p = 0; p != c.shape[0]; ++p)
                    for (std::size_t a = 0; a != c.shape[1]; ++a)
                        for (std::size_t b = 0; b != c.shape[2]; ++b)
                        {
                            const int pp = cell * naux + f.aux.get_global_index(i.first, p);
                            const int aa = cell * nao + f.ao.get_global_index(i.first, a);
                            const int bb = other * nao + f.ao.get_global_index(j, b);
                            product[pair_index(pp, aa, bb)] += winding * c(p, a, b);
                            product[pair_index(pp, bb, aa)] += std::conj(winding) * c(p, a, b);
                        }
            }
        }
    const auto eri_index = [](int a, int b, int c, int d) { return ((a * n + b) * n + c) * n + d; };
    std::vector<cplxdb> eri(n * n * n * n, 0.0);
    for (int a = 0; a != n; ++a)
        for (int b = 0; b != n; ++b)
            for (int c = 0; c != n; ++c)
                for (int d = 0; d != n; ++d)
                    for (int p = 0; p != m; ++p)
                        for (int q = 0; q != m; ++q)
                            eri[eri_index(a, b, c, d)] +=
                                product[pair_index(p, a, b)] *
                                (f.metric(p % naux, q % naux) / static_cast<double>(nk)) *
                                product[pair_index(q, c, d)];
    Matz real_density(n, n, MAJOR::ROW), h(n, n, MAJOR::ROW);
    for (int a = 0; a != n; ++a)
        for (int b = 0; b != n; ++b)
            for (int k = 0; k != nk; ++k)
                real_density(a, b) +=
                    f.density[k](a % nao, b % nao) *
                    std::polar(1.0, two_pi * f.pbc.kfrac_list[k].x * (a / nao - b / nao));
    for (int a = 0; a != n; ++a)
        for (int b = 0; b != n; ++b)
            for (int c = 0; c != n; ++c)
                for (int d = 0; d != n; ++d)
                    h(a, b) += eri[eri_index(a, b, c, d)] * real_density(d, c);
    std::vector<Matz> result;
    for (int k = 0; k != nk; ++k)
    {
        Matz hk(nao, nao, MAJOR::COL);
        for (int a = 0; a != n; ++a)
            for (int b = 0; b != n; ++b)
                hk(a % nao, b % nao) +=
                    h(a, b) *
                    std::polar(1.0 / nk, two_pi * f.pbc.kfrac_list[k].x * (b / nao - a / nao));
        result.push_back(std::move(hk));
    }
    return result;
}

// Explicit four-AO integrals between an arbitrary bra Bloch pair and each
// integration-mesh ket pair. This does not use the kernel's auxiliary charge
// or its backprojection. Physical unwrapped translations enter before forming
// the four-index integral, so folding R incorrectly changes the off-mesh oracle.
std::vector<Matz> arbitrary_k_eri_reference(const Fixture& f,
                                            const std::vector<Vector3_Order<double>>& targets)
{
    const auto pair_at = [&](const Vector3_Order<double>& k)
    {
        std::vector<cplxdb> q(naux * nao * nao, 0.0);
        for (const auto& i : f.all_cs.data_libri)
            for (const auto& jr : i.second)
            {
                const auto& c = jr.second;
                const auto& r = jr.first.second;
                const cplxdb phase =
                    std::polar(1.0, two_pi * (k.x * r[0] + k.y * r[1] + k.z * r[2]));
                for (std::size_t mu = 0; mu != c.shape[0]; ++mu)
                    for (std::size_t a = 0; a != c.shape[1]; ++a)
                        for (std::size_t b = 0; b != c.shape[2]; ++b)
                        {
                            const int p = f.aux.get_global_index(i.first, mu);
                            const int ia = f.ao.get_global_index(i.first, a);
                            const int jb = f.ao.get_global_index(jr.first.first, b);
                            q[(p * nao + ia) * nao + jb] += phase * c(mu, a, b);
                            q[(p * nao + jb) * nao + ia] += std::conj(phase) * c(mu, a, b);
                        }
            }
        return q;
    };
    std::vector<Matz> result;
    for (const auto& target : targets)
    {
        Matz h(nao, nao, MAJOR::COL);
        const auto bra = pair_at(target);
        for (int k = 0; k != nk; ++k)
        {
            const auto ket = pair_at(f.pbc.kfrac_list[k]);
            std::vector<cplxdb> eri(nao * nao * nao * nao, 0.0);
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                    for (int c = 0; c != nao; ++c)
                        for (int d = 0; d != nao; ++d)
                            for (int p = 0; p != naux; ++p)
                                for (int q = 0; q != naux; ++q)
                                    eri[((a * nao + b) * nao + c) * nao + d] +=
                                        bra[(p * nao + a) * nao + b] * f.metric(p, q) *
                                        ket[(q * nao + c) * nao + d];
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                    for (int c = 0; c != nao; ++c)
                        for (int d = 0; d != nao; ++d)
                            h(a, b) +=
                                eri[((a * nao + b) * nao + c) * nao + d] * f.density[k](d, c);
        }
        result.push_back(std::move(h));
    }
    return result;
}

void check_density(int nspin, int nspinor, bool replicated, bool kblacs)
{
    const auto& comm = global::mpi_comm_global_h;
    Dataset ds(comm.comm);
    ds.basis_wfc.set(std::vector<std::size_t>{2, 1});
    ds.mf.set(nspin, nk, 3, nao, nspinor);
    if (kblacs)
    {
        ds.scfk_blacs_ctxt.init({1, comm.nprocs}, comm.comm, nk);
        ds.desc_wfc_kb = ds.scfk_blacs_ctxt.create_array_desc(nao, 3, 1, 1);
        ds.mark_eigvecs_kpara_2d_ready();
    }
    std::vector<Matz> expected;
    for (int k = 0; k != nk; ++k)
    {
        Matz d(nao, nao, MAJOR::COL);
        for (int spin = 0; spin != nspin; ++spin)
        {
            // Empty first state and tiny later occupation expose the old EXX
            // break/cutoff; scalar capacity 2 is already in these occupations.
            const double capacity = 2.0 / (nspin * nspinor * nk);
            for (int band = 0; band != 3; ++band)
                ds.mf.get_weight()[spin](k, band) = capacity * (band == 0   ? 0.0
                                                                : band == 1 ? 0.7
                                                                            : 1e-7);
            for (int spinor = 0; spinor != nspinor; ++spinor)
            {
                ComplexMatrix full(3, nao);
                for (int band = 0; band != 3; ++band)
                    for (int a = 0; a != nao; ++a)
                        full(band, a) = std::polar(
                            1.0 / std::sqrt(3.0 * nspinor),
                            0.43 * a * (band + 1) + 0.27 * k + 0.19 * spin + 0.31 * spinor * a);
                for (int a = 0; a != nao; ++a)
                    for (int b = 0; b != nao; ++b)
                        for (int band = 0; band != 3; ++band)
                            d(a, b) += ds.mf.get_weight()[spin](k, band) * full(band, a) *
                                       std::conj(full(band, b));
                if (kblacs)
                {
                    ComplexMatrix block(ds.desc_wfc_kb.n_loc(), ds.desc_wfc_kb.m_loc());
                    for (int b = 0; b != block.nr; ++b)
                        for (int a = 0; a != block.nc; ++a)
                            block(b, a) =
                                full(ds.desc_wfc_kb.indx_l2g_c(b), ds.desc_wfc_kb.indx_l2g_r(a));
                    ds.mf.get_eigenvectors()[spin][spinor][k] = std::move(block);
                }
                else if (replicated || k % comm.nprocs == comm.myid)
                    ds.mf.get_eigenvectors()[spin][spinor][k] = std::move(full);
            }
        }
        expected.push_back(std::move(d));
    }
    const auto actual = build_hartree_density_k(ds);
    for (int k = 0; k != nk; ++k)
        require(matrix_error(actual[k], expected[k]) < 2e-14,
                "Physical Hartree density spin/occupation/ownership mismatch");
    // A frozen DFT density remains immutable when the same Dataset advances.
    for (auto& spin : ds.mf.get_eigenvectors())
        for (auto& spinor : spin.second)
            for (auto& k : spinor.second)
                for (int a = 0; a != k.second.nc; ++a)
                    for (int band = 0; band != k.second.nr; ++band)
                        k.second(band, a) *= std::polar(1.0, 0.29 * a);
    const auto live = build_hartree_density_k(ds);
    double changed = 0.0;
    for (int k = 0; k != nk; ++k)
    {
        require(matrix_error(actual[k], expected[k]) < 2e-14, "Frozen DFT Hartree density mutated");
        changed = std::max(changed, matrix_error(live[k], actual[k]));
    }
    // A distributed BLACS row may carry global AO phases differently; the
    // immutable-density check applies to all layouts, nonzero control to dense.
    if (!kblacs) require(changed > 1e-4, "Live Hartree density did not change");
}
// An even-mesh boundary needs opposite BvK images. The closed-form Hartree
// values are H(0)=1.026, H(1/2)=0.2052 and H(1/4)=their mean.
void check_owner_trials(int ns, int nc)
{
    // Three k points leave an idle owner on four ranks. Degenerate spin
    // frames, fractional occupations, a zero-weight k, and two different
    // Hamiltonians exercise reuse of rejected-trial storage.
    const auto& comm = global::mpi_comm_global_h;
    const std::vector<double> weights{0.0, 0.25, 0.75};
    const int nb = 2;
    Dataset control(comm.comm);
    control.basis_wfc.set(std::vector<std::size_t>{nao});
    MeanField ref(ns, nk, nb, nao, nc);
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            ref.get_eigenvals()[s](k, 0) = -2.0;
            ref.get_eigenvals()[s](k, 1) = 2.0;
            ref.get_weight()[s](k, 0) = 1.5 * weights[k] / (ns * nc);
            ref.get_weight()[s](k, 1) = 0;
            for (int c = 0; c < nc; ++c)
            {
                auto& w = ref.get_eigenvectors()[s][c][k];
                w.create(nb, nao);
                for (int b = 0; b < nb; ++b)
                    w(b, b) = std::polar(1.0 / std::sqrt(double(nc)), 0.3 * (c + k + s + b));
            }
        }
    qsgw::HartreeGrid fields;
    if (comm.is_root())
        for (int k = 0; k < nk; ++k)
        {
            Matz v(nao, nao, k % 2 ? MAJOR::ROW : MAJOR::COL);
            v(0, 0) = k + 1;
            v(0, 1) = {0.03 * k, 0.08};
            v(1, 0) = std::conj(v(0, 1));
            fields.emplace(k, std::move(v));
        }
    const auto projected = qsgw::project_hartree_root(fields, ref, comm);
    if (comm.is_root())
    {
        const auto expected = qsgw::project_hartree(fields, ref);
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nk; ++k)
                require(matrix_error(projected.at(s).at(k), expected.at(s).at(k)) < 2e-14,
                        "Hartree projection changed with k distribution");
        fields.at(1)(0, 0) += cplxdb(0, 0.01);
    }
    else
        require(projected.empty(), "Hartree trial matrices escaped root");
    bool invalid = false;
    try
    {
        qsgw::project_hartree_root(fields, ref, comm);
    }
    catch (const std::exception&)
    {
        invalid = true;
    }
    require(invalid, "Owner accepted a non-Hermitian Hartree potential");
    const auto nel = qsgw::physical_electron_count(ref, weights);
    MeanField live = ref;
    control.mf = ref;
    qsgw::HartreeTrial trial(ref, comm);
    qsgw::OccupationResult occ;
    qsgw::FixedBasisDiagonalizationResult expected;
    qsgw::SpinKMatrixMap h;
    for (int step = 0; step < 2; ++step)
    {
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nk; ++k)
            {
                Matz block(nb, nb, (k + step) % 2 ? MAJOR::ROW : MAJOR::COL);
                block(0, 0) = -1.0 + 0.1 * k;
                block(1, 1) = 1.0 - 0.1 * k;
                block(0, 1) = {0.07 * (k + 1), 0.2 * step - 0.08 * s};
                block(1, 0) = std::conj(block(0, 1));
                if (step == 0 && k == 1)
                {
                    block(1, 1) = block(0, 0);
                    block(0, 1) = block(1, 0) = 0;
                }
                h[s][k] = std::move(block);
            }
        expected = qsgw::diagonalize_in_reference_basis(control.mf, ref, h, &comm);
        const auto truth = qsgw::update_qsgw_occupations(control.mf, ref, weights, nel);
        const auto dense = build_hartree_density_k(control);
        const auto distributed = trial.evaluate(live, h, weights, nel, occ);
        require(std::abs(occ.gap - truth.gap) < 1e-13 &&
                    std::abs(occ.chemical_potential - truth.chemical_potential) < 1e-13 &&
                    occ.metallic == truth.metallic, "Hartree trial occupations changed");
        for (int k = 0; k < nk; ++k)
            require(matrix_error(dense[k], distributed[k]) < 2e-14, "Hartree trial density changed");
        require(live.get_eigenvals()[0](0, 0) == ref.get_eigenvals()[0](0, 0),
                "Unaccepted Hartree trial changed the live field");
    }
    const auto got = trial.publish(live);
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nk; ++k)
        {
            const auto& u = got.unitary.at(s).at(k);
            require(u.major() == h.at(s).at(k).major() &&
                        matrix_error(expected.unitary.at(s).at(k), u) < 2e-14,
                    "Accepted Hartree trial rotation changed");
            for (int b = 0; b < nb; ++b)
                require(live.get_weight()[s](k, b) == control.mf.get_weight()[s](k, b) &&
                            live.get_eigenvals()[s](k, b) == control.mf.get_eigenvals()[s](k, b),
                        "Accepted Hartree trial spectrum changed");
            for (int c = 0; c < nc; ++c)
            {
                const auto& w = live.get_eigenvectors().at(s).at(c).at(k);
                const auto& target = control.mf.get_eigenvectors().at(s).at(c).at(k);
                for (int i = 0; i < w.size; ++i)
                    require(std::abs(w.c[i] - target.c[i]) < 2e-14,
                            "Accepted Hartree trial spinor changed");
            }
        }
    if (comm.myid == comm.nprocs - 1) h.at(0).at(0)(0, 1) += 0.5;
    bool rejected = false;
    try
    {
        trial.evaluate(live, h, weights, nel, occ);
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    require(rejected, "Rank-local invalid trial was not rejected collectively");
    rejected = false;
    try
    {
        trial.publish(live);
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    require(rejected, "Rejected Hartree trial could be published");
}

void check_even_mesh(const MpiCommHandler& comm, LibrpaParallelRouting route, bool gpu)
{
    AtomicBasis basis{std::vector<std::size_t>{1}};
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
    pbc.set_kgrids_kvec(2, 1, 1, {0, 0, 0, two_pi / 2, 0, 0});
    Cs_LRI cs;
    if (comm.is_root())
        for (int r = 0; r != 2; ++r)
        {
            RI::Tensor<double> c({1, 1, 1});
            c(0, 0, 0) = r == 0 ? 0.3 : 0.2;
            cs.data_libri[0][{0, {r, 0, 0}}] = std::move(c);
        }
    Matz metric(1, 1, MAJOR::COL);
    metric(0, 0) = 2.7;
    std::vector<Matz> density;
    for (double d : {0.3, 0.4})
    {
        Matz block(1, 1, MAJOR::COL);
        block(0, 0) = d;
        density.push_back(std::move(block));
    }
    const std::vector<Vector3_Order<double>> points{{0, 0, 0}, {0.5, 0, 0}, {0.25, 0, 0}};
    const std::map<atom_t, Vector3_Order<double>> positions{{0, {0, 0, 0}}};
    for (int convention : {0, 1})
    {
        const AtomPairBvKRemap<atom_t> remap(positions, pbc.Rlist, pbc.period, pbc.latvec,
                                             convention);
        const auto result =
            compute_hartree_ao_k(basis, basis, cs, metric, pbc, density, comm, &points, remap, route, gpu);
        for (int k = 0; k != 3; ++k)
            require(std::abs(result.at(k)(0, 0) - (k == 0   ? 1.026
                                                   : k == 1 ? 0.2052
                                                            : 0.6156)) < 2e-12,
                    "Even-mesh Hartree BvK boundary differs from closed form");
    }
}

void check_strict_2d_hartree_api(const MpiCommHandler& comm, LibrpaParallelRouting route, bool gpu)
{
    Fixture fixture(0.0);
    LibrpaHandler* handler = librpa_create_handler(comm.comm);
    try
    {
        auto ds = api::get_dataset_instance(handler);
        ds->basis_wfc = fixture.ao;
        ds->basis_aux = fixture.aux;
        ds->pbc = fixture.pbc;
        ds->basis_convention.bloch_ratom = 0;
        ds->atoms.set(std::vector<int>{0, 1},
                      std::vector<coord_t>{{0.0, 0.0, 0.0}, {0.25, 0.0, 0.0}});
        ds->mf.set(1, nk, nao, nao, 1);
        ds->mf.get_efermi() = 0.0;
        for (int k = 0; k != nk; ++k)
        {
            for (int b = 0; b != nao; ++b)
            {
                ds->mf.get_eigenvals()[0](k, b) = b == 0 ? -0.5 : 0.5 + 0.1 * b;
                ds->mf.get_weight()[0](k, b) = b == 0 ? 2.0 / nk : 0.0;
            }
            ComplexMatrix wfc(nao, nao);
            for (int b = 0; b != nao; ++b)
                for (int a = 0; a != nao; ++a)
                    wfc(b, a) = std::polar(1.0 / std::sqrt(double(nao)),
                                           0.37 * (a + 1) * (b + 1) + 0.21 * k);
            ds->mf.get_eigenvectors()[0][0][k] = std::move(wfc);
        }
        ds->cs_data = fixture.distributed_cs(comm);
        ds->cs_data.use_libri = true;
        if (comm.is_root())
        {
            for (int i = 0; i != 2; ++i)
                for (int j = i; j != 2; ++j)
                {
                    const int ni = static_cast<int>(fixture.aux.get_atom_nb(i));
                    const int nj = static_cast<int>(fixture.aux.get_atom_nb(j));
                    auto block = std::make_shared<ComplexMatrix>(ni, nj);
                    for (int r = 0; r != ni; ++r)
                        for (int c = 0; c != nj; ++c)
                            (*block)(r, c) = fixture.metric(fixture.aux.get_global_index(i, r),
                                                            fixture.aux.get_global_index(j, c));
                    ds->vq[i][j][fixture.pbc.klist[0]] = std::move(block);
                }
        }
        LibrpaOptions opts;
        librpa_init_options(&opts);
        opts.parallel_routing = route;
        opts.use_gpu = gpu ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
        opts.use_shrink_abfs = LIBRPA_SWITCH_OFF;
        opts.use_2d_dielectric = LIBRPA_SWITCH_OFF;
        const std::vector<int> kpts = {0, 1, 2};
        std::vector<double> re_3d(nk * nao * nao, 0.0), im_3d(nk * nao * nao, 0.0);
        std::vector<double> re_2d(nk * nao * nao, 0.0), im_2d(nk * nao * nao, 0.0);
        librpa_compute_hartree_ao(handler, &opts, nk, kpts.data(), nao, re_3d.data(), im_3d.data());
        opts.use_2d_dielectric = LIBRPA_SWITCH_ON;
        librpa_compute_hartree_ao(handler, &opts, nk, kpts.data(), nao, re_2d.data(), im_2d.data());
        double diff = 0.0, norm = 0.0;
        for (std::size_t idx = 0; idx != re_3d.size(); ++idx)
        {
            const cplxdb v3(re_3d[idx], im_3d[idx]), v2(re_2d[idx], im_2d[idx]);
            diff = std::max(diff, std::abs(v2 - v3));
            norm = std::max(norm, std::abs(v3));
        }
        require(norm > 1e-6, "2D Hartree API control produced an accidentally zero operator");
        require(diff < 1e-14, "2D Hartree API differed from 3D bare supercell Hartree");

        LibrpaQsgwControls controls;
        librpa_init_qsgw_controls(&controls);
        controls.update_hartree = 1;
        controls.hartree_inner = 1;
        controls.mixer = "pulay";
        controls.mixing_beta = 0.8;
        opts.replace_w_head = LIBRPA_SWITCH_OFF;
        LibrpaQsgwTask* task = librpa_create_qsgw_task(handler, &opts, &controls);
        try
        {
            librpa_prepare_qsgw_task(task);
        }
        catch (...)
        {
            librpa_delete_qsgw_task(task);
            throw;
        }
        librpa_delete_qsgw_task(task);
    }
    catch (...)
    {
        librpa_destroy_handler(handler);
        throw;
    }
    librpa_destroy_handler(handler);
}

}  // namespace

int main(int argc, char** argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);
    int failure = 0;
    try
    {
        const auto& comm = global::mpi_comm_global_h;
        const bool gpu = argc > 2 && std::string(argv[2]) == "--gpu";
        const auto route = argc > 1 && std::string(argv[1]) == "--gdla" ?
                               LIBRPA_ROUTING_LIBGDLA : LIBRPA_ROUTING_LIBRI;
        check_even_mesh(comm, route, gpu);
        check_strict_2d_hartree_api(comm, route, gpu);
        double error = 0.0;
        for (double shift : {0.0, 1.0 / 6.0})
        {
            Fixture fixture(shift);
            const auto reference = finite_supercell_reference(fixture);
            const auto cs = fixture.distributed_cs(comm);
            const auto actual = compute_hartree_ao_k(fixture.ao, fixture.aux, cs, fixture.metric,
                                                     fixture.pbc, fixture.density, comm, nullptr, {}, route, gpu);
            double norm = 0.0;
            for (int k = 0; k != nk; ++k)
            {
                error = std::max(error, matrix_error(actual.at(k), reference[k]));
                for (std::size_t n = 0; n != reference[k].size(); ++n)
                    norm = std::max(norm, std::abs(reference[k].ptr()[n]));
            }
            require(norm > 1e-4, "Hartree oracle fixture is accidentally zero");
            require(error < 2e-12, "Hartree differs from finite-supercell AO ERI oracle");
            if (shift == 0.0)
            {
                const auto kernel = prepare_qsgw_hartree(fixture.ao, fixture.aux, fixture.all_cs,
                                                         fixture.metric, fixture.pbc, comm, gpu);
                require(static_cast<bool>(kernel),
                        "Packed QSGW Hartree kernel failed to prepare on unshifted mesh");
                const auto packed = kernel(fixture.density);
                if (comm.is_root())
                {
                    double packed_error = 0.0;
                    for (int k = 0; k != nk; ++k)
                        packed_error = std::max(packed_error, matrix_error(packed.at(k), reference[k]));
                    require(packed_error < 2e-12,
                            "Packed real-space Hartree kernel differs from AO ERI oracle");
                }
                std::vector<Matz> zero_packed;
                for (int k = 0; k != nk; ++k) zero_packed.emplace_back(nao, nao, MAJOR::COL);
                const auto packed_zero = kernel(zero_packed);
                if (comm.is_root())
                    for (int k = 0; k != nk; ++k)
                        require(matrix_error(packed_zero.at(k), zero_packed[k]) < 1e-15,
                                "Packed real-space Hartree kernel failed zero-density control");
            }
            std::vector<Vector3_Order<double>> targets = fixture.pbc.kfrac_list;
            targets.push_back({0.173, 0.0, 0.0});
            targets.push_back({-0.219, 0.0, 0.0});
            const std::map<atom_t, Vector3_Order<double>> positions{{0, {0.0, 0.0, 0.0}},
                                                                    {1, {0.25, 0.0, 0.0}}};
            double direct_difference = 0.0;
            const auto direct = arbitrary_k_eri_reference(fixture, targets);
            for (int convention : {0, 1})
            {
                const AtomPairBvKRemap<atom_t> remap(positions, fixture.pbc.Rlist,
                                                     fixture.pbc.period, fixture.pbc.latvec,
                                                     convention);
                const auto path =
                    compute_hartree_ao_k(fixture.ao, fixture.aux, cs, fixture.metric, fixture.pbc,
                                         fixture.density, comm, &targets, remap, route, gpu);
                for (std::size_t k = 0; k != targets.size(); ++k)
                {
                    // Independent three-point cardinal trigonometric interpolant
                    // of the explicit four-AO mesh oracle (not kernel output).
                    Matz expected(nao, nao, MAJOR::COL);
                    for (int mesh = 0; mesh != nk; ++mesh)
                    {
                        const double weight =
                            (1.0 + 2.0 * std::cos(two_pi * (targets[k].x -
                                                            fixture.pbc.kfrac_list[mesh].x))) /
                            nk;
                        for (int a = 0; a != nao; ++a)
                            for (int b = 0; b != nao; ++b)
                                expected(a, b) += weight * reference[mesh](a, b);
                    }
                    require(matrix_error(path.at(static_cast<int>(k)), expected) < 2e-12,
                            "Hartree path differs from finite-mesh trigonometric oracle");
                    if (k < nk)
                        require(matrix_error(path.at(static_cast<int>(k)), actual.at(k)) < 2e-12,
                                "Hartree BvK interpolation failed mesh roundtrip");
                    direct_difference = std::max(
                        direct_difference, matrix_error(path.at(static_cast<int>(k)), direct[k]));
                }
            }
            require(
                direct_difference > 1e-4,
                "Hartree control does not distinguish mesh interpolation from raw-R projection");

            std::vector<Matz> zero;
            for (int k = 0; k != nk; ++k) zero.emplace_back(nao, nao, MAJOR::COL);
            const auto zero_result = compute_hartree_ao_k(fixture.ao, fixture.aux, cs,
                                                          fixture.metric, fixture.pbc, zero, comm, nullptr, {}, route, gpu);
            for (int k = 0; k != nk; ++k)
                require(matrix_error(zero_result.at(k), zero[k]) < 1e-15,
                        "Zero Hartree feedback changed the reference");
        }
        for (const auto& spins : std::initializer_list<std::pair<int, int>>{{1, 1}, {2, 1}, {1, 2}})
        {
            check_density(spins.first, spins.second, true, false);
            check_density(spins.first, spins.second, false, false);
            check_density(spins.first, spins.second, false, true);
            check_owner_trials(spins.first, spins.second);
        }
        if (comm.is_root())
            std::cout << "HARTREE_RESULT ranks=" << comm.nprocs << " max_ao_eri_error=" << error
                      << '\n';
    }
    catch (const std::exception& e)
    {
        std::cerr << "Hartree control failed: " << e.what() << '\n';
        failure = 1;
    }
    int any_failure = 0;
    MPI_Allreduce(&failure, &any_failure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
    return any_failure;
}
