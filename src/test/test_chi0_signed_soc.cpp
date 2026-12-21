#ifdef NDEBUG
#undef NDEBUG
#endif
// Full native SOC charge response against an independent finite Lindhard sum.
// No dielectric solver, Hermitian collector, or GW continuation is used here.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <valarray>
#include <vector>

#include "../api/dataset.h"
#include "../api/dataset_helper.h"
#include "../math/utils_matrix_mpi.h"
#include "../api/instance_manager.h"
#include "../core/chi0.h"
#include "../io/global_io.h"
#include "../math/matrix_m.h"
#include "../mpi/global_mpi.h"
#include "../utils/constants.h"
#include "../utils/dev_options.h"
#include "librpa.hpp"

using namespace librpa_int;
using Complex = std::complex<double>;

namespace
{

struct Spectrum
{
    std::vector<std::vector<double>> energies;
    std::vector<Matz> vectors;
};

Spectrum make_spectrum(const int nk, const double bz, const bool rotate_spin)
{
    Spectrum result;
    Matz spin_rotation(6, 6, MAJOR::COL);
    spin_rotation.zero_out();
    const double angle = rotate_spin ? 0.71 : 0.0;
    const auto off_diagonal = std::polar(std::sin(angle / 2), 0.37);
    for (int a = 0; a != 3; ++a)
    {
        spin_rotation(a, a) = spin_rotation(a + 3, a + 3) = std::cos(angle / 2);
        spin_rotation(a, a + 3) = -std::conj(off_diagonal);
        spin_rotation(a + 3, a) = off_diagonal;
    }
    for (int k = 0; k != nk; ++k)
    {
        Matz h(6, 6, MAJOR::COL);
        h.zero_out();
        const double phase = TWO_PI * k / nk;
        for (int a = 0; a != 3; ++a)
        {
            h(a, a) = bz;
            h(a + 3, a + 3) = -bz;
            h(a, a + 3) = std::polar(1.0, -TWO_PI * a / 3);
            h(a + 3, a) = std::conj(h(a, a + 3));
            for (int s = 0; s != 2; ++s)
            {
                const int next = (a + 1) % 3;
                // The periodic case has a nonconstant occupied projector and
                // an odd-k orbital term; its q/-q responses need not coincide.
                const Complex hop{0.15 + (nk > 1 ? 0.025 * std::cos(phase) : 0.0),
                                  s == 0 ? 0.04 : -0.04};
                h(a + 3 * s, next + 3 * s) = hop;
                h(next + 3 * s, a + 3 * s) = std::conj(hop);
                if (nk > 1) h(a + 3 * s, a + 3 * s) += 0.04 * (a - 1) * std::sin(phase);
            }
        }
        h = spin_rotation * h * transpose(spin_rotation, true);
        std::vector<double> eigenvalues;
        Matz eigenvectors;
        eigsh(h, eigenvalues, eigenvectors);
        assert(eigenvalues[3] - eigenvalues[2] > 1.0);
        result.energies.push_back(std::move(eigenvalues));
        result.vectors.push_back(std::move(eigenvectors));
    }
    return result;
}

// Independent charge-vertex Lehmann sum at +iw. The backward transition has
// the opposite momentum; it is not a same-q conjugation of the forward vertex.
Matz lindhard(const Spectrum &spectrum, const int iq, const double omega, const int mesh_y = 1)
{
    const int nk = spectrum.energies.size();
    const int mesh_x = nk / mesh_y;
    Matz response(3, 3, MAJOR::COL);
    response.zero_out();
    for (int sign : {1, -1})
        for (int k = 0; k != nk; ++k)
        {
            const int target = ((k / mesh_y + sign * (iq / mesh_y) + mesh_x) % mesh_x) * mesh_y +
                               (k % mesh_y + sign * (iq % mesh_y) + mesh_y) % mesh_y;
            for (int m = 0; m != 3; ++m)
                for (int n = 3; n != 6; ++n)
                {
                    Complex vertex[3]{};
                    for (int a = 0; a != 3; ++a)
                        for (int spin = 0; spin != 2; ++spin)
                            vertex[a] += std::conj(spectrum.vectors[k](a + 3 * spin, m)) *
                                         spectrum.vectors[target](a + 3 * spin, n);
                    const double delta = spectrum.energies[target][n] - spectrum.energies[k][m];
                    for (int a = 0; a != 3; ++a)
                        for (int b = 0; b != 3; ++b)
                        {
                            const Complex amplitude = vertex[a] * std::conj(vertex[b]);
                            response(a, b) -= (sign == 1 ? amplitude : std::conj(amplitude)) /
                                              (double(nk) * Complex{delta, -sign * omega});
                        }
                }
        }
    return response;
}

Matz projection(const int rows, const double qfrac)
{
    Matz u(rows, 3, MAJOR::COL);
    // Complex orthonormal rows with an additional q-dependent column phase.
    // Rectangular cases deliberately project to two independent charge probes.
    for (int a = 0; a != rows; ++a)
        for (int b = 0; b != 3; ++b)
            u(a, b) = std::polar(1.0 / std::sqrt(3.0),
                                 TWO_PI * a * b / 3 + 0.29 * (b + 1) + 0.43 * b * qfrac);
    return u;
}

std::vector<Complex> run_case(const int natom, const int nk, const double bz,
                              const bool rotate_spin, const int shrink_mode,
                              const int naux, const bool gdla = false)
{
    assert(natom == 1 || natom == 3);
    assert(natom == 1 || naux == 3);
    assert(shrink_mode != 0 || naux == 3);
    const auto spectrum = make_spectrum(nk, bz, rotate_spin);
    Dataset ds(MPI_COMM_WORLD);
    const std::vector<std::size_t> original_basis = natom == 1
        ? std::vector<std::size_t>{3} : std::vector<std::size_t>{1, 1, 1};
    ds.basis_wfc.set(original_basis);
    AtomicBasis original_aux;
    original_aux.set(original_basis);
    ds.basis_aux.set(natom == 1 ? std::vector<std::size_t>{std::size_t(naux)} : original_basis);
    ds.mf.set(1, nk, 6, 3, 2);
    double occupied_max = -std::numeric_limits<double>::infinity();
    double empty_min = std::numeric_limits<double>::infinity();
    for (const auto &energies : spectrum.energies)
    {
        occupied_max = std::max(occupied_max, energies[2]);
        empty_min = std::min(empty_min, energies[3]);
    }
    assert(empty_min - occupied_max > 1.0);
    ds.mf.get_efermi() = 0.5 * (occupied_max + empty_min);
    ds.pbc.set_latvec_and_G({8, 0, 0, 0, 8, 0, 0, 0, 8},
                            {TWO_PI / 8, 0, 0, 0, TWO_PI / 8, 0, 0, 0, TWO_PI / 8});
    std::vector<double> kcart;
    for (int k = 0; k != nk; ++k) kcart.insert(kcart.end(), {TWO_PI * k / (8 * nk), 0, 0});
    ds.pbc.set_kgrids_kvec(nk, 1, 1, kcart);
    ds.scfk_blacs_ctxt.init(KPointBlacsProcessShape(1, ds.comm_h.nprocs, true), MPI_COMM_WORLD, nk);
    ds.desc_wfc_kb_full = ds.scfk_blacs_ctxt.create_array_desc(6, 3, 6, 3);
    ds.tfg.reset(24);
    ds.tfg.generate_minimax(0.4, 4.0);
    for (int k = 0; k != nk; ++k)
    {
        for (int spin = 0; spin != 2; ++spin)
        {
            ComplexMatrix coefficients(6, 3);
            for (int n = 0; n != 6; ++n)
                for (int a = 0; a != 3; ++a)
                    coefficients(n, a) = spectrum.vectors[k](a + 3 * spin, n);
            ds.mf.get_eigenvectors()[0][spin][k] = coefficients;
        }
        for (int n = 0; n != 6; ++n)
        {
            ds.mf.get_eigenvals()[0](k, n) = spectrum.energies[k][n];
            ds.mf.get_weight()[0](k, n) = n < 3 ? 1.0 / nk : 0.0;
        }
    }
    ds.cs_data.use_libri = true;
    if (ds.comm_h.is_root())
        for (int atom = 0; atom != natom; ++atom)
        {
            const std::size_t size = original_basis[atom];
            RI::Tensor<double> coefficients({size, size, size});
            // Two equal RI centers give the exact local density vertex.
            for (std::size_t a = 0; a != size; ++a) coefficients(a, a, a) = 0.5;
            ds.cs_data.data_libri[atom][{atom, {0, 0, 0}}] = std::move(coefficients);
        }
    Chi0 response(ds.mf, ds.basis_wfc, ds.basis_aux, ds.pbc, ds.symmetry_context,
                  ds.tfg, ds.scfk_blacs_ctxt, ds.desc_wfc_kb_full, false, false);
    response.nbands_G=-1;
    response.libri_collect_s0_chunk=0;
    response.gf_threshold = response.libri_threshold_C = response.libri_threshold_G = 0;
    // Exercise byte-chunk collection, including reversed-pair requests.
    response.libri_collect_max_bytes = natom == 3 ? 64 : 0;
    std::map<Vector3_Order<double>, ComplexMatrix> shrink;
    if (shrink_mode)
        for (const auto &q : response.active_qpoints())
        {
            const auto u = projection(naux, (ds.pbc.latvec * q).x);
            ComplexMatrix matrix(naux, 3);
            for (int a = 0; a != naux; ++a)
                for (int b = 0; b != 3; ++b) matrix(a, b) = u(a, b);
            shrink.emplace(q, std::move(matrix));
        }
    const auto ordered = response.build_ordered_soc(
        gdla ? LIBRPA_ROUTING_LIBGDLA : LIBRPA_ROUTING_LIBRI, ds.cs_data, original_aux, shrink,
        ds.blacs_h, gdla);
    assert(response.get_chi0_q().empty());

    const auto &qs = response.active_qpoints();
    const int nf = ds.tfg.get_n_grids(), nq = qs.size();
    const int elements = nf * nq * naux * naux;
    std::vector<Complex> values(elements, 0.0);
    std::vector<int> owners(elements, 0);
    for (const auto &[omega, qmap] : ordered)
        for (const auto &[q, atoms] : qmap)
        {
            const auto found = std::find(qs.begin(), qs.end(), q);
            assert(found != qs.end());
            const int f = ds.tfg.get_freq_index(omega), iq = found - qs.begin();
            for (const auto &[a, cols] : atoms)
                for (const auto &[b, matrix] : cols)
                    for (int i = 0; i != matrix.nr; ++i)
                        for (int j = 0; j != matrix.nc; ++j)
                        {
                            const int row = ds.basis_aux.get_global_index(a, i);
                            const int col = ds.basis_aux.get_global_index(b, j);
                            const int index = ((f * nq + iq) * naux + row) * naux + col;
                            values[index] += matrix(i, j);
                            ++owners[index];
                        }
        }
    MPI_Allreduce(MPI_IN_PLACE, values.data(), elements, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, ds.comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, owners.data(), elements, MPI_INT, MPI_SUM, ds.comm_h.comm);
    for (const int count : owners) assert(count == 1);
    double error = 0.0, skew = 0.0;
    for (int f = 0; f != nf; ++f)
        for (int iq = 0; iq != nq; ++iq)
        {
            const double qfrac = (ds.pbc.latvec * qs[iq]).x;
            const int qindex = (int(std::llround(nk * qfrac)) % nk + nk) % nk;
            auto exact = lindhard(spectrum, qindex, ds.tfg.get_freq_nodes()[f]);
            if (shrink_mode)
            {
                const auto u = projection(naux, qfrac);
                exact = u * exact * transpose(u, true);
            }
            for (int a = 0; a != naux; ++a)
                for (int b = 0; b != naux; ++b)
                {
                    const int index = ((f * nq + iq) * naux + a) * naux + b;
                    error = std::max(error, std::abs(values[index] - exact(a, b)));
                    assert(std::isfinite(std::abs(values[index])));
                    skew = std::max(skew, std::abs(exact(a, b) - std::conj(exact(b, a))));
                }
        }
    assert(error < 5.0e-10);
    if (bz != 0.0 && !shrink_mode) assert(skew > 1.0e-6);
    return values;
}
} // namespace

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    librpa::init_global(LIBRPA_SWITCH_OFF, "stdout", LIBRPA_SWITCH_OFF);
    const bool gdla = argc > 1 && std::string(argv[1]) == "--gpu";
    for (double bz : {0.0, 0.21})
    {
        const auto a = run_case(1, 1, bz, false, 0, 3, gdla);
        const auto b = run_case(1, 1, bz, true, 0, 3, gdla);
        for (std::size_t i = 0; i < a.size(); ++i) assert(std::abs(a[i] - b[i]) < 1.0e-10);
    }
    run_case(1, 3, 0.21, false, 0, 3, gdla);
    run_case(1, 3, 0.21, false, 1, 2, gdla);
    run_case(3, 3, 0.21, true, 0, 3, gdla);
    run_case(3, 3, 0.21, false, 1, 3, gdla);
    librpa::finalize_global();
    MPI_Finalize();
}
