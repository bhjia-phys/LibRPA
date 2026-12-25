#include "../core/meanfield_mpi.h"
#include "../core/qsgw/hamiltonian_symmetry.h"
#include "../core/qsgw/projection_target.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{

using namespace librpa_int;
using qsgw::validate_live_symmetry_state;

void require(const bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void require_rejection(Function function, const std::string& diagnostic = {})
{
    try
    {
        function();
    }
    catch (const std::exception& error)
    {
        require(diagnostic.empty() || std::string(error.what()).find(diagnostic) != std::string::npos,
                "unexpected rejection: " + std::string(error.what()));
        return;
    }
    throw std::runtime_error("invalid live symmetry state was accepted");
}

struct InversionModel
{
    PeriodicBoundaryData pbc;
    AtomicBasis basis{std::vector<std::size_t>{1, 1}};
    SymmetryContext symmetry;

    InversionModel()
    {
        pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
        basis.set_l_shells({{0}, {0}});
        symmetry.set_crystal_structure(
            pbc.latvec, pbc.G, {{0, 0}, {1, 0}},
            {{0, {0.0, 0.0, 0.0}}, {1, {0.25, 0.25, 0.25}}});
        symmetry.basis_convention = {-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL,
                                     LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M};
        SymmetryOperation inversion;
        inversion.rotation = {-1, 0, 0, 0, -1, 0, 0, 0, -1};
        inversion.translation = {0.25, 0.25, 0.25};
        inversion.use_row_convention = true;
        symmetry.set_rspace_operations({SpaceGroupSymOp::IDENTITY, inversion});
        symmetry.set_available();
    }

    SymmetryContext explicit_spin_symmetry() const
    {
        auto result = symmetry;
        SymmetrySpinOperation identity, inversion;
        inversion.spatial_id = 1;
        result.set_symmetry_spin_operations({identity, inversion}, false);
        return result;
    }

    MeanField meanfield(const double angle, const int components = 1,
                        const int spins = 1) const
    {
        MeanField result(spins, 1, 2 * components, 2, components);
        const double c = std::cos(angle), s = std::sin(angle);
        for (int spin = 0; spin < spins; ++spin)
        {
            for (int band = 0; band < 2 * components; ++band)
            {
                result.get_eigenvals()[spin](0, band) = band % 2 == 0 ? -1.0 : 1.0;
                result.get_weight()[spin](0, band) = band % 2 == 0 ? 1.0 : 0.0;
            }
            for (int component = 0; component < components; ++component)
            {
                ComplexMatrix coefficients(2 * components, 2);
                coefficients.zero_out();
                coefficients(2 * component, 0) = c;
                coefficients(2 * component, 1) = s;
                coefficients(2 * component + 1, 0) = -s;
                coefficients(2 * component + 1, 1) = c;
                result.get_eigenvectors()[spin][component][0] = std::move(coefficients);
            }
        }
        return result;
    }
};

void test_covariance_channels()
{
    const InversionModel model;
    auto state = model.meanfield(std::acos(-1.0) / 4.0, 2);
    // Complex unitary rotation within the occupied Kramers pair. An
    // individual column need not transform back to itself.
    auto &up = state.get_eigenvectors()[0][0][0];
    auto &down = state.get_eigenvectors()[0][1][0];
    for (int ao = 0; ao < 2; ++ao)
    {
        up(0, ao) = down(2, ao) = 0.5;
        up(2, ao) = down(0, ao) = {0.0, 0.5};
    }
    using Endpoints = std::vector<std::vector<std::vector<double>>>;
    const auto check = [&](const Endpoints &w = {})
    {
        validate_symmetry_band_weights(state, model.basis, model.pbc, model.symmetry, w);
    };
    check({{{1., 0., 1., 0.}}});
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    require_rejection([&] { check({{{1., 0., nan, 0.}}}); }, "non-finite magnetic endpoint");
    require_rejection([&] { check({{{1., 0., 1.}}}); }, "endpoint band count");
    require_rejection([&] { check({{}}); }, "endpoint k count");
    require_rejection([&] { check({{}, {}}); }, "endpoint spin count");
    require_rejection([&] { check({{{1., 0., 0., 0.}}}); }, "endpoint=1 (target/source bands");
    require_rejection([&] { check({{{1., 0., 0., 0.}}}); }, "antiunitary=1");
    state.get_weight()[0](0, 2) = 1.0 - 1.e-7;
    check();
    state.get_weight()[0](0, 2) = 1.0 - 3.e-7;
    require_rejection([&] { check(); }, "occupation=3e-07 (target/source bands");
    state.get_weight()[0](0, 2) = 1.0;
    state.get_eigenvals()[0](0, 2) = -0.75;
    require_rejection([&] { check(); }, "energy=0.25 (target/source bands");
    state.get_eigenvals()[0](0, 2) = -1.0;
    for (int ao = 0; ao < 2; ++ao)
    {
        up(2, ao) *= 2.0;
        down(2, ao) *= 2.0;
    }
    require_rejection([&] { check(); }, "unitarity=3 (source/source bands");
}

void test_collinear_product_reuse()
{
    const InversionModel model;
    const auto state = model.meanfield(0.0, 1, 2);
    auto ctx = model.explicit_spin_symmetry();
    ctx.kstars.resize(1);
    ctx.kstars.front().members.resize(1);
    require(!symmetry_allows_x_reuse(state, ctx), "unchecked full-grid collinear reuse");
    ctx.kstars.front().members.resize(2);
    require(symmetry_allows_x_reuse(state, ctx), "spin-preserving collinear IBZ refused");
    require(!symmetry_allows_x_reuse(model.meanfield(0.0, 2), ctx), "spinor product reuse");
    ctx.spin_operations.back().antiunitary = true;
    require(!symmetry_allows_x_reuse(state, ctx), "spin-swapping collinear reuse");
    ctx.spin_operations.pop_back();
    require(!symmetry_allows_x_reuse(state, ctx), "missing spin operation accepted");
}

void test_legacy_and_strict_numerical_frames()
{
    const InversionModel model;
    const double broken_angle = 0.31;
    const auto broken = model.meanfield(broken_angle);
    // In this orthonormal two-s-orbital model inversion exchanges the atoms.
    // H = C^T diag(-1,+1) C has H00 != H11 at this angle, independently
    // establishing that the fixture violates A^T H A = H.
    const double h00 = -std::cos(2.0 * broken_angle);
    const double h11 = std::cos(2.0 * broken_angle);
    require(std::abs(h00 - h11) > 0.1, "the negative control is inversion covariant");
    require_rejection(
        [&] { validate_symmetry_band_weights(broken, model.basis, model.pbc, model.symmetry); },
        "covariance failed");

    // The actual Task helper preserves the historical scalar full-grid path
    // without rotating or replacing its finite, complete E/C/f inputs.
    const auto before = broken;
    validate_live_symmetry_state(broken, model.basis, model.pbc, model.symmetry, false);
    for (int band = 0; band < 2; ++band)
    {
        require(broken.get_eigenvals()[0](0, band) == before.get_eigenvals()[0](0, band) &&
                    broken.get_weight()[0](0, band) == before.get_weight()[0](0, band),
                "validation changed E/f");
        for (int ao = 0; ao < 2; ++ao)
            require((*broken.find_wfc(0, 0, 0))(band, ao) ==
                        (*before.find_wfc(0, 0, 0))(band, ao),
                    "validation changed C");
    }

    const auto explicit_spin = model.explicit_spin_symmetry();
    require_rejection(
        [&] { validate_live_symmetry_state(broken, model.basis, model.pbc, explicit_spin, false); },
        "covariance failed");
    // The current mesh is full after expansion; the retained source provenance
    // must still select strict validation.
    require_rejection(
        [&] { validate_live_symmetry_state(broken, model.basis, model.pbc, model.symmetry, true); },
        "covariance failed");

    const auto covariant = model.meanfield(std::acos(-1.0) / 4.0);
    validate_symmetry_band_weights(covariant, model.basis, model.pbc, model.symmetry);
    validate_live_symmetry_state(covariant, model.basis, model.pbc, explicit_spin, false);
    validate_live_symmetry_state(covariant, model.basis, model.pbc, model.symmetry, true);

    // Spinor storage remains strict even for an implicit ordinary/grey table.
    const auto broken_spinor = model.meanfield(broken_angle, 2);
    require_rejection(
        [&]
        {
            validate_live_symmetry_state(broken_spinor, model.basis, model.pbc, model.symmetry,
                                         false);
        },
        "covariance failed");
    const auto covariant_spinor = model.meanfield(std::acos(-1.0) / 4.0, 2);
    validate_live_symmetry_state(covariant_spinor, model.basis, model.pbc, model.symmetry, false);

    // Two-channel collinear states are outside the compatibility exception too.
    const auto broken_collinear = model.meanfield(broken_angle, 1, 2);
    require_rejection(
        [&]
        {
            validate_live_symmetry_state(broken_collinear, model.basis, model.pbc, explicit_spin,
                                         false);
        },
        "covariance failed");
    require_rejection(
        [&]
        {
            validate_live_symmetry_state(broken_collinear, model.basis, model.pbc, model.symmetry,
                                         false);
        },
        "collinear spin channels");
}

void test_legacy_frame_validation_is_not_skipped()
{
    const InversionModel model;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int damaged = 0; damaged < 3; ++damaged)
    {
        auto state = model.meanfield(0.31);
        if (damaged == 0) state.get_eigenvectors()[0][0][0](0, 0) = {nan, 0.0};
        if (damaged == 1) state.get_eigenvals()[0](0, 0) = nan;
        if (damaged == 2) state.get_weight()[0](0, 0) = nan;
        require_rejection(
            [&]
            {
                validate_live_symmetry_state(state, model.basis, model.pbc, model.symmetry, false);
            },
            "non-finite");
    }

    auto incomplete = model.meanfield(0.31);
    incomplete.get_eigenvectors()[0][0].clear();
    require_rejection(
        [&]
        {
            validate_live_symmetry_state(incomplete, model.basis, model.pbc, model.symmetry, false);
        },
        "incomplete");
    auto malformed = model.meanfield(0.31);
    malformed.get_eigenvals()[0].create(1, 1);
    require_rejection(
        [&]
        {
            validate_live_symmetry_state(malformed, model.basis, model.pbc, model.symmetry, false);
        },
        "malformed");

    // A reduced source that has not been expanded cannot qualify merely because
    // expanded_from_ibz is false.
    auto reduced_grid = model.pbc;
    reduced_grid.set_period(2, 1, 1);
    reduced_grid.kfrac_list = model.pbc.kfrac_list;
    reduced_grid.klist = model.pbc.klist;
    require_rejection(
        [&]
        {
            validate_live_symmetry_state(model.meanfield(0.31), model.basis, reduced_grid,
                                         model.symmetry, false);
        });

    // Rectangular frames stay outside the legacy exception. Master supports
    // a retained frame only when its span is closed under the operations.
    MeanField rectangular(1, 1, 1, 2);
    ComplexMatrix coefficients(1, 2);
    coefficients.zero_out();
    coefficients(0, 0) = 1.0;
    rectangular.get_eigenvectors()[0][0][0] = std::move(coefficients);
    rectangular.get_eigenvals()[0](0, 0) = -1.0;
    rectangular.get_weight()[0](0, 0) = 1.0;
    require_rejection(
        [&]
        {
            validate_live_symmetry_state(rectangular, model.basis, model.pbc, model.symmetry, false);
        },
        "covariance failed");

    // Inversion exchanges the two AOs, so (1,1)/sqrt(2) spans a closed
    // one-dimensional retained space. This is a numerical positive control
    // for the retained-frame route inherited from master.
    rectangular.get_eigenvectors()[0][0][0](0, 0) = std::sqrt(0.5);
    rectangular.get_eigenvectors()[0][0][0](0, 1) = std::sqrt(0.5);
    validate_live_symmetry_state(rectangular, model.basis, model.pbc, model.symmetry, false);
}

void test_hamiltonian_symmetry_audit_and_reynolds_projection()
{
    const InversionModel model;
    const double pi = std::acos(-1.0);
    const auto ref = model.meanfield(pi / 4.0);

    // 1. Audit must reject a genuine symmetry bug BEFORE projection without modifying H.
    {
        qsgw::SpinKMatrixMap h;
        Matz block(2, 2, MAJOR::ROW);
        block(0, 0) = 0.3535;
        block(1, 1) = 0.353553;
        block(0, 1) = {5.0e-5, 1.0e-5};
        block(1, 0) = std::conj(block(0, 1));
        h[0][0] = block.copy();
        require_rejection(
            [&]
            {
                qsgw::audit_and_symmetrize_hamiltonian(h, ref, model.basis, model.pbc,
                                                       model.symmetry, 2.0e-6);
            },
            "audit failed before projection");
        require(std::abs(h[0][0](0, 1) - cplxdb(5.0e-5, 1.0e-5)) < 1.0e-15,
                "failed audit modified the input Hamiltonian");
    }

    // 2. Near-degenerate distinct irreps (Delta E = 5.3e-5 Ha = 1.44 meV):
    // microscopic cross-irrep noise passes audit and is zeroed to machine precision,
    // eliminating multi-iteration Mode-B amplification (mu ~ 28/iter).
    {
        constexpr double e0 = 0.3535;
        constexpr double de = 5.3e-5;
        constexpr double e1 = e0 + de;
        const auto run_mode_b_loop = [&](const bool project)
        {
            double h01_re = 1.0e-8;
            double h01_im = 0.5e-8;
            double max_theta = 0.0;
            for (int iter = 0; iter < 20; ++iter)
            {
                qsgw::SpinKMatrixMap h;
                Matz block(2, 2, MAJOR::ROW);
                block(0, 0) = e0;
                block(1, 1) = e1;
                block(0, 1) = {h01_re, h01_im};
                block(1, 0) = std::conj(block(0, 1));
                h[0][0] = block.copy();
                if (project)
                {
                    const auto audit = qsgw::audit_and_symmetrize_hamiltonian(
                        h, ref, model.basis, model.pbc, model.symmetry, 2.0e-6);
                    require(audit.raw_max_residual < 2.0e-6, "unexpected raw residual");
                    require(audit.projected_max_residual < 1.0e-14,
                            "projected residual did not reach machine precision");
                    require(std::abs(h[0][0](0, 0) - e0) < 1.0e-14 &&
                                std::abs(h[0][0](1, 1) - e1) < 1.0e-14,
                            "projection disturbed symmetric diagonal entries");
                    require(std::abs(h[0][0](0, 1)) < 1.0e-15,
                            "projection failed to eliminate symmetry-forbidden cross-irrep coupling");
                }
                // Mixing angle of the 2x2 Hermitian block and Mode-B induced off-diagonal
                // Vc_01 = theta * Delta_Sigma (~0.0015 Ha, amplification ~ 28x per iteration).
                const double abs_off = std::abs(h[0][0](0, 1));
                const double theta = 0.5 * std::atan2(2.0 * abs_off, de);
                max_theta = std::max(max_theta, theta);
                const double next_mag = 0.0015 * theta + 1.0e-9;
                h01_re = next_mag;
                h01_im = 0.5e-9;
            }
            return max_theta;
        };
        const double unprojected_theta = run_mode_b_loop(false);
        const double projected_theta = run_mode_b_loop(true);
        require(unprojected_theta > 0.1, "unprojected Mode-B control did not amplify");
        require(projected_theta < 1.0e-11, "projected Mode-B loop drifted");
    }

    // 3. Multi-k full-BZ star (k != -k) with antiunitary time reversal AND IBZ little group.
    {
        PeriodicBoundaryData pbc;
        pbc.set_latvec({4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0});
        const double two_pi = 2.0 * pi;
        std::vector<double> kvecs;
        for (int ik = 0; ik < 3; ++ik)
            kvecs.insert(kvecs.end(), {two_pi * ik / (4.0 * 3.0), 0.0, 0.0});
        pbc.set_kgrids_kvec(3, 1, 1, kvecs);

        AtomicBasis basis(std::vector<std::size_t>{1, 1});
        basis.set_l_shells({{0}, {0}});
        SymmetryContext sym;
        sym.set_crystal_structure(pbc.latvec, pbc.G, {{0, 0}, {1, 0}},
                                  {{0, {0.25, 0.0, 0.0}}, {1, {0.75, 0.0, 0.0}}});
        sym.basis_convention = {-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL,
                                LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M};
        SymmetryOperation inv;
        inv.rotation = {-1, 0, 0, 0, -1, 0, 0, 0, -1};
        inv.translation = {1.0, 0.0, 0.0};
        inv.use_row_convention = true;
        sym.set_rspace_operations({SpaceGroupSymOp::IDENTITY, inv});
        sym.set_available();

        const double a = 1.0 / std::sqrt(2.0);
        MeanField mf_full(1, 3, 2, 2, 1);
        qsgw::SpinKMatrixMap h_full;
        for (int ik = 0; ik < 3; ++ik)
        {
            const double e_even = -0.2 + 0.03 * std::cos(two_pi * ik / 3.0);
            const double e_odd = 0.4 + 0.03 * std::cos(two_pi * ik / 3.0);
            mf_full.get_eigenvals()[0](ik, 0) = e_even;
            mf_full.get_eigenvals()[0](ik, 1) = e_odd;
            mf_full.get_weight()[0](ik, 0) = 2.0 / 3.0;
            mf_full.get_weight()[0](ik, 1) = 0.0;
            ComplexMatrix w(2, 2);
            w(0, 0) = a;
            w(0, 1) = a;
            w(1, 0) = -a;
            w(1, 1) = a;
            mf_full.get_eigenvectors()[0][0][ik] = std::move(w);

            Matz m(2, 2, MAJOR::ROW);
            m(0, 0) = e_even + (ik == 1 ? 1.5e-7 : (ik == 2 ? -1.5e-7 : 0.0));
            m(1, 1) = e_odd;
            // Purely imaginary off-diagonal at k=1,2 is invariant under I*T (antiunitary
            // conjugation flips sign; B_{IT} = diag(1,-1) flips sign again? Check!).
            // Use tiny real+imag noise to verify exact averaging across star & little group.
            m(0, 1) = {ik == 1 ? 2.0e-7 : -1.0e-7, ik == 0 ? 1.2e-7 : 0.8e-7};
            m(1, 0) = std::conj(m(0, 1));
            h_full[0][ik] = std::move(m);
        }
        const auto audit_full = qsgw::audit_and_symmetrize_hamiltonian(
            h_full, mf_full, basis, pbc, sym, 2.0e-6);
        require(audit_full.raw_max_residual > 1.0e-7 && audit_full.raw_max_residual < 2.0e-6,
                "multi-k audit did not capture injected star splitting");
        require(audit_full.projected_max_residual < 1.0e-14,
                "multi-k projection residual exceeded machine precision");
        require(std::abs(h_full[0][1](0, 0) - h_full[0][2](0, 0)) < 1.0e-15,
                "multi-k star eigenvalues were not symmetrized");

        // IBZ subset (k=0 and k=1/3): little-group projection.
        PeriodicBoundaryData pbc_ibz = pbc;
        pbc_ibz.kfrac_list = {pbc.kfrac_list[0], pbc.kfrac_list[1]};
        pbc_ibz.klist = {pbc.klist[0], pbc.klist[1]};
        pbc_ibz.weight_k = {1.0 / 3.0, 2.0 / 3.0};
        MeanField mf_ibz(1, 2, 2, 2, 1);
        qsgw::SpinKMatrixMap h_ibz;
        for (int ik = 0; ik < 2; ++ik)
        {
            mf_ibz.get_eigenvals()[0](ik, 0) = mf_full.get_eigenvals()[0](ik, 0);
            mf_ibz.get_eigenvals()[0](ik, 1) = mf_full.get_eigenvals()[0](ik, 1);
            mf_ibz.get_weight()[0](ik, 0) = mf_full.get_weight()[0](ik, 0);
            mf_ibz.get_weight()[0](ik, 1) = 0.0;
            mf_ibz.get_eigenvectors()[0][0][ik] = mf_full.get_eigenvectors()[0][0][ik];
            Matz m(2, 2, MAJOR::ROW);
            m(0, 0) = mf_ibz.get_eigenvals()[0](ik, 0);
            m(1, 1) = mf_ibz.get_eigenvals()[0](ik, 1);
            m(0, 1) = {1.5e-7, -1.0e-7};
            m(1, 0) = std::conj(m(0, 1));
            h_ibz[0][ik] = std::move(m);
        }
        const auto audit_ibz = qsgw::audit_and_symmetrize_hamiltonian(
            h_ibz, mf_ibz, basis, pbc_ibz, sym, 2.0e-6);
        require(audit_ibz.projected_max_residual < 1.0e-14,
                "IBZ little-group projection residual exceeded machine precision");
        require(std::abs(h_ibz[0][0](0, 1)) < 1.0e-15,
                "IBZ Gamma inversion-forbidden coupling was not zeroed");
    }

    // 4. Spinor (n_spinor = 2) with antiunitary Kramers symmetry.
    {
        const auto spinor_ref = model.meanfield(pi / 4.0, 2);
        qsgw::SpinKMatrixMap h_spinor;
        Matz block(4, 4, MAJOR::ROW);
        block.zero_out();
        block(0, 0) = -1.0;
        block(2, 2) = -1.0 + 3.0e-8;
        block(1, 1) = 1.0;
        block(3, 3) = 1.0 - 2.0e-8;
        block(0, 1) = {1.5e-8, -1.0e-8};
        block(1, 0) = std::conj(block(0, 1));
        h_spinor[0][0] = block.copy();
        const auto audit = qsgw::audit_and_symmetrize_hamiltonian(
            h_spinor, spinor_ref, model.basis, model.pbc, model.symmetry, 2.0e-6);
        require(audit.projected_max_residual < 1.0e-14,
                "spinor Kramers projection residual exceeded machine precision");
        require(std::abs(h_spinor[0][0](0, 0) - h_spinor[0][0](2, 2)) < 1.0e-15,
                "spinor Kramers doublet splitting was not removed");
        require(std::abs(h_spinor[0][0](0, 1)) < 1.0e-15,
                "spinor inversion-forbidden coupling was not zeroed");

        // Large Kramers-breaking bug must be rejected before projection.
        h_spinor[0][0](2, 2) = -1.0 + 1.0e-4;
        require_rejection(
            [&]
            {
                qsgw::audit_and_symmetrize_hamiltonian(h_spinor, spinor_ref, model.basis,
                                                       model.pbc, model.symmetry, 2.0e-6);
            },
            "audit failed before projection");
    }
}

} // namespace

int main()
{
    try
    {
        test_legacy_and_strict_numerical_frames();
        test_legacy_frame_validation_is_not_skipped();
        test_collinear_product_reuse();
        test_covariance_channels();
        test_hamiltonian_symmetry_audit_and_reynolds_projection();
        const InversionModel model;
        auto ctx = model.explicit_spin_symmetry();
        const auto spinor = model.meanfield(0.0, 2);
        require(!qsgw::has_spinor_pt(spinor, ctx), "unitary inversion is not PT");
        ctx.spin_operations[1].antiunitary = true;
        require(qsgw::has_spinor_pt(spinor, ctx), "shifted inversion times T must pair spinors");
        require(!qsgw::has_spinor_pt(model.meanfield(0.0), ctx), "scalar storage has no Kramers pair");
        ctx.spin_operations[1].spin_u = {0., 1., -1., 0.};
        require(!qsgw::has_spinor_pt(spinor, ctx), "additional spin flip cancels Kramers pairing");
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "QSGW live symmetry validation controls passed\n";
    return 0;
}
