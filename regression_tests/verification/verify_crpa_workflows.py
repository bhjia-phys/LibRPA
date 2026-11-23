#!/usr/bin/env python3
"""Compare standalone, shared-GW and tracked current-HR cRPA numerically.

Reuse the bundled four-state full-BZ SOC model without another dataset archive.
Fractional response weights must give U distinct from both bare V and full W.
Two current-HR QSGW updates are compared with a one-plus-one restart and with
one/four-rank runs. A synthetic scalar two-s+p model additionally checks the
complete DMFT export in the same one/four-rank workflow. These are finite-model
controls, not material acceptance.
"""

import argparse
import json
from pathlib import Path
import re
import tarfile

import numpy as np

from verify_qsgw_restart import compare, run, stage_input


HA_TO_EV = 27.211386245988  # The bundled model and constants_choice=internal.
PDOS_GRID_EV = np.linspace(-20, 20, 201)
PDOS_SIGMA_EV = .15


def orbital_analysis(directory, data, metadata, overlap, ao_counts, shell_l, kweights):
    """Reconstruct this s-shell fixture's complete charge weights and PDOS from C/S."""
    assert np.all(shell_l == 0), shell_l
    ns, nk, nb = data["E"].shape
    nao, nspinor = int(sum(ao_counts)), metadata["n_spinor"]
    offsets = np.r_[0, np.cumsum(ao_counts)]
    ng = len(ao_counts)  # All radial s shells on one atom form one charge group.
    expected, mulliken, lowdin = [], np.empty((ns, nk, nb, ng)), np.empty((ns, nk, nb, ng))
    for k in range(nk):
        eigenvalues, eigenvectors = np.linalg.eigh(overlap[k])
        assert eigenvalues.min() > 0
        root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.conj().T
        for spin in range(ns):
            c = data["C"][spin, k].reshape(nspinor, nao, nb)
            sc = np.einsum("ij,sjb->sib", overlap[k], c)
            sqrt_sc = np.einsum("ij,sjb->sib", root, c)
            wm = np.real(c.conj() * sc).sum(axis=0)
            norm = wm.sum(axis=0)
            wl = (abs(sqrt_sc)**2).sum(axis=0) / norm
            for group in range(ng):
                mulliken[spin, k, :, group] = wm[offsets[group]:offsets[group + 1]].sum(axis=0)
                lowdin[spin, k, :, group] = wl[offsets[group]:offsets[group + 1]].sum(axis=0)
            for band in range(nb):
                for group in range(ng):
                    energy = data["E"][spin, k, band]
                    expected.append([
                        spin, k, band, group, energy * HA_TO_EV,
                        (energy - metadata["fermi_ha"]) * HA_TO_EV,
                        data["occupations"][spin, k, band], kweights[k], norm[band],
                        mulliken[spin, k, band, group], lowdin[spin, k, band, group],
                    ])
    actual = np.loadtxt(directory / "crpa_orbital_weights.dat", ndmin=2)
    np.testing.assert_allclose(actual, np.asarray(expected), rtol=0, atol=1e-10)
    # Sum every loaded pole, with k weights and no occupation/spin multiplier.
    relative_energies = (data["E"] - metadata["fermi_ha"]) * HA_TO_EV
    gaussian = np.exp(-.5 * ((PDOS_GRID_EV[None, :, None, None] -
                             relative_energies[:, None, :, :]) / PDOS_SIGMA_EV)**2)
    gaussian *= kweights[None, None, :, None] / (np.sqrt(2 * np.pi) * PDOS_SIGMA_EV)
    pm = np.einsum("sekb,skbg->seg", gaussian, mulliken)
    pl = np.einsum("sekb,skbg->seg", gaussian, lowdin)
    expected_pdos = [[spin, energy, group, pm[spin, e, group], pl[spin, e, group]]
                     for spin in range(ns) for e, energy in enumerate(PDOS_GRID_EV)
                     for group in range(ng)]
    actual_pdos = np.loadtxt(directory / "crpa_pdos.dat", ndmin=2)
    np.testing.assert_allclose(actual_pdos, np.asarray(expected_pdos), rtol=0, atol=1e-10)
    assert np.max(pl) > 1e-3, pl
    return {"orbital_Mulliken": mulliken, "orbital_Lowdin": lowdin,
            "orbital_PDOS_Mulliken": pm, "orbital_PDOS_Lowdin": pl}


def snapshot(directory):
    with np.load(directory / "crpa_model.npz") as archive:
        data = {key: archive[key].copy() for key in archive.files}
    metadata = json.loads(data["metadata_json"].tobytes().decode())
    with np.load(directory / metadata["static_file"]) as archive:
        overlap = archive["S"].copy()
        ao_counts, shell_l, kweights = (archive[key].copy()
                                       for key in ("ao_counts", "shell_l", "k_weights"))
    coefficients = data["C"]
    probabilities = np.empty_like(data["A_weights"])
    for spin in range(coefficients.shape[0]):
        for k in range(coefficients.shape[1]):
            # The cRPA model uses component-major rows, unlike native H/S/r.
            metric = np.kron(np.eye(metadata["n_spinor"]), overlap[k])
            c = coefficients[spin, k]
            norm = np.real(np.diag(c.conj().T @ metric @ c))
            phi = data["output_Phi"][spin, k]
            np.testing.assert_allclose(phi.conj().T @ metric @ phi,
                                       np.eye(phi.shape[1]), rtol=0, atol=1e-10)
            projector = phi.conj().T @ metric @ c
            np.testing.assert_allclose(projector, data["output_P"][spin, k],
                                       rtol=0, atol=1e-10)
            probabilities[spin, k] = np.sum(abs(projector)**2, axis=0) / norm
    np.testing.assert_allclose(probabilities, data["A_weights"], rtol=0, atol=1e-10)
    assert np.any((probabilities > 1e-4) & (probabilities < 1-1e-4)), probabilities
    numerical = {key: value for key, value in data.items()
                 if key in ("nu", "E", "occupations", "A_weights", "output_Phi")
                 or key.startswith(("v_", "U_", "W_"))}
    for key, value in numerical.items():
        assert np.all(np.isfinite(value)), (directory, key)
    for key in data:
        if key.startswith("U_"):
            assert np.max(abs(data[key] - data["v_" + key[2:]])) > 1e-6, key
    if (directory / "crpa_orbital_weights.dat").exists():
        numerical.update(orbital_analysis(directory, data, metadata, overlap, ao_counts,
                                          shell_l, kweights))
    return numerical


def compare_interactions(reference, actual):
    errors = {}
    assert reference.keys() == actual.keys(), (reference.keys(), actual.keys())
    # Eigenvector gauges may differ. Probabilities and local interaction tensors
    # in the transported physical frame must retain the same numerical values.
    for key in reference:
        assert reference[key].shape == actual[key].shape, key
        if key == "output_Phi":
            continue
        tolerance = (1e-10 if key in ("nu", "E", "occupations", "A_weights")
                     or key.startswith("orbital_") else 1e-10 / HA_TO_EV)
        np.testing.assert_allclose(reference[key], actual[key], rtol=0, atol=tolerance,
                                   err_msg=key)
        errors[key] = float(np.max(abs(reference[key] - actual[key])))
    return errors


def scalar_dmft_dataset(directory, complex_frame=False):
    """Generate an explicitly synthetic two-s+p scalar model, not a material.

    The isolated last p AO has zero RI vertices, so the full export must retain
    structural zeros. Complex Bloch phases distinguish P adjoints; an optional
    complex occupied/empty mixing additionally makes the spatial frame/tensor
    complex. That scalar variant breaks orbital time reversal, not spin symmetry;
    neither variant is a material. The first four AOs mix nontrivially in S/C.
    """
    directory.mkdir()
    rng = np.random.default_rng(8127)
    a = rng.normal(size=(4, 4))
    overlap = np.eye(5)
    overlap[:4, :4] += .12 * (a @ a.T)
    eigenvalues, vectors = np.linalg.eigh(overlap)
    invroot = (vectors / np.sqrt(eigenvalues)) @ vectors.T
    rotation = np.eye(5)
    rotation[:4, :4] = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    c = invroot @ rotation
    if complex_frame:
        # Mixing an excluded occupied band with an included empty band changes
        # the projected spatial frame; Bloch phases alone would leave F real.
        mixing = np.eye(5, dtype=complex)
        theta = .43
        mixing[np.ix_([0, 2], [0, 2])] = [
            [np.cos(theta), 1j * np.sin(theta)],
            [1j * np.sin(theta), np.cos(theta)],
        ]
        c = c @ mixing
    energies = np.array([-.6, -.25, .3, .55, .9])
    phases = np.array([[.23, .71, -.37, 1.1, -.62],
                       [-.41, .17, .93, -.54, .36],
                       [.57, -.83, .29, .46, -1.03]])
    coefficients = c[None] * np.exp(1j * phases[:, None, :])
    np.testing.assert_allclose(c.conj().T @ overlap @ c, np.eye(5), rtol=0, atol=1e-10)
    (directory / "basis_wfc_out").write_text("1 5 abacus\n1 5\n1 3\n0\n0\n1\n")
    (directory / "basis_aux_out").write_text("1 3 abacus\n1 3\n1 3\n0\n0\n0\n")
    lattice = np.eye(3) * 8
    reciprocal = np.eye(3) * (2 * np.pi / 8)
    kfrac = np.array([[0, 0, 0], [1/3, 0, 0], [-1/3, 0, 0]])
    structure = np.r_[lattice, reciprocal]
    (directory / "stru_out").write_text(
        "".join(" ".join(f"{v:.17e}" for v in row) + "\n" for row in structure)
        + "1\n0 0 0 1\n3 1 1\n"
        + "".join(" ".join(f"{v:.17e}" for v in row) + "\n" for row in kfrac @ reciprocal))
    bands = "3\n1\n5\n5\n0\n"
    wavefunctions = ""
    for k in range(3):
        bands += f"{k + 1} 1\n"
        bands += "".join(f"{b + 1} {2 if b < 2 else 0} {e:.17e} {e * HA_TO_EV:.17e}\n"
                         for b, e in enumerate(energies))
        wavefunctions += f"{k + 1}\n" + "".join(
            f"{z.real:.17e} {z.imag:.17e}\n" for z in coefficients[k].ravel())
    (directory / "band_out").write_text(bands)
    (directory / "KS_eigenvector_0.dat").write_text(wavefunctions)
    (directory / "vxc_out").write_text("3\n1\n5\n" + "0 0\n" * 15)
    (directory / "srs1_nao.csr").write_text(
        "STEP: 0\nMatrix Dimension of H(R): 5\nMatrix number of R: 1\n0 0 0 25\n"
        + " ".join(f"({v:.17e},0)" for v in overlap.ravel()) + "\n"
        + " ".join(str(j) for _ in range(5) for j in range(5)) + "\n0 5 10 15 20 25\n")
    cs = np.zeros((5, 5, 3))
    a = rng.normal(size=(4, 4, 3))
    cs[:4, :4] = .06 * (a + a.transpose(1, 0, 2))
    (directory / "Cs_data_0").write_text("1 1\n1 1 0 0 0 5 5 3\n" + "".join(
        f"{v:.17e}\n" for v in cs.ravel()))
    coulomb = np.array([[2., .2, .1], [.2, 1.6, -.1], [.1, -.1, 1.2]])
    assert np.linalg.eigvalsh(coulomb).min() > 0
    text = "3\n"
    for q in range(3):
        text += f"3 1 3 1 3 {q + 1} {1/3:.17e}\n"
        text += "".join(f"{v:.17e} 0\n" for v in coulomb.ravel())
    for name in ("coulomb_mat_0.txt", "coulomb_cut_0.txt"):
        (directory / name).write_text(text)


def dmft_snapshot(directory, complex_frame=False):
    """Import actual DMFT products and compare every entry with the native model."""
    with np.load(directory / "crpa_model.npz") as archive:
        data = {key: archive[key].copy() for key in archive.files}
    metadata = json.loads(data["metadata_json"].tobytes().decode())
    with np.load(directory / metadata["static_file"]) as archive:
        overlap, kweights = archive["S"].copy(), archive["k_weights"].copy()
    ns, nk, nb = data["E"].shape
    assert ns == 1 and metadata["n_spinor"] == 1
    np.testing.assert_array_equal(data["output_sites"], [[0, 0, 3]])
    np.testing.assert_array_equal(data["output_columns"], [1, 2, 3])
    np.testing.assert_array_equal(data["tensor_sites"], [[0, 0, 0]])
    bands = data["B_bands"][:data["B_offsets"][1]]
    np.testing.assert_array_equal(bands, [1, 2, 3, 4])
    for k in range(nk):
        np.testing.assert_array_equal(
            data["B_bands"][data["B_offsets"][k]:data["B_offsets"][k + 1]], bands)
    output = directory / "dmft_export/crpa"
    space = json.loads((output / "space.json").read_text())
    sites = space["correlated_atoms"]
    assert len(sites) == 1 and sites[0]["atom_id"] == sites[0]["impurity_id"] == 0
    labels = json.loads(data["output_labels_json"].tobytes().decode())
    assert sites[0]["orbitals"] == labels == ["pz", "px", "py"]
    pairs = np.loadtxt(output / "projectors.dat", ndmin=2)
    assert pairs.shape == (ns * nk * len(bands) * 3, 2)
    imported = (pairs[:, 0] + 1j * pairs[:, 1]).reshape(ns, nk, len(bands), 3)
    expected = data["output_P"][..., bands].conj().transpose(0, 1, 3, 2)
    np.testing.assert_allclose(imported, expected, rtol=0, atol=1e-10)
    assert np.max(abs(imported.imag)) > 1e-3  # Transpose without conjugation must fail.
    h, rho = np.empty((ns, nk, 3, 3), complex), np.empty((ns, nk, 3, 3), complex)
    for k in range(nk):
        s, c = overlap[k], data["C"][0, k]
        # Reconstruct the complete global sp parent before selecting p rows.
        trial = np.eye(5)[:, [0, 2, 3, 4]]
        def invroot(matrix):
            eigenvalues, vectors = np.linalg.eigh(matrix)
            assert eigenvalues.min() > 0
            return (vectors / np.sqrt(eigenvalues)) @ vectors.conj().T
        t0 = trial @ invroot(trial.conj().T @ s @ trial)
        cb = c[:, bands]
        x = cb @ cb.conj().T @ s @ t0
        parent = x @ invroot(x.conj().T @ s @ x)
        np.testing.assert_allclose(parent, data["parent_Phi"][0, k], rtol=0, atol=1e-10)
        np.testing.assert_allclose(data["output_Phi"][0, k], parent[:, 1:4],
                                   rtol=0, atol=1e-10)
        np.testing.assert_allclose(data["output_P"][0, k],
                                   data["parent_P"][0, k, 1:4], rtol=0, atol=1e-10)
        np.testing.assert_allclose(imported[0, k], cb.conj().T @ s @ parent[:, 1:4],
                                   rtol=0, atol=1e-10)
        p = imported[0, k]
        np.testing.assert_allclose(p.conj().T @ p, np.eye(3), rtol=0, atol=1e-10)
        h[0, k] = p.conj().T @ (data["E"][0, k, bands, None] * p)
        rho[0, k] = p.conj().T @ (data["occupations"][0, k, bands, None] * p)
    np.testing.assert_allclose(h, data["output_H"], rtol=0, atol=1e-10 / HA_TO_EV)
    np.testing.assert_allclose(rho, data["output_density"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.einsum("k,skab->sab", kweights, h),
                               data["output_Hlocal_0"], rtol=0, atol=1e-10 / HA_TO_EV)
    np.testing.assert_allclose(np.einsum("k,skab->sab", kweights, rho),
                               data["output_density_local_0"], rtol=0, atol=1e-10)
    assert np.max(abs(h[..., 0, 1])) > 1e-4
    assert np.max(abs(rho[..., 0, 1])) > 1e-4
    np.testing.assert_array_equal(data["continued_z"], [0])
    status = data["continued_status_0_0_0"][0]
    np.testing.assert_array_equal(status, np.zeros((3, 3, 3, 3), dtype=int))
    # Static is the continued zero query, never the first positive imaginary node.
    density_tensor = data["continued_U_0_0_0"][0] * HA_TO_EV
    assert data["nu"][0] > 0
    assert np.max(abs(density_tensor - data["U_0_0_0"][0] * HA_TO_EV)) > 1e-8
    table = np.loadtxt(output / "Uijkl_impurity0.dat", skiprows=1, ndmin=2)
    assert table.shape == (3**4, 6)
    indices = np.array(list(np.ndindex(3, 3, 3, 3)))
    np.testing.assert_array_equal(table[:, :4], indices)
    fermion = (table[:, 4] + 1j * table[:, 5]).reshape(3, 3, 3, 3)
    target = density_tensor.transpose(0, 2, 1, 3)
    np.testing.assert_allclose(fermion, target, rtol=0, atol=1e-10)
    if complex_frame:
        assert np.max(abs(target.imag)) > 1e-4  # Dropping/conjugating Im F must fail.
    zero_entries = np.any(indices == 2, axis=1)
    np.testing.assert_allclose(table[zero_entries, 4:], 0, rtol=0, atol=1e-10)
    assert np.max(abs(target - density_tensor)) > 1e-4
    intra = np.array([fermion[m, m, m, m] for m in range(3)])
    exchange = np.array([fermion[m, n, n, m] for m in range(3) for n in range(3) if m != n])
    direct = np.array([fermion[m, n, m, n] for m in range(3) for n in range(3) if m != n])
    uj = np.loadtxt(output / "UJ.dat", ndmin=2)
    assert uj.shape == (1, 3)
    np.testing.assert_allclose([intra.mean().imag, exchange.mean().imag], 0,
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(uj, [[0, intra.mean().real, exchange.mean().real]],
                               rtol=0, atol=1e-10)
    assert abs(direct.mean() - (intra.mean() - 2 * exchange.mean())) > 1e-4
    assert np.ptp(intra.real) > 1e-4  # Not a Kanamori reference in disguise.
    return {"P": imported, "H_ev": h * HA_TO_EV, "density": rho,
            "F_ev": fermion, "UJ_ev": uj}, {
        "projector_rows": len(pairs), "full_tensor_entries": len(table),
        "retained_zero_entries": int(zero_entries.sum()),
        "maximum_projector_imaginary": float(np.max(abs(imported.imag))),
        "maximum_tensor_imaginary_ev": float(np.max(abs(fermion.imag))),
        "maximum_density_to_fermion_change_ev": float(np.max(abs(target - density_tensor))),
        "maximum_static_minus_lowest_node_ev": float(np.max(abs(
            density_tensor - data["U_0_0_0"][0] * HA_TO_EV))),
        "maximum_static_status": int(status.max()),
        "non_kanamori_direct_difference_ev": float(abs(
            direct.mean() - (intra.mean() - 2 * exchange.mean()))),
    }


def run_dmft_rank(binary, mpiexec, ranks, root, template, dataset, complex_frame=False):
    name = "scalar_dmft_complex" if complex_frame else "scalar_dmft"
    directory = root / f"np{ranks}" / name
    controls = {
        "task": "crpa", "use_spinor_wfc": "false", "nfreq": "16",
        # Twelve Padé parameters amplify last-bit MPI noise in the complex
        # fixture. Ten pass the same source/holdout/spread and 1e-10 eV gates.
        "n_params_anacon": "10" if complex_frame else "12",
        "tfgrids_freq_min": "0.4", "tfgrids_freq_max": "4.0",
        "replace_w_head": "false", "option_dielect_func": "0",
        "use_fullcoul_eps": "true", "use_fullcoul_wc": "true",
        "crpa_species_labels": "X", "crpa_correlated_species": "X",
        "crpa_parent_orbitals": "sp", "crpa_output_orbitals": "p",
        "crpa_overlap_file": "srs1_nao.csr", "crpa_orbital_bands": "1 2 3 4",
        "crpa_response_mode": "orbital_weights", "crpa_output_analysis": "false",
        "crpa_output_model": "true", "crpa_output_raw": "true",
        "crpa_output_static": "true", "crpa_output_format": "dmft",
    }
    stage_input(template, dataset, directory, controls)
    run(binary, mpiexec, ranks, directory)
    return dmft_snapshot(directory / "librpa.d", complex_frame)


def crpa_states(directory):
    return {int(path.name.removeprefix("state_")): snapshot(path)
            for path in sorted((directory / "librpa.d/crpa").glob("state_*"))}


def run_rank(binary, mpiexec, ranks, root, template, dataset):
    home = root / f"np{ranks}"
    home.mkdir()
    common = {
        "g0w0_hr_unit": "Ry", "tfgrids_freq_min": "0.4", "tfgrids_freq_max": "4.0",
        "use_fullcoul_eps": "true", "use_fullcoul_wc": "true",
        "crpa_species_labels": "X", "crpa_correlated_species": "X",
        "crpa_parent_orbitals": "s", "crpa_output_orbitals": "s",
        "crpa_overlap_file": "srs1_nao.csr", "crpa_orbital_bands": "0 1 2 3",
        "crpa_response_mode": "orbital_weights", "crpa_output_analysis": "true",
        "crpa_pdos_reference": "fermi", "crpa_pdos_min_ev": "-20", "crpa_pdos_max_ev": "20",
        "crpa_pdos_step_ev": ".2", "crpa_pdos_sigma_ev": str(PDOS_SIGMA_EV),
        "crpa_output_model": "true", "crpa_output_raw": "true",
        "crpa_output_static": "false", "crpa_output_format": "npz",
    }
    standalone, shared = home / "standalone", home / "shared"
    for directory, controls in (
        (standalone, {"task": "crpa"}),
        (shared, {"task": "g0w0", "crpa_enabled": "true"}),
    ):
        stage_input(template, dataset, directory, {**common, **controls})
        run(binary, mpiexec, ranks, directory)
    alone = snapshot(standalone / "librpa.d")
    together = crpa_states(shared)
    assert set(together) == {0}, together.keys()
    for values in (alone, together[0]):
        assert {"orbital_Mulliken", "orbital_Lowdin", "orbital_PDOS_Mulliken",
                "orbital_PDOS_Lowdin"} <= values.keys()
    # The shared build intentionally returns U only; require every other result
    # key, including every site/spin tensor, rather than comparing an intersection.
    equality = compare_interactions({key: value for key, value in alone.items()
                                     if not key.startswith("W_")}, together[0])
    for key in alone:
        if key.startswith("U_"):
            assert np.max(abs(alone[key] - alone["W_" + key[2:]])) > 1e-6, key

    # cRPA's standalone all-node continuation must not inherit the GW fit count.
    continuation = []
    for count in (-1, 2):
        directory = home / f"static-nparams-{count}"
        stage_input(template, dataset, directory, {
            **common, "task": "crpa", "crpa_output_static": "true",
            "crpa_real_frequencies_ev": "1.0", "n_params_anacon": str(count),
        })
        run(binary, mpiexec, ranks, directory)
        values = np.loadtxt(directory / "librpa.d/crpa_continuation_summary.dat", ndmin=2)
        assert values.size and np.all(np.isfinite(values)), directory
        continuation.append(values)
    np.testing.assert_allclose(continuation[0], continuation[1], rtol=0, atol=1e-10)

    continuous, initial, resumed, uncoupled = (
        home / name for name in ("continuous", "initial", "resumed", "uncoupled"))
    qsgw = {
        **common, "task": "qsgw", "crpa_enabled": "true", "crpa_track_orbitals": "true",
        "qsgw_update_hartree": "false",  # Fixed-Hartree control; no bare metric in this model.
        "qsgw_headwing_velocity": "current_hr", "qsgw_output_qp": "true",
        "qsgw_write_iteration_matrices": "true", "qsgw_cut_mode": "0",
        "qsgw_checkpoint_file": "checkpoint.bin",
    }
    for directory, end in ((continuous, 2), (initial, 1), (resumed, 2), (uncoupled, 2)):
        settings = {**qsgw, "qsgw_min_iter": str(end), "qsgw_max_iter": str(end)}
        if directory == resumed:
            settings["qsgw_restart_file"] = str(initial / "librpa.d/checkpoint.bin")
        if directory == uncoupled:
            settings["crpa_enabled"] = "false"
        stage_input(template, dataset, directory, settings)
        run(binary, mpiexec, ranks, directory)
    states, restored = crpa_states(continuous), crpa_states(resumed)
    assert set(states) == {0, 1, 2}, states.keys()
    assert set(restored) == {1, 2}, restored.keys()
    restart = {state: compare_interactions(states[state], restored[state]) for state in restored}
    assert np.max(abs(states[2]["E"] - states[0]["E"])) > 1e-6
    assert np.max(abs(states[2]["A_weights"] - states[0]["A_weights"])) > 1e-6
    assert np.max(abs(states[2]["orbital_PDOS_Lowdin"] - states[0]["orbital_PDOS_Lowdin"])) > 1e-6
    return {"shared": together[0], "qsgw": states}, {
        "standalone_shared": equality, "crpa_restart": restart,
        "static_count_independence": float(np.max(abs(continuation[0] - continuation[1]))),
        "maximum_U_minus_V_ha": max(float(np.max(abs(value - alone["v_" + key[2:]])))
                                       for key, value in alone.items() if key.startswith("U_")),
        "maximum_U_minus_W_ha": max(float(np.max(abs(value - alone["W_" + key[2:]])))
                                       for key, value in alone.items() if key.startswith("U_")),
        "qsgw_weight_change": float(np.max(abs(states[2]["A_weights"] - states[0]["A_weights"]))),
        "qsgw_orbital_pdos_change_per_ev": float(np.max(abs(
            states[2]["orbital_PDOS_Lowdin"] - states[0]["orbital_PDOS_Lowdin"]))),
        "qsgw_eigenvalue_change_ha": float(np.max(abs(states[2]["E"] - states[0]["E"]))),
        "qsgw_restart": compare(continuous, resumed, 2, 2),
        "coupled_uncoupled_qsgw": compare(continuous, uncoupled, 1, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--mpiexec", default="mpirun")
    parser.add_argument("--ranks", type=int, action="append")
    args = parser.parse_args()
    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).resolve().parents[1] / "testcases/g0w0_scipy_fourstate_soc_full_native_headwing"
    with tarfile.open(fixture / "dataset.tar.gz") as archive:
        archive.extractall(root, filter="data")
    dataset = root / "dataset"
    # The fixture's H is in eV. QSGW's native baseline consumes Ry. Convert only
    # the extracted numerical values; leave the committed fixture unchanged.
    hamiltonian = dataset / "hrs1_nao.csr"
    hamiltonian.write_text(re.sub(
        r"\(([-+0-9.eE]+),([-+0-9.eE]+)\)",
        lambda match: f"({float(match[1])*2/HA_TO_EV:.17e},{float(match[2])*2/HA_TO_EV:.17e})",
        hamiltonian.read_text()))
    scalar_dataset = root / "scalar_dataset"
    scalar_dmft_dataset(scalar_dataset)
    complex_dataset = root / "scalar_dataset_complex"
    scalar_dmft_dataset(complex_dataset, complex_frame=True)
    first, first_dmft, first_complex, report = None, None, None, {}
    for ranks in args.ranks or (1, 4):
        numerical, metrics = run_rank(args.binary.resolve(), args.mpiexec, ranks, root,
                                      fixture / "librpa/librpa.in", dataset)
        dmft, metrics["scalar_dmft"] = run_dmft_rank(
            args.binary.resolve(), args.mpiexec, ranks, root,
            fixture / "librpa/librpa.in", scalar_dataset)
        complex_dmft, metrics["scalar_dmft_complex"] = run_dmft_rank(
            args.binary.resolve(), args.mpiexec, ranks, root,
            fixture / "librpa/librpa.in", complex_dataset, complex_frame=True)
        if first is None:
            first, first_dmft, first_complex = numerical, dmft, complex_dmft
        else:
            metrics["rank_comparison"] = {
                "shared": compare_interactions(first["shared"], numerical["shared"]),
                "qsgw": {state: compare_interactions(first["qsgw"][state], values)
                          for state, values in numerical["qsgw"].items()},
            }
            for name, reference, actual in (
                ("scalar_dmft", first_dmft, dmft),
                ("scalar_dmft_complex", first_complex, complex_dmft),
            ):
                metrics[name + "_rank_comparison"] = {}
                for key in reference:
                    np.testing.assert_allclose(reference[key], actual[key], rtol=0, atol=1e-10,
                                               err_msg=key)
                    metrics[name + "_rank_comparison"][key] = float(np.max(abs(
                        reference[key] - actual[key])))
        report[ranks] = metrics
        print(json.dumps({ranks: metrics}, indent=2), flush=True)
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
