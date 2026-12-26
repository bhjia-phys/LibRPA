#!/usr/bin/env python3
"""Check thermal occupation, Hartree and restart on the three-k-point H2 fixture.

The FD spectrum is constructed from the bundled KS energies for a numerical
control. It is not a self-consistent finite-temperature DFT calculation.
Requires a CPU LibRI build with Hartree, NumPy, SciPy and sparse-ir.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from verify_qsgw_restart import compare, matrices, run, stage_input

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS.parent / "utilities"))
from generate_thermal_gw_grid import generate_grid as generate_gw
from generate_thermal_rpa_grid import generate_grid as generate_response

BETA = 8.0
HA2EV = 27.211386245988


def prepare(dataset):
    bands = dataset / "band_out"
    lines = bands.read_text().splitlines()
    assert list(map(int, lines[:4])) == [3, 1, 10, 10]
    indices = [6 + 11 * k + b for k in range(3) for b in range(10)]
    energies = np.array([float(lines[i].split()[2]) for i in indices])
    # Three equal k weights, two electrons and a spin capacity of two.
    mu = brentq(lambda x: 2 * expit(BETA * (x - energies)).sum() / 3 - 2,
                -4, 4, xtol=1e-15)
    lines[4] = str(mu)
    for i, occupation in zip(indices, 2 * expit(BETA * (mu - energies))):
        fields = lines[i].split()
        fields[1] = str(occupation)
        lines[i] = " ".join(fields)
    bands.write_text("\n".join(lines) + "\n")
    (dataset / "thermal_occupation_v1.dat").write_text(
        "format thermal_occupation_v1\noccupation_model fermi_dirac\n"
        f"chemical_potential_ha {mu}\nkbt_ha {1 / BETA}\nsmearing_sigma_ry {2 / BETA}\n"
        "occupation_storage band_out_times_nk\nmax_occupation_per_band 2\n"
        "spin_channels 1\nkpoints_per_spin 3\nbands 10\n")
    gw = generate_gw(dataset / "gw.dat", BETA, 5, 8, 13, 1e-9)
    response = generate_response(dataset / "tau.dat", BETA, 7, 8, 1e-9, 1e-9)
    return gw, response


def check_state(directory, iteration, nfermion):
    out = directory / "librpa.d"
    summary = np.atleast_2d(np.loadtxt(out / "qsgw_iterations.dat"))
    row, = summary[summary[:, 0] == iteration]
    assert abs(row[6] - 2) < 1e-11
    mu = row[4] / HA2EV
    eigen = np.loadtxt(out / "qsgw_eigenvalues.dat")
    levels = {(int(r[3]), int(r[7])): r[-1] / HA2EV for r in eigen if r[0] == iteration}
    data = matrices(out / "qsgw_matrices.dat", iteration, iteration)
    occupations = {(int(key[4]), int(key[7])): value[1] for key, value in data.items()
                   if key[2] == "occupation"}
    assert levels.keys() == occupations.keys() and len(levels) == 30
    fd_error = max(abs(occupations[k] - 2 * expit(BETA * (mu - e)) / 3)
                   for k, e in levels.items())
    assert fd_error < 1e-12 and abs(sum(occupations.values()) - 2) < 1e-11
    frequencies = [value[0] for key, value in data.items() if key[2] == "sigma_c_iw"]
    assert len(frequencies) == 300 * nfermion and len(set(frequencies)) == nfermion
    for w in set(frequencies):
        label = w * BETA / np.pi
        assert w > 0 and abs(label - round(label)) < 1e-9 and round(label) % 2 == 1
    with (out / "qsgw_qp.csv").open() as source:
        roots = [r for r in csv.DictReader(source) if int(r["gw_update"]) == iteration]
    assert len(roots) == 30 and all(int(r["solver_info"]) == 0 for r in roots)
    return dict(chemical_potential_eV=float(row[4]), electron_count=float(row[6]),
                max_occupation_error=float(fd_error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--headwing", action="store_true",
                        help="rebuild the analytic head and wings from the current Hamiltonian")
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error("use at least two MPI ranks for the parallel control")
    home = args.work_dir.resolve()
    home.mkdir(parents=True, exist_ok=False)
    case = TESTS / "testcases/qsgw_abacus_H2_hartree"
    with tarfile.open(case / "dataset.tar.gz") as archive:
        archive.extractall(home, filter="data")
    gw, response = prepare(home / "dataset")
    report = dict(gw=gw, response=response)

    def execute(name, ranks, end=2, restart="none"):
        directory = home / name
        controls = dict(output_dir="librpa.d", use_gpu="false", qsgw_hartree_inner="true",
                        tfgrids_type="fd_matsubara", fn_thermal_gw_grid="gw.dat",
                        fn_thermal_tau_grid="tau.dat", nfreq=response["nfreq"],
                        ntau=response["ntau"], qsgw_min_iter=end, qsgw_max_iter=end,
                        qsgw_restart_file=restart)
        if args.headwing:
            controls.update(replace_w_head="true", option_dielect_func=3,
                            option_velocity="native", qsgw_headwing_velocity="current_hr")
        stage_input(case / "librpa/librpa.in", home / "dataset", directory, controls)
        run(args.binary.resolve(), args.mpiexec, ranks, directory)
        log = (directory / "run.log").read_text()
        assert "libRPA finished successfully" in log
        report[name] = []
        for step in range(1 if restart == "none" else 2, end + 1):
            assert any(f"QSGW Hartree outer={step} " in line and "accepted=1" in line
                       for line in log.splitlines())
            report[name].append(check_state(directory, step, gw["nfermion"] // 2))
        return directory

    serial = execute("serial", 1)
    parallel = execute("parallel", args.ranks)
    saved = execute("first", 1, end=1)
    resumed = execute("resumed", args.ranks, restart=saved / "librpa.d/qsgw_checkpoint.bin")
    report["rank_comparison"] = compare(serial, parallel, 1, 2)
    report["checkpoint"] = compare(saved, resumed, 1, 1, exact_boundary=True)
    report["continuation"] = compare(parallel, resumed, 2, 2)
    text = json.dumps(report, indent=2)
    (home / "comparison.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
