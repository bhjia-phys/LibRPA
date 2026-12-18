#!/usr/bin/env python3
"""Check fixed-XC Hartree closure on the complex H2 mesh and off-mesh path."""
import argparse
import re
import subprocess
from pathlib import Path

import numpy as np

from verify_hartree_band import (check_projection, matrix_trace, numerical_rows,
                                 prepare, run)


def verify_solution(directory, coefficients):
    error, signal = check_projection(directory, coefficients)
    print(directory.name, "projection_Ha", error, "path_signal_Ha", signal)
    eigenvalues = np.loadtxt(directory / "qsgw_eigenvalues.dat")
    peak = 0.
    change = 0.
    for channel in (0, 1):
        matrices = matrix_trace(directory, channel)
        for state in (1, 2):
            for k in range(3):
                # The fixture has no cut or outer mixing. Reconstruct the
                # operator using the field from the *output* wavefunctions.
                expected = (matrices[0, "h0", 0, k] - matrices[0, "vxc_dft", 0, k]
                            + matrices[state, "exx", 0, k] + matrices[state, "vc", 0, k]
                            + matrices[state, "delta_vh_updated", 0, k])
                actual = matrices[state, "mixed_h", 0, k]
                peak = max(peak, float(np.max(abs(actual - expected))) * 27.211386245988)
                if state == 1:
                    change = max(change, float(np.max(abs(actual - matrices[state, "raw_h", 0, k]))))
                rows = eigenvalues[(eigenvalues[:, 0] == state) & (eigenvalues[:, 1] == channel)
                                   & (eigenvalues[:, 3] == k)]
                np.testing.assert_allclose(np.linalg.eigvalsh(actual)*27.211386245988,
                                           rows[:, -1], atol=1e-8, rtol=0, equal_nan=False)
    print(directory.name, "closure_eV", peak, "first_correction_Ha", change)
    if not np.isfinite(peak) or peak > 1.01e-9 or change < 1e-5:
        raise AssertionError("Missing or inconsistent fixed-XC Hartree feedback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--backend", choices=["CPU", "HIP", "CUDA"], default="CPU")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    exe = args.binary.resolve()
    text, coefficients = prepare(work)
    text, changed = re.subn(r"(?m)^qsgw_hartree_inner *= *false$", "", text)
    if changed != 1:
        raise AssertionError("Expected the historical lagged feedback fixture")
    gdla = text.replace("parallel_routing = libri", "parallel_routing = libgdla")
    if args.backend != "CPU":
        gdla += "\nuse_gpu = true\n"
    serial = run(exe, work, text, "libri", 1, 2)
    parallel = run(exe, work, gdla, "libgdla", args.ranks, 2)
    first = run(exe, work, gdla, "first", args.ranks, 1)
    resumed = run(exe, work, gdla, "resume", args.ranks, 2, str(first / "qsgw_checkpoint.bin"))
    for directory in (serial, parallel):
        verify_solution(directory, coefficients)
    if "QSGW packed Hartree backend=" + args.backend not in (parallel / "run.log").read_text():
        raise AssertionError("Missing packed contraction")
    for directory in (parallel, resumed):
        for filename in ("qsgw_eigenvalues.dat", "qsgw_qp.csv"):
            state = None if directory == parallel else (1 if filename.endswith(".csv") else 2)
            a = numerical_rows(serial, filename, state)
            b = numerical_rows(directory, filename, state)
            np.testing.assert_allclose(a, b, atol=1e-7, rtol=0, equal_nan=False)
            print(directory.name, filename, "max_difference_eV", np.max(abs(a-b)))
    for label, options, restart, message in [
        ("limit", "qsgw_hartree_max_iter = 1", None, "Hartree inner loop did not converge"),
        ("mismatch", "qsgw_hartree_inner = false", str(first / "qsgw_checkpoint.bin"),
         "Hartree inner loop setting differs"),
    ]:
        try:
            run(exe, work, gdla + "\n" + options + "\n", label, args.ranks, 2, restart)
        except subprocess.CalledProcessError:
            if message not in (work / label / "run.log").read_text():
                raise
            if (work / label / "qsgw_checkpoint.bin").exists():
                raise AssertionError("Failed solve published a checkpoint")
            print(label, "rejected as expected")
        else:
            raise AssertionError("Unexpected success for " + label)


if __name__ == "__main__":
    main()
