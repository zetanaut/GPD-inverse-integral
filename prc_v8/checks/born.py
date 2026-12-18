"""Test v8 Eq. (3) with a full signed-x flavor input whose positive-x Hplus equals x."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from fields import gjr


def born(out):
    # Six signed-flavor cases test the pole, independently of the NLO fit.
    out.mkdir(parents=True, exist_ok=True)
    # Choose u=2x, d=x, s=0 in the positive-x combination. The even part cancels.
    x = np.linspace(0.001, 0.99, 500)
    sig, T = 3 * x, 1.5 * x
    np.testing.assert_allclose(2 / 9 * (sig + T), (4 * 2 * x + x) / 9)
    g = gjr(x)
    if not np.all(g[:, 0] + g[:, 1] > 0):
        raise ValueError("Nonpositive forward charge")
    rows = []
    for xi in (0.05, 0.2, 0.275, 0.37, 0.65, 0.9):

        def H(u):
            return (4 * (u + 0.3 * (1 - u * u)) + (0.5 * u - 0.2 * (1 - u * u))) / 9

        # For both denominators, quad's weight 'cauchy' means 1/(u-c).
        def pv(a):
            return quad(H, -1, 1, weight="cauchy", wvar=a, epsabs=1e-13)[0]

        re = -pv(xi) - pv(-xi)
        im = np.pi * (H(xi) - H(-xi))
        expected = -2 + xi * np.log((1 + xi) / (1 - xi)) + 1j * np.pi * xi
        np.testing.assert_allclose([re, im], [expected.real, expected.imag], atol=1e-12, rtol=1e-12)
        # The same pole prescription evaluated off the real axis.
        z = xi - 1.0e-9j
        finite = -2 + z * np.log((z + 1) / (z - 1))
        if abs(finite - expected) >= 2e-8:
            raise ValueError("LO finite prescription")
        rows.append([xi, re, im, expected.real, expected.imag, finite.real, finite.imag])
    with (out / "LO_vector.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "xi",
                "full_PV",
                "full_residue",
                "analytic_real",
                "analytic_imag",
                "finite_eps_real",
                "finite_eps_imag",
            ]
        )
        wr.writerows(rows)
    print(
        "Six signed-flavor LO tests and 500 forward charge values passed. This test does not give the NLO sign of a fitted distribution."
    )


if __name__ == "__main__":
    born(Path(sys.argv[1]))
