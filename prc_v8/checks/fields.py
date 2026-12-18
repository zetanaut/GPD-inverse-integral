"""Separate field evaluation using signed beta integration and original NLO operators.

The QCD evolution and hard kernels are inherited from the old bank. Reusing them
allows an independent check of alignment, sign, field construction and contraction
but cannot establish that these kernels are correct.
"""

import json
from hashlib import sha256
from itertools import product

import numpy as np
from scipy.special import beta, roots_legendre


def gjr(x):
    # GJR standard NLO, three active flavors, Table 2 at Q0^2=2 GeV^2.
    def term(c, a, b, s=0, t=0):
        return c * x**a * (1 - x) ** b * (1 + s * np.sqrt(x) + t * x)

    uv = term(0.5889, 0.3444, 3.7312, -0.174, 17.997)
    dv = term(0.2585, 0.2951, 4.8682, -1.0552, 26.536)
    delta = term(7.2847, 1.2773, 18.756, -6.3187, 18.306)
    sea = term(0.2295, -0.1573, 8.8819, 0.8704, 8.2179)
    gluon = term(1.3667, -0.105, 3.3358)
    u = (uv + sea - delta) / x
    d = (dv + sea + delta) / x
    s = sea / (2 * x)
    return np.stack((u + d + s, u - (d + s) / 2, gluon), axis=-1)


def dd(X, Z, power):
    """Combine both signs of beta analytically at small beta. Use a fifth-power map."""
    alpha, w = roots_legendre(96)
    y = (alpha + 1) / 2
    X, Z = np.broadcast_arrays(X, Z)
    total = np.zeros((X.size, 3))
    for i in range(0, X.size, 512):
        x = X.ravel()[i : i + 512, None]
        z = Z.ravel()[i : i + 512, None]
        mid = np.where(x < z, (z - x) / (1 + z), (x - z) / (1 - z))
        top = (z + x) / (1 + z)
        for both in (True, False):
            start = np.zeros_like(x) if both else mid
            end = np.where(x < z, mid, 0) if both else top
            delta = end - start
            b = np.where(delta > 0, start + delta * y**5, 0.5)
            lim = z * (1 - b)
            plus = np.maximum(0, (lim - x + b) * (lim + x - b) / lim**2) ** power
            if both:
                minus = np.maximum(0, (lim - x - b) * (lim + x + b) / lim**2) ** power
                # Stable odd channel, including the integrable beta=0 limit.
                a = 1 - (x**2 + b**2) / lim**2
                c = 2 * x * b / lim**2
                odd = 4 * a * c if power == 2 else 2 * c * (3 * a * a + c * c)
                even = plus + minus
            else:
                odd = even = plus
            jac = 2.5 * w * y**4 * delta / (lim * beta(power + 1, 0.5))
            total[i : i + 512] += np.einsum(
                "ij,ijh,ijh->ih", jac, gjr(b), np.stack([odd, odd, even], axis=-1)
            )
    return total.reshape(X.shape + (3,))


def neural(state, x, z, t, power):
    """Use the parity projection after the complete network, including its output."""

    def linear(tag, f):
        return np.matmul(f, state[tag + ".weight"].T) + state[tag + ".bias"]

    cond = np.stack([(z**2 - 0.18) / 0.18, (t + 0.363197) / 0.22654909308690688], axis=-1)

    def side(arg):
        v = np.tanh(linear("input", arg[..., None]))
        for j in range(2):
            key = f"conditioners.{j}"
            r = linear(key + ".2", np.tanh(linear(key + ".0", cond)))
            v = v + 0.5 * np.tanh(linear(f"blocks.{j}", v) * (1 + r[:, None, :24]) + r[:, None, 24:])
        return linear("output", v)

    return (side(x) + side(-x) * [-1, -1, 1]) * (0.5 * (1 - x**2) ** power)[..., None]


def nuisance(model, tag, xb, t, q):
    c = np.array(list(product([0.15, 0.3, 0.45, 0.6], [-0.15, -0.5, -0.85, -1.2], [0.0, 0.95])))
    pos = np.column_stack([xb, t, np.log(q / 2)])
    width = np.array([0.165, 0.45, 0.95]) * (0.6 if tag == "short" else 1)
    f = np.exp(-0.5 * np.sum(((pos[:, None] - c) / width) ** 2, axis=2))
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    g = {"onlyH": (0, 0), "axial": (0, 2), "pauli": (2, 0), "wide": (4, 4), "narrow": (1, 1)}.get(
        tag, (2, 2)
    )
    return f @ model["coefficients"].reshape(2, 32).T * g


class Grid:
    def __init__(self, src, real):
        entries = json.loads((src / "index.json").read_text())["entries"]
        coords = {(r["xi"], r["Q2"]): i for i, r in enumerate(entries)}
        if len(entries) != 102 or len(coords) != 102:
            raise ValueError("Expected 102 distinct (xi, Q2) operators")
        self.z = np.array([r["xi"] for r in entries])
        self.q = np.array([r["Q2"] for r in entries])
        self.xb = 2 * self.z / (1 + self.z)
        self.labels = np.array([coords[z, q] for z, q in zip(real.xi, real.QQ)])
        self.t = real.t.to_numpy()
        data = []
        for e in entries:
            for filename, signature in [("file", "sha256"), ("validation_file", "validation_sha256")]:
                if sha256((src / e[filename]).read_bytes()).hexdigest() != e[signature]:
                    raise ValueError("Changed operator or validation file " + e[filename])
            with np.load(src / e["file"], allow_pickle=False) as r:
                data.append(dict(r))
        self.nodes = np.stack([r["nominal_x"] for r in data])
        if not np.array_equal(self.nodes, np.stack([r["reference_x"] for r in data])):
            raise ValueError("Different nominal and reference nodes")
        self.weights = np.stack(
            [np.stack([r[s + "_weights"] for r in data]) for s in ("nominal", "reference")]
        )
        self.base = {p: dd(self.nodes, self.z[:, None], p) for p in (2, 3)}
        self.curvebase = {}

    def cffs(self, state, tag, indices=None, t=None):
        if indices is None:
            indices, t = self.labels, self.t
        x = self.nodes[indices]
        z = self.z[indices]
        if tag == "v7":
            field = neural(state, x, z, t, 2)
        else:
            b, B = (2, 1.0) if tag == "profile" else (3, 2.0)
            field = neural(state, x, z, t, 6)
            field += np.exp(B * t[:, None, None]) * (
                self.base[b][indices] - neural(state, x, 0 * z, 0 * t, 6)
            )
        # Original files precede the single overall sign conversion.
        return -np.einsum("knacy,nyc->kna", self.weights[:, indices], field)

    def charge(self, state, tag, x, z, t):
        b, B = (2, 1.0) if tag == "profile" else (3, 2.0)
        key = b, x.tobytes(), z.tobytes()
        if key not in self.curvebase:
            self.curvebase[key] = dd(x, z[:, None], b)
        f = neural(state, x, z, t, 6) + np.exp(B * t[:, None, None]) * (
            self.curvebase[key] - neural(state, x, 0 * z, 0 * t, 6)
        )
        return (f[..., 0] + f[..., 1]) * 2 / 9

    def project(self, state, tag, pairs):
        xb, q, t = pairs[["xB", "Q2", "t"]].to_numpy().T
        delta = ((xb[:, None] - self.xb) / 0.035) ** 2 + ((q[:, None] - self.q) / 0.45) ** 2
        idx = np.argsort(delta, axis=1)[:, :4]
        w = 1 / np.take_along_axis(delta, idx, axis=1)
        h = self.cffs(state, tag, idx.ravel(), np.repeat(t, 4))[0, :, 1].reshape(-1, 4)
        return np.column_stack(((w * h).sum(1) / w.sum(1), nuisance(state, tag, xb, t, q)))
