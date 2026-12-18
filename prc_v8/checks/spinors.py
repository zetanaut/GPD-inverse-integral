"""Transverse DVCS interference by explicit spin sums (no traces or harmonics).

Massless electron, target quantized along +z, virtual photon along -z.
Convention and approximations of the v8 draft, BMJ 1212.6674 and Kelly elastic form factors.
The map is a separate calculation of the common model. The experimental convention
and adequacy of the model must be checked separately against the publications.
"""

import numpy as np

M = 0.93827208816
sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
g0 = np.diag([1, 1, -1, -1])
G = np.stack([g0] + [np.kron([[0, 1], [-1, 0]], s) for s in sig])
g5 = np.kron([[0, 1], [1, 0]], np.eye(2))
metric = np.array([1, -1, -1, -1])


def slash(q):
    return (q * metric @ G.reshape(4, 16)).reshape(-1, 4, 4)


def spinor(q, m, axis=None):
    # Rows are spinor components, columns are the two external spin states.
    norm = np.sqrt(q[:, 0] + m)
    chi = np.broadcast_to(np.eye(2), (len(q), 2, 2)) if axis is None else axis
    up = chi * norm[:, None, None]
    low = np.einsum("ni,ijk,nkl->njl", q[:, 1:], sig, chi) / norm[:, None, None]
    return np.concatenate([up, low], axis=1)


def bar(u):
    return u.swapaxes(-2, -1).conj() @ g0


def scattering(E, Q2, x, t, phi_deg):
    """Columns are H, E, Htilde. Outputs are LU, UL and UU interference plus scalar BH contribution. Units nb/GeV^4."""
    E, Q2, x, t, phi_deg = np.broadcast_arrays(
        *[np.atleast_1d(np.asarray(k, float)) for k in (E, Q2, x, t, phi_deg)]
    )
    phi = np.deg2rad(phi_deg)
    nu = Q2 / (2 * M * x)
    kq = np.hypot(nu, np.sqrt(Q2))
    z = np.zeros_like(E)
    theta = np.arccos(-(nu + Q2 / (2 * E)) / kq)
    pin = np.column_stack([z + M, z, z, z])
    kel = np.column_stack([E, E * np.sin(theta), z, E * np.cos(theta)])
    q = np.column_stack([nu, z, z, -kq])
    Er = nu + t / (2 * M)
    c = (nu + (Q2 + t) / (2 * Er)) / kq
    s = np.sqrt(1 - c * c)
    cp, sp = np.cos(phi), np.sin(phi)
    qr = Er[:, None] * np.column_stack([1 + z, s * cp, -s * sp, -c])
    pout = pin + q - qr
    plus, minus = np.cos(theta / 2), np.sin(theta / 2)
    rot = np.array([[plus, -minus], [minus, plus]]).transpose(2, 0, 1)
    e_in = spinor(kel, 0, rot)
    e_out = bar(spinor(kel - q, 0))
    p_in = spinor(pin, M)
    p_out = bar(spinor(pout, M))
    tau = -t / (4 * M * M)
    ge = (1 - 0.24 * tau) / np.polyval([21.97, 12.82, 10.98, 1], tau)
    gm = 2.79284734463 * (1 + 0.12 * tau) / np.polyval([6.55, 18.86, 10.97, 1], tau)
    f2 = (gm - ge) / (1 + tau)
    f1 = gm - f2
    d = slash(q - qr)[:, None]
    # Explicit Dirac-Pauli vertex, no Gordon simplification of the proton current.
    current = f1[:, None, None, None] * G + (d @ G - G @ d) * (f2 / (4 * M))[:, None, None, None]
    elastic = p_out[:, None] @ current @ p_in[:, None]
    qq = slash(q + qr)
    vv = qq / np.sum((pin + pout) * metric * (q + qr), axis=1)[:, None, None]
    vertices = np.stack((vv, (d[:, 0] @ vv - vv @ d[:, 0]) / (4 * M), vv @ g5), axis=1)
    had = p_out[:, None] @ vertices @ p_in[:, None]
    loop1 = kel - qr
    loop2 = kel - q + qr

    def prop(l):
        return slash(l) / np.sum(l * l * metric, axis=1)[:, None, None]

    p1, p2 = prop(loop1)[:, None], prop(loop2)[:, None]
    total = np.zeros((len(x), 3, 2, 2), complex)
    bh_uu = np.zeros(len(E))
    for h in (1, -1):
        eps = np.array([[0.0, 1, 1j * h, 0.0]]) / np.sqrt(2)
        epsr = (np.exp(1j * h * phi) / np.sqrt(2))[:, None] * np.column_stack(
            [z, c * cp - 1j * h * sp, -c * sp - 1j * h * cp, s]
        )
        photon = slash(epsr.conj())[:, None]
        emission = G @ p1 @ photon + photon @ p2 @ G
        electron = e_out[:, None] @ emission @ e_in[:, None]
        dvcs_el = e_out @ slash(eps) @ e_in
        bh = np.einsum("njab,njcd,j->nabcd", electron, elastic, metric)
        bh_uu += np.sum(abs(bh) ** 2, axis=(1, 2, 3, 4))
        dvcs_p = had * np.array([1.0, 1.0, h])[None, :, None, None]
        total += np.einsum("nabcd,nab,nkcd->nkbd", bh.conj(), dvcs_el, dvcs_p)
    phase = 0.389379e6 * (1 / 137.035999177) ** 3 * x * (nu / E) ** 2 / (8 * np.pi * Q2**2 * (kq / nu))
    # factor 2 for interference and 1/4 for spin averages or half differences
    total *= (phase / (2 * Q2 * t))[:, None, None, None]
    lu = np.diff(total.imag.sum(axis=3), axis=2)[:, :, 0]
    ul = np.diff(total.imag.sum(axis=2), axis=2)[:, :, 0]
    return lu, ul, total.real.sum(axis=(2, 3)), bh_uu * phase / (4 * t * t)
