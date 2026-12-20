"""Two-qubit values (SM Sec. S5): weak-field limit of the Murauer model, and
two-qubit Hamiltonians whose stationary concurrence exceeds 1/2 (constant rate)
and C* = 0.7246 (fixed period).

(1) Weak field: at Omega << J the Murauer model reduces to the main-text example
    with coupling delta/2, delta = sqrt(J^2 + Omega^2) - J ~ Omega^2/(2J).
    Predicted optimal period K* = x*/delta and constant probability p* = delta,
    compared with the scan in data/murauer_plane.npz (run compute_murauer.py first).
(2) H_A (Poisson) and H_B (sharp restart), reset to |00>, in continuous time by
    direct quadrature of the age integral and in discrete time (U = exp(-i H'),
    spectral norm of H' inside the range [0.2, 3] of the random sample).

Basis order: |00>, |01>, |10>, |11>.  Run:  python3 ceilings.py
"""
import os
import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
SY = np.array([[0, -1j], [1j, 0]])
YY = np.kron(SY, SY)
RHO0 = np.zeros((4, 4), complex); RHO0[0, 0] = 1.0          # |00><00|


def concurrence(rho):
    """Wootters: sqrt-eigenvalues of sqrt(rho) rho~ sqrt(rho), decreasing."""
    rho = 0.5 * (rho + rho.conj().T)
    rt = YY @ rho.conj() @ YY
    w, V = np.linalg.eigh(rho)
    s = (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T      # PSD square root
    M = s @ rt @ s
    lam = np.sort(np.sqrt(np.clip(np.linalg.eigvalsh(0.5 * (M + M.conj().T)), 0, None)))[::-1]
    return max(0.0, lam[0] - lam[1] - lam[2] - lam[3])


def rho_age(H, a):
    U = expm(-1j * H * a)
    return U @ RHO0 @ U.conj().T


def chain(couplings, onsite=None):
    """Couplings along |00> - |11> - |01> - |10>; optional on-site energies (00, 01, 10, 11)."""
    H = np.zeros((4, 4), complex)
    order = [0, 3, 1, 2]
    for k, g in enumerate(couplings):
        i, j = order[k], order[k + 1]
        H[i, j] = H[j, i] = g
    if onsite is not None:
        H += np.diag(onsite)
    return H


# H_A: chain 00 -(9/4)- 11 -(5/4)- 01, energies E_11 = -4, E_01 = -9/2.
HA = chain([2.25, 1.25], onsite=[0.0, -4.5, 0.0, -4.0])
# H_B: chain 00 -(3/2)- 11 -(2)- 01 -(-3)- 10 = -3/4 XX - 9/4 YY + X(x)1 - X(x)Z.
HB = chain([1.5, 2.0, -3.0])

if __name__ == "__main__":
    # (1) weak-field limit of the Murauer model
    xs = brentq(lambda x: np.tan(x / 2) - x, 2.0, 3.0)
    J, Om = 10.0, 0.05
    delta = np.sqrt(J**2 + Om**2) - J
    print(f"weak field, Omega = {Om}, J = {J}: delta = {delta:.4e} (Omega^2/2J = {Om**2 / (2 * J):.4e})")
    print(f"   predicted K* = x*/delta = {xs / delta:.0f} (= {2 * xs:.3f} J/Omega^2), p* = delta = {delta:.3e}")
    path = os.path.join(HERE, "data", "murauer_plane.npz")
    if os.path.exists(path):
        d = np.load(path)
        a, b = np.unravel_index(d["best_sharp"].argmax(), d["best_sharp"].shape)
        print(f"   scan: largest fixed-period value {d['best_sharp'][a, b]:.5f} at Omega = {d['Omega'][a]:.2f}, "
              f"J = {d['J'][b]:.2f}, K = {d['Kopt'][a, b]}; largest constant-rate value {d['best_const'].max():.5f}")

    from batch import BModel, murauer_H, RHO00, best_const, best_sharp, concurrence_b
    mb = BModel(murauer_H(J, Om), RHO00)
    print("   searches at this point: best constant (C, p) =", tuple(np.round(best_const(mb, concurrence_b), 6)),
          " best period (C, K) =", tuple(np.round(best_sharp(mb, concurrence_b), 5)))

    # (2) Hamiltonians above the main-text values
    print(f"H_A spectrum {np.round(np.linalg.eigvalsh(HA), 3)}")
    r = 1.0
    rhoA, _ = quad_vec(lambda a: r * np.exp(-r * a) * rho_age(HA, a), 0, 80, epsabs=1e-12)
    print(f"H_A, continuous time, Poisson rate r = 1 : C = {concurrence(rhoA):.4f}   (main-text value 1/2)")
    T = 1.0
    rhoB, _ = quad_vec(lambda a: rho_age(HB, a) / T, 0, T, epsabs=1e-13)
    print(f"H_B, continuous time, sharp period T = 1 : C = {concurrence(rhoB):.4f}   (main-text value 0.7246)")

    dt, p = 0.5, 0.01
    U = expm(-1j * HA * dt)
    rho, psi = np.zeros((4, 4), complex), np.eye(4)[:, 0].astype(complex)
    for k in range(5000):
        rho += p * (1 - p) ** k * np.outer(psi, psi.conj()); psi = U @ psi
    print(f"H_A, discrete time, H' = H_A/2 (norm {np.abs(np.linalg.eigvalsh(HA * dt)).max():.2f}), p = {p}: "
          f"C = {concurrence(rho / np.trace(rho).real):.4f}")
    K = 17
    U = expm(-1j * HB / K)
    rho, psi = np.zeros((4, 4), complex), np.eye(4)[:, 0].astype(complex)
    for k in range(K):
        rho += np.outer(psi, psi.conj()) / K; psi = U @ psi
    print(f"H_B, discrete time, H' = H_B/{K} (norm {np.abs(np.linalg.eigvalsh(HB / K)).max():.3f}), period K = {K}: "
          f"C = {concurrence(rho):.4f}")
