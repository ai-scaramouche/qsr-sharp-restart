"""Core routines for stationary states under renewal resetting (discrete time).

Conventions (match Carollo & Wald, arXiv:2601.13367):
  * one step = U = exp(-i H); reset state rho0.
  * hazard r(s), s = 1, 2, ... indexed by age; from age a the next step resets
    with probability r(a+1) (the reset replaces the unitary update), otherwise
    the system evolves and the age becomes a+1.
  * survival S(a) = prod_{s=1}^a (1 - r(s)), S(0) = 1; waiting time N >= 1 with
    Pr(N > a) = S(a); stationary age law w_a = S(a) / E[N].
  * rho_ss = sum_a w_a U^a rho0 U^-a, computed exactly as a Bohr-frequency filter
    in the eigenbasis of U.
"""
import numpy as np

sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)


def expm_herm(H, t=1.0):
    e, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * e * t)) @ V.conj().T


class Model:
    """Unitary step U = exp(-i H dt), reset state rho0; works in eigenbasis of U."""

    def __init__(self, H, rho0, dt=1.0):
        e, V = np.linalg.eigh(H)
        self.V = V
        self.theta = e * dt  # U = V diag(exp(-i theta)) V^dag
        self.rho0_eig = V.conj().T @ rho0 @ V
        self.dtheta = self.theta[:, None] - self.theta[None, :]

    def state_from_filter(self, Kmat):
        """Kmat[n, m] = K_w(theta_n - theta_m) = sum_a w_a exp(-i (theta_n-theta_m) a)."""
        rho = self.V @ (Kmat * self.rho0_eig) @ self.V.conj().T
        return 0.5 * (rho + rho.conj().T)

    def rho_age(self, a):
        ph = np.exp(-1j * self.dtheta * a)
        return self.state_from_filter(ph)

    # --- protocols -------------------------------------------------------
    def rho_const(self, p):
        """Geometric waiting times: w_a = p (1-p)^a."""
        z = np.exp(-1j * self.dtheta)
        K = p / (1.0 - (1.0 - p) * z)
        return self.state_from_filter(K)

    def rho_sharp(self, K):
        """Box average (1/K) sum_{m=0}^{K-1} U^m rho0 U^-m."""
        x = self.dtheta
        z = np.exp(-1j * x)
        with np.errstate(divide="ignore", invalid="ignore"):
            F = (1.0 - z ** K) / (K * (1.0 - z))
        small = np.abs(1.0 - z) < 1e-12
        F[small] = 1.0
        return self.state_from_filter(F)

    def rho_from_w(self, w):
        """Arbitrary finite age law w[a], a = 0..len(w)-1 (sum w = 1)."""
        a = np.arange(len(w))
        K = np.tensordot(w, np.exp(-1j * self.dtheta[None, :, :] * a[:, None, None]), axes=(0, 0))
        return self.state_from_filter(K)


def survival_from_hazard(r_of_s, amax=200000, tol=1e-15):
    """S(a) for a = 0..A with S(A) < tol (or amax)."""
    S = [1.0]
    s = 1
    while S[-1] > tol and s <= amax:
        S.append(S[-1] * (1.0 - r_of_s(s)))
        s += 1
    return np.array(S)


def age_law_from_hazard(r_of_s, **kw):
    S = survival_from_hazard(r_of_s, **kw)
    EN = S.sum()
    return S / EN, EN


def size_biased_from_hazard(r_of_s, **kw):
    """mu_K = K Pr(N = K) / E[N], K = 1, 2, ..."""
    S = survival_from_hazard(r_of_s, **kw)
    EN = S.sum()
    PN = S[:-1] - S[1:]  # Pr(N = K) for K = 1..len(S)-1
    K = np.arange(1, len(S))
    return K, K * PN / EN, EN


# --- figures of merit ------------------------------------------------------
YY = np.kron(sy, sy)


def concurrence(rho):
    R = rho @ YY @ rho.conj() @ YY
    ev = np.sqrt(np.abs(np.sort(np.linalg.eigvals(R).real)[::-1]))
    return max(0.0, ev[0] - ev[1] - ev[2] - ev[3])


def qfi(rho, G, tol=1e-12):
    lam, P = np.linalg.eigh(rho)
    Gk = P.conj().T @ G @ P
    F = 0.0
    for i in range(len(lam)):
        for j in range(len(lam)):
            s = lam[i] + lam[j]
            if s > tol:
                F += 2.0 * (lam[i] - lam[j]) ** 2 / s * abs(Gk[i, j]) ** 2
    return F


# --- models ------------------------------------------------------------------
def carollo_wald(V, Omega=3.0):
    n = (sz + I2) / 2
    H = Omega * (np.kron(sx, I2) + np.kron(I2, sx)) + V * np.kron(n, n)
    down = np.array([0, 1], dtype=complex)  # sigma_z |down> = -|down>
    psi0 = np.kron(down, down)
    return Model(H, np.outer(psi0, psi0.conj()))


def murauer(J, Omega, reset="00"):
    H = -J * np.kron(sz, sz) + 0.5 * Omega * (np.kron(sx, I2) + np.kron(I2, sx))
    if reset == "00":
        up = np.array([1, 0], dtype=complex)
        psi0 = np.kron(up, up)
    else:
        raise ValueError
    return Model(H, np.outer(psi0, psi0.conj()))
