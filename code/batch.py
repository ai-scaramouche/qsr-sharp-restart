"""Vectorized stationary states and figures of merit for two-qubit models."""
import numpy as np
from qsr import sx, sy, sz, I2

YY = np.kron(sy, sy)


class BModel:
    def __init__(self, H, rho0):
        e, V = np.linalg.eigh(H)
        self.V, self.Vh = V, V.conj().T
        self.r0 = self.Vh @ rho0 @ V
        self.z = np.exp(-1j * (e[:, None] - e[None, :]))  # one step, U = exp(-iH)

    def _states(self, F):
        rho = self.V @ (F * self.r0) @ self.Vh
        return 0.5 * (rho + np.conj(np.swapaxes(rho, -1, -2)))

    def sharp(self, Ks):
        Ks = np.asarray(Ks, dtype=float)[:, None, None]
        z = self.z[None]
        one = np.abs(1 - z) < 1e-13
        with np.errstate(divide="ignore", invalid="ignore"):
            F = (1 - z ** Ks) / (Ks * (1 - z))
        F = np.where(one, 1.0, F)
        return self._states(F)

    def const(self, ps):
        ps = np.asarray(ps, dtype=float)[:, None, None]
        F = ps / (1 - (1 - ps) * self.z[None])
        return self._states(F)


def concurrence_b(rho):
    R = rho @ YY @ np.conj(rho) @ YY
    ev = np.sqrt(np.abs(np.linalg.eigvals(R).real))
    ev = -np.sort(-ev, axis=-1)
    return np.maximum(0.0, ev[..., 0] - ev[..., 1] - ev[..., 2] - ev[..., 3])


def qfi_b(rho, G, tol=1e-12):
    lam, P = np.linalg.eigh(rho)
    Gk = np.conj(np.swapaxes(P, -1, -2)) @ G @ P
    li, lj = lam[..., :, None], lam[..., None, :]
    s = li + lj
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(s > tol, 2 * (li - lj) ** 2 / s, 0.0) * np.abs(Gk) ** 2
    return term.sum(axis=(-1, -2))


def murauer_H(J, Om):
    return -J * np.kron(sz, sz) + 0.5 * Om * (np.kron(sx, I2) + np.kron(I2, sx))


UP = np.array([1, 0], dtype=complex)
RHO00 = np.outer(np.kron(UP, UP), np.kron(UP, UP).conj())

P_GRID = np.logspace(-8, 0, 1200)
K_BASE = np.unique(np.concatenate([np.arange(1, 301), np.round(np.logspace(np.log10(300), 7, 600))])).astype(np.int64)


def best_const(m, fom):
    v = fom(m.const(P_GRID))
    i = int(np.argmax(v))
    lo, hi = P_GRID[max(i - 1, 0)], P_GRID[min(i + 1, len(P_GRID) - 1)]
    pf = np.linspace(lo, hi, 200)
    vf = fom(m.const(pf))
    j = int(np.argmax(vf))
    return (vf[j], pf[j]) if vf[j] >= v[i] else (v[i], P_GRID[i])


def best_sharp(m, fom, ntop=3, nref=600):
    v = fom(m.sharp(K_BASE))
    order = np.argsort(-v)[:ntop]
    bestv, bestK = v[order[0]], K_BASE[order[0]]
    for i in order:
        K = K_BASE[i]
        if K <= 300:
            continue
        lo, hi = int(K * 0.97), int(K * 1.03) + 1
        cand = np.unique(np.linspace(lo, hi, min(nref, hi - lo + 1)).astype(np.int64))
        vc = fom(m.sharp(cand))
        j = int(np.argmax(vc))
        if vc[j] > bestv:
            bestv, bestK = vc[j], cand[j]
    return bestv, int(bestK)
