"""Reproduce the two-qubit numbers of Murauer et al., arXiv:2610.40638.

Their conventions: H = -J sz sz + (Omega/2)(sx1 + sx2), U = exp(-iH) (T = 1),
alpha = J/Omega, age law Pr(m) = p(1-p)^m, stationary state
rho_bar = p sum_m (1-p)^m U^m rho0 U^-m. Subsystem A = qubit 1, entropies in bits.
Jensen gap = S(rho_bar_A) - sum_m Pr(m) S(rho_A(m)).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from qsr import sx, sz, I2, concurrence

def H_of(J, Om=1.0):
    return -J*np.kron(sz, sz) + 0.5*Om*(np.kron(sx, I2) + np.kron(I2, sx))

def S2(lam):
    lam = np.clip(lam, 1e-300, 1)
    return -(lam*np.log2(lam)).sum(-1)

def reduced_A(psi):  # psi: (..., 4) -> (..., 2, 2)
    M = psi.reshape(psi.shape[:-1] + (2, 2))
    return np.einsum("...ij,...kj->...ik", M, M.conj())

class TwoQ:
    def __init__(self, J, psi0, Om=1.0):
        e, V = np.linalg.eigh(H_of(J, Om)); self.e, self.V = e, V
        self.c0 = V.conj().T @ psi0
    def psi(self, m):  # m: array of ages
        ph = np.exp(-1j*np.outer(m, self.e))
        return (ph*self.c0) @ self.V.T
    def S_A(self, m):
        rA = reduced_A(self.psi(m))
        return S2(np.linalg.eigvalsh(rA))
    def rho_bar(self, p):
        rho0 = np.outer(self.V @ self.c0, (self.V @ self.c0).conj())
        z = np.exp(-1j*(self.e[:, None] - self.e[None, :]))
        K = p/(1 - (1 - p)*z)
        r0 = self.V.conj().T @ rho0 @ self.V
        return self.V @ (K*r0) @ self.V.conj().T
    def S_bar_A_state(self, p):
        r = self.rho_bar(p).reshape(2, 2, 2, 2)
        rA = np.einsum("ijkj->ik", r)
        return S2(np.linalg.eigvalsh(rA))
    def S_A_traj_avg(self, p, tol=1e-13, chunk=2_000_000):
        mmax = int(np.ceil(np.log(tol)/np.log1p(-p)))
        tot = 0.0
        for a in range(0, mmax, chunk):
            m = np.arange(a, min(a + chunk, mmax))
            w = p*(1 - p)**m
            tot += (w*self.S_A(m)).sum()
        return tot
    def gap(self, p):
        return self.S_bar_A_state(p) - self.S_A_traj_avg(p)

up = np.array([1, 0], dtype=complex)
psi00 = np.kron(up, up)
bell = np.array([1, 0, 0, 1], dtype=complex)/np.sqrt(2)

h = lambda x: -(x*np.log2(x) + (1 - x)*np.log2(1 - x))

# --- product reset, alpha = J = 1
M = TwoQ(1.0, psi00)
r = minimize_scalar(lambda p: -M.gap(p), bounds=(0.02, 0.5), method="bounded", options={"xatol": 1e-6})
print(f"[product, alpha=1] max Jensen gap {-r.fun:.4f} at p* = {r.x:.4f}   (paper: 0.498 at 0.130)")
for p in [1e-3, 1e-4, 1e-5]:
    print(f"   p={p:g}: S(rho_bar_A) = {M.S_bar_A_state(p):.4f}, S_bar_A = {M.S_A_traj_avg(p):.4f}, gap = {M.gap(p):.4f}")
print(f"   paper p->0: S(rho_bar_A) = h(5/8) = {h(5/8):.4f}, S_bar_A = 0.4810, gap = 0.4735")
# long-time (Cesaro) average of S_A(m) as an independent p->0 check
m = np.arange(0, 20_000_000)
print(f"   Cesaro average of S_A(m) over 2e7 steps: {np.mean(np.concatenate([M.S_A(m[i:i+2_000_000]) for i in range(0, len(m), 2_000_000)])):.4f}")

# --- Bell reset, alpha = 1
B = TwoQ(1.0, bell)
for p in [1e-4, 1e-5]:
    print(f"[Bell, alpha=1] p={p:g}: S(rho_bar_A) = {B.S_bar_A_state(p):.4f} (paper h(3/4) = {h(0.75):.4f}), gap = {B.gap(p):.4f} (paper 0.14)")

# --- Bell reset at the resonance alpha = sqrt(pi^2 - 1)
a = np.sqrt(np.pi**2 - 1)
R = TwoQ(a, bell)
for p in [0.05, 0.1, 0.5]:
    rb = R.rho_bar(p)
    print(f"[Bell, alpha=sqrt(pi^2-1)={a:.4f}] p={p}: concurrence {concurrence(rb):.6f}, purity {np.trace(rb@rb).real:.6f}, gap {R.gap(p):.2e}")
