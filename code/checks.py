import numpy as np
from scipy.optimize import minimize_scalar, minimize
from qsr import *

rng = np.random.default_rng(7)
# (1) single long trajectory, ramp schedule, V=1: time average of the pure state
ramp = lambda s: min(0.08, 1e-3*(s-1))
m = carollo_wald(1.0)
U = m.V @ np.diag(np.exp(-1j*m.theta)) @ m.V.conj().T
nsteps = 2_000_000
# accumulate time-averaged density matrix via ages: count visits to each age
age, counts = 0, {}
for _ in range(nsteps):
    counts[age] = counts.get(age, 0) + 1
    if rng.random() < ramp(age+1): age = 0
    else: age += 1
amax = max(counts); w = np.zeros(amax+1)
for a, c in counts.items(): w[a] = c
w /= w.sum()
print("(1) single trajectory ramp concurrence:", concurrence(m.rho_from_w(w)), "formula", concurrence(m.rho_from_w(age_law_from_hazard(ramp)[0])))

# (2) aperiodic law: 9 or 10 steps with prob 1/2 each (waiting-time law)
F = {9: 0.5, 10: 0.5}
EN = sum(k*p for k, p in F.items())
mu = {k: k*p/EN for k, p in F.items()}
rho = sum(mu[k]*m.rho_sharp(k) for k in F)
print("(2) 9-or-10 law concurrence:", concurrence(rho), "vs sharp 9:", concurrence(m.rho_sharp(9)))
# ensemble age distribution after n steps from a reset at t=0
S = np.array([1.0]*9 + [0.5, 0.0])  # S(a) = Pr(N > a), a = 0..10: 1 for a < 9, 1/2 at a = 9, 0 at a = 10
h = 1 - S[1:]/S[:-1]                # reset probability on the step from age a, a = 0..9
w_st = S[:-1]/S[:-1].sum()          # stationary age law w_a = S(a)/E[N], a = 0..9
def age_dist(n):
    # renewal: probability of age a after n steps
    dist = np.zeros(10); dist[0] = 1.0
    for _ in range(n):
        new = np.zeros(10)
        new[0] = (dist*h).sum()
        new[1:] = dist[:-1]*(1-h[:-1])
        dist = new
    return dist
for n in [100, 1000, 3000]:
    d = age_dist(n)
    print(f"   after {n} steps: max |p_n(a) - w(a)| =", np.abs(d - w_st).max())

# (3) inequality chain along Omega = 1 (Murauer model) for p in six values
Gz = 0.5*(np.kron(sz, I2) + np.kron(I2, sz))
for J in [1.0]:
    mm = murauer(J, 1.0)
    for p in [0.01, 0.03, 0.1, 0.2, 0.4, 0.7]:
        # size-biased law of geometric N: mu_K = K p (1-p)^{K-1} / (1/p)
        K = np.arange(1, 4000); muK = K*p**2*(1-p)**(K-1)
        sharpC = np.array([concurrence(mm.rho_sharp(k)) for k in K[muK > 1e-14]])
        sharpQ = np.array([qfi(mm.rho_sharp(k), Gz) for k in K[muK > 1e-14]])
        mk = muK[muK > 1e-14]
        lhsC, lhsQ = concurrence(mm.rho_const(p)), qfi(mm.rho_const(p), Gz)
        print(f"(3) p={p}: C {lhsC:.4f} <= {np.dot(mk, sharpC):.4f} <= {sharpC.max():.4f}; "
              f"F_Q {lhsQ:.4f} <= {np.dot(mk, sharpQ):.4f} <= {sharpQ.max():.4f}")

# (4) non-convex: connected correlation Var_w[cos x], x = Omega a, noninteracting spins
c1 = lambda x: np.sinc(x/np.pi)                     # sin x / x
c2 = lambda x: 0.5 + np.sinc(2*x/np.pi)/2           # mean of cos^2 over box [0,x]
# Poisson exact: E[cos x] = r^2/(r^2+1), E[cos^2 x] = 1/2 + r^2/(2(r^2+4))  (Omega = 1)
pv = lambda r: 0.5 + r**2/(2*(r**2+4)) - (r**2/(r**2+1))**2
rp = minimize_scalar(lambda r: -pv(r), bounds=(0.01, 3), method="bounded")
print("(4) Poisson best", pv(rp.x), "at r/Omega =", rp.x)
sv = lambda x: c2(x) - c1(x)**2
xs = minimize_scalar(lambda x: -sv(x), bounds=(2, 5), method="bounded")
print("    sharp best", sv(xs.x), "at Omega T =", xs.x)
# two atoms: lam at T -> 0 (rho0), (1-lam) at x
def neg(v):
    lam, x = v
    E1 = lam + (1-lam)*c1(x); E2 = lam + (1-lam)*c2(x)
    return -(E2 - E1**2)
best = min((minimize(neg, [l0, x0], bounds=[(0, 1), (0.1, 20)]) for l0 in [0.1, 0.3, 0.5] for x0 in [3, 4, 5, 7]), key=lambda r: r.fun)
print("    atom at 0 + one box:", -best.fun, "lam =", best.x[0], "x =", best.x[1])
# The optimum over all protocols (concave envelope) is computed in checks2.py; it equals this value.
