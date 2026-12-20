"""Carollo-Wald model: V scan and reset-budget curves. Saves npz files in data/."""
import numpy as np
from qsr import *

ps = np.concatenate([np.logspace(-6, -2, 300, endpoint=False), np.linspace(0.01, 1, 1000)])

def best_const(m):
    v = np.array([concurrence(m.rho_const(p)) for p in ps]); i = v.argmax(); return v[i], ps[i]

def sharp_vals(m, Kmax):
    return np.array([concurrence(m.rho_sharp(K)) for K in range(1, Kmax+1)])

# (a) V scan
Vs = np.linspace(0, 3, 121)
bc, bs, Kopt = [], [], []
for V in Vs:
    m = carollo_wald(V)
    c, _ = best_const(m)
    sv = sharp_vals(m, 3000)
    bc.append(c); bs.append(sv.max()); Kopt.append(sv.argmax()+1)
bc, bs, Kopt = map(np.array, (bc, bs, Kopt))
print("V scan: max const %.4f at V=%.3f; max sharp %.4f at V=%.3f; min gain %.4f" %
      (bc.max(), Vs[bc.argmax()], bs.max(), Vs[bs.argmax()], (bs-bc).min()))
print("V where gain minimal:", Vs[(bs-bc).argmin()], "Kopt range", Kopt.min(), Kopt.max())
np.savez("data/cw_vscan.npz", V=Vs, best_const=bc, best_sharp=bs, Kopt=Kopt)

# (b,c) budget curves at V=1, 2
ramp = lambda s: min(0.08, 1e-3*(s-1))
cosr = lambda s: (1-np.cos(s-1))/2
for V, sched, tag in [(1.0, ramp, "V1"), (2.0, cosr, "V2")]:
    m = carollo_wald(V)
    Kmax = 200
    rh = [None] + [m.rho_sharp(K) for K in range(1, Kmax+1)]
    sv = np.array([concurrence(rh[K]) for K in range(1, Kmax+1)])
    cconst = np.array([concurrence(m.rho_const(p)) for p in ps])
    taus = np.unique(np.concatenate([np.logspace(0, np.log10(150), 120), [40.35377, 2.99670]]))
    env, arg = [], []
    for tau in taus:
        K0 = int(np.ceil(tau-1e-12))
        best = sv[K0-1:].max()
        bestarg = (K0 + int(sv[K0-1:].argmax()),)          # single period K >= tau
        for K1 in range(1, int(np.ceil(tau))):
            for K2 in range(max(K1+1, int(np.floor(tau))+1), Kmax+1):
                lam = (1/tau - 1/K2)/(1/K1 - 1/K2)          # size-biased weight of K1
                if 0 <= lam <= 1:
                    c = concurrence(lam*rh[K1] + (1-lam)*rh[K2])
                    if c > best: best, bestarg = c, (K1, K2, lam)
        env.append(best); arg.append(bestarg)
    env = np.array(env)
    w, EN = age_law_from_hazard(sched)
    csched = concurrence(m.rho_from_w(w))
    np.savez(f"data/cw_budget_{tag}.npz", K=np.arange(1, Kmax+1), sharp=sv, p=ps, const=cconst,
             tau=taus, envelope=env, sched_mean=EN, sched_val=csched)
    i = np.argmin(abs(taus-EN))
    print(f"{tag}: schedule mean <N> = {EN:.4f}, concurrence {csched:.4f}; "
          f"constant probability 1/<N>: {concurrence(m.rho_const(1/EN)):.4f}; best at this budget: {env[i]:.4f}")
    if len(arg[i]) == 3:
        K1, K2, lam = arg[i]
        F1 = (lam/K1)/(lam/K1 + (1-lam)/K2)                 # waiting-time probability of K1
        print(f"   attained by periods {K1} and {K2} steps, drawn with probabilities {F1:.3f} and {1-F1:.3f}")
    else:
        print(f"   attained by the single period K = {arg[i][0]} (budget not binding; best K overall {int(sv.argmax())+1})")
