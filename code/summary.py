"""Print the summary statistics quoted in the paper from the saved scans in data/
(run compute_cw.py and compute_murauer.py first, or use the saved files), together
with the Carollo-Wald values that need a short direct computation.

Run:  python3 summary.py
"""
import numpy as np
from scipy.optimize import minimize_scalar
from qsr import carollo_wald, concurrence, size_biased_from_hazard

# ---------------------------------------------------------------- Carollo-Wald
d = np.load("data/cw_vscan.npz")
gain = d["best_sharp"] - d["best_const"]
print("Carollo-Wald, V scan (%d values in [%g, %g]):" % (len(d["V"]), d["V"][0], d["V"][-1]))
print("   best fixed period never below best constant rate: %s (min gain %.4f)" % (bool((gain >= -1e-12).all()), gain.min()))
print("   largest best fixed period %.4f at V = %.3f; largest best constant rate %.4f at V = %.3f"
      % (d["best_sharp"].max(), d["V"][d["best_sharp"].argmax()], d["best_const"].max(), d["V"][d["best_const"].argmax()]))
print("   optimal periods between %d and %d steps" % (d["Kopt"].min(), d["Kopt"].max()))

ramp = lambda s: min(0.08, 1e-3*(s-1))
cosr = lambda s: (1-np.cos(s-1))/2
for V, sched, name, tag in [(1.0, ramp, "ramp", "V1"), (2.0, cosr, "cosine", "V2")]:
    b = np.load(f"data/cw_budget_{tag}.npz")
    m = carollo_wald(V)
    K, mu, EN = size_biased_from_hazard(sched)
    keep = mu > 1e-16
    middle = sum(mk*concurrence(m.rho_sharp(int(k))) for k, mk in zip(K[keep], mu[keep]))
    ic, ik = int(b["const"].argmax()), int(b["sharp"].argmax())
    # refine the best constant probability between the neighbours of the grid maximum
    r = minimize_scalar(lambda p: -concurrence(m.rho_const(p)), bounds=(b["p"][max(ic-1, 0)], b["p"][ic+1]),
                        method="bounded", options={"xatol": 1e-10})
    i = int(np.argmin(abs(b["tau"] - float(b["sched_mean"]))))
    print(f"Carollo-Wald, V = {V:g}, {name} schedule: <N> = {float(b['sched_mean']):.2f}")
    print(f"   schedule {float(b['sched_val']):.3f}; middle term of the inequality chain {middle:.3f}")
    print(f"   best constant p: {-r.fun:.3f} (p = {r.x:.3f}); constant p = 1/<N>: "
          f"{concurrence(m.rho_const(1/float(b['sched_mean']))):.3f}")
    print(f"   best fixed period: {b['sharp'][ik]:.3f} (K = {int(b['K'][ik])}); best at the schedule's budget: "
          f"{b['envelope'][i]:.3f} (periods printed by compute_cw.py)")

# ---------------------------------------------------------------- Murauer plane
P = np.load("data/murauer_plane.npz")
bc, bs, Ko = P["best_const"], P["best_sharp"], P["Kopt"]
g = bs - bc
a, c = np.unravel_index(Ko.argmax(), Ko.shape)
print("Murauer model, plane: %d points (%d values of Omega in [%g, %g], %d of J in [%g, %g])"
      % (bc.size, len(P["Omega"]), P["Omega"][0], P["Omega"][-1], len(P["J"]), P["J"][0], P["J"][-1]))
print("   fixed period wins at every point: %s; smallest gain %.4f, median gain %.2f" % (bool((g > 0).all()), g.min(), np.median(g)))
print("   median best constant rate %.2f, median best fixed period %.2f (ratio of medians %.2f, median of ratios %.2f)"
      % (np.median(bc), np.median(bs), np.median(bs)/np.median(bc), np.median(bs/bc)))
print("   optimal period: median %g steps, %.0f%% of the plane at 20 steps or fewer, longest %d at Omega = %.2f, J = %.2f"
      % (np.median(Ko), 100*np.mean(Ko <= 20), Ko.max(), P["Omega"][a], P["J"][c]))
print("   largest values: %.5f (constant rate), %.5f (fixed period)" % (bc.max(), bs.max()))

# ---------------------------------------------------------------- Murauer line
L = np.load("data/murauer_line.npz")
print("Murauer model, line Omega = 1 (%d values of J): QFI for J_z" % len(L["J"]))
print("   best fixed period: max %.2f, median %.2f, above 2 on %.0f%% of the line"
      % (L["qs"].max(), np.median(L["qs"]), 100*np.mean(L["qs"] > 2)))
print("   best constant rate: max %.2f, median %.2f; smallest difference %.2f"
      % (L["qc"].max(), np.median(L["qc"]), (L["qs"] - L["qc"]).min()))

# ---------------------------------------------------------------- random Hamiltonians
R = np.load("data/random_two_qubit.npz")
rg = R["best_sharp"] - R["best_const"]
print("Random two-qubit Hamiltonians (%d): largest best constant rate %.2f, largest best fixed period %.2f"
      % (len(rg), R["best_const"].max(), R["best_sharp"].max()))
print("   fixed period never worse: %s; median gain %.2f" % (bool((rg >= -1e-12).all()), np.median(rg)))
