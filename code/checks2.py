import numpy as np
from qsr import *
m = carollo_wald(1.0)
for q in [0.5, 0.25, 0.1, 0.05]:
    F = {9: 1-q, 10: q}; EN = sum(k*p for k, p in F.items())
    rho = sum(k*p/EN*m.rho_sharp(k) for k, p in F.items())
    # ensemble age distribution: ages 0..9; hazard h(a+1) = Pr(N=a+1)/Pr(N>a)
    S = np.array([1.0]*9 + [q, 0.0])  # S(a), a = 0..10
    h = np.array([1 - S[a+1]/S[a] for a in range(10)])  # reset prob on step from age a
    w = S[:10]/S[:10].sum()
    d = np.zeros(10); d[0] = 1
    errs = {}
    for n in range(1, 5001):
        new = np.zeros(10); new[0] = (d*h).sum(); new[1:] = d[:-1]*(1-h[:-1]); d = new
        if n in (1000, 3000, 5000): errs[n] = np.abs(d-w).max()
    print(f"q={q}: C={concurrence(rho):.4f}, E[N]={EN}, age-law error {errs}")

# non-convex example: global optimum via concave envelope of the curve (c1, c2)
x = np.linspace(1e-4, 200, 400001)
c1 = np.sin(x)/x; c2 = 0.5 + np.sin(2*x)/(4*x)
pts = np.vstack([np.column_stack([c1, c2]), [[1.0, 1.0]]])
pts = pts[np.argsort(pts[:, 0])]
hull = []
for p in pts:
    while len(hull) >= 2:
        (x1, y1), (x2, y2) = hull[-2], hull[-1]
        if (x2-x1)*(p[1]-y1) - (y2-y1)*(p[0]-x1) >= 0: hull.pop()
        else: break
    hull.append(tuple(p))
hull = np.array(hull)
m1 = np.linspace(hull[0, 0], 1, 200001)
env = np.interp(m1, hull[:, 0], hull[:, 1])
v = env - m1**2
i = v.argmax()
print("non-convex global optimum:", v[i], "at E[cos] =", m1[i])
