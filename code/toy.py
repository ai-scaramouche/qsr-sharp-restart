"""Two-qubit toy model H = J sx sx, reset to |00>: closed forms (J = 1)."""
import numpy as np
from scipy.optimize import brentq

def C_sharp(u):  # u = J T
    x = 2*u; return (1 - np.cos(x))/x
def C_poisson(u):  # u = J <tau> = J / r
    return 2*u/(1 + 4*u**2)

def budget_envelope(us):
    """max over renewal protocols with J<tau> >= u: concave hull of h(y) = y(1-cos(1/y)), y = 1/(2JT)."""
    y = np.concatenate([np.linspace(1e-4, 3, 300000)])
    h = y*(1 - np.cos(1/y))
    # upper concave hull (monotone chain) including origin (y->0, h->0)
    pts = np.column_stack([np.concatenate([[0.0], y]), np.concatenate([[0.0], h])])
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2-x1)*(p[1]-y1) - (y2-y1)*(p[0]-x1) >= 0: hull.pop()
            else: break
        hull.append(tuple(p))
    hull = np.array(hull)
    out = []
    for u in us:
        y0 = 1/(2*u)
        mask = hull[:, 0] <= y0
        # envelope value at y0 (interpolate on hull), then running max over y <= y0
        val = np.interp(y0, hull[:, 0], hull[:, 1])
        out.append(max(val, hull[mask, 1].max() if mask.any() else 0))
    return np.array(out)

if __name__ == "__main__":
    xs = brentq(lambda x: np.tan(x/2) - x, 2.0, 3.0)
    print("x* =", xs, "JT* =", xs/2, "C* =", (1-np.cos(xs))/xs)
    print("Poisson max at J/r = 1/2:", C_poisson(0.5))
    u = np.pi
    print("at J<tau>=pi: Poisson", C_poisson(u), "bound", 1/u, "envelope", budget_envelope([u])[0])
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda t: -C_sharp(t), bounds=(np.pi, 2*np.pi), method="bounded")
    print("best single sharp with JT>=pi:", -r.fun, "at JT=", r.x)
    # Poisson middle bound: Gamma(2) average of sharp values, rate r = 2J
    from scipy.integrate import quad
    rr = 2.0
    mid = quad(lambda T: rr**2*T*np.exp(-rr*T)*C_sharp(T), 0, 60, limit=400)[0]
    print("Poisson r=2J: value 0.5, Gamma(2)-average of sharp values", mid)
    print("envelope check u in [0.3,0.5,1,1.57,2,3]:", budget_envelope([0.3, 0.5, 1, np.pi/2, 2, 3]))
    # reset budget at J<tau> = pi: two optimal size-biased laws on odd multiples of pi/(2J)
    for (T1, T2, m1) in [(np.pi/2, 3*np.pi/2, 0.25), (np.pi/2, 5*np.pi/2, 0.375)]:
        F1 = (m1/T1)/(m1/T1 + (1-m1)/T2)
        print(f"periods JT = {T1:.4f}, {T2:.4f}: mu = ({m1}, {1-m1}), waiting probabilities ({F1:.3f}, {1-F1:.3f}), "
              f"mean J<tau> = {F1*T1 + (1-F1)*T2:.4f}, C = {m1*C_sharp(T1) + (1-m1)*C_sharp(T2):.4f} (1/pi = {1/np.pi:.4f})")
