"""Murauer et al. model: concurrence over the (Omega, J) plane, QFI along Omega = 1,
and best constant-rate and fixed-period values for 300 random two-qubit Hamiltonians.
Saves to data/.  Run:  python3 compute_murauer.py [plane | qfi | random | all]"""
import sys
import time
import numpy as np
from batch import *

which = sys.argv[1] if len(sys.argv) > 1 else "all"
t0 = time.time()

if which in ("plane", "all"):
    Oms = np.linspace(0.05, 6, 120)
    Js = np.linspace(0.05, 10, 200)
    bc = np.zeros((len(Oms), len(Js))); bs = np.zeros_like(bc); Ko = np.zeros_like(bc, dtype=np.int64)
    for a, Om in enumerate(Oms):
        for b, J in enumerate(Js):
            m = BModel(murauer_H(J, Om), RHO00)
            bc[a, b] = best_const(m, concurrence_b)[0]
            v, K = best_sharp(m, concurrence_b)
            bs[a, b], Ko[a, b] = v, K
        print(f"plane row {a+1}/{len(Oms)}  {time.time()-t0:.0f}s", flush=True)
    np.savez("data/murauer_plane.npz", Omega=Oms, J=Js, best_const=bc, best_sharp=bs, Kopt=Ko)

if which in ("qfi", "all"):
    Gz = 0.5 * (np.kron(sz, I2) + np.kron(I2, sz))
    fq = lambda r: qfi_b(r, Gz)
    Js = np.linspace(0.05, 10, 400)
    out = {k: [] for k in ("qc", "qs", "cc", "cs")}
    for J in Js:
        m = BModel(murauer_H(J, 1.0), RHO00)
        out["qc"].append(best_const(m, fq)[0]); out["qs"].append(best_sharp(m, fq)[0])
        out["cc"].append(best_const(m, concurrence_b)[0]); out["cs"].append(best_sharp(m, concurrence_b)[0])
    np.savez("data/murauer_line.npz", J=Js, **{k: np.array(v) for k, v in out.items()})
    print(f"qfi line done {time.time()-t0:.0f}s", flush=True)

if which in ("random", "all"):
    rng = np.random.default_rng(20261201)
    res = []
    for n in range(300):
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        H = (A + A.conj().T) / 2
        H *= rng.uniform(0.2, 3.0) / np.linalg.norm(H, 2)
        def rq():
            v = rng.normal(size=2) + 1j * rng.normal(size=2)
            return v / np.linalg.norm(v)
        psi = np.kron(rq(), rq())
        m = BModel(H, np.outer(psi, psi.conj()))
        res.append((best_const(m, concurrence_b)[0], best_sharp(m, concurrence_b)[0]))
    res = np.array(res)
    np.savez("data/random_two_qubit.npz", best_const=res[:, 0], best_sharp=res[:, 1])
    print(f"random done {time.time()-t0:.0f}s", flush=True)
