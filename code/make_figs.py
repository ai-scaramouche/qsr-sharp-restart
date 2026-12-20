"""Figures for the Letter and the Supplemental Material. Run after compute_*.py.

Fig. 1: (a) a non-increasing age density as a mixture of boxes (Poisson case);
        (b) two-qubit example, concurrence vs mean reset interval.
Fig. 2: Carollo-Wald model: (a) V scan; (b), (c) reset budget at V = 1, 2.
Fig. S1: Murauer model plane; Fig. S2: line Omega = 1 (concurrence, QFI).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from toy import C_sharp, C_poisson, budget_envelope

OUT = os.environ.get("FIGDIR", "../figures")
os.makedirs(OUT, exist_ok=True)

# Palette (checked for distinguishability on a light background): blue, orange, aqua.
C_SHARP, C_CONST, C_BUDGET = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 8, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "lines.linewidth": 1.4,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL1, COL2 = 3.375, 7.0


def tag(ax, s, x=0.03, y=0.95):
    ax.text(x, y, s, transform=ax.transAxes, va="top", ha="left", fontsize=8.5)


# ---------------------------------------------------------------------------- Fig. 1
fig, (axa, axb) = plt.subplots(1, 2, figsize=(COL1, 1.55), gridspec_kw=dict(wspace=0.34, width_ratios=[1, 1.25]))

# (a) w(a) = e^{-a} as a stack of uniform boxes (horizontal slices)
a = np.linspace(0, 4.2, 400)
w = np.exp(-a)
levels = np.linspace(0, 1, 7)
shades = ["#cfe2f9", "#a9cbf3"]
for k in range(len(levels) - 1):
    h0, h1 = levels[k], levels[k + 1]
    T = -np.log(max(h1, 1e-9)) if h1 < 1 else 0.0
    T0 = -np.log(h0) if h0 > 0 else a[-1]
    # slice between heights h0 and h1 under the curve: box of width T plus the curved cap
    xs = a[w >= h0]
    top = np.minimum(w[w >= h0], h1)
    axa.fill_between(xs, h0, top, color=shades[k % 2], lw=0)
axa.plot(a, w, color=C_SHARP, lw=1.4)
axa.set_xlim(0, 4.2); axa.set_ylim(0, 1.08)
axa.set_xlabel(r"age $a$  [$1/r$]", labelpad=1)
axa.set_ylabel(r"$w(a)$", labelpad=1)
axa.set_xticks([0, 2, 4]); axa.set_yticks([0, 0.5, 1])
axa.text(0.55, 0.86, r"$w(a)=\int\mu(dT)\,\frac{\mathbb{1}[a<T]}{T}$", fontsize=6.6)
tag(axa, "(a)", x=0.06, y=0.12)

# (b) two-qubit example
u = np.linspace(0.005, 4.0, 2000)
env = budget_envelope(u)
axb.plot(u, env, color=C_BUDGET, lw=2.4, alpha=0.9, zorder=2, label=r"best at budget")
axb.plot(u, C_sharp(u), color=C_SHARP, zorder=3, label=r"sharp")
axb.plot(u, C_poisson(u), color=C_CONST, ls=(0, (5, 1.5)), zorder=3, label=r"Poisson")
axb.plot([1.16556], [0.72461], "o", ms=3.2, color=C_SHARP, mec="white", mew=0.6, zorder=4)
axb.text(0.10, 0.64, r"$0.725$", fontsize=6.5, color=INK)
axb.text(2.45, 0.425, r"$=1/(J\langle\tau\rangle)$", fontsize=6.5, color=INK)
axb.set_xlim(0, 4); axb.set_ylim(0, 1.02)   # headroom above the curves for the legend
axb.set_xlabel(r"$J\langle\tau\rangle$", labelpad=1)
axb.set_ylabel(r"concurrence $\mathcal{C}(\rho_{\rm ss})$", labelpad=1)
axb.set_xticks([0, 1, 2, 3, 4]); axb.set_yticks([0, 0.25, 0.5, 0.75])
axb.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.8, borderaxespad=0.25, labelspacing=0.2)
tag(axb, "(b)", x=0.04, y=0.99)
fig.savefig(f"{OUT}/fig1_toy.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------- Fig. 2
d = np.load("data/cw_vscan.npz")
b1, b2 = np.load("data/cw_budget_V1.npz"), np.load("data/cw_budget_V2.npz")
fig, axs = plt.subplots(1, 3, figsize=(COL2, 1.85), gridspec_kw=dict(wspace=0.28))
ax = axs[0]
ax.plot(d["V"], d["best_sharp"], color=C_SHARP, label="best fixed period")
ax.plot(d["V"], d["best_const"], color=C_CONST, ls=(0, (5, 1.5)), label="best constant rate")
ax.plot([1.0], [float(b1["sched_val"])], marker="*", ms=7, color=INK, ls="none", label="ramp schedule")
ax.plot([2.0], [float(b2["sched_val"])], marker="D", ms=3.6, color=INK, ls="none", label="cosine schedule")
ax.set_xlim(0, 3); ax.set_ylim(0, 0.72)
ax.set_xlabel(r"$V$", labelpad=1); ax.set_ylabel(r"stationary concurrence", labelpad=1)
tag(ax, "(a)")

for ax, b, V, mk, ms, name, lab in [(axs[1], b1, 1, "*", 7, "ramp", "(b)"), (axs[2], b2, 2, "D", 3.6, "cosine", "(c)")]:
    p, cc = b["p"], b["const"]
    ax.plot(b["tau"], b["envelope"], color=C_BUDGET, lw=2.4, alpha=0.9, label=r"best at budget $\langle N\rangle$")
    ax.plot(1 / p, cc, color=C_CONST, ls=(0, (5, 1.5)), label="constant rate")
    K, sv = b["K"], b["sharp"]
    keep = K <= 150
    ax.plot(K[keep], sv[keep], "o", ms=2.4, color=C_SHARP, mec="none", label="fixed period $K$")
    ax.plot([float(b["sched_mean"])], [float(b["sched_val"])], marker=mk, ms=ms + 1, color=INK, ls="none", label="schedule")
    ax.set_xscale("log"); ax.set_xlim(1, 150); ax.set_ylim(0, 0.72)
    ax.set_xlabel(r"mean reset interval $\langle N\rangle$ (steps)", labelpad=1)
    ax.text(0.97, 0.95, rf"$V={V}$", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
    tag(ax, lab)
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=C_SHARP, marker="o", ms=2.4, mec="none", label="fixed period"),
           Line2D([], [], color=C_CONST, ls=(0, (5, 1.5)), label="constant rate"),
           Line2D([], [], color=C_BUDGET, lw=2.4, alpha=0.9, label="best at reset budget"),
           Line2D([], [], color=INK, marker="*", ms=7, ls="none", label="ramp schedule"),
           Line2D([], [], color=INK, marker="D", ms=3.6, ls="none", label="cosine schedule")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.90), ncol=5, handlelength=2.0, columnspacing=1.6, fontsize=7)
fig.savefig(f"{OUT}/fig2_carollo_wald.pdf")
plt.close(fig)
print("Figs. 1-2 written")

# ---------------------------------------------------------------------------- SM figures
if os.path.exists("data/murauer_plane.npz"):
    P = np.load("data/murauer_plane.npz")
    Om, J, bc, bs = P["Omega"], P["J"], P["best_const"], P["best_sharp"]
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.0), gridspec_kw=dict(wspace=0.35))
    ext = [J[0], J[-1], Om[0], Om[-1]]
    for ax, Z, t, cm, vmax in [(axs[0], bc, r"(a) best constant rate", "Blues", 0.75),
                               (axs[1], bs, r"(b) best fixed period", "Blues", 0.75),
                               (axs[2], bs - bc, r"(c) gain (b)$-$(a)", "Greens", None)]:
        im = ax.imshow(Z, origin="lower", aspect="auto", extent=ext, cmap=cm, vmin=0, vmax=vmax)
        ax.set_xlabel(r"$J$", labelpad=1); ax.set_ylabel(r"$\Omega$", labelpad=1)
        ax.set_title(t, fontsize=7.5, pad=3)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.ax.tick_params(labelsize=6)
    fig.savefig(f"{OUT}/figS1_murauer_plane.pdf"); plt.close(fig)
if os.path.exists("data/murauer_line.npz"):
    L = np.load("data/murauer_line.npz")
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.55), gridspec_kw=dict(wspace=0.42))
    for ax, s, c, yl, lab in [(axs[0], L["cs"], L["cc"], "concurrence", "(a)"),
                              (axs[1], L["qs"], L["qc"], r"QFI for $J_z$", "(b)")]:
        ax.plot(L["J"], s, color=C_SHARP, label="best fixed period")
        ax.plot(L["J"], c, color=C_CONST, ls=(0, (5, 1.5)), label="best constant rate")
        ax.set_xlabel(r"$J$ ($\Omega=1$)", labelpad=1); ax.set_ylabel(yl, labelpad=1); ax.set_xlim(0, 10); ax.set_ylim(bottom=0)
        tag(ax, lab, x=0.06, y=0.97)
    axs[0].legend(loc="lower right", handlelength=1.6)
    fig.savefig(f"{OUT}/figS2_murauer_line.pdf"); plt.close(fig)
    print("SM figures written")
