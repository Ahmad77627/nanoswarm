"""
nanoswarm.plots
===============

Figures. Journal conventions, not dashboard conventions: no gridline clutter,
colourblind-safe (Okabe-Ito), everything labelled with units, vector output.

Figure 1 is the paper's central claim and should be the first thing a reviewer sees.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap, BoundaryNorm

from . import params as P
from . import physics as ph
from . import envelope as env

# Okabe-Ito: distinguishable under all common colour vision deficiencies
OKABE = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00",
             purple="#CC79A7", sky="#56B4E9", yellow="#F0E442", black="#000000")

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.6,
})


def figure_capture_floor(path="fig2_capture_floor.pdf"):
    """FIGURE 2 -- critical cluster radius. Shows single SPIONs are never captured."""
    gB, U, a_crit = env.sweep_capture_floor()   # transport criterion (validated)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    cs = ax.pcolormesh(gB, U * 1e3, (a_crit * 1e6).T,
                       norm=LogNorm(vmin=0.1, vmax=100), cmap="viridis", shading="auto")
    cb = fig.colorbar(cs, ax=ax); cb.set_label(r"critical cluster radius $a_{crit}$ ($\mu$m)")
    ax.contour(gB, U * 1e3, (a_crit * 1e6).T, levels=[P.R_P.value * 1e6],
               colors=[OKABE["red"]], linewidths=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\nabla B$ (T m$^{-1}$)")
    ax.set_ylabel(r"local velocity (mm s$^{-1}$)")
    ax.set_title("Transport-limited capture floor (validated vs Furlani 2007)")
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_dispersal(path="fig3_dispersal_vs_ischaemia.pdf"):
    """FIGURE 3 -- self-limited dispersal against tissue ischaemic tolerance.

    This is the honest version of the manuscript's safety claim: the swarm really
    does disperse itself, but whether that is fast enough is tissue-dependent,
    and the dissolution rate carries three orders of magnitude of uncertainty.
    """
    k, t, tol = env.sweep_dispersal_vs_tissue()
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    finite = np.isfinite(t)
    ax.plot(k[finite] * 1e9, t[finite] / 3600.0, color=OKABE["blue"], lw=2,
            label="dispersal time")

    colors = [OKABE["red"], OKABE["orange"], OKABE["purple"], OKABE["green"], OKABE["sky"]]
    for (name, ts), c in zip(sorted(tol.items(), key=lambda x: x[1]), colors):
        ax.axhline(ts / 3600.0, color=c, ls="--", lw=1.1)
        ax.text(k[0] * 1e9, ts / 3600.0 * 1.06, name.replace("_", " "),
                fontsize=7.5, color=c)

    ax.axvspan(P.K_DISSOLVE.lo * 1e9, P.K_DISSOLVE.hi * 1e9,
               color="0.85", alpha=0.35, zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"core dissolution rate $k_{diss}$ (nm s$^{-1}$)")
    ax.set_ylabel("time to self-dispersal (h)")
    ax.set_title("Self-limited dispersal is a safety argument only in some tissues")
    ax.legend(loc="upper right")
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_rheology(path="fig4_rheology_coupling.pdf"):
    """FIGURE 4 -- the two-way coupling the original model omitted."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.4))

    g = np.logspace(-1, 5, 400)
    a1.loglog(g, ph.viscosity_carreau_yasuda(g) * 1e3, color=OKABE["blue"])
    a1.axhline(1.2, color=OKABE["red"], ls="--", lw=1.2)
    a1.text(1.5, 1.28, "1.2 mPa s used throughout\nthe original manuscript\n(this is PLASMA)",
            fontsize=7.5, color=OKABE["red"])
    a1.set_xlabel(r"shear rate $\dot\gamma$ (s$^{-1}$)")
    a1.set_ylabel("viscosity (mPa s)")
    a1.set_title("Carreau-Yasuda whole blood")

    phi = np.linspace(0, 0.63, 400)
    a2.semilogy(phi, ph.viscosity_krieger_dougherty(1.0, phi), color=OKABE["green"])
    a2.axvline(P.PHI_SAFE.value, color=OKABE["black"], ls=":", lw=1.2)
    a2.text(P.PHI_SAFE.value * 1.15, 2, "design ceiling", fontsize=7.5, rotation=90)
    a2.axvline(P.PHI_MAX.value, color=OKABE["red"], ls="--", lw=1.2)
    a2.text(P.PHI_MAX.value * 0.86, 2, "jamming", fontsize=7.5, rotation=90,
            ha="right", color=OKABE["red"])
    a2.set_xlabel(r"particle volume fraction $\phi$")
    a2.set_ylabel(r"$\eta_{eff}/\eta_0$")
    a2.set_title("Krieger-Dougherty: dose feeds back on flow")

    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(gB=None, Np=None, out=None, processes=None):
    """Generate every LIVE figure. Returns the list of paths written.

    The five figures of the paper, in order.
    """
    return [figure_dose_ceiling(),
            figure_capture_floor(),
            figure_dispersal(),
            figure_rheology(),
            figure_sensitivity()]


def figure_sensitivity(path="fig5_sensitivity.pdf", n_base=16384):
    """FIGURE 5 -- the invariance, demonstrated; and the two arbitrary choices.

    (a) Sobol indices for the delivered-payload ceiling. The seven magnetic and
        flow factors all change capture efficiency and all come out at zero.
    (b) The ceiling against the two numbers we chose rather than measured.
    """
    from . import sensitivity as sens
    from . import dose as ds

    r = sens.sobol_indices(n_base=n_base)
    order = sorted(sens.NAMES, key=lambda n: r["ST"][n])
    vals = [max(r["ST"][n], 0.0) for n in order]
    labs = [sens.LABELS[n] for n in order]
    cols = [OKABE["red"] if n in sens.MAGNETIC else OKABE["blue"] for n in order]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.0))
    fig.subplots_adjust(wspace=0.40)

    a1.barh(range(len(vals)), vals, color=cols, height=0.7)
    a1.set_yticks(range(len(vals)))
    a1.set_yticklabels(labs, fontsize=7.5)
    a1.set_xlabel("Sobol total-order index  $S_T$")
    a1.set_title("(a) Each changes capture efficiency; none changes the ceiling")
    # Zero-length bars are invisible, so say so explicitly rather than relying on
    # a colour the reader cannot see.
    for i, (v, n) in enumerate(zip(vals, order)):
        if v >= 0.01:
            a1.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=7.5)
        else:
            a1.text(0.008, i, "0", va="center", fontsize=7.5, color=OKABE["red"],
                    fontweight="bold")
    mag_sum = sum(r["ST"][n] for n in sens.MAGNETIC)
    a1.text(0.26, 1.2,
            "* = magnetic / flow factor\n"
            "every one of these changes\n"
            "capture efficiency, and none\n"
            "changes the delivered ceiling\n\n"
            + rf"$\sum S_T = {mag_sum:.0e}$" + "  (machine zero)",
            fontsize=7.5, color=OKABE["red"], va="bottom")
    a1.set_xlim(0, 1.0)

    R_t = ph.throat_radius()
    d = np.linspace(P.MAGNET_STANDOFF.lo, P.MAGNET_STANDOFF.hi, 200)
    a2.plot(d * 1e2, ds.max_delivered_iron_mass(R_t, L_accum=ph.capture_zone_length(d)),
            color=OKABE["blue"], lw=2)
    a2.set_xlabel("magnet standoff depth (cm)", color=OKABE["blue"])
    a2.set_ylabel(r"max deliverable iron oxide ($\mu$g)")
    a2.tick_params(axis="x", labelcolor=OKABE["blue"])

    a2b = a2.twiny()
    rise = np.linspace(P.MAX_RESISTANCE_RISE.lo, P.MAX_RESISTANCE_RISE.hi, 200)
    a2b.plot(rise * 100,
             ds.max_delivered_iron_mass(R_t,
                                        phi_safe=ph.phi_safe_from_flow_criterion(rise)),
             color=OKABE["orange"], lw=2, ls="--")
    a2b.set_xlabel("tolerable perfusion loss (%)", color=OKABE["orange"])
    a2b.tick_params(axis="x", labelcolor=OKABE["orange"])
    a2b.spines["right"].set_visible(False)

    a2.axvline(P.MAGNET_STANDOFF.value * 1e2, color="k", ls=":", lw=1.1)
    a2.set_title("(b) The two remaining design choices")
    a2.text(0.03, 0.95,
            "both now DERIVED:\n"
            r"$L_{accum}=1.53\,d$" "\n"
            r"$\phi_{safe}$ from Krieger--Dougherty" "\n\n"
            "deeper target -> longer capture\nzone -> HIGHER ceiling",
            transform=a2.transAxes, fontsize=7, va="top", color="0.3")

    fig.savefig(path)
    plt.close(fig)
    return path


def figure_dose_ceiling(path="fig1_dose_ceiling.pdf"):
    """FIGURE 1 -- the dose ceiling and the magnet-invariance result.

    (a) Capture efficiency rises with gradient; the safe INJECTED dose falls as
        1/CE; the DELIVERED payload is flat. That flat line is the paper.
    (b) The delivered ceiling in clinical units against vessel calibre, for three
        stenosis severities.
    """
    from . import dose as ds

    gB, CE, N_inj, N_del = ds.dose_ceiling_curve()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    fig.subplots_adjust(wspace=0.42)

    a1.loglog(gB, N_inj, color=OKABE["red"], lw=2, label="max safe INJECTED dose")
    a1.loglog(gB, N_del, color=OKABE["green"], lw=2.4, label="max DELIVERED payload")
    a1b = a1.twinx()
    a1b.semilogx(gB, CE * 100, color=OKABE["blue"], lw=1.5, ls="--",
                 label="capture efficiency")
    a1b.set_ylabel("capture efficiency (%)", color=OKABE["blue"])
    a1b.tick_params(axis="y", labelcolor=OKABE["blue"])
    a1b.set_ylim(0, 105)
    a1b.spines["top"].set_visible(False)

    a1.axvline(5.0, color="k", ls=":", lw=1.1)
    a1.text(5.6, N_inj.max() * 0.5, "clinical\n5 T/m", fontsize=7.5)
    a1.set_xlabel(r"field gradient $\nabla B$ (T m$^{-1}$)")
    a1.set_ylabel("particles")
    a1.set_title("(a) A better magnet buys no extra payload")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a1b.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5)

    R = np.logspace(np.log10(5e-6), np.log10(5e-4), 250)
    for s, c, lab in [(0.0, OKABE["blue"], "no stenosis"),
                      (0.50, OKABE["orange"], "50% stenosis"),
                      (0.80, OKABE["red"], "80% stenosis")]:
        R_t = ph.throat_radius(R, s)
        a2.loglog(2 * R * 1e6, ds.max_delivered_iron_mass(R_t), color=c, lw=2, label=lab)
    a2.set_xlabel(r"vessel diameter ($\mu$m)")
    a2.set_ylabel(r"max deliverable iron oxide ($\mu$g)")
    a2.set_title("(b) The ceiling is geometric")
    a2.legend(loc="upper left", fontsize=8)
    for x0, x1, name in [(8, 100, "arterioles"), (100, 500, "small arteries")]:
        a2.annotate("", xy=(x0, 2e-2), xytext=(x1, 2e-2),
                    arrowprops=dict(arrowstyle="<->", lw=0.9, color="0.45"))
        a2.text(np.sqrt(x0 * x1), 2.4e-2, name, fontsize=7, ha="center", color="0.35")

    fig.savefig(path)
    plt.close(fig)
    return path
