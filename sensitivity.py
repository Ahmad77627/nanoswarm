"""
nanoswarm.sensitivity
=====================

Variance-based (Sobol) sensitivity of the paper's headline number.

THE OUTPUT METRIC
-----------------
The maximum deliverable payload at the target (ug of iron oxide), computed via
`delivered_payload_ceiling`. Twelve inputs are varied: five geometric/threshold
and seven magnetic/flow.

The point of including the magnetic block is to demonstrate the central claim
numerically rather than algebraically. Field gradient, magnetisation, flux
density, cluster radius, velocity, viscosity and magnet length all change capture
efficiency substantially -- and the code evaluates CE from them and multiplies,
never applying the cancellation by hand. If the invariance is real their Sobol
indices must come out at zero. They do: the seven total-order indices sum to
~1e-32, i.e. machine zero.

A further consequence falls out of the same run: SPION core radius also has zero
index, because expressing the ceiling as a MASS cancels particle volume too. The
mass ceiling is phi_safe * pi R_throat^2 L_accum * rho_core -- geometry, an
occlusion threshold and a density. Nothing else.

What is left carrying the variance is exactly what should: vessel radius (0.89),
tolerable perfusion loss (0.03), magnet footprint (0.03), magnet standoff (0.03),
stenosis (0.03).

Note what those ARE. Since Aug 2026 the study is run over quantities a clinician or
engineer actually picks or measures -- not over derived intermediates. The
capture-zone length and the occlusion threshold used to appear here as free
parameters; both are now computed inside the target function from magnet geometry
and a stated tolerable perfusion loss (physics.capture_zone_length,
physics.phi_safe_from_flow_criterion), so the sensitivity study and the model can
no longer disagree about them.

Magnet FOOTPRINT was added after checking Barnsley et al. 2015. It had been missing,
and because it dominates the capture zone below 41 mm standoff, leaving it out made
the study understate what actually drives the ceiling -- standoff alone reported
0.010 with the footprint fixed, and 0.027 once the footprint was allowed to vary
alongside it.

Caveat on the ranked list: these indices are variances over the STATED input
ranges, not statements that the model is accurate. The capture-zone length carries
a separate 2.4x structural uncertainty (three defensible ways to combine standoff
and footprint) that no variance decomposition over those ranges can see, because it
is a disagreement about the FORM of the relation rather than the value of an input.
See physics.capture_zone_bounds and quote the ceiling as a range.

METHOD
------
Saltelli sampling with Jansen estimators:
    S_i  = first-order  (Saltelli et al. 2010, Comput Phys Commun 181:259)
    S_Ti = total-order  (Jansen 1999, Comput Phys Commun 120:1)

Implemented directly so the dependency list stays numpy + matplotlib. Uses a
scrambled Sobol sequence when scipy is available and a seeded pseudo-random
fallback otherwise; the estimator is identical either way, only convergence differs.

No dependency on SALib, deliberately: a reviewer can read these forty lines.
"""

from __future__ import annotations

from multiprocessing import Pool
from typing import Optional

import numpy as np

from . import params as P
from . import physics as ph


# ---------------------------------------------------------------------------
# Uncertain inputs
#
# Ranges come straight from the parameter table -- these are the SAME lo/hi the
# manuscript will print, so the sensitivity study and Table 1 cannot disagree.
# ---------------------------------------------------------------------------

FACTORS = [
    # --- GEOMETRIC AND THRESHOLD: these are the only things that can matter -----
    ("R_vessel",  P.R_VESSEL.lo,   P.R_VESSEL.hi,   "vessel radius"),
    ("stenosis",  0.20,            0.85,            "stenosis severity"),
    ("standoff",  P.MAGNET_STANDOFF.lo, P.MAGNET_STANDOFF.hi, "magnet standoff depth"),
    ("L_array",   P.MAGNET_FOOTPRINT.lo, P.MAGNET_FOOTPRINT.hi, "magnet footprint"),
    ("dR_over_R", P.MAX_RESISTANCE_RISE.lo, P.MAX_RESISTANCE_RISE.hi,
                                                   "tolerable perfusion loss"),
    ("R_p",       P.R_P.lo,        P.R_P.hi,        "SPION core radius"),
    # --- MAGNETIC AND FLOW: included ON PURPOSE, to demonstrate they cancel -----
    ("grad_B",    P.GRAD_B.lo,     P.GRAD_B.hi,     "field gradient *"),
    ("Ms_eff",    P.MS_EFF.lo,     P.MS_EFF.hi,     "SPION magnetisation *"),
    ("B_applied", P.B_APPLIED.lo,  P.B_APPLIED.hi,  "applied flux density *"),
    ("a_cluster", 5 * P.R_P.lo,    50 * P.R_P.hi,   "cluster radius *"),
    ("U_mean",    P.U_MEAN.lo,     P.U_MEAN.hi,     "mean velocity *"),
    ("eta_inf",   P.ETA_INF.lo,    P.ETA_INF.hi,    "blood viscosity *"),
    ("L_magnet",  P.L_MAGNET.lo,   P.L_MAGNET.hi,   "magnet length *"),
]

NAMES = [f[0] for f in FACTORS]
LABELS = {f[0]: f[3] for f in FACTORS}

#: factors marked "*" enter capture efficiency but must cancel out of the ceiling
MAGNETIC = [n for n, _, _, lab in FACTORS if lab.endswith("*")]


def delivered_payload_ceiling(x: np.ndarray) -> np.ndarray:
    """THE QUANTITY THE PAPER CLAIMS. Max deliverable iron oxide (ug) at the target.

    Computed the LONG way on purpose -- capture efficiency is evaluated from the
    magnetic and flow inputs, the injected-dose ceiling is derived from it, and the
    delivered payload is the product. Nothing is cancelled by hand.

    If the invariance claim is right, the seven starred factors must come out with
    Sobol indices of exactly zero even though every one of them changes CE. That is
    a much stronger demonstration than quoting the algebra, because the algebra is
    never applied: the code multiplies N_injected by CE numerically.
    """
    from . import dose as _d
    (R_vessel, stenosis, standoff, L_array, dR_over_R, R_p,
     grad_B, Ms_eff, B_applied, a_cluster, U_mean, eta_inf, L_magnet) = x.T

    # Both were free choices until Aug 2026; both are now derived, so the
    # sensitivity study is over quantities you can actually pick or measure.
    L_accum = ph.capture_zone_length(standoff, L_array)
    phi_safe = ph.phi_safe_from_flow_criterion(dR_over_R)

    R_t = R_vessel * np.sqrt(1.0 - stenosis)
    U_t = U_mean / (1.0 - stenosis)

    CE = ph.capture_efficiency(a_cluster, R_t, U_t, grad_B, L_magnet=L_magnet,
                               eta=eta_inf, Ms=Ms_eff, B=B_applied)
    CE = np.clip(CE, 1e-12, None)
    N_inj = _d.max_injected_dose(CE, R_t, L_accum=L_accum, R_p=R_p, phi_safe=phi_safe)
    N_del = N_inj * CE                                    # <- the product, not the identity
    return N_del * (4.0 / 3.0) * np.pi * R_p ** 3 * P.RHO_CORE.value * 1e9   # ug


#: the sensitivity target
grad_B_threshold = delivered_payload_ceiling      # back-compat alias for older callers


# ---------------------------------------------------------------------------
# Saltelli sampling + Jansen estimators
# ---------------------------------------------------------------------------

def _sample_AB(n: int, k: int, seed: int = 12345):
    """Two INDEPENDENT n x k sample matrices in the unit hypercube.

    Subtle and worth stating, because getting it wrong is silent: draw n points in
    2k dimensions and split by COLUMN. Do not draw 2n points in k dimensions and
    split by row -- consecutive points of a Sobol sequence are correlated by
    construction, so the two halves are not independent, and the Saltelli
    estimators assume independence. Doing it the wrong way here made the most
    influential factor in the model (vessel radius, a 3285x swing under direct
    perturbation) report S_T = 0.000, and dropped the sum of first-order indices
    to 0.39. Validated against the Ishigami function in test_estimator().
    """
    try:
        from scipy.stats import qmc
        u = qmc.Sobol(d=2 * k, scramble=True, seed=seed).random(n)
    except Exception:
        u = np.random.default_rng(seed).random((n, 2 * k))
    return u[:, :k], u[:, k:]


def _scale(u: np.ndarray) -> np.ndarray:
    """Map unit hypercube to the factor ranges. Log-uniform where the range
    spans more than a decade, which is the honest prior for a quantity known
    only to order of magnitude."""
    out = np.empty_like(u)
    for j, (_, lo, hi, _) in enumerate(FACTORS):
        if hi / lo > 10.0:
            out[:, j] = np.exp(np.log(lo) + u[:, j] * (np.log(hi) - np.log(lo)))
        else:
            out[:, j] = lo + u[:, j] * (hi - lo)
    return out


def sobol_indices(n_base: int = 16384, seed: int = 12345,
                  transform: str = "log10", processes: Optional[int] = None):
    """First-order and total-order Sobol indices for grad_B_threshold.

    Total model evaluations = n_base * (k + 2). With n_base = 16384 and k = 12
    that is 229k evaluations -- under a second, vectorised. `processes` is
    accepted for interface symmetry but the evaluation is already vectorised in
    numpy, so it is not used; there is nothing here worth distributing.

    WHY transform='log10' IS THE DEFAULT -- read this before changing it.

    The raw threshold spans six decades across the parameter ranges (0.006 to
    ~46,000 T/m). On that output the top 0.1% of samples carry ~60% of the total
    sum of squares, so a variance decomposition measures whatever drives the
    extreme tail and is estimator noise everywhere else. Run with
    transform='none' and vessel radius reports S_T = 0.000 despite being, by
    direct one-at-a-time perturbation, the single most influential factor
    (3285x swing). That is a diagnostic artefact, not physics.

    Decomposing log10(threshold) fixes it, and is the honest question anyway:
    we care whether the answer is 5 T/m or 500 T/m, not about linear differences
    between two unreachable numbers. It also makes the indices interpretable --
    the threshold is close to a product of powers, so log10 is nearly additive
    in the log-inputs and the first-order indices nearly sum to one. Any large
    gap between S1 and S_T is then real interaction, not tail noise.
    """
    k = len(FACTORS)
    uA, uB = _sample_AB(n_base, k, seed)
    A, B = _scale(uA), _scale(uB)

    if transform == "log10":
        def f(x):
            return np.log10(np.clip(grad_B_threshold(x), 1e-12, None))
    elif transform == "none":
        f = grad_B_threshold
    else:
        raise ValueError("transform must be 'log10' or 'none'")

    yA, yB = f(A), f(B)
    varY = np.var(np.concatenate([yA, yB]), ddof=1)

    S1, ST = {}, {}
    for i, name in enumerate(NAMES):
        AB = A.copy()
        AB[:, i] = B[:, i]
        yAB = f(AB)
        # Saltelli 2010 first-order; Jansen 1999 total-order
        S1[name] = float(np.mean(yB * (yAB - yA)) / varY)
        ST[name] = float(np.mean((yA - yAB) ** 2) / (2.0 * varY))

    # Report the threshold itself (not the transformed value) for the spread stats.
    y_raw = np.concatenate([grad_B_threshold(A), grad_B_threshold(B)])
    return dict(S1=S1, ST=ST, y=y_raw, var=float(varY), transform=transform,
                n_eval=n_base * (k + 2))


def report(n_base: int = 16384, transform: str = "log10", verbose: bool = True):
    """Run the analysis and print a ranked table plus the threshold's own spread."""
    r = sobol_indices(n_base=n_base, transform=transform)
    y = r["y"]
    pct = np.percentile(y, [5, 50, 95])

    order = sorted(NAMES, key=lambda n: r["ST"][n], reverse=True)

    if verbose:
        print("\n" + "=" * 74)
        print("SOBOL SENSITIVITY  --  maximum deliverable payload (ug Fe oxide)")
        print("=" * 74)
        print(f"  model evaluations : {r['n_eval']:,}"
              f"   (indices computed on {r['transform']} of the threshold)")
        print(f"  median ceiling    : {pct[1]:.3g} ug")
        print(f"  90% interval      : {pct[0]:.3g} - {pct[2]:.3g} ug")
        mag_total = sum(r["ST"][n] for n in MAGNETIC)
        print(f"\n  SUM of total-order indices over the 7 MAGNETIC/FLOW factors:"
              f" {mag_total:.2e}")
        print("  (grad_B, magnetisation, flux density, cluster size, velocity,")
        print("   viscosity, magnet length -- every one of them changes capture")
        print("   efficiency, and none of them changes the delivered ceiling.)")
        print(f"  sum of first-order indices: {sum(r['S1'].values()):.2f}"
              "   (near 1.0 means the response is close to additive in log space)")
        print("\n  {:<28s} {:>8s} {:>8s}".format("parameter", "S1", "S_total"))
        print("  " + "-" * 46)
        for name in order:
            print(f"  {LABELS[name]:<28s} {r['S1'][name]:>8.3f} {r['ST'][name]:>8.3f}")
        print("=" * 74)
        top = order[0]
        print(f"  Dominant factor: {LABELS[top]} (S_T = {r['ST'][top]:.2f}).")
        neg = [n for n in NAMES if r["ST"][n] < 0.01]
        if neg:
            print(f"  Negligible (S_T < 0.01): {', '.join(LABELS[n] for n in neg)}.")
            print("  These can stay as cited ranges; no further literature work needed.")
        print("=" * 74 + "\n")
    return r


# ---------------------------------------------------------------------------
# Estimator validation
# ---------------------------------------------------------------------------

def test_estimator(n_base: int = 32768, verbose: bool = True):
    """Validate the Saltelli/Jansen machinery on the Ishigami function.

    Ishigami has closed-form Sobol indices, so this separates "my estimator is
    broken" from "the physics is surprising". Run it whenever the indices look
    implausible.

        f(x) = sin(x1) + a sin^2(x2) + b x3^4 sin(x1),  xi ~ U(-pi, pi)

    with a = 7, b = 0.1. Note x3 has S1 = 0 exactly but S_T = 0.244: it acts
    only through its interaction with x1. A correct implementation must show that.
    """
    a, b = 7.0, 0.1
    def ishigami(x):
        return (np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2
                + b * x[:, 2] ** 4 * np.sin(x[:, 0]))

    Vx = a ** 2 / 8 + b * np.pi ** 4 / 5 + b ** 2 * np.pi ** 8 / 18 + 0.5
    exact_S1 = {"x1": (0.5 * (1 + b * np.pi ** 4 / 5) ** 2) / Vx,
                "x2": (a ** 2 / 8) / Vx,
                "x3": 0.0}
    exact_ST = {"x1": exact_S1["x1"] + (8 * b ** 2 * np.pi ** 8 / 225) / Vx,
                "x2": exact_S1["x2"],
                "x3": (8 * b ** 2 * np.pi ** 8 / 225) / Vx}

    uA, uB = _sample_AB(n_base, 3, seed=999)
    A, B = -np.pi + 2 * np.pi * uA, -np.pi + 2 * np.pi * uB
    yA, yB = ishigami(A), ishigami(B)
    varY = np.var(np.concatenate([yA, yB]), ddof=1)

    rows, ok = [], True
    for i, nm in enumerate(["x1", "x2", "x3"]):
        AB = A.copy(); AB[:, i] = B[:, i]
        yAB = ishigami(AB)
        s1 = float(np.mean(yB * (yAB - yA)) / varY)
        st = float(np.mean((yA - yAB) ** 2) / (2 * varY))
        good = abs(s1 - exact_S1[nm]) < 0.02 and abs(st - exact_ST[nm]) < 0.02
        ok &= good
        rows.append((nm, s1, exact_S1[nm], st, exact_ST[nm], good))

    if verbose:
        print("\n" + "=" * 68)
        print("ESTIMATOR VALIDATION  --  Ishigami function (analytic indices)")
        print("=" * 68)
        print("  {:<5s} {:>8s} {:>8s}   {:>8s} {:>8s}".format(
            "", "S1", "exact", "S_total", "exact"))
        for nm, s1, e1, st, et, good in rows:
            print(f"  {nm:<5s} {s1:>8.3f} {e1:>8.3f}   {st:>8.3f} {et:>8.3f}"
                  f"   [{'PASS' if good else 'FAIL'}]")
        print("=" * 68)
        print(f"  {'ESTIMATOR CORRECT' if ok else 'ESTIMATOR BROKEN'}"
              f"  ({n_base * 5:,} evaluations)")
        print("=" * 68 + "\n")
    return ok
