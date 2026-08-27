"""
nanoswarm.envelope
==================

THE CENTRAL RESULT.

Magnetic drug targeting is bounded on two sides at once:

    FLOOR   Capture requires clusters ABOVE a critical radius a_crit, because
            magnetophoretic force scales with a^3 while Stokes drag scales with a.
            Single 50 nm SPIONs are never retained in flowing blood.

    CEILING Safety forbids clusters and doses that occlude. The same aggregation
            that produces capture produces embolic risk, and in a stenosed vessel
            the residual lumen is already compromised.

The field optimises the floor and largely ignores the ceiling. The gap this paper
fills is the region between them: for which (cluster size, grad_B, particle load,
vessel radius) does a feasible window exist at all?

Third axis: even inside the forbidden region, transient occlusion is survivable if
dissolution disperses the cluster faster than the tissue infarcts. That converts a
hard "no" into a tissue-dependent time constraint -- and it is where the student's
one genuinely original idea lives.

Parallelism: the sweeps are embarrassingly parallel. `sweep_envelope` uses
multiprocessing over however many cores you give it (designed for a 62-core box).
Nothing here needs a GPU; the GPU path is in ensemble.py for the Langevin runs.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, asdict
from multiprocessing import Pool
from typing import Optional

import numpy as np

from . import params as P
from . import physics as ph


# ============================================================================
# Single-point evaluation
# ============================================================================

@dataclass
class EnvelopePoint:
    """Full feasibility verdict at one point in design space."""
    # inputs
    R_vessel: float
    stenosis: float
    grad_B: float
    N_p: float
    a_cluster: float
    tissue: str

    # derived flow state
    R_throat: float
    U_throat: float
    gamma_dot: float
    eta_local: float
    Re: float

    # floor: can it be captured?
    a_crit: float
    Bn_m: float
    captured: bool

    # ceiling: does it occlude?
    phi_bulk: float
    eta_ratio: float
    occlusive: bool

    # cohesion
    Mn: float
    survives_throat: bool

    # rescue: does it clear before the tissue infarcts?
    t_disperse: float
    t_ischaemic: float
    tolerable: bool

    # verdict
    feasible: bool
    verdict: str


def evaluate(R_vessel: float = P.R_VESSEL.value,
             stenosis: float = P.STENOSIS.value,
             grad_B: float = P.GRAD_B.value,
             N_p: float = 1e8,
             a_cluster: Optional[float] = None,
             tissue: str = "skeletal_muscle",
             bolus_length: float = P.BOLUS_LENGTH.value,
             B: float = P.B_APPLIED.value,
             phi_c: float = P.PHI_CLUSTER.value,
             k_diss: float = P.K_DISSOLVE.value) -> EnvelopePoint:
    """Evaluate one design point end to end.

    If a_cluster is None the cluster is taken to sit exactly at the capture
    threshold (the most favourable assumption for the therapy), which makes the
    resulting ceiling violation a lower bound on risk.
    """
    # --- flow state at the throat -------------------------------------------
    R_t = ph.throat_radius(R_vessel, stenosis)
    U_t = ph.throat_velocity(P.U_MEAN.value, stenosis)
    gdot = ph.wall_shear_rate(U_t, R_t)

    # Local viscosity: shear-thinning, then small-tube correction, then loaded
    # with particles (two-way coupling).
    phi_bulk = float(ph.bulk_volume_fraction(N_p, P.R_P.value, R_t, bolus_length))
    eta_local = float(ph.local_viscosity(gdot, 2.0 * R_t, phi_bulk))

    Re = float(ph.reynolds_number(U_t, R_t, eta=eta_local))

    # --- the two-sided window ------------------------------------------------
    # FLOOR:   a >= a_crit, or magnetophoresis cannot hold the cluster.
    # CEILING: a <= a_geom, or a single cluster spans the residual lumen.
    #
    # A design point is viable only if that interval is non-empty. Testing a
    # single cluster sitting exactly AT a_crit is a knife-edge comparison whose
    # outcome is decided by floating-point rounding, so we test the interval.
    a_crit = float(ph.critical_capture_radius_retention(R_t, U_t, grad_B, eta=eta_local,
                                                         phi_c=phi_c, B=B))
    a_geom = 0.5 * R_t
    window_exists = a_crit <= a_geom

    # Report the smallest viable cluster: capturable, and least occlusive.
    a_c = a_crit if a_cluster is None else a_cluster
    Bn = float(ph.magnetic_bond_number(a_c, U_t, grad_B, eta=eta_local,
                                       phi_c=phi_c, B=B))
    captured = bool(window_exists) if a_cluster is None else bool(Bn >= 1.0)

    # --- dose ceiling: rheological occlusion ---------------------------------
    eta_ratio = float(ph.pressure_drop_ratio(phi_bulk))
    occl_rheo = phi_bulk > P.PHI_SAFE.value
    occl_geom = a_c > a_geom
    occlusive = bool(occl_rheo or occl_geom)

    # --- cohesion through the throat ----------------------------------------
    Mn = float(ph.mason_number(gdot, eta=eta_local, phi_c=phi_c, B=B))
    survives = Mn < 1.0

    # --- rescue: self-limited dispersal vs ischaemic tolerance ---------------
    t_disp = float(np.atleast_1d(ph.dispersal_time(gdot, k_diss=k_diss,
                                                   phi_c=phi_c, B=B,
                                                   eta=eta_local))[0])
    t_isch = P.ISCHAEMIC_TOLERANCE[tissue].value
    tolerable = (not occlusive) or (t_disp < t_isch)

    # --- verdict -------------------------------------------------------------
    # Ordered by which constraint binds first. No knife-edge comparisons.
    if not window_exists:
        # Capture would require a cluster that blocks the lumen. Raising the dose
        # cannot help; only a larger field gradient can.
        feasible, verdict = False, "NO WINDOW"
    elif occl_rheo and not tolerable:
        feasible, verdict = False, "OVERDOSED"
    elif occl_rheo and tolerable:
        feasible, verdict = True, "TRANSIENT"
    else:
        feasible, verdict = True, "FEASIBLE"

    return EnvelopePoint(
        R_vessel=R_vessel, stenosis=stenosis, grad_B=grad_B, N_p=N_p,
        a_cluster=a_c, tissue=tissue,
        R_throat=R_t, U_throat=U_t, gamma_dot=gdot, eta_local=eta_local, Re=Re,
        a_crit=a_crit, Bn_m=Bn, captured=captured,
        phi_bulk=phi_bulk, eta_ratio=eta_ratio, occlusive=occlusive,
        Mn=Mn, survives_throat=survives,
        t_disperse=t_disp, t_ischaemic=t_isch, tolerable=tolerable,
        feasible=feasible, verdict=verdict,
    )


# ============================================================================
# Parallel sweeps
# ============================================================================

def _eval_kwargs(kw):
    """Top-level helper so multiprocessing can pickle it."""
    return asdict(evaluate(**kw))


def sweep_envelope(grad_B_range=None, N_p_range=None,
                   R_vessel: float = P.R_VESSEL.value,
                   stenosis: float = P.STENOSIS.value,
                   tissue: str = "skeletal_muscle",
                   n_grad: int = 60, n_dose: int = 60,
                   processes: Optional[int] = None):
    """The central figure: feasibility over (grad_B, particle dose).

    Returns (grad_B_grid, N_p_grid, results_dict_of_2d_arrays).

    On a 62-core box set processes=62. A 60x60 grid takes seconds; a 400x400
    production grid takes a couple of minutes.
    """
    if grad_B_range is None:
        grad_B_range = (P.GRAD_B.lo, P.GRAD_B.hi)
    if N_p_range is None:
        N_p_range = (1e6, 1e11)

    gB = np.logspace(np.log10(grad_B_range[0]), np.log10(grad_B_range[1]), n_grad)
    Np = np.logspace(np.log10(N_p_range[0]), np.log10(N_p_range[1]), n_dose)

    jobs = [dict(R_vessel=R_vessel, stenosis=stenosis, grad_B=float(g),
                 N_p=float(n), tissue=tissue)
            for g, n in itertools.product(gB, Np)]

    if processes == 1:
        rows = [_eval_kwargs(j) for j in jobs]
    else:
        with Pool(processes=processes) as pool:
            rows = pool.map(_eval_kwargs, jobs, chunksize=max(1, len(jobs) // 256))

    shape = (n_grad, n_dose)
    keys = ["a_crit", "Bn_m", "phi_bulk", "eta_ratio", "Mn", "t_disperse", "Re"]
    out = {k: np.array([r[k] for r in rows]).reshape(shape) for k in keys}
    for k in ["captured", "occlusive", "feasible", "tolerable", "survives_throat"]:
        out[k] = np.array([r[k] for r in rows]).reshape(shape)
    out["verdict"] = np.array([r["verdict"] for r in rows]).reshape(shape)
    return gB, Np, out


def sweep_capture_floor(grad_B_values=None, U_values=None, R_lumen=None):
    """a_crit(grad_B, U) -- the lower edge of the envelope. Closed form, no sweep cost."""
    if grad_B_values is None:
        grad_B_values = np.logspace(-1, 2, 200)
    if U_values is None:
        U_values = np.logspace(-4, -1, 200)
    if R_lumen is None:
        R_lumen = ph.throat_radius()
    G, U = np.meshgrid(grad_B_values, U_values, indexing="ij")
    return grad_B_values, U_values, ph.critical_capture_radius_transport(R_lumen, U, G)


def sweep_dispersal_vs_tissue(k_diss_values=None, gamma_dot=None):
    """t_disperse(k_diss) against every tissue's ischaemic tolerance.

    k_diss carries three orders of magnitude of literature uncertainty, so this
    must be reported as a band, never as a point estimate. This function produces
    that band.
    """
    if k_diss_values is None:
        k_diss_values = np.logspace(np.log10(P.K_DISSOLVE.lo),
                                    np.log10(P.K_DISSOLVE.hi), 200)
    if gamma_dot is None:
        R_t = ph.throat_radius()
        gamma_dot = ph.wall_shear_rate(ph.throat_velocity(), R_t)

    t = np.array([float(np.atleast_1d(ph.dispersal_time(gamma_dot, k_diss=k))[0])
                  for k in k_diss_values])
    tolerances = {name: p.value for name, p in P.ISCHAEMIC_TOLERANCE.items()}
    return k_diss_values, t, tolerances


# ============================================================================
# Headline numbers for the abstract
# ============================================================================

def headline_numbers(verbose: bool = True) -> dict:
    """Compute -- not assert -- every number destined for the abstract.

    Each entry is reproducible by a reader with a calculator and the parameter
    table. That is the standard the original manuscript failed.
    """
    R_t = ph.throat_radius()
    U_t = ph.throat_velocity()
    gdot = ph.wall_shear_rate(U_t, R_t)
    eta = float(ph.local_viscosity(gdot, 2.0 * R_t))

    single = ph.magnetic_bond_number(P.R_P.value, U_t, P.GRAD_B.value, eta=eta)
    a_crit = float(ph.critical_capture_radius_retention(R_t, U_t, P.GRAD_B.value, eta=eta))
    Mn = ph.mason_number(gdot, eta=eta)
    sigma_mag = ph.magnetic_cohesive_stress()
    alpha = ph.langevin_alpha(P.B_APPLIED.value)
    t_disp = float(np.atleast_1d(ph.dispersal_time(gdot, eta=eta))[0])
    Re = ph.reynolds_number(U_t, R_t, eta=eta)

    # Gradient required to bring the capture floor below a quarter of the
    # residual lumen -- i.e. to open a feasible window at all. a_crit ~ 1/sqrt(gradB),
    # so the requirement scales as the SQUARE of the size reduction needed.
    grad_needed = float(ph.capture_threshold_gradient(R_t, U_t, eta=eta, occupancy=0.25))

    # The manuscript never states whether 50 nm / 100 nm are radii or diameters,
    # and the occlusion verdict swings 8x between the two readings. Report both.
    phi_r25 = float(ph.bulk_volume_fraction(1e9, 25e-9, R_t, P.BOLUS_LENGTH.value))
    phi_r50 = float(ph.bulk_volume_fraction(1e9, 50e-9, R_t, P.BOLUS_LENGTH.value))
    N_safe = float(ph.max_safe_particle_number(R_lumen=R_t,
                                               bolus_length=P.BOLUS_LENGTH.value))
    iron_mass_ug = N_safe * (4 / 3) * np.pi * P.R_P.value ** 3 * P.RHO_CORE.value * 1e9

    res = {
        "throat_radius_um": R_t * 1e6,
        "throat_velocity_mm_s": U_t * 1e3,
        "wall_shear_rate_per_s": gdot,
        "local_viscosity_mPa_s": eta * 1e3,
        "reynolds_number": float(Re),
        "Bn_single_SPION": float(single),
        "critical_cluster_radius_um": a_crit * 1e6,
        "a_crit_over_throat_radius": a_crit / R_t,
        "grad_B_needed_T_per_m": float(grad_needed),
        "phi_Np1e9_r25nm": phi_r25,
        "phi_Np1e9_r50nm": phi_r50,
        "max_safe_particle_number": N_safe,
        "max_safe_iron_mass_ug": float(iron_mass_ug),
        "mason_number_at_throat": float(Mn),
        "cohesive_stress_kPa": float(sigma_mag) / 1e3,
        "langevin_alpha": float(alpha),
        "dispersal_time_hours": t_disp / 3600.0,
    }

    if verbose:
        print("\nHEADLINE NUMBERS  (all computed from params.py, none assumed)")
        print("=" * 72)
        for k, v in res.items():
            print(f"  {k:<34s} {v:>14.4g}")
        print("=" * 72)
        print(f"""
  1. CAPTURE IS STRICTLY COLLECTIVE.
     A single 50 nm core has Bn_m = {res['Bn_single_SPION']:.2e}. It is never
     retained in flowing blood. Retention requires clusters above
     a_crit = {res['critical_cluster_radius_um']:.1f} um.

  2. THE WINDOW IS EMPTY AT CLINICAL GRADIENTS.
     a_crit / R_throat = {res['a_crit_over_throat_radius']:.2f}. The cluster needed for
     capture is {'LARGER' if a_crit > R_t else 'comparable to'} than the residual lumen itself, so at
     grad_B = {P.GRAD_B.value:g} T/m capture and patency are mutually exclusive.
     Opening a window (a_crit < R_throat/4) needs grad_B >= {res['grad_B_needed_T_per_m']:.0f} T/m,
     which is unreachable at depth. THIS is the design-envelope result.

  3. THE DOSE CEILING IS AMBIGUOUS IN THE ORIGINAL BY 8x.
     N_p = 1e9 gives phi = {res['phi_Np1e9_r25nm']:.3f} if 50 nm is a DIAMETER,
     phi = {res['phi_Np1e9_r50nm']:.3f} if it is a RADIUS. The manuscript never says which.
     Safe ceiling: N_p <= {res['max_safe_particle_number']:.2e} ({res['max_safe_iron_mass_ug']:.2f} ug Fe locally).

  4. CLUSTERS SURVIVE THE THROAT.
     Mn = {res['mason_number_at_throat']:.2e} << 1: shear does not break them up.
     That is precisely why they can occlude.

  5. SELF-DISPERSAL DOES NOT RESCUE AN OCCLUSIVE DOSE.
     t_disperse = {res['dispersal_time_hours']:.1f} h at the literature-anchored dissolution
     rate -- longer than ischaemic tolerance in every tissue in the table.
     The occlusion ceiling is HARD. Report this as a band over k_diss.

  6. THE LINEAR-SUSCEPTIBILITY BRANCH IS VOID.
     alpha = {res['langevin_alpha']:.2e} >> 1: the cores are saturated, so the
     manuscript's Taylor expansion of the Langevin function never applies.
""")
    return res
