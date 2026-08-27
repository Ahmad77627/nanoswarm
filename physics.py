"""
nanoswarm.physics
=================

Constitutive relations and force balances. Pure functions, no state, no plotting.

Everything here is either a textbook relation with the citation in the docstring,
or an explicit modelling choice flagged as such. Where the original manuscript
made a physical error, the correct relation is given and the error is named in
the docstring so it can be quoted directly in the response to reviewers.

All quantities SI.
"""

from __future__ import annotations
import numpy as np

from . import params as P

MU0 = P.MU0.value
KB = P.KB.value


# ============================================================================
# 1. BLOOD RHEOLOGY
# ============================================================================

def viscosity_carreau_yasuda(gamma_dot,
                             eta_0=P.ETA_0.value,
                             eta_inf=P.ETA_INF.value,
                             lam=P.CY_LAMBDA.value,
                             a=P.CY_A.value,
                             n=P.CY_N.value):
    """Shear-thinning whole-blood viscosity.

        eta(g) = eta_inf + (eta_0 - eta_inf) [1 + (lam g)^a]^((n-1)/a)

    Gijsen, van de Vosse & Janssen (1999) J Biomech 32:601.

    Limits:  g -> 0  gives eta_0 (rouleaux-dominated)
             g -> inf gives eta_inf (plasma-dominated)

    At arteriolar shear rates (1e3 - 1e4 /s) this returns ~3.5e-3 Pa s, NOT the
    1.2e-3 Pa s used throughout the original manuscript. 1.2e-3 is plasma alone.
    """
    g = np.asarray(gamma_dot, dtype=float)
    return eta_inf + (eta_0 - eta_inf) * (1.0 + (lam * g) ** a) ** ((n - 1.0) / a)


def fahraeus_lindqvist(diameter_m, hct=P.HCT.value):
    """Relative apparent viscosity in a small tube (in-vitro form).

    Pries, Neuhaus & Gaehtgens (1992) Am J Physiol 263:H1770.

    Returns eta_apparent / eta_plasma. Falls below 1 is impossible; the model
    bottoms out near D ~ 7 um where the cell-free layer is thickest relative
    to the lumen.

    This matters here because arteriole diameters (10-100 um) sit squarely in the
    regime where apparent viscosity is a strong function of diameter. Treating
    blood as a single Newtonian viscosity across the stenosis, as the manuscript
    does, is a real (if second-order) error.
    """
    D = np.asarray(diameter_m, dtype=float) * 1e6          # -> micrometres

    # Viscosity at Hct = 0.45
    eta_045 = 220.0 * np.exp(-1.3 * D) + 3.2 - 2.44 * np.exp(-0.06 * D ** 0.645)

    # Haematocrit shape factor
    C = (0.8 + np.exp(-0.075 * D)) * (-1.0 + 1.0 / (1.0 + 1e-11 * D ** 12)) \
        + 1.0 / (1.0 + 1e-11 * D ** 12)

    num = (1.0 - hct) ** C - 1.0
    den = (1.0 - 0.45) ** C - 1.0
    return 1.0 + (eta_045 - 1.0) * num / den


def local_viscosity(gamma_dot, diameter_m, phi=0.0):
    """THE viscosity used everywhere. Single definition, three effects composed:

        1. shear thinning        (Carreau-Yasuda)
        2. small-tube reduction  (Fahraeus-Lindqvist, normalised to a large tube)
        3. particle loading      (Krieger-Dougherty)

    Every module calls this rather than composing the three itself, so the
    reported headline numbers and the swept envelope cannot drift apart. (They
    did, once: the annotation line in Fig. 1 disagreed with the computed boundary
    by a factor of 1.7 because one path omitted step 2.)
    """
    eta_shear = viscosity_carreau_yasuda(gamma_dot)
    fl_ratio = fahraeus_lindqvist(diameter_m) / fahraeus_lindqvist(10e-3)
    return viscosity_krieger_dougherty(eta_shear * fl_ratio, phi)


def viscosity_krieger_dougherty(eta_carrier, phi,
                                phi_m=P.PHI_MAX.value,
                                intrinsic=P.INTRINSIC_VISC.value):
    """Suspension viscosity as a function of particle volume fraction.

        eta_eff = eta_carrier (1 - phi/phi_m)^(-[eta] phi_m)

    Krieger & Dougherty (1959) Trans Soc Rheol 3:137.

    Diverges at phi -> phi_m (jamming). THIS is the two-way coupling the original
    manuscript asserts qualitatively ("the swarm's collective presence changes the
    effective viscosity of the local fluid") but never implements: its momentum
    equation carries a constant eta.

    Reduces to Einstein's eta(1 + 2.5 phi) as phi -> 0; verified in verify.py.
    """
    phi = np.clip(np.asarray(phi, dtype=float), 0.0, phi_m * 0.9999)
    return eta_carrier * (1.0 - phi / phi_m) ** (-intrinsic * phi_m)


# ============================================================================
# 2. APPLIED MAGNETIC FIELD
# ============================================================================

def halbach_axial_field(z, B_surface=P.B_APPLIED.value, k_wavelength=0.04):
    """Field magnitude on the axis of a Halbach array, distance z from its face.

        B(z) = B_surface * exp(-2 pi z / lambda)

    Halbach (1980) Nucl Instrum Methods 169:1. The exponential decay with
    wavelength lambda is the defining property of a Halbach cylinder and is why
    deep-tissue magnetic targeting is hard.

    k_wavelength is the array's spatial period (m). A 4 cm period is a realistic
    clinical-scale device.

    The manuscript non-dimensionalises grad(H) by H_0/R_vessel, i.e. it assumes
    the external field varies over 25 micrometres. Real magnets vary over
    centimetres. That single choice inflates its N_mv by ~1e3.
    """
    z = np.asarray(z, dtype=float)
    return B_surface * np.exp(-2.0 * np.pi * z / k_wavelength)


def halbach_gradient(z, B_surface=P.B_APPLIED.value, k_wavelength=0.04):
    """|dB/dz| for the Halbach field above. Analytic derivative, no finite differences."""
    return (2.0 * np.pi / k_wavelength) * halbach_axial_field(z, B_surface, k_wavelength)


def langevin_magnetisation(B, R_p=P.R_P.value, Ms=P.MS_EFF.value, T=P.T_BODY.value):
    """Magnetisation of a superparamagnetic core: M = Ms * L(alpha).

        L(alpha) = coth(alpha) - 1/alpha,   alpha = mu_0 m_p H / (k_B T) = m_p B / (k_B T)

    Returned as M/Ms in [0, 1].

    Why this function exists: the manuscript linearises L(alpha) ~ alpha/3, valid
    only for alpha << 1, and then separately assumes full saturation M -> Ms in
    its Phase III. Both cannot hold. Evaluate alpha and see which one is true --
    at B = 0.5 T with a 25 nm core, alpha ~ 1e4 and the core is saturated to
    better than four decimal places. The linear branch is never valid here, so
    every result built on the linear susceptibility chi is void.
    """
    B = np.asarray(B, dtype=float)
    V_p = (4.0 / 3.0) * np.pi * R_p ** 3
    m_p = Ms * V_p
    alpha = m_p * B / (KB * T)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        L = np.where(alpha < 1e-3, alpha / 3.0, 1.0 / np.tanh(alpha) - 1.0 / alpha)
    return np.clip(L, 0.0, 1.0)


def langevin_alpha(B, R_p=P.R_P.value, Ms=P.MS_EFF.value, T=P.T_BODY.value):
    """The ratio alpha = m_p B / k_B T. Diagnostic: alpha << 1 linear, alpha >> 1 saturated."""
    V_p = (4.0 / 3.0) * np.pi * R_p ** 3
    return Ms * V_p * np.asarray(B, dtype=float) / (KB * T)


# ============================================================================
# 3. FORCES ON A CLUSTER
# ============================================================================

def magnetic_force_on_cluster(a_c, grad_B, phi_c=P.PHI_CLUSTER.value,
                              Ms=P.MS_EFF.value, B=P.B_APPLIED.value):
    """Magnetophoretic force on a spherical cluster of radius a_c.

        F = V_c * phi_c * M(B) * grad(B)

    with V_c = (4/3) pi a_c^3 and M(B) = Ms * L(alpha) the Langevin magnetisation.

    NOTE ON THE MANUSCRIPT'S sigma_maxwell = B^2/(2 mu_0) = 1.6 MPa:
    that expression is the ENERGY DENSITY OF THE FIELD IN VACUUM. It is not a
    stress delivered to tissue. A uniform field exerts zero net force on any body;
    only a gradient does. The realisable body stress here is of order
    phi_c * Ms * grad_B * L_body, which for L_body = 1 mm gives ~0.7 Pa -- six
    orders of magnitude below the claimed 1.6 MPa. The mechanical-ablation claim
    does not survive this correction.
    """
    a_c = np.asarray(a_c, dtype=float)
    V_c = (4.0 / 3.0) * np.pi * a_c ** 3
    M = Ms * langevin_magnetisation(B)
    return V_c * phi_c * M * grad_B


def stokes_drag(a_c, u_rel, eta):
    """F = 6 pi eta a_c u_rel.  Creeping flow, no-slip, rigid sphere.

    Valid for Re_p = rho u a / eta << 1, which holds by ~5 orders here.
    A permeable cluster feels less drag than this (Brinkman correction), so
    using rigid-sphere Stokes drag is the CONSERVATIVE choice for a capture
    estimate: it underestimates retention. State that in the paper.
    """
    return 6.0 * np.pi * eta * np.asarray(a_c, dtype=float) * u_rel


def critical_capture_radius(u_flow, grad_B, eta=None,
                            phi_c=P.PHI_CLUSTER.value,
                            Ms=P.MS_EFF.value, B=P.B_APPLIED.value):
    """Smallest cluster that magnetophoresis can hold against the flow.

    Set F_mag = F_drag with the cluster held stationary (u_rel = u_flow):

        (4/3) pi a^3 phi_c M grad_B = 6 pi eta a u_flow

        =>  a_crit = sqrt( 9 eta u_flow / (2 phi_c M grad_B) )

    Note a_crit scales as sqrt(u) and as 1/sqrt(grad_B): halving the required
    cluster size costs a FOURFOLD increase in field gradient. That scaling is the
    reason single 50 nm SPIONs cannot be captured in flowing blood, and it is the
    lower edge of the design envelope.
    """
    if eta is None:
        eta = P.ETA_INF.value
    M = Ms * langevin_magnetisation(B)
    return np.sqrt(9.0 * eta * np.asarray(u_flow, dtype=float)
                   / (2.0 * phi_c * M * grad_B))


# Wall-correction factor for a sphere touching a plane wall in simple shear.
# Goldman, Cox & Brenner (1967) Chem Eng Sci 22:653, the classic result: drag is
# 1.7009x the free-stream Stokes value. Not optional -- captured clusters sit
# against the endothelium by construction, because that is where the magnet pulls
# them.
GCB_WALL_FACTOR = 1.7009


def critical_capture_radius_nearwall(a_or_R, u_mean, grad_B, eta=None,
                                     phi_c=P.PHI_CLUSTER.value,
                                     Ms=P.MS_EFF.value, B=P.B_APPLIED.value,
                                     wall_factor=GCB_WALL_FACTOR):
    """Smallest capturable cluster, with the drag evaluated WHERE CAPTURE HAPPENS.

    `a_or_R` is the lumen radius R.

    The mean-flow version of this calculation (critical_capture_radius, kept for
    comparison) evaluates Stokes drag at the cross-sectional mean velocity. That
    is wrong for a capture criterion in two compounding ways:

      1. A magnetically retained cluster sits against the wall, not in the core.
         The undisturbed Poiseuille velocity averaged over a wall-touching sphere
         of radius a in a tube of radius R is

             u_c(a) = 2 U (a/R) (2 - a/R)

         which tends to the wall shear form 4 U a / R for a << R, and reaches
         1.5 U for a = R/2. So a large cluster sees MORE than the mean, not less.

      2. The wall itself increases drag by the Goldman-Cox-Brenner factor 1.7009.

    Together these make capture 2.55x harder at a = R/2 than the mean-flow
    estimate suggests. Balancing

        (4/3) pi a^3 phi_c M grad_B  =  wall_factor * 6 pi eta a * u_c(a)

    is linear in x = a/R once u_c is substituted, giving the closed form

        x = 24 f eta U / [ (4/3) R^2 phi_c M grad_B + 12 f eta U ]

    with f the wall factor. No root-finding, no NaN branches, and x is bounded in
    (0, 2) by construction so the geometric ceiling test is always well posed.
    """
    if eta is None:
        eta = P.ETA_INF.value
    R = np.asarray(a_or_R, dtype=float)
    U = np.asarray(u_mean, dtype=float)
    M = Ms * langevin_magnetisation(B)
    f = wall_factor
    num = 24.0 * f * eta * U
    den = (4.0 / 3.0) * R ** 2 * phi_c * M * np.asarray(grad_B, dtype=float) + 12.0 * f * eta * U
    return R * num / den


def critical_capture_radius_retention(R_lumen, u_mean, grad_B, eta=None,
                                      phi_c=P.PHI_CLUSTER.value,
                                      Ms=P.MS_EFF.value, B=P.B_APPLIED.value):
    """Retention floor: the LARGER of the free-stream and near-wall criteria.

    REGIME WARNING -- this function exists because neither criterion alone is
    valid across the whole range of a/R, and using the near-wall one everywhere
    was silently wrong.

      a/R -> 1   The cluster spans a good fraction of the lumen, so it sits IN
                 the flow whether or not it touches the wall. The near-wall
                 criterion (Poiseuille over the cluster + Goldman-Cox-Brenner)
                 is the right one and it BINDS.

      a/R -> 0   A small particle pinned exactly at the wall sits in the viscous
                 sublayer and feels almost no drag, so the near-wall criterion
                 says capture is trivially easy. That is an artefact: it omits
                 the Brownian and lift excursions that carry a small particle
                 back into the stream, where it feels the full free-stream drag.
                 The mean-flow criterion binds instead.

    Checked against Lunnoo & Puangmali (2015), Nanoscale Res Lett 10:426, whose
    4 mm artery at 180 T/m puts them deep in the a/R << 1 corner. The near-wall
    criterion alone predicts a_crit = 0.08 um against their observed ~2 um
    transition -- optimistic by 25x. Taking the maximum recovers 4.9 um, within
    2.4x of the observation, and leaves our own arteriole result unchanged
    because the near-wall branch binds there.

    Taking the max is a MODELLING CHOICE, not a derivation: it is the statement
    that a cluster must resist drag both at the wall and on a stream excursion.
    Say so in the paper. A proper treatment needs a Fokker-Planck residence-time
    calculation, which is the honest Phase 2 task.
    """
    mean_flow = critical_capture_radius(u_mean, grad_B, eta=eta, phi_c=phi_c,
                                        Ms=Ms, B=B)
    near_wall = critical_capture_radius_nearwall(R_lumen, u_mean, grad_B, eta=eta,
                                                 phi_c=phi_c, Ms=Ms, B=B)
    return np.maximum(mean_flow, near_wall)


def capture_threshold_gradient(R, u_mean, eta=None, phi_c=P.PHI_CLUSTER.value,
                               Ms=P.MS_EFF.value, B=P.B_APPLIED.value,
                               occupancy=0.5, wall_factor=GCB_WALL_FACTOR):
    """Field gradient at which a_crit equals `occupancy` x the lumen radius.

    This is the paper's headline quantity. Setting x = occupancy in the closed
    form above and solving for grad_B:

        grad_B = 12 f eta U (2 - x) / ( (4/3) x R^2 phi_c M )

    `occupancy` is the geometric ceiling -- how much of the residual lumen a
    single cluster may span before we call it occlusive. It is a MODELLING CHOICE,
    like PHI_SAFE. Sweep it; do not present 0.5 as physics.
    """
    if eta is None:
        eta = P.ETA_INF.value
    M = Ms * langevin_magnetisation(B)
    x = occupancy
    return (12.0 * wall_factor * eta * np.asarray(u_mean, dtype=float) * (2.0 - x)) / \
           ((4.0 / 3.0) * x * np.asarray(R, dtype=float) ** 2 * phi_c * M)


def magnetic_bond_number(a_c, u_flow, grad_B, eta=None,
                         phi_c=P.PHI_CLUSTER.value,
                         Ms=P.MS_EFF.value, B=P.B_APPLIED.value):
    """Ratio of magnetophoretic force to Stokes drag on a cluster.

        Bn_m = F_mag / F_drag = (2 a_c^2 phi_c M grad_B) / (9 eta u)

    Bn_m >= 1 means the cluster is retained.

    This is the honest replacement for the manuscript's "newly proposed" N_mv.
    Phase 1 of this project established that this group is NOT novel -- it is the
    magnetophoretic capture parameter already in Grief & Richardson (2005) and in
    Furlani's magnetophoresis analyses. Present it as a regime coordinate, not a
    discovery.
    """
    if eta is None:
        eta = P.ETA_INF.value
    a_c = np.asarray(a_c, dtype=float)
    M = Ms * langevin_magnetisation(B)
    return (2.0 * a_c ** 2 * phi_c * M * grad_B) / (9.0 * eta * np.asarray(u_flow, dtype=float))


# ============================================================================
# 4. CLUSTER COHESION AND FRAGMENTATION
# ============================================================================

def magnetic_cohesive_stress(phi_c=P.PHI_CLUSTER.value, Ms=P.MS_EFF.value,
                             B=P.B_APPLIED.value, structure_factor=1.0 / 3.0):
    """Tensile stress holding a field-assembled cluster together.

        sigma_mag = structure_factor * mu_0 (phi_c M)^2

    The prefactor depends on internal arrangement: 1/2 for a saturated continuum
    upper bound, ~1/3 for dipolar chains aligned with the field (Bossis et al.
    2002, Philos Trans R Soc A 360:2123). We take 1/3 and sweep it.

    This is the physically meaningful magnetic stress -- and note it is ~4e4 Pa,
    not the manuscript's 1.6e6 Pa, because it scales with the MAGNETISATION of
    the material, not with the field energy density of vacuum.
    """
    M = Ms * langevin_magnetisation(B)
    return structure_factor * MU0 * (phi_c * M) ** 2


def mason_number(gamma_dot, eta=None, phi_c=P.PHI_CLUSTER.value,
                 Ms=P.MS_EFF.value, B=P.B_APPLIED.value):
    """Viscous shear stress / magnetic cohesive stress.

        Mn = eta * gamma_dot / sigma_mag

    Mn << 1 : cluster survives the shear field intact
    Mn >> 1 : cluster is torn apart by shear

    The convention for Mn varies by a factor of order unity across the MR-fluid
    literature; the definition used is stated explicitly here so results are
    reproducible. Fragmentation threshold Mn_crit is taken as 1 and swept.

    This is the load-bearing calculation for the embolic-risk argument: if
    Mn << 1 through the stenotic throat, clusters do NOT break up on their way
    through, which is precisely why they can occlude.
    """
    if eta is None:
        eta = P.ETA_INF.value
    return eta * np.asarray(gamma_dot, dtype=float) / magnetic_cohesive_stress(phi_c, Ms, B)


def max_stable_cluster_radius(gamma_dot, eta=None, phi_c=P.PHI_CLUSTER.value,
                              Ms=P.MS_EFF.value, B=P.B_APPLIED.value,
                              a_particle=P.R_P.value):
    """Largest cluster that survives a given shear rate.

    A cluster fragments when the hydrodynamic tensile stress across its diameter
    exceeds magnetic cohesion. For a sphere in simple shear the disruptive stress
    scales as eta*gamma_dot independent of size, so in the simplest form the
    criterion is size-independent (Mn > 1 breaks everything, Mn < 1 breaks
    nothing). Real aggregates fail at flaws, giving a weak size dependence; we
    adopt the standard chain-rupture scaling

        a_max = a_particle * Mn^(-1/2)   for Mn > 1,  else unbounded (capped)

    Cap at the vessel radius: nothing larger is meaningful.
    """
    Mn = mason_number(gamma_dot, eta, phi_c, Ms, B)
    Mn = np.atleast_1d(np.asarray(Mn, dtype=float))
    a = np.where(Mn > 1.0, a_particle * Mn ** (-0.5), np.inf)
    return a if a.size > 1 else float(a[0])


# ============================================================================
# 5. STENOTIC FLOW  (quasi-1D, area-averaged, two-way coupled)
# ============================================================================

def throat_radius(R_vessel=P.R_VESSEL.value, stenosis=P.STENOSIS.value):
    """Residual lumen radius for a given fractional AREA reduction."""
    return R_vessel * np.sqrt(1.0 - stenosis)


def throat_velocity(U_mean=P.U_MEAN.value, stenosis=P.STENOSIS.value):
    """Mass conservation through the throat: U_t = U_0 / (1 - s)."""
    return U_mean / (1.0 - stenosis)


def wall_shear_rate(U, R):
    """Poiseuille wall shear rate, gamma_dot = 4U/R for mean velocity U."""
    return 4.0 * np.asarray(U, dtype=float) / np.asarray(R, dtype=float)


def reynolds_number(U, R, rho=P.RHO_BLOOD.value, eta=None):
    """Re = rho U (2R) / eta, on vessel DIAMETER.

    Reported because the manuscript asserts Re << 1 (its Eq. 4) to drop the
    convective term, while its own introduction describes flow recirculation
    downstream of the thrombus. Recirculation requires inertia. Both cannot be
    true; this function shows which regime the stated parameters actually put
    you in.
    """
    if eta is None:
        eta = P.ETA_INF.value
    return rho * np.asarray(U, dtype=float) * 2.0 * np.asarray(R, dtype=float) / eta


def bulk_volume_fraction(N_p, R_p=P.R_P.value, R_lumen=None, bolus_length=1e-3):
    """Volume fraction of a bolus of N_p cores dispersed over a length of lumen.

        phi = N_p (4/3) pi R_p^3 / (pi R_lumen^2 L_bolus)

    This is the calculation that kills the manuscript's stated N_p = 1e9: at the
    stenotic throat that bolus does not navigate the lesion, it IS the lesion.
    """
    if R_lumen is None:
        R_lumen = throat_radius()
    V_particles = np.asarray(N_p, dtype=float) * (4.0 / 3.0) * np.pi * R_p ** 3
    V_lumen = np.pi * R_lumen ** 2 * bolus_length
    return V_particles / V_lumen


def max_safe_particle_number(phi_safe=P.PHI_SAFE.value, R_p=P.R_P.value,
                             R_lumen=None, bolus_length=1e-3):
    """Inverse of bulk_volume_fraction: the occlusion ceiling on dose."""
    if R_lumen is None:
        R_lumen = throat_radius()
    V_lumen = np.pi * R_lumen ** 2 * bolus_length
    return phi_safe * V_lumen / ((4.0 / 3.0) * np.pi * R_p ** 3)


def pressure_drop_ratio(phi, phi_m=P.PHI_MAX.value):
    """Fractional increase in driving pressure needed to maintain flow rate.

    Poiseuille: dP ~ eta Q / R^4 at fixed Q, so dP scales with eta_eff/eta_0,
    which is exactly the Krieger-Dougherty factor. Returns dP(phi)/dP(0).

    A ratio of 2 means the perfusion pressure must double to keep flow constant --
    which the arteriole cannot do. Beyond that, flow falls instead.
    """
    return viscosity_krieger_dougherty(1.0, phi, phi_m)


# ============================================================================
# 6. DISSOLUTION AND SELF-LIMITED DISPERSAL
# ============================================================================

def core_radius_vs_time(t, R_p0=P.R_P.value, k_diss=P.K_DISSOLVE.value):
    """Shrinking-core model: dR/dt = -k_diss, floored at zero."""
    return np.maximum(R_p0 - k_diss * np.asarray(t, dtype=float), 0.0)


def dispersal_time(gamma_dot, R_p0=P.R_P.value, k_diss=P.K_DISSOLVE.value,
                   phi_c=P.PHI_CLUSTER.value, Ms=P.MS_EFF.value,
                   B=P.B_APPLIED.value, eta=None):
    """Time until a cluster loses cohesion and disperses into clearable particles.

    As cores dissolve, the magnetic material fraction inside the cluster falls as
    (R(t)/R_p0)^3, so the cohesive stress falls as the sixth power of radius.
    The cluster disperses when Mn(t) = 1, i.e. when

        phi_c(t) = sqrt( eta gamma_dot / (structure_factor mu_0 Ms^2) )

    This is the ONE argument in the original manuscript that survives correction:
    the swarm really is self-limiting, because the same dissolution that releases
    the therapeutic payload also destroys the cohesion that makes it embolic.
    It is the paper's closing result -- but it must be compared against ischaemic
    tolerance for the target tissue, not asserted as blanket safety.

    Returns seconds. np.inf if the cluster is already sub-critical at t = 0.
    """
    if eta is None:
        eta = P.ETA_INF.value
    sigma_needed = eta * np.asarray(gamma_dot, dtype=float)      # Mn = 1
    M = Ms * langevin_magnetisation(B)
    phi_crit = np.sqrt(np.clip(sigma_needed / ((1.0 / 3.0) * MU0 * M ** 2), 0.0, None))

    if np.all(phi_crit >= phi_c):
        return np.inf if np.isscalar(gamma_dot) else np.full_like(phi_crit, np.inf)

    # phi_c(t)/phi_c(0) = (R(t)/R_0)^3  =>  R_crit = R_0 (phi_crit/phi_c)^(1/3)
    R_crit = R_p0 * (phi_crit / phi_c) ** (1.0 / 3.0)
    t = (R_p0 - R_crit) / k_diss
    return np.where(phi_crit >= phi_c, np.inf, np.maximum(t, 0.0))


# ============================================================================
# 7. TRANSPORT-LIMITED CAPTURE  (the validated criterion)
#
# Added Aug 2026 after the retention criterion failed validation against
# Furlani & Furlani (2007) by 17x. THIS is the criterion the field uses and the
# only one in this package that reproduces a published result.
#
# A particle is captured if it can migrate transversely to the vessel wall
# within its residence time under the magnet. Everything below follows from that
# one statement.
# ============================================================================

def magnetophoretic_velocity(a_c, grad_B, eta=None, phi_c=P.PHI_CLUSTER.value,
                             Ms=P.MS_EFF.value, B=P.B_APPLIED.value):
    """Terminal transverse drift speed of a cluster under the field gradient.

        v_mag = F_mag / (6 pi eta a) = 2 a^2 phi_c M grad_B / (9 eta)

    Note the a^2: doubling cluster size quadruples drift speed. This is the whole
    reason capture is collective.
    """
    if eta is None:
        eta = P.ETA_INF.value
    a_c = np.asarray(a_c, dtype=float)
    M = Ms * langevin_magnetisation(B)
    return 2.0 * a_c ** 2 * phi_c * M * np.asarray(grad_B, dtype=float) / (9.0 * eta)


def capture_efficiency(a_c, R_lumen, u_mean, grad_B, L_magnet=P.L_MAGNET.value,
                       eta=None, phi_c=P.PHI_CLUSTER.value,
                       Ms=P.MS_EFF.value, B=P.B_APPLIED.value):
    """Fraction of entering particles captured, transport-limited.

    Residence time under the magnet is t = L_magnet / u_mean, during which a
    cluster drifts a transverse distance

        delta = v_mag * L_magnet / u_mean.

    A particle starting at transverse position x (measured toward the magnet,
    x in [-R, R]) reaches the wall if delta >= R - x. The captured set is
    therefore a circular segment of height delta, and for a uniform inlet
    distribution the captured area fraction is

        CE = [ R^2 acos(1 - h/R) - (R-h) sqrt(2Rh - h^2) ] / (pi R^2),  h = min(delta, 2R)

    Assumes a uniform inlet concentration. Flow weighting (Poiseuille) would
    down-weight the near-wall annulus and reduce CE slightly; stated as a
    simplification rather than buried.

    Validated: reproduces Furlani & Furlani (2007) 100%-capture threshold of
    375 nm in a 50 um microvessel to within ~1.2x.
    """
    R = np.asarray(R_lumen, dtype=float)
    v = magnetophoretic_velocity(a_c, grad_B, eta=eta, phi_c=phi_c, Ms=Ms, B=B)
    delta = v * L_magnet / np.asarray(u_mean, dtype=float)
    h = np.clip(delta, 0.0, 2.0 * R)
    with np.errstate(invalid="ignore"):
        seg = R ** 2 * np.arccos(np.clip(1.0 - h / R, -1.0, 1.0)) \
            - (R - h) * np.sqrt(np.clip(2.0 * R * h - h ** 2, 0.0, None))
    return np.clip(seg / (np.pi * R ** 2), 0.0, 1.0)


def critical_capture_radius_transport(R_lumen, u_mean, grad_B,
                                      L_magnet=P.L_MAGNET.value, eta=None,
                                      phi_c=P.PHI_CLUSTER.value,
                                      Ms=P.MS_EFF.value, B=P.B_APPLIED.value,
                                      crossing=2.0):
    """Cluster radius giving delta = crossing * R, i.e. capture of the worst-placed
    particle (crossing = 2) or of half the inlet (crossing = 1).

        a_crit = sqrt( 9 eta (crossing R) u / (2 L_magnet phi_c M grad_B) )

    THE VALIDATED CAPTURE FLOOR. Supersedes critical_capture_radius and
    critical_capture_radius_nearwall, both of which are retention criteria and
    are retained only for the comparison table in the paper.
    """
    if eta is None:
        eta = P.ETA_INF.value
    M = Ms * langevin_magnetisation(B)
    return np.sqrt(9.0 * eta * crossing * np.asarray(R_lumen, dtype=float)
                   * np.asarray(u_mean, dtype=float)
                   / (2.0 * L_magnet * phi_c * M * np.asarray(grad_B, dtype=float)))


# ============================================================================
# 8. DERIVING THE TWO NUMBERS THAT WERE PREVIOUSLY CHOSEN
#
# Sobol showed the payload ceiling rests on four inputs, two of which were
# modelling choices: the occlusion threshold and the capture-zone length. Both
# turn out to be derivable, and doing so moved the headline number by 9x.
# ============================================================================

def phi_safe_from_wall_deposit(max_resistance_rise=0.10):
    """The same criterion under the OTHER physical picture, as a bound.

    Captured carriers do not disperse homogeneously through the lumen -- they
    are pulled to the wall and build up there. The hydraulic consequence of a
    wall deposit is not a bulk viscosity rise but a reduced bore. Treating the
    deposit as a uniform annular layer occupying volume fraction phi,

        R_eff = R sqrt(1 - phi)

    and Poiseuille resistance ~ 1/R^4 gives

        resistance ratio = (1 - phi)^-2   =>   phi = 1 - (1 + rise)^(-1/2)

    At a 10% rise this returns 0.0465 against Krieger-Dougherty's 0.0370, so
    the two pictures differ by 1.26x and KRIEGER-DOUGHERTY IS THE STRICTER.
    That is why the paper keeps it: of the two defensible readings we take the
    conservative one, and the spread is reported rather than hidden.

    Deliberately crude. A real deposit is eccentric (the magnet is on one side),
    porous rather than solid, and rough. This is a bound, not a model.
    """
    return 1.0 - (1.0 + float(max_resistance_rise)) ** -0.5


def phi_safe_from_flow_criterion(max_resistance_rise=0.10,
                                 phi_m=P.PHI_MAX.value,
                                 intrinsic=P.INTRINSIC_VISC.value):
    """Deposition volume fraction implied by a STATED hydraulic-resistance rise.

    THIS IS NOT AN OCCLUSION THRESHOLD, and calling it one would be a claim we
    have not earned. Krieger-Dougherty describes the bulk viscosity of a
    HOMOGENEOUS SUSPENSION of rigid spheres. Inverting it says only:

        a homogeneous suspension at this volume fraction would raise hydraulic
        resistance by the stated percentage.

    It does NOT say a vessel occludes at phi = 0.037. Nothing here demonstrates
    a physiological occlusion point. Use phi_safe as an engineering criterion,
    quote it as such, and see phi_safe_from_wall_deposit() for how far the
    number moves under the competing physical picture.

    Perfusion pressure is not adjustable on demand, so at fixed driving pressure
    Poiseuille gives Q ~ 1/eta: a Krieger-Dougherty viscosity rise by factor f
    cuts flow to 1/f. Invert for the volume fraction that produces a chosen f:

        (1 - phi/phi_m)^(-[eta] phi_m) = 1 + max_resistance_rise

    =>  phi = phi_m [ 1 - (1 + rise)^(-1 / ([eta] phi_m)) ]

    This replaces an arbitrary constant with a clinical criterion the reader can
    argue with: state the tolerable perfusion loss, get the threshold. For
    reference, the previously assumed phi_safe = 0.05 corresponds to a 13.9%
    resistance rise -- defensible, but it was never stated as such.

        rise  5%  -> phi_safe 0.019
        rise 10%  -> phi_safe 0.037   <- default
        rise 20%  -> phi_safe 0.069
    """
    f = 1.0 + np.asarray(max_resistance_rise, dtype=float)
    return phi_m * (1.0 - f ** (-1.0 / (intrinsic * phi_m)))


#: half-width coefficient of the gradient profile along a vessel running
#: perpendicular to a cylindrical magnet: grad_B ~ (d^2 + z^2)^(-3/2), which
#: falls to half its peak at z = sqrt(2^(2/3) - 1) d = 0.766 d.
CAPTURE_ZONE_COEFF = 2.0 * float(np.sqrt(2.0 ** (2.0 / 3.0) - 1.0))     # = 1.532


def capture_zone_length(standoff=P.MAGNET_STANDOFF.value,
                        magnet_size=P.MAGNET_FOOTPRINT.value):
    """Axial extent of the capture zone. TWO length scales, combined in quadrature.

        L_accum = sqrt( (1.532 d)^2 + L_array^2 )

    The gradient profile along the vessel is broadened by two independent things:

      * the STANDOFF. For a compact magnet at distance d the gradient falls as
        (d^2 + z^2)^(-3/2), whose FWHM is 2*sqrt(2^(2/3)-1)*d = 1.532 d.
      * the MAGNET'S OWN FOOTPRINT. An extended array holds a high gradient over
        its whole face, so the profile is at least as wide as the array.

    WHY THE SECOND TERM EXISTS (added after checking Barnsley et al. 2015).
    Their constructed array is a double layer of 50 half-inch N52 cubes -- 25 per
    layer, a 5x5 grid, a 63.6 mm footprint. (Independently confirmed: their stated
    0.77 kg of magnetic material at NdFeB density is exactly 50 cubes.) They work
    at 15-20 mm standoff, where 1.532 d is only 23-31 mm. **The footprint dominates
    below d = 41 mm**, which is the entire clinically interesting range. Using the
    compact-magnet formula alone understates the capture zone by 2-3x there.

    HONEST STATEMENT OF THE REMAINING UNCERTAINTY. Three defensible ways to combine
    the two scales give, at d = 30 mm with this array: max() = 64 mm, quadrature =
    78 mm, sum = 110 mm. That is a 2.4x spread, and the payload ceiling is LINEAR in
    L_accum, so the ceiling inherits it. Quadrature is the standard convolution-like
    choice and is the default, but the paper must quote the ceiling as a RANGE.

    A second, unmodelled effect pushes the other way: particles accumulate
    preferentially where the gradient is highest rather than uniformly across the
    zone, which concentrates them and LOWERS the safe ceiling. Resolving both
    properly needs a measured field map plus an accumulation-profile calculation.
    Until then this is the dominant modelling uncertainty in the headline number.

    Pass magnet_size=0 to recover the pure compact-magnet result.
    """
    d = CAPTURE_ZONE_COEFF * np.asarray(standoff, dtype=float)
    return np.hypot(d, np.asarray(magnet_size, dtype=float))


def capture_zone_bounds(standoff=P.MAGNET_STANDOFF.value,
                        magnet_size=P.MAGNET_FOOTPRINT.value):
    """(lower, default, upper) for the capture zone, from the three combinations.

    Use this to quote the payload ceiling as a range rather than a point.
    """
    a = CAPTURE_ZONE_COEFF * np.asarray(standoff, dtype=float)
    L = np.asarray(magnet_size, dtype=float)
    return np.maximum(a, L), np.hypot(a, L), a + L


def deposition_peak_to_mean(standoff=P.MAGNET_STANDOFF.value,
                            magnet_size=P.MAGNET_FOOTPRINT.value, n_face=41):
    """Peak-to-mean of the deposition profile across the capture zone.

    CLOSES THE ONE UNMODELLED EFFECT IN THE DOSE CEILING.

    `dose.max_delivered_payload` assumes carriers fill the capture zone uniformly.
    They do not: deposition rate follows local capture rate, which follows local
    |grad B|, so they pile up where the gradient peaks. Occlusion therefore occurs
    when max(phi) reaches phi_safe, not when the mean does, and the true ceiling is
    lower than the uniform estimate by exactly this ratio.

    The profile is the compact-magnet kernel (d^2+z^2)^(-3/2) convolved with a
    top-hat of width L_array, averaged over the FWHM from capture_zone_length.

    RESULT: 1.26 for a compact magnet, 1.23 for a Barnsley-class array. So the
    correction is ~23%, taking the nominal ceiling from 14.8 to 12.1 ug -- which
    sits INSIDE the 12.0-20.6 ug range already quoted from capture_zone_bounds.

    That is the useful conclusion: the effect is real, it is bounded, and it does
    not escape the stated range. No further modelling of it is warranted, and no
    larger simulation would sharpen it -- it is a geometric ratio, not a resolution
    problem.
    """
    from scipy.integrate import quad
    d = float(standoff)
    L = float(magnet_size)

    def profile(z):
        if L <= 0:
            return (d ** 2 + z ** 2) ** -1.5
        return float(np.mean([(d ** 2 + (z - s) ** 2) ** -1.5
                              for s in np.linspace(-L / 2, L / 2, n_face)]))

    half = float(capture_zone_length(d, L)) / 2.0
    mean = quad(profile, -half, half)[0] / (2 * half)
    return profile(0.0) / mean
