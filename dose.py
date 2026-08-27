"""
nanoswarm.dose
==============

THE CENTRAL RESULT (rebuilt Aug 2026, after the capture-window thesis failed
validation against Furlani & Furlani 2007).

The question
------------
Magnetic drug targeting concentrates particles at one place on purpose. In a
stenosed microvessel the lumen there is already compromised. So: how much can you
inject before the delivered payload itself obstructs the vessel it was delivered
to?

Nobody in the reference set asks this. Ardalan et al. (2021, Powder Technology),
the BioNanoScience 2024 stenosis study and Bose & Banerjee (2015, JMMM 385:32-46)
all optimise capture efficiency in vessels of 2 mm and above; "occlusion" in their
text always means the pre-existing stenosis, never the particles. Furlani &
Furlani (2007) reach the microvasculature but ask only whether a particle can be
captured, not what happens once many are.

The result
----------
Accumulated volume fraction at the capture site is

    phi_acc = N_p * CE * V_particle / (pi R_throat^2 L_accum)

Requiring phi_acc <= phi_safe gives a ceiling on the injected dose

    N_p,max = phi_safe * pi R_throat^2 L_accum / (CE * V_particle)

which falls as capture efficiency rises. But the DELIVERED payload is

    N_delivered,max = N_p,max * CE = phi_safe * pi R_throat^2 L_accum / V_particle

and CE has cancelled.

**The maximum deliverable payload is independent of CAPTURE EFFICIENCY.**

Field gradient, flux density, magnetisation, cluster size, flow speed and
viscosity — every quantity that acts through CE, which is to say everything the
field optimises — cancels out. A stronger magnet does not let you deliver more
drug to the target; it only means you must inject less to get the same amount
there.

BE PRECISE ABOUT WHAT DOES *NOT* CANCEL. The ceiling is proportional to the
lumen volume pi R_throat^2 L_accum, and capture_zone_length() makes L_accum a
function of the magnet's STANDOFF and FOOTPRINT. Those survive the cancellation
and carry a combined Sobol index of 0.056 — third and fourth largest of the
thirteen inputs. An earlier version of this docstring said "independent of the
magnet", which its own sensitivity output contradicted; the students caught it.

The honest statement is a split between two roles of the same device:

    magnet STRENGTH  (grad_B, B, M_s)     -> acts through CE      -> CANCELS
    magnet PLACEMENT (standoff, L_array)  -> acts through L_accum -> SURVIVES

Note that L_magnet, the AXIAL extent, cancels: it enters only through residence
time, hence only through CE. Two dimensions of one magnet behave differently
according to which channel each acts through.

This is falsifiable, it follows in two lines from a validated capture model, and
it inverts the field's implicit assumption that higher capture efficiency is
straightforwardly better.
"""

from __future__ import annotations

import numpy as np

from . import params as P
from . import physics as ph


def particle_volume(R_p=P.R_P.value):
    return (4.0 / 3.0) * np.pi * np.asarray(R_p, dtype=float) ** 3


def accumulated_volume_fraction(N_p, CE, R_throat=None,
                                L_accum=P.ACCUM_LENGTH.value, R_p=P.R_P.value):
    """Volume fraction of retained particles in the capture zone."""
    if R_throat is None:
        R_throat = ph.throat_radius()
    V_lumen = np.pi * np.asarray(R_throat, dtype=float) ** 2 * L_accum
    return np.asarray(N_p, dtype=float) * np.asarray(CE, dtype=float) \
        * particle_volume(R_p) / V_lumen


def max_injected_dose(CE, R_throat=None, L_accum=P.ACCUM_LENGTH.value,
                      R_p=P.R_P.value, phi_safe=P.PHI_SAFE.value):
    """Largest injectable N_p that keeps the capture site below phi_safe.

    Scales as 1/CE: the better your magnet, the LESS you may inject.
    """
    if R_throat is None:
        R_throat = ph.throat_radius()
    V_lumen = np.pi * np.asarray(R_throat, dtype=float) ** 2 * L_accum
    return phi_safe * V_lumen / (np.clip(np.asarray(CE, dtype=float), 1e-12, None)
                                 * particle_volume(R_p))


def max_delivered_payload(R_throat=None, L_accum=P.ACCUM_LENGTH.value,
                          R_p=P.R_P.value, phi_safe=P.PHI_SAFE.value):
    """THE INVARIANT. Maximum number of particles that may end up at the target.

        N_delivered,max = phi_safe * pi R_throat^2 L_accum / V_particle

    Contains no FIELD quantity: independent of grad_B, B, M_s, cluster size, flow
    speed, viscosity and capture efficiency. It is NOT independent of the magnet's
    standoff or footprint, which enter through L_accum. Verified numerically in
    verify.py across five decades of gradient, and guarded there by an explicit
    check that the geometry factors do NOT come out at zero.
    """
    if R_throat is None:
        R_throat = ph.throat_radius()
    V_lumen = np.pi * np.asarray(R_throat, dtype=float) ** 2 * L_accum
    return phi_safe * V_lumen / particle_volume(R_p)


def max_delivered_iron_mass(R_throat=None, L_accum=P.ACCUM_LENGTH.value,
                            R_p=P.R_P.value, phi_safe=P.PHI_SAFE.value,
                            rho=P.RHO_CORE.value):
    """The same ceiling expressed as micrograms of iron oxide -- the clinically
    meaningful form, and the number to put in the abstract."""
    return max_delivered_payload(R_throat, L_accum, R_p, phi_safe) \
        * particle_volume(R_p) * rho * 1e9          # kg -> ug


# ---------------------------------------------------------------------------
# The SECOND ceiling: systemic burden.
#
# Everything above is LOCAL. The invariance says the magnet cannot raise the
# delivered ceiling. It does not say the magnet is irrelevant, because the dose
# you must INJECT to reach that ceiling is N_delivered / CE, and the uncaptured
# (1 - CE) fraction goes to liver, spleen and marrow.
#
# So there are two constraints and they are not the same constraint:
#
#   local   : m_delivered  <= rho phi_safe V_lumen        (CE-INdependent)
#   systemic: m_delivered / CE <= m_tolerated             (CE-dependent)
#
# NOTE ON NAMING: phi_safe is a PERFUSION criterion, not an occlusion point.
# The paper is titled "perfusion-limited" for that reason. Occlusion is the
# hazard that motivates the work; a tolerable loss of perfusion is the thing
# we can actually state and defend. Do not conflate them in comments either.
#
# Combining them gives a FLOOR on capture efficiency, below which the occlusion
# ceiling cannot be reached without exceeding systemic tolerance:
#
#   CE >= m_delivered,territory / m_tolerated
#
# For a single arteriole this floor is ~1e-5 and never binds. Over a whole
# lesion it lands in the single-digit percent, which is exactly where real MDT
# operates -- Lunnoo & Puangmali report under 5% for sub-200 nm carriers.
# ---------------------------------------------------------------------------

def territory_lumen_volume(D_lesion=P.LESION_DIAMETER.value,
                           f_bv=P.BLOOD_VOLUME_FRACTION.value):
    """Microvascular lumen volume inside the target territory.

    The capture zone (L_accum = 78 mm) spans a tissue territory, not a single
    vessel, so the mass that can be deposited before occlusion is the per-vessel
    ceiling summed over every vessel in that territory. To first order that is
    the same expression with the territory's total lumen volume substituted.
    """
    V_tissue = (np.pi / 6.0) * np.asarray(D_lesion, dtype=float) ** 3
    return f_bv * V_tissue


def territory_delivered_mass(D_lesion=P.LESION_DIAMETER.value,
                             f_bv=P.BLOOD_VOLUME_FRACTION.value,
                             phi_safe=P.PHI_SAFE.value, rho=P.RHO_CORE.value):
    """Iron-oxide mass (kg) deliverable to a whole territory at the occlusion
    ceiling. Still magnet-independent -- the invariance survives the rescaling."""
    return rho * phi_safe * territory_lumen_volume(D_lesion, f_bv)


def systemic_oxide_allowance(m_Fe=P.SYSTEMIC_FE_DOSE.value,
                             w_Fe=P.FE_FRACTION_MAGNETITE.value):
    """Convert a clinical ELEMENTAL IRON dose to iron-oxide mass (kg).

    Clinical labels state elemental iron; this model works in oxide mass.
    Comparing them directly is a 1/0.7236 = 1.38x error.
    """
    return m_Fe / w_Fe


def min_capture_efficiency_systemic(D_lesion=P.LESION_DIAMETER.value,
                                    f_bv=P.BLOOD_VOLUME_FRACTION.value,
                                    m_Fe=P.SYSTEMIC_FE_DOSE.value,
                                    phi_safe=P.PHI_SAFE.value,
                                    rho=P.RHO_CORE.value):
    """Capture efficiency below which the occlusion ceiling is UNREACHABLE.

    Returns CE_min = m_delivered,territory / m_systemic_allowance. A value above
    1 means the occlusion ceiling cannot be reached at any capture efficiency:
    for that territory the systemic constraint binds first and this paper's
    ceiling is not the operative limit.
    """
    return territory_delivered_mass(D_lesion, f_bv, phi_safe, rho) \
        / systemic_oxide_allowance(m_Fe)


def systemic_crossover(verbose: bool = True) -> dict:
    """The scoping caveat on the invariance claim, with its uncertainty span."""
    D, f = P.LESION_DIAMETER, P.BLOOD_VOLUME_FRACTION

    # single arteriole: the paper's own headline geometry
    R_t = ph.throat_radius()
    m_vessel = float(max_delivered_iron_mass(R_t)) * 1e-9        # ug -> kg
    CE_vessel = m_vessel / systemic_oxide_allowance()

    nominal = float(min_capture_efficiency_systemic())
    best = float(min_capture_efficiency_systemic(
        D_lesion=D.lo, f_bv=f.lo, m_Fe=P.SYSTEMIC_FE_DOSE.hi))
    worst = float(min_capture_efficiency_systemic(
        D_lesion=D.hi, f_bv=f.hi, m_Fe=P.SYSTEMIC_FE_DOSE.lo))

    res = {
        "single_vessel_CE_min": CE_vessel,
        "territory_mass_mg": float(territory_delivered_mass()) * 1e6,
        "systemic_allowance_mg_oxide": systemic_oxide_allowance() * 1e6,
        "CE_min_nominal": nominal,
        "CE_min_best_case": best,
        "CE_min_worst_case": worst,
    }

    if verbose:
        print("\nSYSTEMIC CROSSOVER -- scoping the invariance claim")
        print("=" * 74)
        print(f"  A single arteriole needs CE > {CE_vessel:.2e} "
              f"({CE_vessel*100:.1e} %) to stay inside a")
        print("  clinical iron dose. That never binds: the occlusion ceiling")
        print("  always binds first, by four orders of magnitude.\n")
        print(f"  A {D.value*100:.0f} cm territory at {f.value*100:.0f} % blood volume "
              f"holds {res['territory_mass_mg']:.1f} mg of oxide")
        print(f"  at the occlusion ceiling, against a single-dose allowance of")
        print(f"  {res['systemic_allowance_mg_oxide']:.0f} mg oxide "
              f"({P.SYSTEMIC_FE_DOSE.value*1e6:.0f} mg elemental Fe).\n")
        print(f"  => capture efficiency must exceed {nominal*100:.1f} % or the")
        print("     occlusion ceiling cannot be reached within that dose.")
        print(f"     Across the tabulated ranges: {best*100:.2f} % to "
              f"{worst*100:.0f} %.")
        if worst > 1.0:
            print("\n  NOTE: the worst case exceeds 100 %. For a large, well-")
            print("  vascularised lesion the SYSTEMIC constraint binds first and")
            print("  the occlusion ceiling is not the operative limit at all.")
        print("=" * 74)
        print("""
  This does not weaken the invariance -- it scopes it. The delivered ceiling
  is magnet-independent; the SYSTEMIC COST of reaching it is not, and falls
  as 1/CE. Field strength therefore does matter. It does not buy more drug at
  the target; it buys the same drug at the target for a smaller systemic
  burden. That is a different design objective from the one the field
  currently optimises, and it is the one that survives this analysis.
""")
    return res


# ---------------------------------------------------------------------------
# Is the ceiling a THERAPEUTICALLY meaningful quantity?
#
# The two clinical uses of magnetic carriers answer this differently, and the
# reason is one line: in drug delivery the iron is a vehicle, in magnetic
# hyperthermia the iron is the drug. Our ceiling constrains iron mass, so it
# binds exactly when iron mass is the therapeutic quantity.
# ---------------------------------------------------------------------------

def lesion_mass(D_lesion=P.LESION_DIAMETER.value, rho_tissue=1000.0):
    """Mass of the target territory, taking tissue as water-dense (kg)."""
    return rho_tissue * (np.pi / 6.0) * np.asarray(D_lesion, dtype=float) ** 3


def delivered_iron_concentration(D_lesion=P.LESION_DIAMETER.value,
                                 f_bv=P.BLOOD_VOLUME_FRACTION.value,
                                 w_Fe=P.FE_FRACTION_MAGNETITE.value):
    """Elemental iron per unit lesion volume at the occlusion ceiling,
    in kg m^-3 == mg mL^-1. Compare against the hyperthermia requirement."""
    m_fe = territory_delivered_mass(D_lesion, f_bv) * w_Fe
    V = (np.pi / 6.0) * np.asarray(D_lesion, dtype=float) ** 3
    return m_fe / V


def delivered_drug_mass(w_drug=P.DRUG_LOADING.value,
                        D_lesion=P.LESION_DIAMETER.value,
                        f_bv=P.BLOOD_VOLUME_FRACTION.value):
    """Drug mass carried in at the ceiling (kg), for a given loading."""
    return w_drug * territory_delivered_mass(D_lesion, f_bv)


def systemic_drug_dose(dose_per_m2=P.DOX_DOSE_PER_M2.value,
                       bsa=P.BODY_SURFACE_AREA.value):
    """Absolute drug mass in one systemic cycle (kg)."""
    return dose_per_m2 * bsa


def clinical_comparators(verbose: bool = True) -> dict:
    """Answer the referee's question: is the ceiling enough to treat anything?"""
    m_ox = float(territory_delivered_mass())          # kg iron oxide
    m_fe = m_ox * P.FE_FRACTION_MAGNETITE.value
    M_les = float(lesion_mass())                      # kg
    V_les = M_les / 1000.0                            # m^3, water density

    c_fe = float(delivered_iron_concentration())      # kg m^-3 = mg/mL
    target = P.HYPERTHERMIA_FE_TARGET.value
    m_drug = float(delivered_drug_mass())             # kg
    m_sys = float(systemic_drug_dose())               # kg
    c_local = m_drug / M_les                          # kg/kg
    c_body = m_sys / P.BODY_MASS.value                # kg/kg

    res = {
        "lesion_diameter_cm": P.LESION_DIAMETER.value * 100,
        "lesion_mass_g": M_les * 1e3,
        "delivered_oxide_mg": m_ox * 1e6,
        "delivered_iron_mg": m_fe * 1e6,
        "iron_conc_mg_per_mL": c_fe,
        "hyperthermia_target_mg_per_mL": target,
        "shortfall_vs_hyperthermia": target / c_fe,
        "drug_loading_pct": P.DRUG_LOADING.value * 100,
        "delivered_drug_mg": m_drug * 1e6,
        "systemic_cycle_mg": m_sys * 1e6,
        "pct_of_one_systemic_cycle": 100 * m_drug / m_sys,
        # c_local and c_body are mass fractions (kg/kg == g/g), so the
        # conversion to ug/g is 1e6, NOT 1e9. Getting this wrong reads as
        # 958000 ug/g, i.e. the lesion would be 96% doxorubicin by mass --
        # which is how the slip was caught.
        "local_drug_ug_per_g": c_local * 1e6,
        "bodyavg_drug_ug_per_g": c_body * 1e6,
        "concentration_advantage": c_local / c_body,
    }

    if verbose:
        print("\nTHERAPEUTIC COMPARATORS -- is the ceiling a meaningful dose?")
        print("=" * 74)
        print(f"  Target territory: {res['lesion_diameter_cm']:.0f} cm lesion, "
              f"{res['lesion_mass_g']:.1f} g, {V_les*1e6:.1f} mL")
        print(f"  Occlusion ceiling delivers {res['delivered_oxide_mg']:.1f} mg oxide "
              f"= {res['delivered_iron_mg']:.1f} mg Fe\n")

        print("  AS A DRUG VEHICLE (doxorubicin)")
        print(f"    at {res['drug_loading_pct']:.0f} % loading -> "
              f"{res['delivered_drug_mg']:.2f} mg delivered")
        print(f"    one systemic cycle is {res['systemic_cycle_mg']:.0f} mg "
              f"({P.DOX_DOSE_PER_M2.value*1e6:.1f} mg/m^2 x {P.BODY_SURFACE_AREA.value} m^2)")
        print(f"    so the ceiling carries {res['pct_of_one_systemic_cycle']:.1f} % "
              f"of one cycle,")
        print(f"    but at {res['local_drug_ug_per_g']:.0f} ug/g of lesion against a "
              f"body average of {res['bodyavg_drug_ug_per_g']:.1f} ug/g")
        print(f"    -- a concentration advantage of "
              f"{res['concentration_advantage']:.0f}x.")
        print("    VERDICT: the occlusion ceiling is NOT the binding constraint.\n")

        print("  AS THE THERAPEUTIC AGENT ITSELF (magnetic hyperthermia)")
        print(f"    ceiling gives {res['iron_conc_mg_per_mL']:.1f} mg Fe/mL of lesion")
        print(f"    requirement is {P.HYPERTHERMIA_FE_LO.value:.0f}-"
              f"{P.HYPERTHERMIA_FE_HI.value:.0f} mg Fe/mL, "
              f"clinical target ~{target:.0f} mg Fe/mL")
        print(f"    -> at the BOTTOM of the therapeutic window, and "
              f"{res['shortfall_vs_hyperthermia']:.1f}x short of the target.")
        print("    VERDICT: the occlusion ceiling IS binding, and no magnet lifts it.")
        print("=" * 74)
        print("""
  The asymmetry has one cause. In drug delivery the iron is a VEHICLE, and a
  vehicle needs only to be numerous enough to carry its cargo. In hyperthermia
  the iron IS the therapeutic agent, needed in gram-per-litre quantities to
  deposit power. Our ceiling constrains iron mass, so it binds precisely when
  iron mass is the medicine.

  This is the actionable form of the result: magnetic targeting of a cytotoxic
  is unaffected by the occlusion ceiling; intravascular magnetic hyperthermia
  of a lesion this size runs into it, and cannot be rescued by a stronger
  magnet.
""")
    return res


def dose_ceiling_curve(grad_B_values=None, a_cluster=None, R_vessel=P.R_VESSEL.value,
                       stenosis=P.STENOSIS.value, L_accum=P.ACCUM_LENGTH.value):
    """Injected-dose ceiling and delivered payload against field gradient.

    Returns (grad_B, CE, N_injected_max, N_delivered_max). The third falls as
    1/CE; the fourth is flat. That contrast is the figure.
    """
    if grad_B_values is None:
        grad_B_values = np.logspace(-1, 2.7, 300)
    R_t = ph.throat_radius(R_vessel, stenosis)
    U_t = ph.throat_velocity(P.U_MEAN.value, stenosis)
    eta = float(ph.local_viscosity(ph.wall_shear_rate(U_t, R_t), 2 * R_t))
    if a_cluster is None:
        a_cluster = 10 * P.R_P.value          # a modest 250 nm aggregate

    CE = ph.capture_efficiency(a_cluster, R_t, U_t, grad_B_values, eta=eta)
    N_inj = max_injected_dose(CE, R_t, L_accum)
    N_del = np.full_like(np.asarray(grad_B_values, dtype=float),
                         max_delivered_payload(R_t, L_accum))
    return np.asarray(grad_B_values), CE, N_inj, N_del


def headline(verbose: bool = True) -> dict:
    """Every number destined for the rebuilt abstract."""
    R_t = ph.throat_radius()
    U_t = ph.throat_velocity()
    gdot = ph.wall_shear_rate(U_t, R_t)
    eta = float(ph.local_viscosity(gdot, 2 * R_t))
    a_c = 10 * P.R_P.value

    CE5 = float(ph.capture_efficiency(a_c, R_t, U_t, 5.0, eta=eta))
    CE100 = float(ph.capture_efficiency(a_c, R_t, U_t, 100.0, eta=eta))
    res = {
        "throat_radius_um": R_t * 1e6,
        "cluster_radius_nm": a_c * 1e9,
        "CE_at_5_T_per_m": CE5,
        "CE_at_100_T_per_m": CE100,
        "max_injected_at_5": float(max_injected_dose(CE5, R_t)),
        "max_injected_at_100": float(max_injected_dose(CE100, R_t)),
        "max_delivered_particles": float(max_delivered_payload(R_t)),
        "max_delivered_iron_ug": float(max_delivered_iron_mass(R_t)),
        "ceiling_lo_ug": float(max_delivered_iron_mass(
            R_t, L_accum=float(ph.capture_zone_bounds()[0]))),
        "ceiling_hi_ug": float(max_delivered_iron_mass(
            R_t, L_accum=float(ph.capture_zone_bounds()[2]))),
        "a_crit_transport_um": float(
            ph.critical_capture_radius_transport(R_t, U_t, 5.0, eta=eta)) * 1e6,
        "mason_number": float(ph.mason_number(gdot, eta=eta)),
        "dispersal_time_h": float(np.atleast_1d(
            ph.dispersal_time(gdot, eta=eta))[0]) / 3600.0,
    }

    if verbose:
        print("\nDOSE-CEILING HEADLINE NUMBERS")
        print("=" * 70)
        for k, v in res.items():
            print(f"  {k:<28s} {v:>16.4g}")
        print("=" * 70)
        print(f"""
  Raising the gradient from 5 to 100 T/m lifts capture efficiency from
  {CE5*100:.1f}% to {CE100*100:.1f}% -- and therefore CUTS the safe injected dose
  from {res['max_injected_at_5']:.2e} to {res['max_injected_at_100']:.2e} particles.

  The delivered payload is unchanged at {res['max_delivered_particles']:.2e}
  particles ({res['max_delivered_iron_ug']:.2f} ug of iron oxide) in both cases,
  and at every gradient in between. A better magnet buys no extra drug at
  the target -- only a smaller injection.

  The ceiling is set by lumen geometry and the occlusion threshold alone.

  QUOTE IT AS A RANGE: {res['ceiling_lo_ug']:.1f} - {res['ceiling_hi_ug']:.1f} ug.
  The three defensible ways to combine magnet standoff and footprint into a
  capture-zone length span 2.4x, and the ceiling is linear in that length.
  This is the dominant modelling uncertainty; the INVARIANCE is exact
  regardless, but the value is not. A measured field map would close it.
  A second, unmodelled effect pushes the other way: particles accumulate
  where the gradient peaks rather than uniformly, which lowers the ceiling.
""")
    return res
