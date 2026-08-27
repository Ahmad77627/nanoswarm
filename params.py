"""
nanoswarm.params
================

THE PARAMETER TABLE.

Every physical constant used anywhere in this package lives here, exactly once,
with a value, units, a literature source, and an uncertainty range.

Rule for this project (this is the rule whose absence produced 16 unreproducible
numbers in the original manuscript):

    No number enters a figure, an equation, or the manuscript text unless it is
    either (a) defined in this file with a citation, or (b) computed by code in
    this package from things that are.

`Param.provenance()` prints the table in manuscript-ready form. Paste it into the
paper as Table 1. A reviewer with a calculator must be able to reproduce every
result in the paper from this table alone.

Author: rebuilt for the Alhwarat nanoswarm project, Aug 2026.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple
import math


# ----------------------------------------------------------------------------
# Parameter container
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Param:
    """A single physical parameter with full provenance."""
    symbol: str
    value: float
    units: str
    source: str
    lo: Optional[float] = None       # lower plausible bound
    hi: Optional[float] = None       # upper plausible bound
    note: str = ""

    def __float__(self) -> float:
        return self.value

    @property
    def range(self) -> Tuple[float, float]:
        return (self.lo if self.lo is not None else self.value,
                self.hi if self.hi is not None else self.value)

    def row(self) -> str:
        rng = ""
        if self.lo is not None or self.hi is not None:
            rng = f"{self.lo:.3g} – {self.hi:.3g}"
        return f"| {self.symbol} | {self.value:.4g} | {self.units} | {rng} | {self.source} |"


# ----------------------------------------------------------------------------
# 1. Universal constants
# ----------------------------------------------------------------------------

MU0 = Param("mu_0", 4 * math.pi * 1e-7, "T m A^-1",
            "CODATA 2018 (exact by former definition)")

KB = Param("k_B", 1.380649e-23, "J K^-1",
           "CODATA 2018 (exact)")

T_BODY = Param("T", 310.15, "K",
               "Normal core body temperature, 37 degC",
               lo=309.0, hi=311.5)


# ----------------------------------------------------------------------------
# 2. Blood rheology
#
# Carreau-Yasuda model:  eta(gdot) = eta_inf + (eta_0 - eta_inf) *
#                                    [1 + (lambda*gdot)^a]^((n-1)/a)
#
# Parameter set is the widely-used Gijsen/Cho-Kensey fit for whole human blood
# at Hct = 45%. These are the values Physics of Fluids reviewers expect to see.
# ----------------------------------------------------------------------------

ETA_0 = Param("eta_0", 0.056, "Pa s",
              "Cho & Kensey (1991), Biorheology 28:241 - zero-shear blood viscosity",
              lo=0.040, hi=0.16,
              note="Strongly haematocrit-dependent; rises steeply above Hct 50%.")

ETA_INF = Param("eta_inf", 3.45e-3, "Pa s",
                "Cho & Kensey (1991) - infinite-shear (plasma-dominated) limit",
                lo=3.0e-3, hi=4.0e-3,
                note="The original manuscript used 1.2e-3 Pa s, which is PLASMA "
                     "viscosity, not whole-blood high-shear viscosity. That "
                     "single substitution understates drag by ~2.9x.")

CY_LAMBDA = Param("lambda_CY", 3.313, "s",
                  "Gijsen et al. (1999), J Biomech 32:601 - Carreau-Yasuda time constant",
                  lo=1.0, hi=8.2)

CY_A = Param("a_CY", 2.0, "-",
             "Gijsen et al. (1999) - Yasuda transition exponent")

CY_N = Param("n_CY", 0.3568, "-",
             "Gijsen et al. (1999) - power-law index",
             lo=0.22, hi=0.45)

RHO_BLOOD = Param("rho_f", 1060.0, "kg m^-3",
                  "Cutnell & Johnson, Physics 4e; standard whole-blood density",
                  lo=1050.0, hi=1065.0)

HCT = Param("Hct", 0.45, "-",
            "Nominal adult haematocrit",
            lo=0.35, hi=0.55)


# ----------------------------------------------------------------------------
# 3. Magnetic material  (magnetite Fe3O4 SPION core)
# ----------------------------------------------------------------------------

MS_BULK = Param("M_s", 4.46e5, "A m^-1",
                "Bulk magnetite saturation magnetisation, 92 Am^2/kg x 5180 kg/m^3; "
                "Cullity & Graham, Introduction to Magnetic Materials 2e",
                lo=3.0e5, hi=4.8e5,
                note="Real SPIONs run 40-75% of bulk because of the magnetically "
                     "dead surface layer. Use MS_EFF for anything predictive.")

MS_EFF = Param("M_s,eff", 2.7e5, "A m^-1",
               "Measured for ~50 nm citrate-coated Fe3O4; typ. 55-65 Am^2/kg "
               "(Ferguson et al. 2011, Biomed Opt Express 2:3088)",
               lo=1.8e5, hi=3.6e5,
               note="THIS is the value that belongs in predictions. Using bulk M_s "
                    "inflates every magnetic force by ~1.65x.")

RHO_CORE = Param("rho_core", 5180.0, "kg m^-3",
                 "Magnetite crystal density",
                 lo=5100.0, hi=5240.0)

R_P = Param("R_p", 25e-9, "m",
            "SPION core RADIUS (50 nm diameter). Note the manuscript used R_p and "
            "d_p inconsistently - Eq. 49 treats 50 nm as a radius, Sec. 2.7.1 "
            "treats 100 nm as a radius.",
            lo=5e-9, hi=100e-9,
            note="Superparamagnetic limit for magnetite is ~12.5 nm RADIUS; above "
                 "that the core is ferrimagnetic and remanence/aggregation apply.")


# ----------------------------------------------------------------------------
# 4. Vessel geometry and haemodynamics
# ----------------------------------------------------------------------------

R_VESSEL = Param("R_vessel", 25e-6, "m",
                 "Arteriole radius (50 um diameter) - the vessel class where "
                 "magnetic drug targeting is actually attempted",
                 lo=5e-6, hi=500e-6,
                 note="A 210 um standoff gap is impossible in ANY vessel of this class.")

U_MEAN = Param("U_0", 10e-3, "m s^-1",
               "Mean arteriole blood velocity; Popel & Johnson (2005), "
               "Annu Rev Fluid Mech 37:43",
               lo=1e-3, hi=100e-3)

STENOSIS = Param("s", 0.50, "-",
                 "Fractional AREA reduction at the throat (50% stenosis). "
                 "Clinically significant threshold.",
                 lo=0.0, hi=0.90)


# ----------------------------------------------------------------------------
# 5. Applied magnetic field  (finite Halbach cylinder, external to the body)
# ----------------------------------------------------------------------------

GRAD_B = Param("grad_B", 5.0, "T m^-1",
               "Achievable field gradient ~2-3 cm from a clinical-scale Halbach / "
               "NdFeB pole pair; Barnsley, Carugo, Owen & Stride (2015), "
               "Phys. Med. Biol. 60(21):8303. They report >100 T/m at 2 mm from "
               "the magnet, 10-13 T/m at 20-42 mm and 0.17-0.68 T/m at 50 mm, and "
               "call 10 T/m a useful magnetic force.",
               lo=0.5, hi=100.0,
               note="Superconducting systems reach 500 T/m and electromagnets 100 T/m, "
                    "but only close in. The manuscript's Eq. 41 needs ~4500 T/m to "
                    "make its own safety argument work.")

B_APPLIED = Param("B_0", 0.5, "T",
                  "Flux density at the target depth for the same hardware",
                  lo=0.05, hi=2.0,
                  note="At B >= 0.05 T a 50 nm magnetite core is already >95% "
                       "saturated (alpha >> 1). The manuscript's linear-susceptibility "
                       "expansion (its Eq. 8, valid only for alpha << 1) is therefore "
                       "invalid everywhere in its own operating range.")

MAGNET_STANDOFF = Param("z_magnet", 0.03, "m",
                        "Skin-to-target depth for an extracorporeal magnet",
                        lo=0.005, hi=0.10)


# ----------------------------------------------------------------------------
# 6. Cluster / suspension mechanics
# ----------------------------------------------------------------------------

PHI_CLUSTER = Param("phi_c", 0.50, "-",
                    "SPION volume fraction WITHIN a magnetically formed cluster; "
                    "Andreu et al. (2011), Phys Rev E 84:021402",
                    lo=0.30, hi=0.64,
                    note="0.74 (FCC) as used in the manuscript is the crystalline "
                         "close-packing limit and is unreachable for field-assembled "
                         "aggregates; random close packing is 0.64.")

PHI_MAX = Param("phi_m", 0.64, "-",
                "Random close packing - the jamming point for monodisperse spheres; "
                "Krieger-Dougherty divergence",
                lo=0.58, hi=0.64)

#: tolerable loss of perfusion at the capture site -- the CLINICAL criterion that
#: now sets PHI_SAFE. State this, argue about this; the threshold follows.
_DR_NOTE = (
    "DO NOT justify this by autoregulation. Autoregulation maintains flow "
    "against changes in PERFUSION PRESSURE, and it does so by dilating the "
    "small arteries and arterioles -- which are exactly the vessels the "
    "carriers deposit in. Claiming it here means claiming the control element "
    "compensates for its own obstruction, and a lumen that is physically "
    "occupied cannot be dilated out of. An earlier version of this file made "
    "that argument and it was wrong.\n"
    "The defensible reasons are: (1) it is a conservative proxy -- the real "
    "failure mode is plugging of individual vessels and focal ischaemia, not "
    "a 10% loss of mean flow, and phi_safe = 0.037 sits 17x below jamming, "
    "which is the margin that absorbs deposition heterogeneity; (2) reserve, "
    "not resting flow, is the physiological currency, and reserve degrades "
    "well before resting flow does (Gould & Lipscomb 1974) -- in a "
    "post-stenotic bed it is already partly spent; (3) it barely propagates, "
    "S_T = 0.03, and the range 0.019-0.143 spans a 5-50% rise; (4) it is "
    "directly measurable as a pressure-drop rise, which is the experiment's "
    "endpoint.")

MAX_RESISTANCE_RISE = Param("Delta_R/R", 0.10, "-",
                            "Tolerable increase in vascular resistance at the capture "
                            "site, at fixed perfusion pressure. A 10% rise cuts flow "
                            "by 9%. A stated design criterion, not a measured "
                            "physiological tolerance -- see the note.",
                            lo=0.05, hi=0.50,
                            note="This replaced an arbitrary phi_safe = 0.05. That value "
                                 "corresponds to a 13.9% rise -- defensible, but it was "
                                 "never stated as a criterion.\n" + _DR_NOTE)

PHI_SAFE = Param("phi_safe", 0.0370, "-",
                 "DERIVED: inverting Krieger-Dougherty for MAX_RESISTANCE_RISE = 0.10 "
                 "via physics.phi_safe_from_flow_criterion. NOT an occlusion "
                 "threshold -- an engineering criterion for a stated 10% rise in "
                 "hydraulic resistance. The wall-deposit picture gives 0.0465 for "
                 "the same rise; we keep the stricter value.",
                 lo=0.019, hi=0.143,
                 note="No longer a free choice. Range spans a 5%-50% tolerable "
                      "resistance rise.")

INTRINSIC_VISC = Param("[eta]", 2.5, "-",
                       "Einstein intrinsic viscosity for rigid spheres")


# ----------------------------------------------------------------------------
# 7. Dissolution / clearance kinetics
# ----------------------------------------------------------------------------

K_DISSOLVE = Param("k_diss", 3.0e-13, "m s^-1",
                   "Effective radial recession rate of a magnetite core in the acidic "
                   "tumour/lysosomal microenvironment (pH 4.5-5.5). Anchored on complete "
                   "degradation of a ~25 nm core in ~1 day: Arbab et al. (2005), NMR "
                   "Biomed 18:383 (SPION degradation over ~7 d in cells); Levy et al. "
                   "(2010), Biomaterials 31:3988 (multi-week intracellular degradation)",
                   lo=1.0e-14, hi=1.0e-11,
                   note="THREE ORDERS of uncertainty and the single weakest parameter in "
                        "the model. Must be a sensitivity band, never a point prediction. "
                        "At the literature-anchored value, self-dispersal takes ~15 h -- "
                        "LONGER than ischaemic tolerance in every tissue below. The "
                        "self-limiting-safety argument therefore does NOT rescue an "
                        "occlusive dose; the occlusion ceiling is hard, not soft.")

# Bolus and accumulation geometry -- these set the occlusion ceiling and were
# never specified in the original manuscript, which is why its N_p = 1e9 claim
# cannot be checked as written.

BOLUS_LENGTH = Param("L_bolus", 1.0e-3, "m",
                     "Axial extent of the particle bolus during transit through the "
                     "lesion. Modelling choice; sweep it.",
                     lo=1.0e-4, hi=1.0e-2,
                     note="Occlusion verdict scales linearly with this. Report the sweep, "
                          "not a single value.")

L_MAGNET = Param("L_magnet", 0.04, "m",
                 "Axial extent over which the magnet exerts useful force. Furlani & "
                 "Furlani (2007) use a 6 cm cylindrical NdFeB magnet and release "
                 "particles 4 R_mag upstream; Barnsley et al. (2015) report useful "
                 "gradients out to ~40 mm of array.",
                 lo=0.01, hi=0.15,
                 note="Capture efficiency scales linearly with this, so it belongs in "
                      "the sensitivity study, not in a footnote.")

MAGNET_FOOTPRINT = Param("L_array", 6.36e-2, "m",
                         "Lateral extent of the magnet face. Barnsley et al. (2015) built a "
                         "double-layer Halbach of 50 half-inch N52 cubes: 25 per layer in a "
                         "5x5 grid = 63.6 mm. Their stated 0.77 kg of magnetic material at "
                         "NdFeB density gives exactly 50 cubes, confirming the geometry.",
                         lo=1.0e-2, hi=1.5e-1,
                         note="Dominates the capture zone below d = 41 mm, i.e. across the "
                              "whole clinically interesting range. Omitting it understates "
                              "L_accum by 2-3x at Barnsley's own working depths.")

ACCUM_LENGTH = Param("L_accum", 7.85e-2, "m",
                     "DERIVED: sqrt((1.532 d)^2 + L_array^2) -- the gradient-profile FWHM "
                     "broadened by both the standoff and the magnet footprint. "
                     "See physics.capture_zone_length.",
                     lo=6.4e-2, hi=1.1e-1,
                     note="THE DOMINANT MODELLING UNCERTAINTY. Three defensible ways to "
                          "combine standoff and footprint span 64-110 mm at d=30mm (2.4x), "
                          "and the ceiling is linear in it. The lo/hi here are those "
                          "bounds, not a literature range. Quote the ceiling as a RANGE.")


# ----------------------------------------------------------------------------
# 8. Ischaemic tolerance - the safety yardstick
#
# The self-limiting-dispersal argument is only a safety argument if dispersal
# beats ischaemic tolerance in the tissue actually being treated. It does not
# beat it everywhere. Stating this honestly is stronger than claiming blanket
# safety, and it is what makes the result defensible in review.
# ----------------------------------------------------------------------------

ISCHAEMIC_TOLERANCE = {
    "brain":            Param("t_isch,brain", 5 * 60, "s",
                              "Cerebral ischaemic tolerance; Astrup et al. (1981), Stroke 12:723",
                              lo=180, hi=600),
    "myocardium":       Param("t_isch,heart", 20 * 60, "s",
                              "Myocardial tolerance before irreversible injury; "
                              "Reimer & Jennings (1979), Lab Invest 40:633",
                              lo=900, hi=1800),
    "kidney":           Param("t_isch,kidney", 30 * 60, "s",
                              "Warm renal ischaemia threshold; Thompson et al. (2010), Eur Urol 58:340",
                              lo=1200, hi=2400),
    "skeletal_muscle":  Param("t_isch,muscle", 4 * 3600, "s",
                              "Limb warm ischaemia tolerance; Blaisdell (2002), Cardiovasc Surg 10:620",
                              lo=2 * 3600, hi=6 * 3600),
    "liver":            Param("t_isch,liver", 60 * 60, "s",
                              "Normothermic hepatic inflow occlusion tolerance; "
                              "Huguet et al. (1992), Am J Surg 163:277",
                              lo=1800, hi=5400),
}


# ----------------------------------------------------------------------------
# 9. Systemic dose - the SECOND ceiling
#
# The occlusion ceiling is LOCAL: it applies to one capture site. The injected
# dose needed to reach it is N_delivered / CE, and the uncaptured fraction
# (1 - CE) circulates. So a second, independent constraint exists, and unlike
# the occlusion ceiling it DOES depend on the magnet.
#
# Which of the two binds depends on the size and vascularity of the target
# territory. For one arteriole the occlusion ceiling always binds first, by
# four orders of magnitude. For a whole lesion it can invert.
#
# This is the caveat that scopes the invariance claim. The invariance is exact;
# it is a statement about a ceiling, not about safety.
# ----------------------------------------------------------------------------

FE_FRACTION_MAGNETITE = Param(
    "w_Fe", 0.72360, "-",
    "Elemental iron mass fraction of magnetite, 3*55.845/(3*55.845+4*15.999). "
    "Needed because clinical iron doses are stated as ELEMENTAL IRON while "
    "this model works in iron-oxide mass. Confusing the two is a 1.38x error.")

SYSTEMIC_FE_DOSE = Param(
    "m_Fe,sys", 510e-6, "kg",
    "Single clinical dose of intravenous iron oxide, stated as elemental iron: "
    "ferumoxytol (Feraheme) 510 mg, 17 mL at 30 mg/mL. A second 510 mg dose is "
    "given 3-8 days later, so 1.02 g is a full course. US FDA prescribing "
    "information, NDA 022180.",
    lo=510e-6, hi=1020e-6,
    note="This is an ANAEMIA dose in patients without a targeting magnet, used "
         "here only as the best-attested upper bound on how much iron oxide a "
         "human is routinely given intravenously. A targeted agent may tolerate "
         "more or less; ferumoxytol carries a boxed warning for hypersensitivity. "
         "It is a yardstick, not a limit we are deriving.")

LESION_DIAMETER = Param(
    "D_lesion", 0.02, "m",
    "Diameter of the target territory the magnet's capture zone spans. 2 cm is "
    "a typical solid-tumour target; the capture zone L_accum = 78 mm is far "
    "wider than any single arteriole, so the relevant volume is a territory, "
    "not one vessel.",
    lo=0.01, hi=0.05)

BLOOD_VOLUME_FRACTION = Param(
    "f_bv", 0.05, "-",
    "Microvascular blood volume as a fraction of tissue volume in the target "
    "territory. Tumour values from DCE-MRI and micro-CT span roughly 1-10%, "
    "with solid tumours commonly 2-6%.",
    lo=0.01, hi=0.10,
    note="THE WEAKEST PARAMETER IN THE SYSTEMIC ARGUMENT after the dose "
         "yardstick itself. The result is linear in it, so report the crossover "
         "capture efficiency as a range across the full 1-10% span, never as a "
         "point.")


# ----------------------------------------------------------------------------
# 10. Therapeutic comparators - is the ceiling a meaningful dose?
#
# A referee will ask whether 12-21 ug (one vessel) or ~40 mg (a territory) is
# enough to treat anything. The answer differs completely between the two uses
# of magnetic carriers, and the reason is simple:
#
#     in drug delivery the iron is a VEHICLE;
#     in magnetic hyperthermia the iron IS the therapeutic agent.
#
# The occlusion ceiling is a constraint on iron mass. It therefore binds
# precisely when iron mass is the medicine.
# ----------------------------------------------------------------------------

DOX_DOSE_PER_M2 = Param(
    "D_dox", 67.5e-6, "kg m^-2",
    "Single-agent doxorubicin dose, 60-75 mg/m^2 at 21-day intervals; midpoint "
    "taken. US prescribing information (doxorubicin hydrochloride monograph).",
    lo=60e-6, hi=75e-6)

DOX_CUMULATIVE_LIMIT = Param(
    "D_dox,cum", 450e-6, "kg m^-2",
    "Cumulative anthracycline exposure above which congestive heart failure "
    "risk rises steeply: 3-5% at 400 mg/m^2, 5-8% at 450, 6-20% at 500. This "
    "is the toxicity ceiling that local delivery exists to relieve.",
    lo=400e-6, hi=550e-6)

BODY_SURFACE_AREA = Param(
    "BSA", 1.7, "m^2",
    "Nominal adult body surface area used to convert mg/m^2 dosing to an "
    "absolute dose.", lo=1.5, hi=2.0)

BODY_MASS = Param(
    "M_body", 70.0, "kg",
    "Nominal adult body mass. Used ONLY for the crude body-average "
    "concentration a systemic dose produces, as a reference point for the "
    "local concentration. It is not a pharmacokinetic model.",
    lo=50.0, hi=100.0)

DRUG_LOADING = Param(
    "w_drug", 0.10, "-",
    "Drug mass per unit carrier mass. ILLUSTRATIVE. Reported loadings for "
    "doxorubicin on functionalised iron oxide vary widely with coating "
    "chemistry; 10% is a round middle figure, not a measured constant for any "
    "particular carrier.",
    lo=0.02, hi=0.30,
    note="AH: this is the one number in this block I could not pin to a "
         "citation I had read. The conclusion does not depend on it -- drug "
         "delivery clears the bar by two to three orders of magnitude at any "
         "loading in this range -- but if we quote a figure we should cite a "
         "specific carrier.")

HYPERTHERMIA_FE_LO = Param(
    "c_Fe,lo", 1.0, "kg m^-3",
    "Lower end of the iron concentration needed for magnetic fluid "
    "hyperthermia, 1 mg Fe per mL of tumour. Nanoscale 16 (2024), "
    "doi:10.1039/D4NR00240G.")

HYPERTHERMIA_FE_HI = Param(
    "c_Fe,hi", 50.0, "kg m^-3",
    "Upper end of the same range, 50 mg Fe per mL of tumour. Same source.")

HYPERTHERMIA_FE_TARGET = Param(
    "c_Fe,clin", 25.0, "kg m^-3",
    "Concentration targeted in a reported clinical application, ~25 mg Fe per "
    "mL of tumour tissue (pancreatic). Same source. This is the figure worth "
    "comparing against: it is what somebody actually aimed for.",
    lo=1.0, hi=50.0)


# ----------------------------------------------------------------------------
# Registry and manuscript-table export
# ----------------------------------------------------------------------------

_REGISTRY = [
    ("Universal constants", [MU0, KB, T_BODY]),
    ("Blood rheology",      [ETA_0, ETA_INF, CY_LAMBDA, CY_A, CY_N, RHO_BLOOD, HCT]),
    ("Magnetic material",   [MS_BULK, MS_EFF, RHO_CORE, R_P]),
    ("Vessel geometry",     [R_VESSEL, U_MEAN, STENOSIS]),
    ("Applied field",       [GRAD_B, B_APPLIED, MAGNET_STANDOFF]),
    ("Cluster mechanics",   [PHI_CLUSTER, PHI_MAX, MAX_RESISTANCE_RISE, PHI_SAFE,
                             INTRINSIC_VISC]),
    ("Dissolution",         [K_DISSOLVE]),
    ("Bolus geometry",      [BOLUS_LENGTH, MAGNET_FOOTPRINT, ACCUM_LENGTH, L_MAGNET]),
    ("Ischaemic tolerance", list(ISCHAEMIC_TOLERANCE.values())),
    ("Systemic dose",       [FE_FRACTION_MAGNETITE, SYSTEMIC_FE_DOSE,
                             LESION_DIAMETER, BLOOD_VOLUME_FRACTION]),
    ("Therapeutic comparators",
                            [DOX_DOSE_PER_M2, DOX_CUMULATIVE_LIMIT,
                             BODY_SURFACE_AREA, BODY_MASS, DRUG_LOADING,
                             HYPERTHERMIA_FE_LO, HYPERTHERMIA_FE_HI,
                             HYPERTHERMIA_FE_TARGET]),
]


def provenance() -> str:
    """Return the full parameter table as manuscript-ready markdown."""
    out = ["# Parameter table",
           "",
           "Every value used in the model, with source. Results in this paper are",
           "reproducible from this table alone.",
           ""]
    for section, params in _REGISTRY:
        out += [f"## {section}", "",
                "| Symbol | Value | Units | Plausible range | Source |",
                "|---|---|---|---|---|"]
        out += [p.row() for p in params]
        out.append("")
        notes = [(p.symbol, p.note) for p in params if p.note]
        if notes:
            out.append("Notes:")
            out += [f"- **{s}** — {n}" for s, n in notes]
            out.append("")
    return "\n".join(out)


def sensitivity_inputs():
    """Parameters worth including in a Sobol / Morris sensitivity study.

    Returns (symbol, low, high) for every parameter carrying a real range.
    """
    out = []
    for _, params in _REGISTRY:
        for p in params:
            if p.lo is not None and p.hi is not None and p.hi > p.lo:
                out.append((p.symbol, p.lo, p.hi))
    return out


if __name__ == "__main__":
    print(provenance())
