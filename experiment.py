"""
nanoswarm.experiment
====================

THE FALSIFIABLE PREDICTION.

A simulation-only paper needs one number a wet lab can go and check. This module
computes a complete, costed microfluidic protocol that would falsify the central
claim if it is wrong.

THE INSIGHT THAT MAKES IT CHEAP
-------------------------------
Our occlusion threshold is not an abstract volume fraction. `phi_safe` is DEFINED
by inverting Krieger-Dougherty for a stated rise in vascular resistance (default
10%). At fixed flow rate, resistance is pressure drop. So the threshold is
directly observable with a pressure transducer: keep injecting until dP rises 10%.

That converts the model's central quantity into a benchtop endpoint. No imaging,
no particle counting, no CFD. A syringe pump, a phantom with a stenosis, a
differential pressure sensor, and any way to assay retained iron.

THE PREDICTION
--------------
Run the same phantom at two field gradients that differ enough to change capture
efficiency several-fold. In each run, inject until the pressure drop rises by 10%.
Then recover and assay the iron retained at the capture site.

    The retained mass at the 10% endpoint is THE SAME in both runs,
    even though the injected doses differ by the capture-efficiency ratio.

    m_retained = rho_core * phi_safe * pi R_throat^2 L_accum

That is the invariance, stated as something you can weigh.

WHAT WOULD FALSIFY IT
---------------------
- Retained masses differing by more than the assay error between the two
  gradients. That kills the invariance outright.
- Retained mass depending systematically on gradient, cluster size or particle
  magnetisation. Same thing.
- A measured mass far from rho*phi_safe*V_lumen while still being gradient-
  independent. That preserves the invariance but refutes our capture-zone
  geometry -- which is exactly the 2.4x uncertainty we already flag, so this
  outcome would be informative rather than fatal.

A NOTE ON WHAT THIS DOES *NOT* TEST
-----------------------------------
It does not test the arteriolar claim. A microfluidic phantom is a rigid channel
with Newtonian working fluid unless you go out of your way; there are no red cells,
no endothelium, no Fahraeus-Lindqvist. It tests the INVARIANCE and the capture
model, which is what the paper's novelty rests on. Say so plainly rather than
letting a reviewer say it for you.
"""

from __future__ import annotations

import numpy as np

from . import params as P
from . import physics as ph
from . import dose as ds


# ---------------------------------------------------------------------------
# A realistic benchtop configuration
# ---------------------------------------------------------------------------

PHANTOM = dict(
    R_channel=100e-6,        # 100 um radius -- standard soft-lithography or glass capillary
    stenosis=0.50,           # 50% area reduction at the throat
    L_channel=50e-3,         # 50 mm of channel between pressure taps
    shear_target=2000.0,     # /s at the throat -- arteriolar range
    standoff=5e-3,           # bench magnet 5 mm from the channel
    magnet_footprint=12.7e-3,   # a single 1/2 inch NdFeB cube
    eta=3.5e-3,              # glycerol-water blood analogue at high shear
    R_p=25e-9,
    a_cluster=500e-9,        # commercial SPION aggregate; see note in protocol()
)


def pressure_drop(Q, R, L, eta):
    """Hagen-Poiseuille pressure drop. dP = 8 eta L Q / (pi R^4)."""
    return 8.0 * eta * L * Q / (np.pi * R ** 4)


def protocol(grad_B_low=9.1, grad_B_high=43.5, cfg=None, verbose=True):
    """Compute the full two-arm protocol and the falsifiable number.

    grad_B_low / grad_B_high are the two field gradients. They only need to give
    capture efficiencies that differ severalfold; the exact values are whatever
    your magnet and standoff produce.

    THE DEFAULTS ARE CHOSEN FOR PRACTICALITY, and the choice matters. Capture
    efficiency scales as a_cluster^2, so the workable gradient window moves by two
    orders of magnitude between a 100 nm and a 1 um aggregate:

        a_cluster    CE=10% at    CE=80% at
          100 nm      228 T/m      1088 T/m      <- unreachable on a bench
          250 nm       37 T/m       174 T/m
          500 nm        9 T/m        44 T/m      <- default
         1000 nm        2 T/m        11 T/m

    A first pass with grad_B = 2 and 40 T/m on a 250 nm aggregate gave CE = 0.1%
    in the low arm, requiring 33 MILLIGRAMS of injectate -- a slurry, not a
    suspension, with its own bulk rheology. Always check `m_inject_ug`; the
    protocol flags an arm above 1 mg as impractical.

    The retained mass at the endpoint is unchanged by any of this. That is the
    point of the experiment.
    """
    c = dict(PHANTOM, **(cfg or {}))
    R_t = ph.throat_radius(c["R_channel"], c["stenosis"])
    U_t = c["shear_target"] * R_t / 4.0                  # from gamma_dot = 4U/R
    U_ch = U_t * (1.0 - c["stenosis"])
    Q = np.pi * c["R_channel"] ** 2 * U_ch

    L_accum = float(ph.capture_zone_length(c["standoff"], c["magnet_footprint"]))
    dP = pressure_drop(Q, c["R_channel"], c["L_channel"], c["eta"])
    rise = P.MAX_RESISTANCE_RISE.value

    # THE PREDICTED NUMBER -- identical in both arms.
    m_ret = float(ds.max_delivered_iron_mass(R_t, L_accum=L_accum, R_p=c["R_p"]))

    arms = []
    for gB in (grad_B_low, grad_B_high):
        CE = float(ph.capture_efficiency(c["a_cluster"], R_t, U_t, gB,
                                         eta=c["eta"]))
        m_inj = m_ret / max(CE, 1e-12)
        arms.append(dict(grad_B=gB, CE=CE, m_inject_ug=m_inj,
                         practical=m_inj < 1000.0))

    out = dict(R_throat=R_t, U_throat=U_t, Q_uL_per_min=Q * 6e10,
               L_accum_mm=L_accum * 1e3, dP_Pa=dP,
               dP_endpoint_Pa=dP * rise, m_retained_ug=m_ret, arms=arms,
               lo_hi=[float(ds.max_delivered_iron_mass(
                   R_t, L_accum=float(b), R_p=c["R_p"]))
                   for b in ph.capture_zone_bounds(c["standoff"],
                                                   c["magnet_footprint"])])

    if verbose:
        print("\n" + "=" * 74)
        print("FALSIFIABLE PREDICTION -- microfluidic dose-ceiling test")
        print("=" * 74)
        print(f"""
  PHANTOM
    channel radius            {c['R_channel']*1e6:.0f} um, {c['stenosis']*100:.0f}% stenosis
    throat radius             {R_t*1e6:.1f} um
    flow rate                 {out['Q_uL_per_min']:.1f} uL/min  (throat shear {c['shear_target']:.0f}/s)
    baseline pressure drop    {dP:.0f} Pa over {c['L_channel']*1e3:.0f} mm
    magnet                    1/2" NdFeB cube at {c['standoff']*1e3:.0f} mm standoff
    aggregate size            {c['a_cluster']*1e9:.0f} nm  (sets the usable gradient window)
    capture zone              {out['L_accum_mm']:.1f} mm

  ENDPOINT -- no imaging or particle counting needed
    inject until the pressure drop rises by {rise*100:.0f}%,
    i.e. by {out['dP_endpoint_Pa']:.0f} Pa (baseline {dP:.0f} Pa).
    Standard differential sensors resolve ~1 Pa, so this is a {out['dP_endpoint_Pa']:.0f}:1 signal.

  TWO ARMS""")
        for a in arms:
            flag = "" if a["practical"] else "   <-- IMPRACTICAL (>1 mg: a slurry)"
            print(f"    grad_B = {a['grad_B']:>5.1f} T/m  ->  CE = {a['CE']*100:5.1f}%  "
                  f"->  inject {a['m_inject_ug']:8.1f} ug Fe-oxide{flag}")
        ratio = arms[0]["m_inject_ug"] / arms[1]["m_inject_ug"]
        print(f"""
    The two injected doses differ by {ratio:.1f}x.

  THE PREDICTION
    Retained iron at the endpoint is the SAME in both arms:

        m_retained = {m_ret:.1f} ug        (model range {out['lo_hi'][0]:.0f} - {out['lo_hi'][2]:.0f} ug)

    Assay by ICP-MS, or by VSM on the excised capture segment. Either resolves
    a microgram comfortably.

  FALSIFIED IF
    the two retained masses differ by more than assay error. A mass that is
    gradient-INdependent but far from {m_ret:.0f} ug refutes our capture-zone
    geometry rather than the invariance -- informative, not fatal.

  DOES NOT TEST
    the arteriolar claim. A rigid phantom with a Newtonian analogue has no red
    cells, no endothelium, no Fahraeus-Lindqvist. State that in the paper.
""")
        print("=" * 74 + "\n")
    return out
