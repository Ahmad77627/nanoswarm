"""
nanoswarm
=========

Perfusion-limited dose-ceiling model for magnetic drug targeting in stenosed
microvessels.

Thesis
------
Magnetic drug targeting is bounded on two sides simultaneously. Capture requires
clusters above a critical radius (magnetophoretic force scales as a^3, drag as a).
Safety forbids clusters and doses that occlude an already-compromised lumen. The
literature optimises the first bound and largely ignores the second. This model
maps the feasible window between them, and shows that dissolution kinetics bound
the residence time of any transient occlusion -- tissue-dependently.

Modules
-------
params    The parameter table. Every constant, with citation. Single source of truth.
physics   Constitutive relations and force balances. Pure functions.
verify    Audit of the original manuscript, code verification, literature validation.
plots     Figures.
run       CLI.

Quick start
-----------
    python -m nanoswarm verify       # analytic limits + grid convergence
    python -m nanoswarm headline     # every number destined for the abstract
    python -m nanoswarm all -j 62
"""

__version__ = "3.0.0"

from . import params, physics, verify, sensitivity, dose, experiment  # noqa: F401
