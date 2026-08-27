"""
nanoswarm CLI.

    python -m nanoswarm verify          # analytic limits + grid convergence
    python -m nanoswarm validate        # trend comparison vs published experiments
    python -m nanoswarm headline        # every number destined for the abstract
    python -m nanoswarm systemic        # the systemic constraint that scopes the invariance
    python -m nanoswarm clinical        # is the ceiling a therapeutically meaningful dose?
    python -m nanoswarm table           # emit the cited parameter table
    python -m nanoswarm figures -j 62   # all figures
    python -m nanoswarm all -j 62       # everything, in order

On the 62-core server, `-j 62` is the only flag that matters. Nothing here needs
a GPU; GPU acceleration only becomes relevant for the Lagrangian ensemble runs
in Phase 2 of the project plan.
"""

import argparse
import os
import sys

from . import params, verify, plots


def main(argv=None):
    p = argparse.ArgumentParser(prog="nanoswarm",
                                description="Perfusion-limited dose-ceiling model for magnetic drug "
                                            "targeting in stenosed microvessels")
    p.add_argument("command",
                   choices=["verify", "validate", "headline", "table",
                            "figures", "all", "sensitivity", "dose",
                            "systemic", "clinical", "experiment"])
    p.add_argument("-j", "--jobs", type=int, default=None,
                   help="worker processes for parallel sweeps (use 62 on the server)")
    p.add_argument("-n", "--grid", type=int, default=120,
                   help="sweep resolution per axis (default 120; use 400 for production)")
    p.add_argument("-o", "--outdir", default=".", help="output directory")
    a = p.parse_args(argv)

    os.makedirs(a.outdir, exist_ok=True)
    os.chdir(a.outdir)

    if a.command in ("verify", "all"):
        verify.verify_analytic_limits()
        verify.verify_grid_convergence()
    if a.command in ("validate", "all"):
        verify.validate_capture_efficiency()
    if a.command in ("sensitivity", "all"):
        from . import sensitivity
        sensitivity.test_estimator()
        sensitivity.report()
    if a.command in ("dose", "headline", "all"):
        from . import dose as _dose
        _dose.headline()
    if a.command in ("systemic", "dose", "all"):
        from . import dose as _dose
        _dose.systemic_crossover()
    if a.command in ("clinical", "dose", "all"):
        from . import dose as _dose
        _dose.clinical_comparators()
    if a.command in ("experiment", "all"):
        from . import experiment as _exp
        _exp.protocol()
    if a.command == "table":
        print(params.provenance())
    if a.command in ("figures", "all"):
        paths = plots.make_all(processes=a.jobs)
        print("\nFigures written:")
        for path in paths:
            print(f"  {os.path.abspath(path)}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
