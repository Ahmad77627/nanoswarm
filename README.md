# nanoswarm

Reproducible model for the **perfusion-limited dose ceiling** in magnetic drug
targeting, and the code behind every number in the accompanying paper.

> **A. Alhwarat, L. A. Alhasanat, A. Hassanat**, *A perfusion-limited dose
> ceiling for magnetic drug targeting in stenosed microvessels: the deliverable
> payload is independent of capture efficiency.*

## The question

Magnetic drug targeting concentrates carriers at one site on purpose. Many
candidate patients also have atherosclerotic disease, so the vessel being
targeted may already be narrowed. How much can be injected before the delivered
payload itself obstructs the vessel it was delivered to?

## The result

Requiring the accumulated volume fraction to stay below a stated
hydraulic-resistance criterion bounds the injected dose:

```
N_inj,max = phi_safe * pi R_throat^2 L_accum / (CE * V_particle)
```

which *falls* as capture efficiency rises. But the delivered payload is

```
N_del,max = N_inj,max * CE = phi_safe * pi R_throat^2 L_accum / V_particle
```

and capture efficiency has cancelled identically.

**The local ceiling is independent of capture efficiency**, and therefore of
field gradient, flux density, magnetisation, carrier size, flow speed and
viscosity. It is *not* independent of the magnet's placement: standoff and
footprint enter through `L_accum` and carry a combined Sobol index of 0.056.
Capture efficiency also governs the *systemic* burden of reaching the ceiling,
which scales as 1/CE. Three channels, one cancellation — see the paper's Table I.

## Install and run

```bash
pip install -r requirements.txt
python -m nanoswarm all            # everything, in order
```

`all` runs the verification suite, the validation against published results, the
Sobol analysis, every headline number, and writes the five figures.

| command | what it does |
|---|---|
| `verify` | analytic limits, closed-form checks, convergence |
| `validate` | comparison against Furlani (2007) and Lunnoo (2015) |
| `sensitivity` | Sobol indices, with the Ishigami estimator check |
| `dose` | the ceiling, the systemic crossover, the clinical comparators |
| `systemic` | the capture-efficiency floor set by systemic tolerance |
| `clinical` | is the ceiling a therapeutically meaningful quantity? |
| `experiment` | the falsifiable benchtop protocol |
| `table` | the parameter table, with every citation |
| `figures` | the five figures as 300 dpi vector PDF |

`-j N` sets worker processes; `-n N` sets sweep resolution; `-o DIR` sets the
output directory.

## The rule this package exists to enforce

> No number enters a figure, an equation, or the manuscript unless it is either
> defined in `params.py` with a citation, or computed by code here from things
> that are.

`params.py` is the single source of truth: every constant carries a value,
units, a literature source and an uncertainty range. `python -m nanoswarm table`
prints it in manuscript form.

## Module map

| file | contents |
|---|---|
| `params.py` | the parameter table — every constant, cited |
| `physics.py` | constitutive relations: magnetophoresis, rheology, capture, dissolution |
| `dose.py` | the ceiling, the invariance, the systemic constraint, clinical comparators |
| `sensitivity.py` | Saltelli sampling with Jansen estimators, validated on Ishigami |
| `verify.py` | verification and validation, 67 checks |
| `experiment.py` | the falsifiable microfluidic protocol |
| `plots.py` | the five figures |
| `envelope.py` | parallel sweeps used by figures 2 and 3 |

## Verification

`python -m nanoswarm verify` runs 67 checks. Among them:

- **The invariance, the long way.** The Sobol study evaluates
  `N_inj,max(CE) x CE` numerically and never applies the cancellation. Running
  the same study on the closed form returns magnetic indices of *exactly* zero;
  the numerical product leaves a residue of order `eps^2`. That nonzero residue
  is the evidence the long path was taken.
- **Magnet placement must not cancel.** Guarded from both sides, so neither half
  of the claim can drift.
- **The phantom capture zone is 14.8 mm, not 78.5 mm.** The bench protocol uses a
  single half-inch cube at 5 mm standoff, not the clinical array. Confusing them
  changes the predicted retained mass by 5.3x.
- **The suspension picture must stay stricter than the wall-deposit picture.**
- **The phantom fluid is a blood analogue, not plasma**, and the channel is
  50 mm. An earlier derivation used plasma viscosity and compensated with a
  147 mm channel; the two errors cancelled to within 1%.

## Reproducibility

The quasi-Monte-Carlo sequences are seeded, so sampling is deterministic. The
one quantity that is *not* bit-reproducible across machines is the sum of
total-order indices over the magnetic block: it is a round-off residual of an
identically zero quantity, and agrees only in order of magnitude. Everything
else reproduces to every quoted digit.

## Licence

MIT. See `LICENSE`.
