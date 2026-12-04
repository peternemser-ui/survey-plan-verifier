# Survey Plan Verifier

The constraint engine for a survey **designer**: given a polygon, an aircraft and the relief, generate
the cheapest flight plan that is **provably levelable** and **provably flyable**.

This repository holds the plan reader and the audit checks the designer is built on. The
identifiability engine is the work ahead.

MIT licensed. Pure numpy/pandas. Synthetic data only — no network, no aircraft, no ground station.

## Why this exists

A ground-station mission plan of mine contained a tie-line grid with the correct angle, the correct
spacing and the correct polygon — and **zero generated waypoints**. Editing a grid's parameters does
not regenerate its transects, and nothing in the interface shows that. The file is perfectly valid;
the defect is visible only in the structure:

```
93 KB of JSON, 4 mission items, 2 survey grids
  grid 1:  80 transect points  ->  120 generated waypoints   ok
  grid 2:   0 transect points  ->    0 generated waypoints   <- the tie grid
```

Nobody noticed. The survey flew, zero tie lines were acquired, levelling fell back to a statistical
method, and a 620 m feature appeared in the map whose azimuth sits within 3° of the flight-line
azimuth. It is still unresolved. The flight cost a day; the ambiguity is permanent, because the only
fix is to fly it again.

## The system

A verifier answers one question about one plan. A designer has to answer it thousands of times inside
a search — which forces the analysis to be fast, exact and **constructive**: it is not enough to say
*unlevelable*, it has to say what would fix it.

**1. The identifiability engine** — the core. Build the crossover graph from plan geometry. Analyse
rank, null space and conditioning of the implied levelling system. Name the defect in the operator's
language:

- *"sorties 3 and 4 share no crossover"*
- *"the tie grid generated no transects"*
- *"ties meet traverses at 8°, datum conditioned 400:1"*

Conditioning matters as much as rank. A system that is technically full-rank but badly conditioned
fails in practice, and that boundary region is where this is actually hard.

**2. The flight-feasibility model** — drape under climb rate, acceleration, turn radius and wind over
fractal relief; a battery model; sortie packing. A plan that is levelable but unflyable is not a plan.

**3. The two-sided oracle** — fly each candidate in simulation over synthetic relief and a synthetic
field, with planted datum offsets, drift and heading error of known size, then run a deliberately
plain reference estimator and check they are recovered. The estimator is a **judge, not a deliverable**
— kept dumb on purpose so it does not become the project.

**4. The designer** — search plan space under both constraints, minimising cost.

## The bar

Rank is binary and exact. Conditioning is a continuous *prediction*, and a prediction has to be
calibrated or "provably" is doing no work.

So the engine does not emit a bare condition number. For each datum parameter it predicts a **standard
error** — roughly `κ · σ_x / √N`, where κ is the conditioning of that direction, σ_x the crossover
discrepancy noise and N the number of crossovers constraining it. That converts a dimensionless number
into nanotesla, which is the only unit the decision can be made in.

> **A plan passes when every datum parameter's predicted standard error is under 1 nT** — an order of
> magnitude below the ~10 nT anomalies these surveys target, which is the margin where levelling can
> neither manufacture nor erase the feature. At a realistic crossover discrepancy of ~1.3 nT RMS that
> admits roughly κ ≤ 8 at 100 crossovers, or κ ≤ 15 at 400. The engine states the number *and* the
> count that justifies it.
>
> **Calibration is the real test.** Across thousands of synthetic plans, predicted error must track
> measured recovery error within a factor of two, with **no systematic optimism near the boundary** —
> because that is exactly where "provably levelable" would otherwise be false.
>
> **Zero disagreements** outside a stated margin band, in either direction: no plan passed that the
> oracle then fails, and none rejected that the oracle recovers cleanly.
>
> And a concrete target: the designer should reproduce the **7 tie lines, 3.85 km, 14.2 minutes — one
> battery** remediation that my software computed *after* the survey, as something it proposes
> *before* one.

## Planned work

1. Crossover graph, and the rank / null-space / conditioning analysis with defects named.
2. The two-sided oracle — simulated flight, synthetic field, reference estimator — over thousands of
   synthetic plans with planted failures.
3. Feasibility: drape, turns, wind, battery, sortie packing, checked against closed-form cases
   (constant-slope drape, circular turns at fixed bank).
4. The designer, searching plan space under both constraints.
5. The boundary region and the cost-versus-identifiability-margin trade-off.

First milestone is 1 and 2 together: the engine makes a claim, the oracle tests it. Either alone is
half a result.

## Data

**The corpus is entirely synthetic.** Polygons, line azimuths and spacings, tie grids, relief and
aircraft parameters are drawn from distributions, with failures planted by construction: empty grids,
disconnected tie networks, ties at too shallow an angle, drape beyond climb rate, endurance that does
not close.

Real plans contribute only realism parameters — typical line counts, spacing, turn radii, polygon
shapes. Never data, never coordinates, never property boundaries.

## What is here today

| Module | Lines | What it does |
|---|---|---|
| `src/planverify/planning.py` | 826 | Plan ingest and the audit checks as they stand, including the empty-grid case |
| `src/planverify/mission.py` | 321 | Mission geometry — line generation, spacing and coverage |
| `src/planverify/standards.py` | 257 | Grading against published UAV-magnetics guidelines, with verdicts that return NOT DEMONSTRATED rather than quietly passing |

46 tests pass:

```
pip install -e ".[test]"
pytest
```

The identifiability engine, the oracle, the feasibility model and the designer are all ahead.

## A related project, kept separate

I have a separate project on solving levelling properly — a joint solver that works **from data, after
the flight**, and reports which parameters the crossovers can separate.

This one works **from the plan, before the flight**, and predicts that answer from geometry alone. The
estimator here is instrumentation for checking the prediction, not the deliverable. The interesting
question is whether you can know from a drawing what you would otherwise discover from a day of
flying.

## Licence

MIT, see `LICENSE`. `magsurvey`, the pipeline these modules came from, remains private.
