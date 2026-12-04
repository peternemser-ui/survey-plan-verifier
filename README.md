# Survey Plan Verifier

Static verification of an aerial survey mission plan **before anyone flies it** — proving the plan will
produce data the processing chain can actually use.

MIT licensed. Pure numpy/pandas. No network, no aircraft, no ground station.

## Why this exists

A ground-station mission plan contained a tie-line grid with the correct angle, the correct spacing,
the correct polygon — and **zero generated waypoints**. Editing a grid's parameters does not regenerate
its transects, and nothing in the interface draws that distinction. The plan looked right in every
view.

Nobody noticed. The survey flew. Zero tie lines were acquired, so the levelling fell back to a
statistical method, and a 620 m feature appeared in the final map whose azimuth sits within 3° of the
flight-line azimuth. Two years later that anomaly is still unresolved, and the honest answer to "is it
geology or is it levelling?" is *nobody knows*.

The flight cost a day. The ambiguity is permanent — the only fix is to fly it again.

## The hard core

The easy version of this is a schema check: does the file parse, are the fields present. That catches
nothing, because the file was perfectly well-formed.

The real question is **whether the plan, as written, can produce data that the downstream estimator can
invert.** That is a property of the plan's geometry considered against the processing it feeds:

- **Transect realisation** — a grid object that declares a spacing and generates no waypoints is
  internally consistent and useless. The declared geometry and the realised waypoint set have to be
  compared, not assumed equal.
- **Levelling identifiability** — tie lines exist so that per-line datums can be separated. Too few
  ties, or ties that form a disconnected network, make the datums unidentifiable no matter how the
  data is processed afterwards. That is checkable from the plan alone, before the battery is charged,
  and it is the check that would have caught this.
- **Coverage against the polygon** — planned lines against the area actually claimed, including the
  fraction of planned samples that land outside it. On the flight in question only ~54% of processed
  points fell inside the lease boundary.
- **Drape feasibility** — terrain-following altitude against the aircraft's climb rate and the
  underlying relief. A drape that demands more climb rate than the aircraft has is a plan that will
  silently fly something else.
- **Endurance** — line-km, turn overhead and transit against battery capacity, so a plan that cannot
  be flown in the sorties allowed is rejected rather than discovered at the field.

## The bar

> On a corpus of real mission plans with known outcomes, the verifier reproduces every verdict: it
> **rejects the plan that shipped with zero tie waypoints**, naming the empty grid and the resulting
> unidentifiable datums, and **accepts the plans that flew successfully** — no false rejection of a
> plan that produced usable data.

Both error directions are measured. A verifier that rejects everything is worthless in a way that is
easy to miss, because its failures look like caution.

## What is here today

Extracted from `magsurvey`, a drone-magnetometer processing pipeline, where these modules grew in
response to the failure above.

| Module | Lines | What it does |
|---|---|---|
| `src/planverify/planning.py` | 826 | Plan ingest and the audit checks as they stand, including the empty-grid case |
| `src/planverify/mission.py` | 321 | Mission geometry — line generation, spacing and coverage |
| `src/planverify/standards.py` | 257 | Grading against published UAV-magnetics survey guidelines, with verdicts that can return NOT DEMONSTRATED rather than quietly passing |

46 tests pass:

```
pip install -e ".[test]"
pytest
```

**What is not here, and is the work:** the identifiability analysis proper — deciding from plan
geometry alone whether the levelling system the plan implies is solvable — plus the corpus of real
plans with recorded outcomes, drape feasibility against measured relief, and endurance modelling.

## Data

Plans in the corpus are de-identified: real coordinates, property boundaries and registration
identifiers are replaced. The geometry that matters to the verifier — relative spacing, azimuth,
counts, connectivity — is preserved exactly.

## Licence

MIT, see `LICENSE`. `magsurvey` itself remains private; this subsystem is published on its own.
