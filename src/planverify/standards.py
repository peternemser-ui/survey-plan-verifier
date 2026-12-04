"""Compliance audit against the published UAV magnetics guidelines.

Reference: Near-Surface Geophysics Inter-Society Committee on UAV Geophysics,
"UAV Total and Vector Field Magnetics Surveying Guidelines", Version 1,
13 November 2022 (guidelinesfordronegeophysics.com). Section 9.3 sets numeric
tolerances for tendering and QA/QC; Section 11 covers processing.

Why this module exists: a survey report that says "the data are good" is an
opinion. A survey report that says "line deviation p95 is 1.4 m against a 2 m
tolerance" is a measurement anyone can re-check. Every tolerance below is quoted
from the guidelines rather than invented here, and each check reports the measured
value whether it passes or not.

Checks that cannot be evaluated from the delivered data - most importantly the
repeatability test, which requires a line flown a dozen times - are reported as
NOT DEMONSTRATED rather than silently omitted or assumed to pass.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

REFERENCE = ("Near-Surface Geophysics Inter-Society Committee on UAV Geophysics, "
             "UAV Total and Vector Field Magnetics Surveying Guidelines v1 (2022)")

PASS, WARN, FAIL, NA = "pass", "marginal", "fail", "not demonstrated"


def _row(check, requirement, measured, status, note="", section=""):
    return {"check": check, "requirement": requirement, "measured": measured,
            "status": status, "note": note, "guideline_section": section}


# --------------------------------------------------------------------------
# individual measurements
# --------------------------------------------------------------------------
def line_deviation(g: pd.DataFrame, by: str = "line") -> dict:
    """Perpendicular distance of each sample from its own line's best-fit straight line."""
    dev = []
    for _, sub in g.groupby(by):
        if len(sub) < 4:
            continue
        p = np.column_stack([sub.e.values, sub.n.values]).astype(float)
        c = p - p.mean(0)
        _, vec = np.linalg.eigh(np.cov(c.T))
        minor = vec[:, 0]                      # smallest-variance direction
        dev.append(np.abs(c @ minor))
    if not dev:
        return {}
    d = np.concatenate(dev)
    return {"p95_m": float(np.percentile(d, 95)), "max_m": float(d.max()),
            "rms_m": float(np.sqrt(np.mean(d ** 2))), "n": int(d.size)}


def line_gaps(g: pd.DataFrame, by: str = "line") -> dict:
    """Along-line sample gaps - the guideline calls for reflys beyond 20 m."""
    gaps = []
    for _, sub in g.groupby(by):
        if len(sub) < 3:
            continue
        sub = sub.sort_values("t") if "t" in sub.columns else sub
        gaps.append(np.hypot(np.diff(sub.e.values), np.diff(sub.n.values)))
    if not gaps:
        return {}
    d = np.concatenate(gaps)
    return {"max_m": float(d.max()), "p99_m": float(np.percentile(d, 99)),
            "n_over_20m": int((d > 20.0).sum())}


def spacing_regularity(g: pd.DataFrame, nominal: float, by: str = "line",
                       min_samples: int = 30) -> dict:
    """Traverse spacing must be equidistant; ties may vary.

    Line fragments - a few samples left over from a turn or a break - have
    centroids that sit anywhere and would dominate the statistic without being
    traverses at all. They are excluded and counted separately rather than
    quietly folded in.
    """
    n = g.groupby(by).size()
    full = n[n >= min_samples].index
    sub = g[g[by].isin(full)]
    cen = sub.groupby(by)[["e", "n"]].mean()
    if len(cen) < 3:
        return {}

    # Across-track is perpendicular to the FLIGHT direction, which must be measured
    # from the samples within each line. Taking an eigenvector of the centroid cloud
    # instead measures how the centroids scatter along-track and reports a perfectly
    # regular grid as irregular.
    dirs, names = [], []
    for name, ln in sub.groupby(by):
        p = np.column_stack([ln.e.values, ln.n.values]).astype(float)
        c = p - p.mean(0)
        _, vec = np.linalg.eigh(np.cov(c.T))
        d = vec[:, 1]
        dirs.append(-d if d[1] < 0 else d)          # resolve the 180 deg ambiguity
        names.append(name)
    dirs = np.asarray(dirs)
    # dominant direction from the doubled-angle circular mean, then keep only the
    # lines within 25 deg of it: ties, transits and turn fragments are not traverses
    ang = np.arctan2(dirs[:, 0], dirs[:, 1])
    dom = np.angle(np.exp(2j * ang).mean()) / 2
    off = np.abs((ang - dom + np.pi / 2) % np.pi - np.pi / 2)
    keep = off < np.radians(25.0)
    if keep.sum() >= 3:
        cen = cen.loc[[nm for nm, k in zip(names, keep) if k]]
        dirs = dirs[keep]
    u = np.mean(dirs, axis=0)
    u = u / max(np.hypot(*u), 1e-12)
    perp = np.array([u[1], -u[0]])

    across = np.sort((cen.values - cen.values.mean(0)) @ perp)
    step = np.diff(across)
    step = step[step > nominal * 0.3]
    if not step.size:
        return {}
    return {"mean_m": float(step.mean()), "std_m": float(step.std()),
            "median_m": float(np.median(step)),
            "cv_pct": float(100 * step.std() / max(step.mean(), 1e-9)),
            "n_traverses": int(len(cen)), "n_fragments": int((n < min_samples).sum())}


# --------------------------------------------------------------------------
# the audit
# --------------------------------------------------------------------------
def audit(g: pd.DataFrame, qc: dict, spacing: float,
          n_tie_lines: int | None = None) -> dict:
    """Every guideline tolerance that the delivered data can actually test."""
    rows = []
    # the levelling stage already classified the lines; trust that over a caller
    # who has to remember to pass a count
    if n_tie_lines is None:
        n_tie_lines = int((qc.get("tie_lines") or {}).get("n_ties", 0))

    # ---- 9.3 sensor deviation off line: 2 m or 20% of line spacing, whichever smaller
    tol = min(2.0, 0.20 * spacing)
    dev = line_deviation(g)
    if dev:
        v = dev["p95_m"]
        rows.append(_row(
            "Sensor deviation off line", f"≤ {tol:.1f} m (2 m or 20% of line spacing)",
            f"{v:.2f} m at p95, {dev['max_m']:.2f} m max",
            PASS if v <= tol else (WARN if v <= 1.5 * tol else FAIL),
            "perpendicular distance from each sample to its line's best fit", "9.3"))

    # ---- 9.3 drape variation: 5-10% of survey height, no obstacle avoidance
    #
    # Measured clearance wins where it exists. A DEM-derived series carries the
    # DEM's own noise, and grading the drape on that measures the elevation model
    # rather than the pilot - which on this survey turned a tight drape into a
    # spurious failure.
    t = qc.get("terrain") or {}
    src = t.get("flight_log") if (t.get("flight_log") or {}).get("available") else t
    agl = src.get("agl_p5_50_95")
    if agl and src.get("agl_std_m"):
        h, sd = agl[1], src["agl_std_m"]
        pct = 100 * sd / max(h, 1e-9)
        measured = src is not t
        note = ("from the aircraft rangefinder over "
                f"{src.get('coverage_pct', 0):.0f}% of observations"
                if measured else
                "derived from a public DEM; carries the elevation model's own error")
        rows.append(_row(
            "Drape variation", "≤ 5–10% of survey height",
            f"{pct:.1f}% (σ {sd:.2f} m on {h:.1f} m clearance)",
            PASS if pct <= 5 else (WARN if pct <= 10 else FAIL),
            note, "9.3"))

    # ---- 9.3 noise envelope: <0.5 nT at 3SD, from a repeatability test
    st = qc.get("stacking") or {}
    if st.get("stacked_noise_nT"):
        three_sd = 3 * st["stacked_noise_nT"]
        rows.append(_row(
            "Noise envelope", "< 0.5 nT at 3SD (99.5%), geological surveys",
            f"{three_sd:.2f} nT (3× stacked sensor noise, proxy)",
            NA,
            "the guideline value comes from a repeat line flown ~12 times; no "
            "repeatability test was flown, so this is the best available proxy and "
            "is not a substitute", "9.1, 9.3"))

    # ---- 10.1 compensation / manoeuvre noise < 10 nT
    tl = qc.get("tolles_lawson") or {}
    if tl.get("noise_after_nT") is not None:
        v = tl["noise_after_nT"]
        rows.append(_row(
            "Compensation / manoeuvre noise", "< 10 nT after compensation",
            f"{v:.2f} nT ({tl.get('improvement_ratio', 0):.1f}× improvement)",
            PASS if v < 10 else FAIL,
            ("16-term Tolles-Lawson fitted in-flight on the band-passed survey lines; "
             "the pre-flight manoeuvre gave only "
             f"{(tl.get('manoeuvre_fit') or {}).get('improvement_ratio', float('nan')):.1f}x"
             if tl.get("fit_source") == "survey"
             else "16-term Tolles-Lawson fitted on the pre-flight manoeuvre"), "10.1"))

    # ---- 11.4 heading correction < 10 nT
    he = qc.get("heading_error") or {}
    if he.get("delta_nT") is not None:
        v = abs(he["delta_nT"])
        rows.append(_row(
            "Heading correction", "< 10 nT",
            f"{v:.2f} nT forward vs reverse",
            PASS if v < 10 else FAIL, "corrected in levelling", "11.4"))

    # ---- 11.2 diurnal magnitude: tens of nT expected, >100 nT indicates disturbance
    bs = qc.get("base_station") or {}
    if bs.get("total_range_nT") is not None:
        v = bs["total_range_nT"]
        rows.append(_row(
            "Diurnal range", "tens of nT; > 100 nT indicates a disturbed day",
            f"{v:.1f} nT over the campaign",
            PASS if v <= 100 else WARN,
            f"observatory {bs.get('observatory')} at "
            f"{bs.get('distance_km', float('nan')):.0f} km, "
            f"{bs.get('coverage_pct', 0):.0f}% coverage", "11.2"))

    # ---- 7 tie lines: 1:5 to 1:10 tie-to-traverse, and one at each boundary
    tq = qc.get("tie_lines") or {}
    n_traverse = int(tq.get("n_traverses") or (qc.get("geometry") or {}).get("n_lines", 0))
    need = int(np.ceil(n_traverse / 10)) if n_traverse else 0
    rows.append(_row(
        "Tie lines", "1 tie per 5–10 traverses, plus one at each boundary",
        f"{n_tie_lines} flown, {need}–{int(np.ceil(n_traverse / 5))} indicated "
        f"for {n_traverse} traverses",
        PASS if n_tie_lines >= need and need > 0 else FAIL,
        "without ties, line levelling is referenced to neighbouring lines rather "
        "than to independent crossings", "7, 11.4"))

    # ---- 7 traverse spacing must be equidistant
    reg = spacing_regularity(g, spacing)
    if reg:
        rows.append(_row(
            "Traverse spacing regularity", "traverse spacing to be equidistant",
            f"{reg['median_m']:.1f} m median, CV {reg['cv_pct']:.0f}% "
            f"over {reg['n_traverses']} full traverses",
            PASS if reg["cv_pct"] <= 15 else (WARN if reg["cv_pct"] <= 30 else FAIL),
            f"{reg['n_fragments']} short line fragments excluded from this statistic",
            "7"))

    # ---- 9.3 line breaks / GPS dropouts: reflys beyond 20 m
    gp = line_gaps(g)
    if gp:
        rows.append(_row(
            "Line breaks and GPS dropouts", "≤ 20 m gap, else refly",
            f"{gp['max_m']:.1f} m max, {gp['n_over_20m']} gaps over 20 m",
            PASS if gp["n_over_20m"] == 0 else WARN, "", "9.3"))

    counts = {k: sum(1 for r in rows if r["status"] == k)
              for k in (PASS, WARN, FAIL, NA)}
    return {"reference": REFERENCE, "checks": rows, "counts": counts,
            "n_checks": len(rows),
            "overall": (FAIL if counts[FAIL] else WARN if counts[WARN] else PASS)}


def summary_line(a: dict) -> str:
    c = a.get("counts", {})
    return (f"guideline audit: {c.get(PASS,0)} pass, {c.get(WARN,0)} marginal, "
            f"{c.get(FAIL,0)} fail, {c.get(NA,0)} not demonstrated "
            f"({a.get('n_checks',0)} checks)")
