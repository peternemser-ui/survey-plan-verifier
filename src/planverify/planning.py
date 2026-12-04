"""Pre-flight audit of a QGroundControl mission plan.

`standards.py` grades a survey after it is flown. By then a bad plan has already
cost a mobilisation: the Example block passed compensation, heading and diurnal
and still failed its guideline audit outright, because a tie grid sat in the plan
with an empty transect list and nobody looked. Zero ties flown, levelling fell
back to statistical, 12.8 nT crossover residual. Everything needed to catch that
was in the `.plan` file the night before.

So this module asks the same questions of the plan that `standards.py` asks of
the data, and reports them the same way - measured value against a quoted
tolerance, pass or fail, with the checks that a plan simply cannot answer marked
NOT DEMONSTRATED rather than assumed good.

Reference is the same: Near-Surface Geophysics Inter-Society Committee on UAV
Geophysics, "UAV Total and Vector Field Magnetics Surveying Guidelines", Version
1, 13 November 2022. Section 7 covers line geometry and tie networks, 9.1 and 9.3
acquisition and QA/QC tolerances, 10.1 compensation.

Geometry is done on a local tangent plane about the plan centroid. At survey
scale - a few kilometres - that is sub-metre, and it avoids having to guess a UTM
zone before the plan has told us where it is.
"""
from __future__ import annotations
from pathlib import Path
import json
import re
import zipfile
import numpy as np

from .standards import PASS, WARN, FAIL, NA, _row

REFERENCE = ("Near-Surface Geophysics Inter-Society Committee on UAV Geophysics, "
             "UAV Total and Vector Field Magnetics Surveying Guidelines v1 (2022)")

# MAVLink, so the parsing below reads without a lookup table
MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_NAV_LAND = 21
MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_NAV_LOITER_TIME = 19
MAV_CMD_NAV_LOITER_TURNS = 18
MAV_CMD_DO_SET_CAM_TRIGG_DIST = 206
MAV_FRAME_GLOBAL_TERRAIN_ALT = 10
MAV_FRAME_GLOBAL_TERRAIN_ALT_INT = 11
TERRAIN_FRAMES = (MAV_FRAME_GLOBAL_TERRAIN_ALT, MAV_FRAME_GLOBAL_TERRAIN_ALT_INT)

# QGroundControl's AltitudeMode enum, as written into CameraCalc.DistanceMode
ALT_MODE = {0: "none", 1: "relative to home", 2: "AMSL",
            3: "calculated above terrain", 4: "terrain frame", 5: "mixed"}
ALT_MODE_DRAPED = (3, 4)

EARTH_M_PER_DEG = 111320.0


# --------------------------------------------------------------------------
# local frame
# --------------------------------------------------------------------------
def _frame(lat0: float, lon0: float):
    """Equirectangular projection about a point: metres east, metres north."""
    mlon = EARTH_M_PER_DEG * np.cos(np.radians(lat0))

    def fwd(pts):
        a = np.asarray(pts, float).reshape(-1, 2)
        return np.column_stack([(a[:, 1] - lon0) * mlon,
                                (a[:, 0] - lat0) * EARTH_M_PER_DEG])
    return fwd


def _ring_area(P: np.ndarray) -> float:
    """Shoelace area of a projected ring, in square metres."""
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _contains(ring: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon. Local, so the module carries no plotting import."""
    pts = np.atleast_2d(pts)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        straddles = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xcross = x0 + (y - y0) * (x1 - x0) / np.where(y1 == y0, np.nan, y1 - y0)
        inside ^= straddles & (x < xcross)
    return inside


def _azimuth(v: np.ndarray) -> np.ndarray:
    """Bearing of a vector in the local frame, degrees clockwise from north."""
    return np.degrees(np.arctan2(v[..., 0], v[..., 1])) % 360.0


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def read_boundary(path) -> list:
    """Rings of (lat, lon) from KML, KMZ or GeoJSON.

    The boundary is what the client is paying to have covered - a lease, a claim
    block, a permit area. It is the one thing the plan cannot be checked against
    from inside itself.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".kmz":
        with zipfile.ZipFile(path) as z:
            name = next((n for n in z.namelist() if n.lower().endswith(".kml")), None)
            if name is None:
                raise ValueError(f"{path.name} contains no KML")
            text = z.read(name).decode("utf-8", "replace")
        return _rings_from_kml(text)
    if suffix in (".kml", ".xml"):
        return _rings_from_kml(path.read_text(encoding="utf-8", errors="replace"))
    if suffix in (".geojson", ".json"):
        return _rings_from_geojson(json.loads(path.read_text(encoding="utf-8")))
    raise ValueError(f"unsupported boundary format: {path.suffix} "
                     "(expected .kml, .kmz or .geojson)")


def _rings_from_kml(text: str) -> list:
    rings = []
    for block in re.findall(r"<coordinates>(.*?)</coordinates>", text, re.S):
        pts = []
        for tok in block.split():
            parts = tok.split(",")
            if len(parts) >= 2:
                pts.append((float(parts[1]), float(parts[0])))
        if len(pts) >= 4:                       # a closed ring, not a path or pin
            if pts[0] == pts[-1]:
                pts = pts[:-1]
            rings.append(np.array(pts, float))
    if not rings:
        raise ValueError("no polygon found in the KML")
    return rings


def _rings_from_geojson(obj: dict) -> list:
    rings = []

    def walk(g):
        if not isinstance(g, dict):
            return
        t = g.get("type")
        if t == "FeatureCollection":
            for f in g.get("features", []):
                walk(f)
        elif t == "Feature":
            walk(g.get("geometry"))
        elif t == "Polygon":
            rings.append(np.array([(c[1], c[0]) for c in g["coordinates"][0]], float))
        elif t == "MultiPolygon":
            for poly in g["coordinates"]:
                rings.append(np.array([(c[1], c[0]) for c in poly[0]], float))
    walk(obj)
    if not rings:
        raise ValueError("no polygon found in the GeoJSON")
    return [r[:-1] if np.allclose(r[0], r[-1]) else r for r in rings]


def read_plan(path) -> dict:
    """Parse a QGroundControl `.plan` into the pieces an audit needs.

    Transects are recovered from the *generated* waypoints rather than from the
    grid's stated angle and spacing, because those two can disagree - a grid can
    carry a perfectly sensible spacing and an empty transect list, which is
    exactly the failure this module exists to catch.
    """
    path = Path(path)
    return read_plan_dict(json.loads(path.read_text(encoding="utf-8")),
                          name=path.stem, source=str(path))


def read_plan_dict(doc: dict, name: str = "plan", source: str = "") -> dict:
    """The parsing half of `read_plan`, for a plan already in memory."""
    if doc.get("fileType") != "Plan":
        raise ValueError(f"{name} is not a QGroundControl plan")

    m = doc.get("mission", {})
    items = m.get("items", [])
    grids, simple = [], []
    for it in items:
        if it.get("type") == "ComplexItem" and it.get("complexItemType") == "survey":
            grids.append(_read_grid(it))
        elif it.get("type") == "SimpleItem":
            simple.append(it)

    fence = doc.get("geoFence", {}) or {}
    return {"path": source, "name": name,
            "home": m.get("plannedHomePosition"),
            "vehicle_type": m.get("vehicleType"),
            "cruise_speed_ms": m.get("cruiseSpeed"),
            "hover_speed_ms": m.get("hoverSpeed"),
            "global_alt_mode": m.get("globalPlanAltitudeMode"),
            "grids": grids, "simple_items": simple,
            "fence_circles": [c["circle"] for c in fence.get("circles", [])
                              if c.get("inclusion", True)],
            "fence_polygons": [p for p in fence.get("polygons", [])
                               if p.get("inclusion", True)],
            "rally_points": (doc.get("rallyPoints") or {}).get("points", [])}


def _read_grid(it: dict) -> dict:
    tsci = it.get("TransectStyleComplexItem", {}) or {}
    cam = tsci.get("CameraCalc", {}) or {}
    pts = [(w["params"][4], w["params"][5])
           for w in tsci.get("Items", [])
           if w.get("command") == MAV_CMD_NAV_WAYPOINT
           and w.get("params") and w["params"][4] is not None]
    frames = {w.get("frame") for w in tsci.get("Items", [])
              if w.get("command") == MAV_CMD_NAV_WAYPOINT}
    alts = [w["params"][6] for w in tsci.get("Items", [])
            if w.get("command") == MAV_CMD_NAV_WAYPOINT and w.get("params")]
    return {"angle": it.get("angle"),
            "items": tsci.get("Items", []),
            "polygon": np.array(it.get("polygon") or [], float),
            "spacing_m": cam.get("AdjustedFootprintSide"),
            "height_m": cam.get("DistanceToSurface"),
            "distance_mode": cam.get("DistanceMode"),
            "turnaround_m": tsci.get("TurnAroundDistance"),
            "refly_90": tsci.get("Refly90Degrees"),
            "alternate": it.get("flyAlternateTransects"),
            "waypoints": np.array(pts, float) if pts else np.empty((0, 2)),
            "frames": frames,
            "altitudes": alts,
            "n_trigger_cmds": sum(1 for w in tsci.get("Items", [])
                                  if w.get("command") == MAV_CMD_DO_SET_CAM_TRIGG_DIST)}


# --------------------------------------------------------------------------
# transect recovery
# --------------------------------------------------------------------------
def _trigger_runs(items: list) -> list:
    """Waypoint runs bracketed by the camera-trigger on/off pair.

    A survey grid's waypoint list interleaves the lines themselves with the
    turnaround legs leading into and out of them. Both are waypoints; only one is
    data. QGroundControl already marks the difference - it switches the trigger
    on at the start of each line and off at the end - so read that rather than
    infer it. It matters at the corners, where a sliver line can be shorter than
    the turnaround leg and no amount of geometry will separate the two.
    """
    runs, cur, prev, on = [], [], None, False
    for it in items:
        cmd = it.get("command")
        if cmd == MAV_CMD_DO_SET_CAM_TRIGG_DIST:
            now = bool((it.get("params") or [0])[0])
            if now and not on:
                # the trigger fires once the aircraft is already at the line's
                # first waypoint, so that waypoint precedes the command
                cur = [prev] if prev is not None else []
            elif on and not now:
                if len(cur) >= 2:
                    runs.append(cur)
                cur = []
            on = now
        elif cmd == MAV_CMD_NAV_WAYPOINT:
            p = it.get("params") or []
            if len(p) >= 6 and p[4] is not None:
                prev = (p[4], p[5])
                if on:
                    cur.append(prev)
    if len(cur) >= 2:
        runs.append(cur)
    return runs


def transects(grid: dict, fwd) -> list:
    """On-line segments of a grid, in the local frame.

    Trigger brackets first; where a plan carries none, the lines are recovered
    geometrically - an on-line segment runs along the grid's own azimuth and is
    longer than the turnaround leg.
    """
    runs = _trigger_runs(grid.get("items") or [])
    if runs:
        out = []
        for r in runs:
            E = fwd(r)
            out.append({"start": E[0], "end": E[-1],
                        "length_m": float(np.hypot(*(E[-1] - E[0])))})
        return out

    P = grid["waypoints"]
    if len(P) < 2:
        return []
    E = fwd(P)
    seg = np.stack([E[:-1], E[1:]], axis=1)
    v = seg[:, 1] - seg[:, 0]
    length = np.hypot(v[:, 0], v[:, 1])
    az = _azimuth(v) % 180.0

    ref = float(grid["angle"] % 180.0) if grid.get("angle") is not None else None
    if ref is None:
        ref = float(np.median(az[length > np.median(length)])) if len(az) else 0.0
    off = np.abs((az - ref + 90.0) % 180.0 - 90.0)

    turn = float(grid.get("turnaround_m") or 0.0)
    keep = (off <= 5.0) & (length > max(turn * 1.5, 1.0))
    return [{"start": seg[i, 0], "end": seg[i, 1], "length_m": float(length[i])}
            for i in np.flatnonzero(keep)]


def grid_geometry(grid: dict, fwd) -> dict:
    """Measured line count, spacing, azimuth and line-km for one grid."""
    lines = transects(grid, fwd)
    if not lines:
        return {"n_lines": 0, "line_km": 0.0, "spacing_m": None,
                "azimuth": grid.get("angle"), "across_width_m": 0.0,
                "short_lines": 0}
    L = np.array([l["length_m"] for l in lines])
    mid = np.array([(l["start"] + l["end"]) / 2 for l in lines])
    v = np.array([l["end"] - l["start"] for l in lines])
    az = float(np.median(_azimuth(v) % 180.0))
    u = np.array([np.sin(np.radians(az)), np.cos(np.radians(az))])
    perp = np.array([u[1], -u[0]])
    off = np.sort(mid @ perp)
    step = np.diff(off)
    step = step[step > 1e-6]
    nominal = float(grid.get("spacing_m") or (np.median(step) if step.size else 0.0))
    return {"n_lines": len(lines), "line_km": float(L.sum() / 1000),
            "spacing_m": float(np.median(step)) if step.size else None,
            "spacing_cv_pct": float(100 * step.std() / max(step.mean(), 1e-9))
            if step.size else None,
            "azimuth": az, "across_width_m": float(np.ptp(off)),
            "median_line_m": float(np.median(L)),
            "short_lines": int((L < max(3 * nominal, 20.0)).sum()),
            "lines": lines}


def classify_grids(plan: dict, fwd) -> dict:
    """Split the grids into traverses and ties.

    The traverse grid is the one carrying the most line-km; anything roughly
    perpendicular to it is a tie grid. A plan with a single grid has no ties,
    which is itself the finding.
    """
    geoms = [grid_geometry(g, fwd) for g in plan["grids"]]
    if not geoms:
        return {"traverse": None, "ties": [], "geoms": []}
    # the grid a plan means as its survey is the one with the most line-km; when
    # the tie grid failed to generate it has zero, so fall back to stated spacing
    key = [(g["line_km"], -(plan["grids"][i].get("spacing_m") or 1e9))
           for i, g in enumerate(geoms)]
    ti = int(np.argmax([k[0] for k in key])) if any(k[0] for k in key) else \
        int(np.argmin([plan["grids"][i].get("spacing_m") or 1e9
                       for i in range(len(geoms))]))
    trav = geoms[ti]
    ties = []
    for i, g in enumerate(geoms):
        if i == ti:
            continue
        a = plan["grids"][i].get("angle")
        ta = plan["grids"][ti].get("angle")
        sep = None
        if a is not None and ta is not None:
            sep = abs((float(a) - float(ta) + 90.0) % 180.0 - 90.0)
        ties.append({**g, "index": i, "separation_deg": sep,
                     "stated_spacing_m": plan["grids"][i].get("spacing_m")})
    return {"traverse": {**trav, "index": ti}, "ties": ties, "geoms": geoms}


# --------------------------------------------------------------------------
# the audit
# --------------------------------------------------------------------------
def audit(plan: dict, boundary: list | None = None, speed_ms: float | None = None,
          endurance_min: float = 25.0, sample_rate_hz: float = 200.0,
          target_depth_m: float | None = None) -> dict:
    """Every tolerance the plan itself can be tested against."""
    rows = []
    pts = [g["waypoints"] for g in plan["grids"] if len(g["waypoints"])]
    if boundary:
        anchor = boundary[0]
    elif pts:
        anchor = np.vstack(pts)
    elif plan["grids"] and len(plan["grids"][0]["polygon"]):
        anchor = plan["grids"][0]["polygon"]
    else:
        raise ValueError("plan contains no survey geometry to audit")
    fwd = _frame(float(np.mean(anchor[:, 0])), float(np.mean(anchor[:, 1])))

    cls = classify_grids(plan, fwd)
    trav = cls["traverse"]
    if trav is None:
        raise ValueError("plan contains no survey grid")
    src = plan["grids"][trav["index"]]

    if speed_ms is None:
        # multirotor (vehicleType 2) flies the hover speed; cruise is fixed wing
        speed_ms = (plan.get("hover_speed_ms") if plan.get("vehicle_type") == 2
                    else plan.get("cruise_speed_ms")) or 5.0
    spacing = trav["spacing_m"] or src.get("spacing_m") or 0.0
    height = src.get("height_m") or 0.0

    # ---- 7 the survey grid generated at all
    rows.append(_row(
        "Traverse grid generated", "the survey grid must produce waypoints",
        f"{trav['n_lines']} lines, {trav['line_km']:.2f} line-km",
        PASS if trav["n_lines"] >= 3 else FAIL,
        "measured from the generated waypoints, not the stated spacing", "7"))

    # ---- 7, 11.4 a tie network that actually exists
    #
    # This is the check that would have caught Example. A grid can sit in the
    # plan with a correct angle and spacing and an empty transect list, and
    # QGroundControl draws nothing to tell you.
    flown_ties = [t for t in cls["ties"] if t["n_lines"] > 0]
    empty_ties = [t for t in cls["ties"] if t["n_lines"] == 0]
    n_ties = sum(t["n_lines"] for t in flown_ties)
    if empty_ties and not flown_ties:
        rows.append(_row(
            "Tie network generated", "tie grid must produce waypoints",
            f"{len(empty_ties)} tie grid(s) present, 0 waypoints generated",
            FAIL,
            "the grid is in the plan but has an empty transect list - it will fly "
            "nothing and levelling will fall back to statistical", "7, 11.4"))
    elif not cls["ties"]:
        rows.append(_row(
            "Tie network generated", "tie grid must produce waypoints",
            "no tie grid in the plan", FAIL,
            "without ties there is no independent levelling datum", "7, 11.4"))
    else:
        rows.append(_row(
            "Tie network generated", "tie grid must produce waypoints",
            f"{n_ties} tie lines across {len(flown_ties)} grid(s)",
            PASS, "", "7, 11.4"))

    # ---- 7 one tie per 5 to 10 traverses
    n_trav = trav["n_lines"]
    lo, hi = int(np.ceil(n_trav / 10)), int(np.ceil(n_trav / 5))
    rows.append(_row(
        "Tie ratio", "1 tie per 5-10 traverses, plus one at each boundary",
        f"{n_ties} planned, {lo}-{hi} indicated for {n_trav} traverses",
        PASS if lo <= n_ties else (WARN if n_ties else FAIL),
        "ties are the only independent diurnal control without a local base "
        "magnetometer", "7, 11.4"))

    # ---- 7 ties perpendicular to the traverses
    for t in cls["ties"]:
        # a grid that generated nothing has already failed above; grading the
        # angle of a line that will never be flown just pads the report
        if t["separation_deg"] is None or t["n_lines"] == 0:
            continue
        rows.append(_row(
            "Tie orientation", "ties perpendicular to the traverses",
            f"{t['separation_deg']:.0f} deg separation",
            PASS if t["separation_deg"] >= 60 else WARN,
            "a shallow crossing angle gives a poorly conditioned levelling "
            "network", "7"))

    # ---- 9.3 drape: the grid must be flown against the ground, not against home
    mode = src.get("distance_mode")
    terrain_frame = bool(src["frames"] & set(TERRAIN_FRAMES))
    draped = mode in ALT_MODE_DRAPED or terrain_frame
    rows.append(_row(
        "Survey altitude reference", "height held above ground, not above home",
        f"{ALT_MODE.get(mode, mode)}"
        + (", waypoints in terrain frame" if terrain_frame else ""),
        PASS if draped else FAIL,
        "drape tolerance is 5-10% of survey height; flown against home, terrain "
        "relief goes straight into that budget", "9.3"))

    # ---- 9.3 line spacing against survey height
    #
    # The guideline sets no single number, but a block flown at a height greater
    # than its line spacing is smoothing away the anomalies it is there to find:
    # the sensor sees a footprint of roughly its own clearance.
    if spacing and height:
        ratio = spacing / height
        rows.append(_row(
            "Line spacing vs survey height", "spacing no wider than ~2x clearance",
            f"{spacing:.1f} m spacing at {height:.1f} m clearance ({ratio:.1f}x)",
            PASS if ratio <= 2.0 else (WARN if ratio <= 3.0 else FAIL),
            "wider spacing aliases anomalies narrower than the line separation",
            "7, 9.3"))

    if target_depth_m and spacing:
        rows.append(_row(
            "Spacing vs target depth", "at least 2 lines across the target",
            f"{spacing:.1f} m spacing for a target at {target_depth_m:.1f} m",
            PASS if spacing <= target_depth_m else WARN,
            "a source is resolvable when its depth exceeds the line spacing", "7"))

    # ---- 7 spacing regularity, as planned
    if trav.get("spacing_cv_pct") is not None:
        cv = trav["spacing_cv_pct"]
        rows.append(_row(
            "Traverse spacing regularity", "traverse spacing to be equidistant",
            f"{trav['spacing_m']:.2f} m median, CV {cv:.1f}%",
            PASS if cv <= 5 else (WARN if cv <= 15 else FAIL),
            "as planned; the flown value is graded separately after the survey",
            "7"))

    # ---- 9.3 run-in before the line starts
    #
    # Data cannot be used until the aircraft is straight, level and on heading.
    # The turnaround is what buys that, and it is quoted in metres while what
    # matters is seconds.
    turn = src.get("turnaround_m")
    if turn is not None:
        secs = turn / max(speed_ms, 0.1)
        rows.append(_row(
            "Turnaround / run-in", ">= 5 s of straight run-in at survey speed",
            f"{turn:.0f} m = {secs:.1f} s at {speed_ms:.1f} m/s",
            PASS if secs >= 5 else (WARN if secs >= 2.5 else FAIL),
            "too short and the first samples of every line carry the turn's "
            "attitude change as heading error", "9.3"))

    # ---- 9.1 along-line sample spacing
    if sample_rate_hz:
        along = speed_ms / sample_rate_hz
        rows.append(_row(
            "Along-line sample spacing", "dense relative to line spacing",
            f"{along * 100:.1f} cm at {speed_ms:.1f} m/s and {sample_rate_hz:.0f} Hz",
            PASS if not spacing or along <= spacing / 4 else WARN,
            "raw rate; stacking to 1 Hz gives one sample per "
            f"{speed_ms:.1f} m along line", "9.1"))

    # ---- short lines are wasted turns
    if trav.get("short_lines"):
        rows.append(_row(
            "Short line fragments", "no transects shorter than ~3x line spacing",
            f"{trav['short_lines']} of {n_trav} lines are corner slivers",
            WARN,
            "each costs a full turn and contributes almost no data; trim the "
            "polygon corner or accept the overhead", "7"))

    # ---- geofence containment
    rows.extend(_fence_rows(plan, cls, fwd))

    # ---- boundary coverage
    if boundary:
        rows.append(_coverage_row(boundary, cls, fwd, spacing))

    # ---- 10.1 a compensation manoeuvre in the mission
    rows.append(_calibration_row(plan))

    # ---- 9.1 repeatability line
    rows.append(_row(
        "Repeatability line", "a line repeated to establish the noise envelope",
        "not present in the plan", NA,
        "the < 0.5 nT at 3SD envelope comes from one line flown about a dozen "
        "times; without it the delivered report can only quote a proxy", "9.1, 9.3"))

    # ---- endurance and sortie count
    rows.append(_endurance_row(cls, speed_ms, endurance_min, src))

    counts = {k: sum(1 for r in rows if r["status"] == k)
              for k in (PASS, WARN, FAIL, NA)}
    return {"reference": REFERENCE, "plan": plan["name"], "checks": rows,
            "counts": counts, "n_checks": len(rows),
            "geometry": {"traverses": n_trav, "ties": n_ties,
                         "line_km": round(trav["line_km"], 2),
                         "spacing_m": round(spacing, 2) if spacing else None,
                         "height_m": height, "azimuth": round(trav["azimuth"], 1)
                         if trav["azimuth"] is not None else None,
                         "speed_ms": speed_ms},
            "overall": (FAIL if counts[FAIL] else WARN if counts[WARN] else PASS)}


def _fence_rows(plan: dict, cls: dict, fwd) -> list:
    """Every planned waypoint, and home, inside the inclusion fence."""
    circles = plan["fence_circles"]
    polys = plan["fence_polygons"]
    if not circles and not polys:
        return [_row("Geofence", "an inclusion fence containing the survey",
                     "no inclusion fence in the plan", WARN,
                     "a fence is the last guard against a runaway into a "
                     "neighbouring lease", "")]
    P = [g["waypoints"] for g in plan["grids"] if len(g["waypoints"])]
    if not P:
        return []
    E = fwd(np.vstack(P))
    home = fwd([plan["home"][:2]])[0] if plan.get("home") else None

    rows = []
    for c in circles:
        centre = fwd([c["center"]])[0]
        R = float(c["radius"])
        d = np.hypot(*(E - centre).T)
        out = int((d > R).sum())
        margin = R - d.max()
        note = f"tightest margin {margin:.0f} m" if out == 0 else \
               f"worst waypoint {d.max() - R:.0f} m outside"
        if home is not None and np.hypot(*(home - centre)) > R:
            note += "; home is outside the fence"
        rows.append(_row(
            "Geofence containment", "all waypoints inside the inclusion fence",
            f"{out} of {len(E)} waypoints outside a {R:.0f} m radius fence",
            PASS if out == 0 else FAIL, note, ""))
    for p in polys:
        ring = fwd(p["polygon"])
        out = int((~_contains(ring, E)).sum())
        rows.append(_row(
            "Geofence containment", "all waypoints inside the inclusion fence",
            f"{out} of {len(E)} waypoints outside the fence polygon",
            PASS if out == 0 else FAIL, "", ""))
    return rows


def _coverage_row(boundary: list, cls: dict, fwd, spacing: float) -> dict:
    """How much of the client's ground the plan actually flies over.

    Sampled on a grid rather than by polygon intersection: what matters is
    whether a point on the lease will have a reading near it, and half the
    reason a block gets missed is that the plan covers a shape the survey
    outline does not.
    """
    ring = fwd(boundary[0])
    area = _ring_area(ring)
    lines = cls["traverse"].get("lines") or []
    if not lines:
        return _row("Boundary coverage", "the plan to cover the boundary",
                    "no traverses to cover it with", FAIL, "", "")

    step = max(min(spacing or 20.0, 20.0), 5.0)
    xs = np.arange(ring[:, 0].min(), ring[:, 0].max() + step, step)
    ys = np.arange(ring[:, 1].min(), ring[:, 1].max() + step, step)
    X, Y = np.meshgrid(xs, ys)
    G = np.column_stack([X.ravel(), Y.ravel()])
    G = G[_contains(ring, G)]
    if not len(G):
        return _row("Boundary coverage", "the plan to cover the boundary",
                    "boundary too small to sample", NA, "", "")

    reach = (spacing or 20.0) * 0.75
    covered = np.zeros(len(G), bool)
    for l in lines:
        a, b = l["start"], l["end"]
        ab = b - a
        L2 = float(ab @ ab) or 1.0
        t = np.clip((G - a) @ ab / L2, 0, 1)
        proj = a + t[:, None] * ab
        covered |= np.hypot(*(G - proj).T) <= reach
    pct = 100 * covered.mean()
    acres = area / 4046.86
    return _row(
        "Boundary coverage", ">= 95% of the boundary within half a line spacing",
        f"{pct:.1f}% of {acres:.1f} acres",
        PASS if pct >= 95 else (WARN if pct >= 80 else FAIL),
        f"sampled on a {step:.0f} m grid, covered where a traverse passes within "
        f"{reach:.0f} m; {acres * (1 - pct / 100):.1f} acres unflown", "")


def _calibration_row(plan: dict) -> dict:
    """A compensation manoeuvre high and clear of the ground, in the mission.

    Tolles-Lawson needs a figure-of-merit box - pitch, roll and yaw through each
    of the cardinal headings - flown well above any local gradient. Example's was
    flown by hand and passed at 2.06 nT, but nothing in the plan required it, so
    it survived on the pilot remembering.
    """
    loiters = [s for s in plan["simple_items"]
               if s.get("command") in (MAV_CMD_NAV_LOITER_TIME,
                                       MAV_CMD_NAV_LOITER_TURNS)]
    survey_alt = next((g.get("height_m") for g in plan["grids"] if g.get("height_m")),
                      0.0)
    high = [s for s in plan["simple_items"]
            if s.get("command") == MAV_CMD_NAV_WAYPOINT
            and (s.get("Altitude") or 0) > max(3 * survey_alt, 40.0)]
    if loiters or high:
        return _row(
            "Compensation manoeuvre", "a figure-of-merit box before the survey",
            f"{len(loiters) + len(high)} item(s) at calibration altitude", PASS,
            "confirm it flies pitch, roll and yaw on all four cardinal headings",
            "10.1")
    return _row(
        "Compensation manoeuvre", "a figure-of-merit box before the survey",
        "no calibration item in the mission", WARN,
        "Tolles-Lawson needs a manoeuvre box flown high and clear; if it is done "
        "by hand it depends on the pilot remembering, and nothing in the plan "
        "will notice when it is skipped", "10.1")


def _endurance_row(cls: dict, speed_ms: float, endurance_min: float,
                   src: dict, turn_s: float = 12.0) -> dict:
    """Sorties needed, because every battery swap is a levelling discontinuity.

    Transit is measured between consecutive line ends in plan order rather than
    assumed, since that is flight order: a grid that hops across the block
    between lines can spend more time off line than on it, and the estimate
    should say so before the batteries are packed rather than after.
    """
    lines = []
    for g in ([cls["traverse"]] + cls["ties"]):
        lines += (g or {}).get("lines") or []
    if not lines:
        return _row("Sorties", f"flight time against {endurance_min:.0f} min endurance",
                    "no lines to fly", FAIL, "", "11.2")

    line_m = sum(l["length_m"] for l in lines)
    transit_m = sum(float(np.hypot(*(b["start"] - a["end"])))
                    for a, b in zip(lines[:-1], lines[1:]))
    minutes = (line_m + transit_m) / max(speed_ms, 0.1) / 60 + len(lines) * turn_s / 60
    sorties = int(np.ceil(minutes / max(endurance_min, 1)))
    on_line = 100 * line_m / max(line_m + transit_m, 1.0)
    return _row(
        "Sorties", f"flight time against {endurance_min:.0f} min endurance",
        f"{minutes:.0f} min over {line_m / 1000:.2f} line-km -> {sorties} sortie(s)",
        PASS if sorties <= 1 else (WARN if sorties <= 4 else FAIL),
        f"{on_line:.0f}% of the flown path is on line, {transit_m / 1000:.2f} km "
        "transit; each battery swap is a DC offset the levelling has to remove, "
        "and the Example campaign's four ranged over 71 nT", "11.2")


def summary_line(a: dict) -> str:
    c = a.get("counts", {})
    return (f"plan audit: {c.get(PASS, 0)} pass, {c.get(WARN, 0)} marginal, "
            f"{c.get(FAIL, 0)} fail, {c.get(NA, 0)} not demonstrated "
            f"({a.get('n_checks', 0)} checks)")


def review(plan_path, boundary_path=None, **kw) -> dict:
    """Read a plan and its boundary from disk and audit them."""
    plan = read_plan(plan_path)
    boundary = read_boundary(boundary_path) if boundary_path else None
    return audit(plan, boundary=boundary, **kw)


# --------------------------------------------------------------------------
# next flights: ground worth going back for
# --------------------------------------------------------------------------
def _clip_to_rect(c, u, v, L, W, origin, direction, n=400):
    """Clip an infinite line to a rotated rectangle. Returns None when it misses.

    The rectangle is the set of points whose (u, v) offsets from `c` lie within
    +/- L/2 and +/- W/2, so clipping is the 1-D slab intersection in that frame -
    exact, and free of the corner overshoot you get from drawing every line at
    the block's full diagonal.
    """
    t = np.linspace(-n, n, 2)  # only the direction matters; solve the slabs
    lo, hi = -np.inf, np.inf
    p0 = origin - c
    for axis, half in ((u, L / 2), (v, W / 2)):
        d = float(direction @ axis)
        o = float(p0 @ axis)
        if abs(d) < 1e-12:
            if abs(o) > half:
                return None
            continue
        a, b = (-half - o) / d, (half - o) / d
        lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1.0:
        return None
    return np.array([origin + direction * lo, origin + direction * hi])


def next_flight_block(spec: dict, cfg) -> dict:
    """Turn one `nextflights.blocks` entry into drawable geometry and a cost.

    Returns the rectangle's corner ring, the traverse and tie segments clipped to
    it, and the line-km / sortie estimate. Everything is plane geometry in the
    survey's own projected CRS: at block scale that is exact enough, and it keeps
    the result directly comparable with the flown geometry the report quotes.

    The rectangle's orientation and the flight direction are independent on
    purpose. A block is shaped to the ground it has to cover - a lease corner, a
    strike-elongate body - while the traverses want one azimuth across the whole
    job, so that the next survey is one grid rather than four.
    """
    nf = cfg.nextflights
    cx, cy = (float(x) for x in spec["centre"])
    L, W = (float(x) for x in spec.get("size_m", [300.0, 300.0]))   # along, across
    az = float(spec.get("azimuth", 0.0))                            # long axis bearing
    spacing = float(spec.get("spacing_m", nf.spacing_m))
    tie_sp = float(spec.get("tie_spacing_m", nf.tie_spacing_m))
    height = float(spec.get("height_m", nf.height_m))
    a = np.radians(az)
    u = np.array([np.sin(a), np.cos(a)])          # along the long axis
    v = np.array([np.cos(a), -np.sin(a)])         # across it
    c = np.array([cx, cy])
    ring = np.array([c - u * L / 2 - v * W / 2, c + u * L / 2 - v * W / 2,
                     c + u * L / 2 + v * W / 2, c - u * L / 2 + v * W / 2])
    ring = np.vstack([ring, ring[:1]])

    # traverses run across the long axis unless the spec names their bearing
    line_az = spec.get("line_az")
    if line_az is None:
        line_az = (az + 90.0) % 360.0
    b = np.radians(float(line_az))
    d_line = np.array([np.sin(b), np.cos(b)])
    d_step = np.array([np.cos(b), -np.sin(b)])

    def _fan(direction, step_dir, step):
        # the rectangle's extent measured along the stepping direction sets how
        # many lines there are; each is then clipped to the rectangle itself
        half = abs(float(u @ step_dir)) * L / 2 + abs(float(v @ step_dir)) * W / 2
        n = max(int(np.floor(2 * half / step)), 1)
        offs = (np.arange(n + 1) - n / 2) * step
        segs = []
        for o in offs:
            seg = _clip_to_rect(c, u, v, L, W, c + step_dir * o, direction)
            if seg is not None:
                segs.append(seg)
        return segs

    traverses = _fan(d_line, d_step, spacing)
    ties = _fan(d_step, d_line, tie_sp)
    trav_km = sum(float(np.linalg.norm(s[1] - s[0])) for s in traverses) / 1000.0
    tie_km = sum(float(np.linalg.norm(s[1] - s[0])) for s in ties) / 1000.0
    total_km = (trav_km + tie_km) * float(nf.turn_overhead)
    km_per_sortie = float(nf.speed_ms) * float(nf.endurance_min) * 60.0 / 1000.0
    return {
        "id": spec.get("id", "NF"), "name": spec.get("name", ""),
        "why": spec.get("why", ""), "centre": [cx, cy], "ring": ring,
        "traverses": traverses, "ties": ties,
        "azimuth": az,
        "line_azimuth": float(line_az % 180.0),
        "tie_azimuth": float((line_az + 90.0) % 180.0),
        "spacing_m": spacing, "tie_spacing_m": tie_sp, "height_m": height,
        "size_m": [L, W], "area_ha": L * W / 1e4, "area_acres": L * W / 1e4 * 2.4710538,
        "n_traverses": len(traverses), "n_ties": len(ties),
        "traverse_km": trav_km, "tie_km": tie_km, "line_km": total_km,
        "sorties": int(np.ceil(total_km / km_per_sortie)) if km_per_sortie else None,
        "flight_min": total_km * 1000.0 / float(nf.speed_ms) / 60.0,
    }


def next_flights(cfg) -> list:
    """Every declared next-flight block, costed. Empty when none are declared."""
    nf = getattr(cfg, "nextflights", None)
    if not nf or not nf.enabled or not nf.blocks:
        return []
    return [next_flight_block(b, cfg) for b in nf.blocks]
