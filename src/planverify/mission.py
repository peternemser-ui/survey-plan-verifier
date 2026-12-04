"""Flight plans: generate survey and tie lines, and export them to a planner.

Planning a tie network by hand is where the guideline gets quietly ignored. The
rules are simple - perpendicular to the traverses, one per five to ten of them,
one at each boundary, overhanging far enough to cross the outermost lines - but
they are fiddly to draw and easy to get almost right, and a tie that stops short
of the edge traverses leaves exactly the lines that need it most unconstrained.

So the plan is computed from the survey that has already been flown: its own
outline, its own traverse azimuth, its own line spacing.

Exports Mission Planner `.waypoints`, QGroundControl `.plan`, KML for Google
Earth, and GeoJSON. Lines are ordered serpentine, so the aircraft finishes each
line where the next one starts rather than deadheading back.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

# MAVLink constants, so the waypoint files are readable without a lookup table
MAV_FRAME_GLOBAL_RELATIVE_ALT = 3
MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_NAV_TAKEOFF = 22


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def _axes(azimuth_deg: float):
    """Unit vectors along and across a heading measured clockwise from north."""
    th = np.radians(azimuth_deg)
    along = np.array([np.sin(th), np.cos(th)])
    return along, np.array([along[1], -along[0]])


def outline_extent(outline, azimuth_deg: float):
    """Extent of a polygon along and across a heading, and its centre."""
    pts = np.vstack([np.asarray(r, float)[:, :2] for r in outline])
    along, across = _axes(azimuth_deg)
    c = pts.mean(axis=0)
    rel = pts - c
    a, b = rel @ along, rel @ across
    return {"centre": c, "along": along, "across": across,
            "along_min": float(a.min()), "along_max": float(a.max()),
            "across_min": float(b.min()), "across_max": float(b.max()),
            "length_m": float(a.max() - a.min()),
            "width_m": float(b.max() - b.min())}


def tie_lines(outline, traverse_azimuth: float, n_ties: int = 7,
              overhang_m: float = 30.0, edge_inset: float = 0.03) -> list:
    """Tie lines across a block, evenly spaced with one near each boundary.

    `edge_inset` keeps the outermost ties just inside the survey rather than on
    its very edge, where a line would clip the corner and cross fewer traverses.
    """
    ext = outline_extent(outline, traverse_azimuth)
    c, along, across = ext["centre"], ext["along"], ext["across"]
    if n_ties < 1:
        return []
    lo, hi = ext["along_min"], ext["along_max"]
    span = hi - lo
    if n_ties == 1:
        fracs = [0.5]
    else:
        f0, f1 = edge_inset, 1.0 - edge_inset
        fracs = list(np.linspace(f0, f1, n_ties))
    b0 = ext["across_min"] - overhang_m
    b1 = ext["across_max"] + overhang_m

    lines = []
    for i, f in enumerate(fracs):
        a = lo + f * span
        p0 = c + along * a + across * b0
        p1 = c + along * a + across * b1
        lines.append({"id": f"T{i + 1:02d}", "kind": "tie",
                      "start": p0.tolist(), "end": p1.tolist(),
                      "length_m": float(np.hypot(*(p1 - p0)))})
    return lines


def traverse_lines(outline, azimuth: float, spacing: float,
                   overhang_m: float = 20.0) -> list:
    """Survey lines across a block at a given spacing - for planning a new survey."""
    ext = outline_extent(outline, azimuth)
    c, along, across = ext["centre"], ext["along"], ext["across"]
    n = max(int(np.floor(ext["width_m"] / spacing)) + 1, 1)
    total = (n - 1) * spacing
    b0 = (ext["across_min"] + ext["across_max"]) / 2 - total / 2
    a0 = ext["along_min"] - overhang_m
    a1 = ext["along_max"] + overhang_m
    lines = []
    for i in range(n):
        b = b0 + i * spacing
        p0 = c + across * b + along * a0
        p1 = c + across * b + along * a1
        lines.append({"id": f"L{i + 1:03d}", "kind": "traverse",
                      "start": p0.tolist(), "end": p1.tolist(),
                      "length_m": float(np.hypot(*(p1 - p0)))})
    return lines


def serpentine(lines: list) -> list:
    """Alternate line direction so the aircraft never deadheads back to the start."""
    out = []
    for i, ln in enumerate(lines):
        ln = dict(ln)
        if i % 2:
            ln["start"], ln["end"] = ln["end"], ln["start"]
        out.append(ln)
    return out


def plan_stats(lines: list, speed_ms: float = 5.0,
               turn_s: float = 12.0) -> dict:
    """Line-km and a flying-time estimate including turns and transits."""
    if not lines:
        return {"n_lines": 0, "line_km": 0.0, "transit_km": 0.0, "minutes": 0.0}
    line_m = sum(float(l["length_m"]) for l in lines)
    transit = 0.0
    for a, b in zip(lines[:-1], lines[1:]):
        transit += float(np.hypot(*(np.asarray(b["start"]) - np.asarray(a["end"]))))
    total = line_m + transit
    minutes = total / max(speed_ms, 0.1) / 60 + len(lines) * turn_s / 60
    return {"n_lines": len(lines), "line_km": line_m / 1000,
            "transit_km": transit / 1000, "total_km": total / 1000,
            "minutes": minutes, "speed_ms": speed_ms}


# --------------------------------------------------------------------------
# exports
# --------------------------------------------------------------------------
def _to_wgs84(lines: list, epsg: int):
    from pyproj import Transformer
    tr = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    out = []
    for ln in lines:
        (x0, y0), (x1, y1) = ln["start"], ln["end"]
        lon0, lat0 = tr.transform(x0, y0)
        lon1, lat1 = tr.transform(x1, y1)
        out.append({**ln, "start_ll": (lat0, lon0), "end_ll": (lat1, lon1)})
    return out


def to_waypoints(lines: list, epsg: int, path: Path, alt_m: float = 20.0,
                 home=None) -> Path:
    """Mission Planner / ArduPilot `.waypoints` (QGC WPL 110).

    Altitudes are RELATIVE. Terrain following is a vehicle setting, not a
    waypoint one: switch it on in the planner so the aircraft holds height above
    ground rather than above the launch point, or every line will drift in
    clearance with the topography.
    """
    ll = _to_wgs84(lines, epsg)
    rows = []
    first = home or ll[0]["start_ll"]
    rows.append([0, 1, 0, MAV_CMD_NAV_WAYPOINT, 0, 0, 0, 0,
                 first[0], first[1], 0.0, 1])
    rows.append([1, 0, MAV_FRAME_GLOBAL_RELATIVE_ALT, MAV_CMD_NAV_TAKEOFF,
                 0, 0, 0, 0, first[0], first[1], alt_m, 1])
    i = 2
    for ln in ll:
        for lat, lon in (ln["start_ll"], ln["end_ll"]):
            rows.append([i, 0, MAV_FRAME_GLOBAL_RELATIVE_ALT, MAV_CMD_NAV_WAYPOINT,
                         0, 0, 0, 0, lat, lon, alt_m, 1])
            i += 1
    body = ["QGC WPL 110"]
    for r in rows:
        body.append("\t".join(
            [str(r[0]), str(r[1]), str(r[2]), str(r[3]),
             f"{r[4]:.8f}", f"{r[5]:.8f}", f"{r[6]:.8f}", f"{r[7]:.8f}",
             f"{r[8]:.8f}", f"{r[9]:.8f}", f"{r[10]:.6f}", str(r[11])]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(body) + "\n", encoding="utf8")
    return Path(path)


def to_qgc_plan(lines: list, epsg: int, path: Path, alt_m: float = 20.0,
                speed_ms: float = 5.0) -> Path:
    """QGroundControl `.plan` (JSON)."""
    ll = _to_wgs84(lines, epsg)
    home = [ll[0]["start_ll"][0], ll[0]["start_ll"][1], 0]
    items, seq = [], 1
    for ln in ll:
        for lat, lon in (ln["start_ll"], ln["end_ll"]):
            items.append({"AMSLAltAboveTerrain": None, "Altitude": alt_m,
                          "AltitudeMode": 1, "autoContinue": True,
                          "command": MAV_CMD_NAV_WAYPOINT, "doJumpId": seq,
                          "frame": MAV_FRAME_GLOBAL_RELATIVE_ALT,
                          "params": [0, 0, 0, None, lat, lon, alt_m],
                          "type": "SimpleItem"})
            seq += 1
    doc = {"fileType": "Plan", "version": 1, "groundStation": "magsurvey",
           "geoFence": {"circles": [], "polygons": [], "version": 2},
           "rallyPoints": {"points": [], "version": 2},
           "mission": {"cruiseSpeed": speed_ms, "firmwareType": 3,
                       "globalPlanAltitudeMode": 1, "hoverSpeed": speed_ms,
                       "items": items, "plannedHomePosition": home,
                       "vehicleType": 2, "version": 2}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=2), encoding="utf8")
    return Path(path)


def to_kml(lines: list, epsg: int, path: Path, name: str = "Tie line plan",
           outline=None) -> Path:
    """KML so the plan can be checked on imagery before anyone drives out."""
    import simplekml
    from pyproj import Transformer
    tr = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    k = simplekml.Kml(name=name)
    if outline is not None:
        f = k.newfolder(name="Survey outline")
        for r in outline:
            a = np.asarray(r, float)
            lon, lat = tr.transform(a[:, 0], a[:, 1])
            p = f.newpolygon(name="outline", outerboundaryis=list(zip(lon, lat)))
            p.style.linestyle.width = 2
            p.style.linestyle.color = simplekml.Color.white
            p.style.polystyle.fill = 0
    folder = k.newfolder(name=name)
    for ln in _to_wgs84(lines, epsg):
        (lat0, lon0), (lat1, lon1) = ln["start_ll"], ln["end_ll"]
        ls = folder.newlinestring(name=ln["id"],
                                  coords=[(lon0, lat0), (lon1, lat1)])
        ls.style.linestyle.width = 3
        ls.style.linestyle.color = (simplekml.Color.orangered
                                    if ln["kind"] == "tie"
                                    else simplekml.Color.aliceblue)
        ls.description = (f"{ln['kind']} {ln['id']}<br/>"
                          f"length {ln['length_m']:.0f} m")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    k.save(str(path))
    return Path(path)


def to_geojson(lines: list, epsg: int, path: Path) -> Path:
    feats = []
    for ln in _to_wgs84(lines, epsg):
        (lat0, lon0), (lat1, lon1) = ln["start_ll"], ln["end_ll"]
        feats.append({"type": "Feature",
                      "properties": {"id": ln["id"], "kind": ln["kind"],
                                     "length_m": round(ln["length_m"], 1)},
                      "geometry": {"type": "LineString",
                                   "coordinates": [[lon0, lat0], [lon1, lat1]]}})
    doc = {"type": "FeatureCollection",
           "crs": {"type": "name",
                   "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
           "features": feats}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1), encoding="utf8")
    return Path(path)


def to_csv(lines: list, epsg: int, path: Path) -> Path:
    rows = []
    for ln in _to_wgs84(lines, epsg):
        rows.append({"id": ln["id"], "kind": ln["kind"],
                     "start_lat": ln["start_ll"][0], "start_lon": ln["start_ll"][1],
                     "end_lat": ln["end_ll"][0], "end_lon": ln["end_ll"][1],
                     "start_e": ln["start"][0], "start_n": ln["start"][1],
                     "end_e": ln["end"][0], "end_n": ln["end"][1],
                     "length_m": round(ln["length_m"], 1)})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return Path(path)


# --------------------------------------------------------------------------
# planning from a completed survey
# --------------------------------------------------------------------------
def plan_ties_for(R, ratio: int = 5, overhang_m: float = 30.0,
                  alt_m: float | None = None, speed_ms: float = 5.0,
                  n_ties: int | None = None) -> dict:
    """A tie-line plan for a block that has already been flown once.

    Takes the traverse azimuth, outline and line count from the survey itself,
    so the ties are guaranteed perpendicular to the lines actually flown rather
    than to the ones that were intended.
    """
    qc = R.get("qc", {}) or {}
    geom = qc.get("geometry", {}) or {}
    az = (qc.get("heading_error") or {}).get("azimuth")
    if az is None:
        az = (qc.get("microleveling") or {}).get("line_azimuth", 0.0)
    n_trav = int(geom.get("n_lines", 0) or 0)
    if n_ties is None:
        n_ties = max(int(np.ceil(n_trav / max(ratio, 1))), 2)

    outline = R.get("outline")
    lines = serpentine(tie_lines(outline, az, n_ties, overhang_m))
    agl = R.get("agl")
    alt = alt_m if alt_m is not None else (round(float(agl)) if agl else 20.0)
    stats = plan_stats(lines, speed_ms)
    ext = outline_extent(outline, az)
    return {"lines": lines, "traverse_azimuth": float(az),
            "tie_azimuth": float((az + 90) % 180),
            "n_traverses": n_trav, "n_ties": len(lines), "ratio": n_trav / max(len(lines), 1),
            "altitude_m": alt, "overhang_m": overhang_m,
            "block_length_m": ext["length_m"], "block_width_m": ext["width_m"],
            "epsg": R.get("epsg"), **stats}


def write_plan(plan: dict, outdir: Path, outline=None, stem: str = "tie_lines",
               name: str = "Tie line plan") -> list:
    outdir = Path(outdir)
    epsg, lines, alt = plan["epsg"], plan["lines"], plan["altitude_m"]
    written = [
        to_waypoints(lines, epsg, outdir / f"{stem}.waypoints", alt),
        to_qgc_plan(lines, epsg, outdir / f"{stem}.plan", alt, plan.get("speed_ms", 5.0)),
        to_kml(lines, epsg, outdir / f"{stem}.kml", name, outline),
        to_geojson(lines, epsg, outdir / f"{stem}.geojson"),
        to_csv(lines, epsg, outdir / f"{stem}.csv"),
    ]
    (outdir / f"{stem}_plan.json").write_text(
        json.dumps({k: v for k, v in plan.items() if k != "lines"}, indent=2),
        encoding="utf8")
    written.append(outdir / f"{stem}_plan.json")
    return [str(p) for p in written]
