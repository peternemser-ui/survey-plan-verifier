"""Pre-flight plan audit.

Same bargain as the post-flight audit in test_standards.py: each test builds a
plan that breaks exactly one tolerance and requires that tolerance to trip. A
plan reviewer that passes everything is worth less than no reviewer at all,
because it converts an unread file into a signed-off one.

The reference case is the Example plan - a tie grid present in the file with an
empty transect list, which cost that survey its guideline compliance.
"""
import json
import math
import zipfile

import numpy as np
import pytest

from planverify import planning as pl

LAT0, LON0 = 41.0, -108.0
MPD = 111320.0


def ll(e, n):
    """Local metres east/north back to (lat, lon)."""
    return (LAT0 + n / MPD, LON0 + e / (MPD * math.cos(math.radians(LAT0))))


def grid(n_lines=20, spacing=8.0, length=300.0, height=9.144, angle=0.0,
         turnaround=30.0, terrain=True, generate=True, offset_e=0.0,
         offset_n=0.0, first_line_m=None):
    """A QGroundControl survey grid with its transects generated.

    QGroundControl writes each line as turnaround-entry, line-start, trigger on,
    line-end, trigger off, turnaround-exit - the shape the parser has to survive.
    """
    th = math.radians(angle)
    along = np.array([math.sin(th), math.cos(th)])
    across = np.array([along[1], -along[0]])
    items = []
    for i in range(n_lines):
        L = first_line_m if (i == 0 and first_line_m is not None) else length
        base = across * (i * spacing) + np.array([offset_e, offset_n])
        a0, a1 = (0.0, L) if i % 2 == 0 else (L, 0.0)
        sgn = 1 if i % 2 == 0 else -1
        pts = [base + along * (a0 - sgn * turnaround), base + along * a0,
               base + along * a1, base + along * (a1 + sgn * turnaround)]
        wp = [{"command": 16, "frame": 10 if terrain else 3, "type": "SimpleItem",
               "params": [0, 0, 0, None, *ll(*p), height]} for p in pts]
        trig = lambda d: {"command": 206, "frame": 2, "type": "SimpleItem",
                          "params": [d, 0, 1, 0, 0, 0, 0]}
        items += [wp[0], wp[1], trig(25.0), wp[2], trig(0.0), wp[3]]

    poly = [ll(*(across * (n_lines * spacing) * f + along * length * g))
            for f, g in ((0, 0), (1, 0), (1, 1), (0, 1))]
    return {"type": "ComplexItem", "complexItemType": "survey", "angle": angle,
            "polygon": [list(p) for p in poly], "flyAlternateTransects": False,
            "TransectStyleComplexItem": {
                "CameraCalc": {"AdjustedFootprintSide": spacing,
                               "DistanceToSurface": height,
                               "DistanceMode": 4 if terrain else 1},
                "TurnAroundDistance": turnaround, "Refly90Degrees": False,
                "Items": items if generate else [],
                "VisualTransectPoints": [] if not generate else [[0, 0]]}}


def plan(grids=None, fence_radius=None, fence_centre=(0.0, 0.0), home=(0.0, -50.0),
         hover=5.0, simple=()):
    grids = [grid()] if grids is None else grids
    doc = {"fileType": "Plan", "version": 1, "groundStation": "QGroundControl",
           "mission": {"vehicleType": 2, "cruiseSpeed": 15, "hoverSpeed": hover,
                       "globalPlanAltitudeMode": 1,
                       "plannedHomePosition": [*ll(*home), 1900],
                       "items": [*grids, *simple]},
           "geoFence": {"circles": [], "polygons": [], "version": 2},
           "rallyPoints": {"points": []}}
    if fence_radius:
        doc["geoFence"]["circles"] = [{"inclusion": True, "version": 1,
                                       "circle": {"center": list(ll(*fence_centre)),
                                                  "radius": fence_radius}}]
    return doc


def audit(doc, **kw):
    return pl.audit(pl.read_plan_dict(doc), **kw)


def get(a, name):
    return next(r for r in a["checks"] if r["check"] == name)


def statuses(a, name):
    return [r["status"] for r in a["checks"] if r["check"] == name]


def boundary_ring(w=200.0, h=300.0, e0=0.0, n0=0.0):
    return [np.array([ll(e0, n0), ll(e0 + w, n0), ll(e0 + w, n0 + h),
                      ll(e0, n0 + h)], float)]


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------
def test_transects_recovered_from_trigger_brackets():
    p = pl.read_plan_dict(plan([grid(n_lines=12, length=300.0)]))
    fwd = pl._frame(LAT0, LON0)
    t = pl.transects(p["grids"][0], fwd)
    assert len(t) == 12
    assert all(abs(x["length_m"] - 300.0) < 1.0 for x in t)


def test_short_first_line_is_kept_not_dropped():
    """A corner sliver shorter than the turnaround still costs a full turn.

    Recovering lines geometrically loses it - there is no length that separates
    an 8 m line from a 30 m turnaround leg on the same bearing - which is why the
    trigger brackets are read in preference.
    """
    p = pl.read_plan_dict(plan([grid(n_lines=6, turnaround=30.0, first_line_m=8.0)]))
    fwd = pl._frame(LAT0, LON0)
    t = pl.transects(p["grids"][0], fwd)
    assert len(t) == 6
    assert min(x["length_m"] for x in t) == pytest.approx(8.0, abs=1.0)


def test_geometric_fallback_when_no_trigger_commands():
    g = grid(n_lines=10, length=300.0, turnaround=30.0)
    g["TransectStyleComplexItem"]["Items"] = [
        i for i in g["TransectStyleComplexItem"]["Items"] if i["command"] != 206]
    p = pl.read_plan_dict(plan([g]))
    t = pl.transects(p["grids"][0], pl._frame(LAT0, LON0))
    assert len(t) == 10


def test_measured_geometry_beats_stated_spacing():
    """The stated spacing is a claim; the waypoints are the survey."""
    g = grid(n_lines=10, spacing=8.0)
    g["TransectStyleComplexItem"]["CameraCalc"]["AdjustedFootprintSide"] = 25.0
    a = audit(plan([g]))
    assert get(a, "Traverse spacing regularity")["measured"].startswith("8.0")


# --------------------------------------------------------------------------
# the tie network - the check that exists because of Example
# --------------------------------------------------------------------------
def test_tie_grid_present_but_ungenerated_fails():
    ties = grid(n_lines=3, spacing=80.0, angle=90.0, generate=False)
    a = audit(plan([grid(n_lines=20), ties]))
    r = get(a, "Tie network generated")
    assert r["status"] == pl.FAIL
    assert "0 waypoints" in r["measured"]


def test_no_tie_grid_at_all_fails():
    a = audit(plan([grid(n_lines=20)]))
    assert get(a, "Tie network generated")["status"] == pl.FAIL


def test_generated_tie_grid_passes():
    a = audit(plan([grid(n_lines=20), grid(n_lines=4, spacing=40.0, angle=90.0,
                                           length=160.0)]))
    assert get(a, "Tie network generated")["status"] == pl.PASS
    assert get(a, "Tie ratio")["status"] == pl.PASS


def test_too_few_ties_is_marginal_not_pass():
    a = audit(plan([grid(n_lines=40), grid(n_lines=1, spacing=320.0, angle=90.0,
                                           length=320.0)]))
    assert get(a, "Tie ratio")["status"] == pl.WARN


def test_ungenerated_tie_grid_is_not_also_graded_on_angle():
    """A line that will never fly should not collect a passing grade."""
    ties = grid(n_lines=3, spacing=80.0, angle=90.0, generate=False)
    a = audit(plan([grid(n_lines=20), ties]))
    assert "Tie orientation" not in [r["check"] for r in a["checks"]]


def test_shallow_tie_crossing_angle_warns():
    a = audit(plan([grid(n_lines=20), grid(n_lines=4, spacing=40.0, angle=20.0,
                                           length=200.0)]))
    assert get(a, "Tie orientation")["status"] == pl.WARN


# --------------------------------------------------------------------------
# geometry against the guidelines
# --------------------------------------------------------------------------
def test_altitude_referenced_to_home_fails():
    a = audit(plan([grid(terrain=False)]))
    assert get(a, "Survey altitude reference")["status"] == pl.FAIL


def test_terrain_framed_altitude_passes():
    a = audit(plan([grid(terrain=True)]))
    assert get(a, "Survey altitude reference")["status"] == pl.PASS


def test_spacing_wider_than_twice_clearance_fails():
    a = audit(plan([grid(spacing=40.0, height=9.0)]))
    assert get(a, "Line spacing vs survey height")["status"] == pl.FAIL


def test_short_turnaround_fails_and_adequate_one_passes():
    assert get(audit(plan([grid(turnaround=10.0)], hover=5.0)),
               "Turnaround / run-in")["status"] == pl.FAIL
    assert get(audit(plan([grid(turnaround=30.0)], hover=5.0)),
               "Turnaround / run-in")["status"] == pl.PASS


def test_turnaround_is_graded_in_seconds_not_metres():
    """30 m is generous at 5 m/s and thin at 12 m/s. The tolerance is time."""
    slow = get(audit(plan([grid(turnaround=30.0)], hover=5.0)), "Turnaround / run-in")
    fast = get(audit(plan([grid(turnaround=30.0)], hover=12.0)), "Turnaround / run-in")
    assert slow["status"] == pl.PASS
    assert fast["status"] != pl.PASS


def test_corner_slivers_are_flagged():
    a = audit(plan([grid(n_lines=10, first_line_m=8.0)]))
    assert get(a, "Short line fragments")["status"] == pl.WARN


def test_clean_plan_has_no_failures():
    a = audit(plan([grid(n_lines=20, turnaround=30.0),
                    grid(n_lines=4, spacing=40.0, angle=90.0, length=200.0)],
                   fence_radius=600.0,
                   simple=[{"type": "SimpleItem", "command": 19, "frame": 3,
                            "params": [30, 0, 0, 0, *ll(0, 0), 80]}]),
              boundary=boundary_ring(w=150.0, h=300.0))
    assert a["counts"][pl.FAIL] == 0, [r for r in a["checks"]
                                       if r["status"] == pl.FAIL]


# --------------------------------------------------------------------------
# containment and coverage
# --------------------------------------------------------------------------
def test_geofence_too_small_fails():
    a = audit(plan([grid(n_lines=20, length=300.0)], fence_radius=80.0))
    assert get(a, "Geofence containment")["status"] == pl.FAIL


def test_geofence_containing_the_survey_passes():
    a = audit(plan([grid(n_lines=20, length=300.0)], fence_radius=600.0,
                   fence_centre=(80.0, 150.0)))
    assert get(a, "Geofence containment")["status"] == pl.PASS


def test_missing_geofence_warns():
    a = audit(plan([grid()]))
    assert get(a, "Geofence")["status"] == pl.WARN


def test_partial_boundary_coverage_fails():
    """The Example case: a plan covering a corner of the lease it is billed for."""
    a = audit(plan([grid(n_lines=10, spacing=8.0, length=150.0)]),
              boundary=boundary_ring(w=600.0, h=700.0))
    r = get(a, "Boundary coverage")
    assert r["status"] == pl.FAIL
    assert float(r["measured"].split("%")[0]) < 20


def test_full_boundary_coverage_passes():
    a = audit(plan([grid(n_lines=25, spacing=8.0, length=300.0)]),
              boundary=boundary_ring(w=180.0, h=280.0, e0=5.0, n0=10.0))
    assert get(a, "Boundary coverage")["status"] == pl.PASS


def test_coverage_is_skipped_without_a_boundary():
    a = audit(plan([grid()]))
    assert "Boundary coverage" not in [r["check"] for r in a["checks"]]


# --------------------------------------------------------------------------
# mission content
# --------------------------------------------------------------------------
def test_missing_compensation_manoeuvre_warns():
    assert get(audit(plan([grid()])), "Compensation manoeuvre")["status"] == pl.WARN


def test_loiter_item_counts_as_a_compensation_box():
    a = audit(plan([grid()], simple=[{"type": "SimpleItem", "command": 19,
                                      "frame": 3, "params": [30, 0, 0, 0,
                                                             *ll(0, 0), 80]}]))
    assert get(a, "Compensation manoeuvre")["status"] == pl.PASS


def test_repeatability_line_is_never_claimed_as_passing():
    """A plan cannot demonstrate a noise envelope. It must not pretend to."""
    assert get(audit(plan([grid()])), "Repeatability line")["status"] == pl.NA


def test_sortie_count_scales_with_the_survey():
    small = get(audit(plan([grid(n_lines=10, length=200.0)])), "Sorties")
    big = get(audit(plan([grid(n_lines=120, length=900.0)])), "Sorties")
    assert small["status"] == pl.PASS
    assert big["status"] != pl.PASS
    assert "sortie" in big["measured"]


def test_multirotor_uses_hover_speed_not_cruise():
    """vehicleType 2 flies hoverSpeed; reading cruiseSpeed triples the estimate."""
    a = audit(plan([grid(turnaround=30.0)], hover=5.0))
    assert "5.0 m/s" in get(a, "Turnaround / run-in")["measured"]


# --------------------------------------------------------------------------
# boundary formats
# --------------------------------------------------------------------------
KML = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark><Polygon>
<outerBoundaryIs><LinearRing><coordinates>
-108.0,41.0,0 -107.998,41.0,0 -107.998,41.002,0 -108.0,41.002,0 -108.0,41.0,0
</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark></Document></kml>"""


def test_read_boundary_kml(tmp_path):
    p = tmp_path / "lease.kml"
    p.write_text(KML, encoding="utf-8")
    rings = pl.read_boundary(p)
    assert len(rings) == 1 and len(rings[0]) == 4
    assert rings[0][0] == pytest.approx([41.0, -108.0])


def test_read_boundary_kmz(tmp_path):
    p = tmp_path / "lease.kmz"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("doc.kml", KML)
    assert len(pl.read_boundary(p)[0]) == 4


def test_read_boundary_geojson(tmp_path):
    p = tmp_path / "lease.geojson"
    p.write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {}, "geometry": {
            "type": "Polygon", "coordinates": [[[-108.0, 41.0], [-107.998, 41.0],
                                                [-107.998, 41.002], [-108.0, 41.002],
                                                [-108.0, 41.0]]]}}]}), encoding="utf-8")
    assert len(pl.read_boundary(p)[0]) == 4


def test_unsupported_boundary_format_is_refused(tmp_path):
    p = tmp_path / "lease.dxf"
    p.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError):
        pl.read_boundary(p)


def test_non_plan_json_is_refused(tmp_path):
    p = tmp_path / "not.plan"
    p.write_text(json.dumps({"fileType": "Fence"}), encoding="utf-8")
    with pytest.raises(ValueError):
        pl.read_plan(p)


def test_plan_without_a_survey_grid_is_refused():
    with pytest.raises(ValueError):
        audit(plan([], simple=[{"type": "SimpleItem", "command": 22, "frame": 3,
                                "params": [0, 0, 0, None, *ll(0, 0), 10]}]))


# --------------------------------------------------------------------------
# the audit as a whole
# --------------------------------------------------------------------------
def test_overall_is_fail_when_any_check_fails():
    a = audit(plan([grid(terrain=False)]))
    assert a["overall"] == pl.FAIL


def test_counts_add_up():
    a = audit(plan([grid()]), boundary=boundary_ring())
    assert sum(a["counts"].values()) == a["n_checks"] == len(a["checks"])


def test_every_check_quotes_a_measured_value():
    """A status with no number behind it is an opinion."""
    a = audit(plan([grid(), grid(n_lines=4, spacing=40.0, angle=90.0, length=200.0)],
                   fence_radius=600.0), boundary=boundary_ring())
    for r in a["checks"]:
        assert r["measured"], r["check"]
        assert r["requirement"], r["check"]
