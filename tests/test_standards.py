"""Guideline compliance audit.

The audit is only worth having if it fails when it should. Each test builds a
survey that violates exactly one tolerance and requires that tolerance to trip -
an audit that passes everything is indistinguishable from no audit at all.
"""
import numpy as np
import pandas as pd
import pytest

from planverify import standards as std


def survey(n_lines=20, n=80, spacing=13.0, jitter=0.0, along=5.0, gap_at=None):
    rows = []
    for L in range(n_lines):
        e = np.full(n, L * spacing) + (np.random.default_rng(L).normal(0, jitter, n)
                                       if jitter else 0.0)
        nn = np.arange(n) * along
        if gap_at is not None and L == 0:
            nn[gap_at:] += 40.0
        rows.append(pd.DataFrame({"line": L, "e": e, "n": nn,
                                  "t": pd.date_range("2026-08-07", periods=n, freq="s")}))
    return pd.concat(rows, ignore_index=True)


def base_qc(**kw):
    qc = {"stacking": {"stacked_noise_nT": 0.1},
          "tolles_lawson": {"noise_after_nT": 2.0, "improvement_ratio": 5.0},
          "heading_error": {"delta_nT": 4.0},
          "base_station": {"total_range_nT": 40.0, "observatory": "BOU",
                           "distance_km": 100.0, "coverage_pct": 100.0},
          "geometry": {"n_lines": 20},
          "terrain": {"agl_p5_50_95": [18.0, 20.0, 22.0], "agl_std_m": 0.6}}
    qc.update(kw)
    return qc


def get(audit, name):
    return next(r for r in audit["checks"] if r["check"] == name)


def test_a_clean_survey_passes_everything_it_can():
    a = std.audit(survey(), base_qc(), 13.0, n_tie_lines=4)
    assert get(a, "Sensor deviation off line")["status"] == std.PASS
    assert get(a, "Drape variation")["status"] == std.PASS
    assert get(a, "Compensation / manoeuvre noise")["status"] == std.PASS
    assert get(a, "Heading correction")["status"] == std.PASS
    assert get(a, "Tie lines")["status"] == std.PASS


def test_wandering_lines_trip_the_deviation_tolerance():
    a = std.audit(survey(jitter=4.0), base_qc(), 13.0, n_tie_lines=4)
    assert get(a, "Sensor deviation off line")["status"] in (std.WARN, std.FAIL)


def test_loose_drape_trips_the_percentage_tolerance():
    """The tolerance is a fraction of flight height, not an absolute figure."""
    qc = base_qc(terrain={"agl_p5_50_95": [12.0, 17.0, 22.0], "agl_std_m": 2.6})
    assert get(std.audit(survey(), qc, 13.0), "Drape variation")["status"] == std.FAIL
    qc_ok = base_qc(terrain={"agl_p5_50_95": [95.0, 100.0, 105.0], "agl_std_m": 2.6})
    assert get(std.audit(survey(), qc_ok, 13.0), "Drape variation")["status"] == std.PASS


def test_missing_tie_lines_fail_and_state_how_many_are_needed():
    r = get(std.audit(survey(), base_qc(), 13.0, n_tie_lines=0), "Tie lines")
    assert r["status"] == std.FAIL
    assert "2" in r["measured"] or "4" in r["measured"]


def test_noise_envelope_is_never_reported_as_a_pass_without_a_repeat_line():
    """A proxy must not be dressed up as a demonstrated result."""
    a = std.audit(survey(), base_qc(), 13.0)
    assert get(a, "Noise envelope")["status"] == std.NA


def test_excessive_compensation_residual_fails():
    qc = base_qc(tolles_lawson={"noise_after_nT": 25.0, "improvement_ratio": 1.2})
    assert get(std.audit(survey(), qc, 13.0),
               "Compensation / manoeuvre noise")["status"] == std.FAIL


def test_line_gaps_are_detected():
    a = std.audit(survey(gap_at=40), base_qc(), 13.0)
    assert get(a, "Line breaks and GPS dropouts")["status"] == std.WARN


def test_spacing_regularity_ignores_short_fragments():
    g = survey(n_lines=10, n=80, spacing=13.0)
    frag = pd.DataFrame({"line": 99, "e": [500.0] * 5, "n": np.arange(5) * 5.0,
                         "t": pd.date_range("2026-08-07", periods=5, freq="s")})
    reg = std.spacing_regularity(pd.concat([g, frag], ignore_index=True), 13.0)
    assert reg["n_fragments"] == 1
    assert reg["cv_pct"] < 5, "a regular grid must not read as irregular"


def test_overall_verdict_is_the_worst_individual_one():
    a = std.audit(survey(), base_qc(), 13.0, n_tie_lines=0)
    assert a["overall"] == std.FAIL
