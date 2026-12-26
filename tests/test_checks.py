"""Check records, the verdict, and what a suite run writes of them.

The record model and verdict are pure. ``RunHealth.checks`` is read off small steps
tables built by hand (``tests.test_run_health``'s ``_row``), and the suite runner is
driven with a stand-in ``run_health`` module, so nothing here reads model data.
"""

from __future__ import annotations

import json
import sys
import types
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from ocean_metrics import checks
from ocean_metrics.checks import CheckRecord
from ocean_metrics.config import HEALTH_DRAWS
from ocean_metrics.run_health import RunHealth
from ocean_metrics.suites.run import _REPORT_ARTIFACTS, run_suite
from tests.test_run_health import _row, stress_run


def _record(level, **kw):
    return CheckRecord(
        id=kw.pop("id", "x.y"),
        source=kw.pop("source", "run"),
        quantity=kw.pop("quantity", "temp"),
        level=level,
        message=kw.pop("message", "m"),
        **kw,
    )


# -- the record ------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [np.nan, float("inf"), -np.inf, np.float32("nan")])
def test_a_value_that_is_not_finite_cannot_be_judged(bad):
    r = _record("pass", value=bad, message="T min")
    assert r.level == checks.UNEVALUATED
    assert r.value is None
    assert "could not be judged" in r.message


def test_a_stop_without_a_finite_value_still_stops():
    # after a blow-up the number a check judges may itself be NaN: the stop stands
    r = _record("stop", value=np.nan, message="max CFL")
    assert r.level == "stop" and r.value is None
    assert "could not be judged" in r.message


@pytest.mark.parametrize("bad", ["nan", "inf", Decimal("NaN"), b"nan"])
def test_a_value_given_as_text_or_decimal_is_judged_for_its_number(bad):
    r = _record("pass", value=bad)
    assert r.level == checks.UNEVALUATED and r.value is None
    assert _record("pass", value="3.5").value == 3.5


def test_the_limit_is_kept_as_plain_json_values():
    r = _record("report", limit={"above": np.int64(3), "rules": [np.float32(1.5)]})
    assert r.limit == {"above": 3, "rules": [1.5]}
    json.dumps(r.model_dump(mode="json"), allow_nan=False)


def test_one_record_that_is_not_json_never_costs_the_others(tmp_path):
    odd = _record("pass", id="p.odd", where={"thing": object()})
    path = tmp_path / "checks.json"
    checks.write(path, [_record("stop", id="p.ok"), odd], verdict="stop", limits=None)
    got = {r["id"]: r for r in json.loads(path.read_text())["checks"]}
    assert got["p.ok"]["level"] == "stop"
    assert got["p.odd"]["level"] == checks.UNEVALUATED
    assert "could not be written" in got["p.odd"]["message"]
    # a stop that cannot be written is still a stop
    bad_stop = _record("stop", id="p.bad", where={"thing": object()})
    checks.write(path, [bad_stop], verdict="stop", limits=None)
    assert json.loads(path.read_text())["checks"][0]["level"] == "stop"


def test_where_is_kept_as_plain_json_values():
    r = _record(
        "report",
        where={
            "time": pd.Timestamp("2012-01-03"),
            "lon": np.float64(238.0),
            "level": np.int64(3),
            "depth": np.nan,  # a 2-D field has no depth: left out, not NaN
            "missing": pd.NaT,
        },
    )
    assert r.where == {"time": "2012-01-03T00:00:00", "lon": 238.0, "level": 3}
    json.dumps(r.model_dump(mode="json"), allow_nan=False)


def test_a_record_refuses_unknown_fields_and_levels():
    with pytest.raises(ValidationError):
        _record("pass", count=3)
    with pytest.raises(ValidationError):
        _record("warn")
    with pytest.raises(ValidationError):
        _record("pass", id="")


def test_judge_leaves_a_level_and_makes_a_missing_one_unevaluated():
    kept = _record("report")
    assert checks.judge(kept) is kept
    judged = checks.judge(_record(None, id="halifax.cfl"))
    assert judged.level == checks.UNEVALUATED
    assert "'halifax.cfl'" in judged.message


# -- the verdict -----------------------------------------------------------------------


def test_the_verdict_is_the_worst_level_and_unevaluated_ranks_above_report():
    levels = ["pass", "info", "report", "unevaluated", "stop"]
    for i, worst in enumerate(levels):
        assert checks.verdict([_record(lv) for lv in levels[: i + 1]]) == worst
    assert checks.verdict([_record("report"), _record("unevaluated")]) == "unevaluated"
    assert checks.verdict([_record("unevaluated"), _record("stop")]) == "stop"


def test_nothing_judged_is_never_a_pass():
    assert checks.verdict([]) == checks.UNEVALUATED
    assert checks.verdict([_record("pass"), _record(None)]) == checks.UNEVALUATED


def test_checks_json_lists_the_worst_first_and_counts_each_level(tmp_path):
    records = [_record("pass"), _record("stop", id="a"), _record("report", id="b")]
    path = tmp_path / "checks.json"
    checks.write(
        path, records, verdict="stop", limits={"profile": "built-in"}, modes=None
    )
    got = json.loads(path.read_text())
    assert got["complete"] is True
    assert got["verdict"] == "stop"
    assert got["counts"] == {
        "pass": 1,
        "info": 0,
        "report": 1,
        "unevaluated": 0,
        "stop": 1,
    }
    assert [r["level"] for r in got["checks"]] == ["stop", "report", "pass"]
    assert got["limits"] == {"profile": "built-in"}


# -- RunHealth.checks ------------------------------------------------------------------

TIMES = pd.date_range("2012-01-01", periods=5, freq="7D")


def _health(rows_for, *, source="run"):
    rows = [r for k, t in enumerate(TIMES) for r in rows_for(k, t)]
    return RunHealth(source, pd.DataFrame(rows))


def _by(records, id, quantity):
    found = [r for r in records if r.id == id and r.quantity == quantity]
    assert len(found) == 1, [(r.id, r.quantity, r.level) for r in records]
    return found[0]


def test_a_clean_run_passes_every_check_it_made():
    h = _health(
        lambda k, t: [
            _row(t, "temp", value=1.0 + k),
            _row(t, "NO3", value=10.0 * (1 + 1e-4 * k)),
        ]
    )
    records = h.checks()
    assert checks.verdict(records) == "pass"
    # every check, for every variable, is on record -- "checked and fine"
    for v in ("temp", "NO3"):
        for check in (
            "health.nonfinite",
            "health.range",
            "health.copy",
            "health.all_zero",
            "health.repeat",
        ):
            r = _by(records, check, v)
            assert r.level == "pass" and r.source == "run"
            assert r.when == "2012-01-01/2012-01-29"
    assert _by(records, "health.step", "NO3").level == "pass"


def test_nan_in_the_output_stops_and_names_its_worst_restart():
    h = _health(lambda k, t: [_row(t, "temp", n_nan=7 if k == 2 else 0)])
    r = _by(h.checks(), "health.nonfinite", "temp")
    assert r.level == "stop"
    assert r.value == 7
    assert r.where == {"time": "2012-01-15"}
    assert r.limit["section"] == "checks" and r.limit["name"] == "health.nonfinite"
    assert r.limit["basis"] and r.limit["from"] == "default"


def test_a_negative_concentration_reports_with_its_share_and_place():
    h = _health(lambda k, t: [_row(t, "NO3", n_neg=20 if k == 1 else 0)])
    r = _by(h.checks(), "health.range", "NO3")
    assert r.level == "report"
    assert r.value == pytest.approx(2.0)  # 20 of 1000 ocean cells, in percent
    assert r.limit["section"] == "ranges" and r.limit["name"] == "*"
    assert r.limit["from"] == "default" and r.limit["basis"]
    assert r.where == {"time": "2012-01-08", "lon": 238.0, "lat": 41.5, "depth": 16.0}


def test_a_share_under_the_threshold_is_a_pass_that_says_so():
    h = _health(lambda k, t: [_row(t, "NO3", n_neg=1 if k == 1 else 0)])
    r = _by(h.checks(), "health.range", "NO3")
    assert r.level == "pass"
    assert r.value == pytest.approx(0.1)
    assert "under its report limit" in r.message
    assert "0.1%" not in r.message.split("at worst")[1]


def test_a_field_with_no_finite_value_is_not_passed_on_anything_else():
    h = _health(lambda k, t: [_row(t, "PH", "2d", n_nan=1000, value=np.nan)])
    records = h.checks()
    assert _by(records, "health.nonfinite", "PH").level == "stop"
    for check in ("health.range", "health.copy", "health.all_zero", "health.repeat"):
        assert _by(records, check, "PH").level == checks.UNEVALUATED


def test_too_few_restarts_to_judge_a_step_is_unevaluated_not_pass():
    two = pd.DataFrame(
        [_row(t, "NO3", value=10.0 + k) for k, t in enumerate(TIMES[:2])]
    )
    r = _by(RunHealth("run", two).checks(), "health.step", "NO3")
    assert r.level == checks.UNEVALUATED
    assert "1 of the 3 pairs" in r.message


def test_the_stress_run_gives_one_record_per_problem_and_stops():
    h = stress_run()
    records = h.checks()
    assert checks.verdict(records) == "stop"
    hits = [r for r in records if r.level not in ("pass", checks.UNEVALUATED)]
    assert len(hits) == len(h.problems())
    assert h.checks() == records  # computed once


# -- the suite run ---------------------------------------------------------------------

INDEX = pd.date_range("2010-01-05", periods=10, freq="7D")


class _FakeHealth:
    """Stands in for RunHealth: one figure per draw and the records it was given."""

    def __init__(self, records):
        self.records = records

    def figures(self, draw):
        return [("", plt.figure())]

    def table(self):
        return pd.DataFrame({"x": [1]})

    def problems(self):
        return []

    def checks(self):
        return list(self.records)


@pytest.fixture
def fake_health(monkeypatch):
    """Install a stand-in ``run_health``; return the records each source gives."""
    by_source = {}
    calls = []

    def health(source, *, time=None, joins=None, cache=True, limits=None):
        calls.append(source)
        if source == "broken":
            raise OSError("cannot read the restarts")
        return _FakeHealth(by_source.get(source, []))

    module = types.ModuleType("ocean_metrics.run_health")
    module.health, module.HEALTH_DRAWS = health, HEALTH_DRAWS
    monkeypatch.setitem(sys.modules, "ocean_metrics.run_health", module)
    monkeypatch.setattr(
        "ocean_metrics.extrema._native_time_index", lambda source: INDEX
    )
    yield by_source, calls
    plt.close("all")


def _run(tmp_path, pages, **top):
    suite = {
        "name": "checks",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "defaults": {"test": "run"},
        "pages": pages,
        **top,
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.dump(suite))
    return run_suite(path)


def test_a_run_writes_checks_json_and_the_verdict_once_per_scan(tmp_path, fake_health):
    by_source, calls = fake_health
    by_source["run"] = [
        _record("pass", quantity="temp"),
        _record("report", id="health.range", quantity="NO3"),
    ]
    result = _run(
        tmp_path,
        [
            {"title": "Health summary", "health": {"draw": "summary"}},
            {"title": "Health integrity", "health": {"draw": "integrity"}},
        ],
    )
    assert calls == ["run"]
    assert result.exit_code == 0  # every page drew: the verdict does not change it
    assert result.verdict == "report"
    assert len(result.checks) == 2  # two pages, one scan: its records once
    written = json.loads(result.checks_file.read_text())
    assert written["complete"] is True
    assert written["verdict"] == "report"
    assert [r["quantity"] for r in written["checks"]] == ["NO3", "temp"]
    manifest = json.loads(result.manifest.read_text())
    assert manifest["limits"]["file"] is None and manifest["limits"]["sha256"] is None
    assert manifest["limits"]["default_sha256"]
    assert (result.report_dir / "run.log").read_text().count("verdict: report") == 1


def test_a_check_page_that_fails_is_unevaluated_never_a_pass(tmp_path, fake_health):
    by_source, _ = fake_health
    by_source["run"] = [_record("pass")]
    result = _run(
        tmp_path,
        [
            {"title": "Good", "health": {"draw": "summary"}},
            {"title": "Bad", "health": {"source": "broken", "draw": "summary"}},
            {"title": "Bad again", "health": {"source": "broken", "draw": "inventory"}},
        ],
    )
    assert result.exit_code == 4  # a page failed
    assert result.verdict == checks.UNEVALUATED
    bad = [r for r in result.checks if r.level == checks.UNEVALUATED]
    assert len(bad) == 1  # one scan failed, however many of its pages
    assert bad[0].id == "health.page" and bad[0].source == "broken"
    assert bad[0].cause == checks.FAULT
    assert "cannot read the restarts" in bad[0].message


def test_a_check_page_skipped_before_drawing_is_unevaluated(
    tmp_path, fake_health, monkeypatch
):
    def unreadable(source):
        raise KeyError(source)

    # the page's source cannot be read at expand time, so it is never built
    monkeypatch.setattr("ocean_metrics.extrema._native_time_index", unreadable)
    result = _run(tmp_path, [{"title": "H", "health": {"draw": "summary"}}])
    assert result.pages[0].status == "skipped"
    assert result.verdict == checks.UNEVALUATED
    assert [(r.id, r.cause) for r in result.checks] == [("health.page", checks.FAULT)]


def test_a_scan_whose_records_fail_is_unevaluated_and_still_draws(
    tmp_path, fake_health
):
    by_source, _ = fake_health

    class Broken(list):
        def __iter__(self):
            raise RuntimeError("a bug in checks()")

    by_source["run"] = Broken()
    with pytest.warns(UserWarning, match="no check records"):
        result = _run(tmp_path, [{"title": "H", "health": {"draw": "summary"}}])
    assert result.pages[0].status == "ok"  # the figures did not pay for it
    (record,) = result.checks
    assert record.level == checks.UNEVALUATED and "a bug in checks()" in record.message


def test_a_run_that_fails_early_leaves_no_old_verdict(tmp_path, fake_health):
    by_source, _ = fake_health
    by_source["run"] = [_record("pass")]
    page = {"title": "H", "health": {"draw": "summary"}}
    first = _run(tmp_path, [page])
    assert json.loads(first.checks_file.read_text())["verdict"] == "pass"
    # the same suite, now broken where it expands: no report is drawn at all
    with pytest.raises(ValueError, match="placeholder"):
        _run(tmp_path, [page, {"title": "{nope}", "health": {"draw": "summary"}}])
    assert not first.checks_file.exists()


def test_a_suite_that_does_not_load_leaves_no_old_verdict(tmp_path, fake_health):
    by_source, _ = fake_health
    by_source["run"] = [_record("pass")]
    first = _run(tmp_path, [{"title": "H", "health": {"draw": "summary"}}])
    assert first.checks_file.exists()
    with pytest.raises(ValueError, match="no_such_key"):
        _run(
            tmp_path,
            [{"title": "H", "health": {"draw": "summary"}}],
            no_such_key=True,
        )
    assert not first.checks_file.exists()


def test_a_run_that_dies_partway_keeps_what_it_found(
    tmp_path, fake_health, monkeypatch
):
    from ocean_metrics.suites import report

    by_source, _ = fake_health
    unjudged = _record(None, id="health.log_pattern", value=7)
    by_source["run"] = [_record("stop", id="health.nonfinite"), unjudged]
    limits = tmp_path / "limits.yaml"
    limits.write_text("checks: {health.log_pattern: {report: {above: 0}, basis: b}}")
    calls = {"n": 0}
    emit = report.PdfReport.emit

    def emit_once(self, *a, **k):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("disk full")
        return emit(self, *a, **k)

    monkeypatch.setattr(report.PdfReport, "emit", emit_once)
    pages = [
        {"title": "Found", "health": {"draw": "summary"}},
        {"title": "Dies", "health": {"draw": "integrity"}},
    ]
    with pytest.raises(RuntimeError, match="disk full"):
        _run(tmp_path, pages, limits=str(limits))
    written = json.loads((tmp_path / "out" / "checks" / "checks.json").read_text())
    assert written["complete"] is False and written["verdict"] is None
    assert [r["level"] for r in written["checks"]] == ["stop", "report"]
    assert written["checks"][1]["limit"]["name"] == "health.log_pattern"


def test_a_scans_records_are_judged_by_the_limits_file(tmp_path, fake_health):
    # a scan judges most of its records itself; one it leaves open is judged here
    by_source, _ = fake_health
    by_source["run"] = [
        _record(None, id="health.log_pattern", value=7),
        _record(None, id="health.other", value=7),
    ]
    limits = tmp_path / "limits.yaml"
    limits.write_text("checks: {health.log_pattern: {stop: {above: 0}, basis: b}}")
    page = {"title": "H", "health": {"draw": "summary"}}
    result = _run(tmp_path, [page], limits=str(limits))
    assert [r.level for r in result.checks] == ["stop", checks.UNEVALUATED]
    assert result.verdict == "stop"


def test_a_suite_without_check_pages_has_no_verdict(tmp_path, fake_health):
    result = _run(tmp_path, [{"title": "Notes", "section": "text"}])
    assert result.verdict is None
    assert json.loads(result.checks_file.read_text())["verdict"] is None


def test_checks_json_is_cleared_with_the_reports_own_files():
    assert "checks.json" in _REPORT_ARTIFACTS


# -- why a record is unevaluated -------------------------------------------------------


@pytest.mark.parametrize("level", ["pass", "info", "report", "stop", None])
def test_only_an_unevaluated_record_has_a_cause(level):
    with pytest.raises(ValidationError, match="is only for an 'unevaluated'"):
        _record(level, cause=checks.NOT_DUE)


@pytest.mark.parametrize(
    ("level", "becomes"), [("unevaluated", "unevaluated"), ("stop", "stop")]
)
def test_a_value_that_is_nan_drops_the_cause(level, becomes):
    record = _record(level, value=float("nan"), cause=checks.NOT_DUE)
    assert (record.level, record.cause) == (becomes, None)


def test_the_stand_in_of_a_record_that_is_not_json_keeps_its_cause():
    record = _record("unevaluated", cause=checks.NOT_DUE, where={"at": object()})
    stand_in = checks.writable(record)
    assert stand_in.message.startswith("this record could not be written")
    assert stand_in.cause == checks.NOT_DUE
    stopped = checks.writable(_record("stop", where={"at": object()}))
    assert (stopped.level, stopped.cause) == ("stop", None)


@pytest.mark.parametrize(
    ("cause", "start"),
    [
        (checks.NOT_DUE, "UNEVALUATED (not yet due) x.y "),
        (checks.FAULT, "UNEVALUATED (fault) x.y "),
        (None, "UNEVALUATED x.y "),
    ],
)
def test_describe_says_the_cause(cause, start):
    assert checks.describe(_record("unevaluated", cause=cause)).startswith(start)


def test_causes_add_no_level_count_or_verdict_word(tmp_path):
    path = tmp_path / "checks.json"
    records = [_record("pass"), _record("unevaluated", cause=checks.FAULT)]
    checks.write(path, records, verdict=checks.verdict(records), limits=None)
    got = json.loads(path.read_text())
    assert got["verdict"] == "unevaluated"
    assert list(got["counts"]) == list(checks.VERDICT_ORDER)
    assert [(r["level"], r["cause"]) for r in got["checks"]] == [
        ("unevaluated", "fault"),
        ("pass", None),
    ]


def test_a_scan_that_gives_no_records_is_a_fault(tmp_path, fake_health):
    result = _run(tmp_path, [{"title": "H", "health": {"draw": "summary"}}])
    (record,) = result.checks
    assert (record.id, record.cause) == ("health.page", checks.FAULT)
    assert "gave no check records" in record.message
    assert result.verdict == checks.UNEVALUATED


def _no3(*values):
    return RunHealth(
        "run",
        pd.DataFrame([_row(t, "NO3", value=v) for t, v in zip(TIMES, values)]),
    )


def test_two_restarts_are_not_due_and_say_what_is_needed():
    r = _by(_no3(10.0, 11.0).checks(), "health.step", "NO3")
    assert (r.level, r.cause) == (checks.UNEVALUATED, checks.NOT_DUE)
    assert r.message == (
        "NO3 has 1 of the 3 pairs of adjacent restarts that a sudden step is judged "
        "from (2 restarts; 4 are needed)."
    )


def test_a_series_without_a_value_at_every_restart_is_not_merely_not_due():
    r = _by(_no3(10.0, np.nan).checks(), "health.step", "NO3")
    assert (r.level, r.cause) == (checks.UNEVALUATED, None)
    assert "too few" in r.message


@pytest.mark.parametrize(
    ("level", "cause", "kept"),
    [
        ("unevaluated", checks.FAULT, checks.FAULT),
        ("unevaluated", checks.NOT_DUE, None),
        ("stop", checks.FAULT, None),
    ],
)
def test_a_value_that_is_nan_drops_only_not_due(level, cause, kept):
    assert _record(level, value=float("nan"), cause=cause).cause == kept


def test_a_write_that_fails_partway_leaves_the_file_before_it_whole(
    tmp_path, monkeypatch
):
    path = tmp_path / "checks.json"
    checks.write(path, [_record("pass")], verdict="pass", limits=None)
    before = path.read_text()
    write_text = Path.write_text

    def half(self, text, **kwargs):
        write_text(self, text[: len(text) // 2], **kwargs)
        raise OSError("no space left")

    monkeypatch.setattr(Path, "write_text", half)
    with pytest.raises(OSError, match="no space"):
        checks.write(path, [_record("stop")], verdict="stop", limits=None)
    assert path.read_text() == before
    assert list(tmp_path.iterdir()) == [path]
