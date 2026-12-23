"""Limits as data: the limits model, and a real health scan judged by a site file.

The scan tests use the tiny synthetic ROMS run of ``tests.test_run_health`` with its
bottom depth changed (25 m on one side, 15 m on the other) and one planted cell, and
Halifax's D41 limit for temperature: below -2 stops only over water deeper than 20 m.
"""

from __future__ import annotations

import re
import textwrap

import numpy as np
import pandas as pd
import pytest

from ocean_metrics import checks, run_health
from ocean_metrics.limits import DEFAULT_FILE, load
from ocean_metrics.run_health import RunHealth, health
from tests import test_run_health as trh

D41 = """
    ranges:
      temp:
        report: {below: -2.0, above: 25.0}
        stop:
          - {below: -2.0, where: {bottom_deeper_than: 20}}
          - {below: -3.0}
          - {above: 25.0}
        basis: "D41"
"""


def _site(tmp_path, text, name="site.yaml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text))
    return path


# -- the model ----------------------------------------------------------------------


def test_a_site_file_replaces_only_the_entries_it_names(tmp_path):
    path = _site(tmp_path, D41)
    limits, default = load(path), load()

    assert limits.range_for("temp")[1].stop and not default.range_for("temp")[1].stop
    assert limits.range_for("salt") == default.range_for("salt")
    assert limits.checks == default.checks and limits.rivers == default.rivers
    assert limits.describe("ranges", "temp")["from"] == str(path.resolve())
    assert limits.describe("ranges", "salt")["from"] == "default"
    assert limits.describe("ranges", "temp")["basis"] == "D41"
    assert limits.info()["file"] == str(path.resolve())
    assert load().info()["file"] is None and DEFAULT_FILE.exists()


def test_a_level_is_one_rule_or_a_list(tmp_path):
    path = _site(
        tmp_path,
        """
        ranges:
          temp:
            report: {below: -2.0}
            stop: [{below: -3.0}, {above: 30.0}]
            basis: x
        """,
    )
    temp = load(path).range_for("temp")[1]
    assert [level for level, _ in temp.rules()] == ["report", "stop", "stop"]
    assert temp.level(-2.5) == "report" and temp.level(-3.5) == "stop"
    assert temp.level(31.0) == "stop" and temp.level(5.0) == "pass"


@pytest.mark.parametrize("text", ["", "# no limits yet\n", "---\n"])
def test_an_empty_limits_file_is_not_the_defaults(tmp_path, text):
    path = _site(tmp_path, text, name="mysite.yaml")
    with pytest.raises(ValueError, match=r"mysite\.yaml is empty"):
        load(path)


@pytest.mark.parametrize(
    "text",
    [
        "weather: {x: 1}",  # an unknown section
        "ranges: {temp: {report: {share_pct: 1}, basis: x}}",  # a rule bounding nothing
        "ranges: {temp: {report: {below: 5, above: 1}, basis: x}}",  # below > above
        "checks: {health.copy: {report: {above: 0, where: "
        "{bottom_deeper_than: 5}}, basis: x}}",  # where: outside the ranges
        "ranges: {temp: {report: {below: 0}}}",  # no basis
        "ranges: {pH: {report: {below: 6}, missing_value: .nan, basis: x}}",  # NaN
        "rivers: {NO3: {report: {below: 0}, missing_value: 0, basis: x}}",  # not cells
        "checks: {health.copy: {report: {above: 0}, missing_value: 0, basis: x}}",
        "ranges: {'*': {report: {below: 0}, missing_value: 0, basis: x}}",  # all
    ],
)
def test_a_bad_limits_file_is_an_error_that_names_it(tmp_path, text):
    path = _site(tmp_path, text, name="mysite.yaml")
    with pytest.raises(ValueError, match=re.escape("mysite.yaml")):
        load(path)


# -- a real scan, judged by a site file ---------------------------------------------


@pytest.fixture
def plant(tmp_path, isolated_catalogs, monkeypatch):
    """Return ``write(xi, value)``: the synthetic run, one cell of ``temp`` planted.

    Bottom depth is 25 m for ``xi`` under 5 and 15 m from there on; the cell is the
    surface of ``(eta 4, xi)`` at the second restart.
    """
    bottom = np.where(np.arange(trh.NX) < 5, 25.0, 15.0)
    monkeypatch.setattr(trh, "BOTTOM", bottom)
    real = trh._fields
    state = {}

    def fields(i, shift):
        f = real(i, shift)
        if i == 1 and "xi" in state:
            f["temp"][-1, 4, state["xi"]] = state["value"]
        return f

    monkeypatch.setattr(trh, "_fields", fields)
    n = [0]

    def write(xi, value):
        state.update(xi=xi, value=value)
        n[0] += 1
        return trh.write_run(tmp_path / f"run{n[0]}", isolated_catalogs, steps=2)

    return write


def _range(result: RunHealth):
    (record,) = [
        r for r in result.checks() if r.id == "health.range" and r.quantity == "temp"
    ]
    return record


@pytest.mark.parametrize(
    "xi, value, level",
    [
        (2, -2.1, "stop"),  # 25 m deep: below -2 stops
        (7, -2.1, "report"),  # 15 m deep: the same value only reports
        (7, -3.1, "stop"),  # below -3 stops at any depth
    ],
)
def test_d41_known_answers_through_a_real_scan(tmp_path, plant, xi, value, level):
    limits = load(_site(tmp_path, D41))
    result = health(plant(xi, value), cache=False, limits=limits)

    record = _range(result)
    assert record.level == level
    assert record.limit["name"] == "temp" and record.limit["basis"] == "D41"
    assert record.value > 0
    assert record.where["time"] == "2011-02-28"
    # the planted cell is the extreme the record points at
    assert record.where["lon"] == pytest.approx(200.0 + xi)
    assert record.where["lat"] == pytest.approx(14.0)
    # the shipped limits only report below -2.5, at any depth
    default = _range(health(plant(xi, value), cache=False))
    assert default.level == ("report" if value < -2.5 else "pass")


def test_a_rule_needs_more_than_its_share_of_cells(tmp_path, plant):
    text = "ranges: {temp: {report: {below: -2.0, share_pct: 1.0}, basis: x}}"
    limits = load(_site(tmp_path, text))
    # one cell of 316 is 0.3%: under the 1% this rule allows
    assert _range(health(plant(2, -5.0), cache=False, limits=limits)).level == "pass"
    assert _range(health(plant(2, -5.0), cache=False)).level == "report"


# -- the cache ----------------------------------------------------------------------


def test_the_cache_is_keyed_by_the_rules_the_counts_came_from(
    tmp_path, plant, monkeypatch
):
    calls = []
    real = run_health._scan_step

    def counting(run, step, stamp, zeta):
        calls.append(stamp)
        return real(run, step, stamp, zeta)

    monkeypatch.setattr(run_health, "_scan_step", counting)
    nickname = plant(2, -2.1)
    site = load(_site(tmp_path, D41))

    default = health(nickname)
    assert len(calls) == 2
    health(nickname)  # the same limits: every step from the cache
    assert len(calls) == 2

    stopped = health(nickname, limits=site)  # other rules: counted again
    assert len(calls) == 4
    health(nickname, limits=site)
    assert len(calls) == 4
    assert _range(default).level == "pass" and _range(stopped).level == "stop"
    assert (
        default.steps["rule_counts"].tolist() != stopped.steps["rule_counts"].tolist()
    )


# -- the checks section ---------------------------------------------------------------


def test_a_checks_entry_in_a_site_file_changes_a_built_in_level(tmp_path, plant):
    nickname = plant(2, np.nan)
    softer = load(
        _site(
            tmp_path,
            "checks: {health.nonfinite: {report: {above: 0}, basis: 'a site'}}",
        )
    )

    def nonfinite(limits):
        result = health(nickname, cache=False, limits=limits)
        (record,) = [
            r
            for r in result.checks()
            if r.id == "health.nonfinite" and r.quantity == "temp"
        ]
        return record

    assert nonfinite(None).level == "stop" and nonfinite(None).value == 1
    soft = nonfinite(softer)
    assert soft.level == "report" and soft.limit["basis"] == "a site"


def test_the_step_check_needs_a_threshold_in_its_limit(tmp_path):
    # refused when the file loads, before any run is scanned
    site = _site(tmp_path, "checks: {health.step: {report: {below: 1}, basis: x}}")
    with pytest.raises(ValueError, match=r"health\.step: needs a rule with above"):
        load(site)


def test_a_table_counted_against_other_rules_is_an_error(tmp_path, plant):
    scanned = health(plant(2, -2.1), cache=False, limits=load(_site(tmp_path, D41)))
    other = RunHealth("x", scanned.steps)  # the default limits: one rule, not four
    with pytest.raises(ValueError, match="scan again"):
        other.problems()
    assert isinstance(other.steps, pd.DataFrame)


def test_a_boundary_layer_depth_is_judged_by_its_checks_entry(tmp_path):
    # hbls is outside its bound in 11 of 1000 ocean cells at one restart
    times = pd.date_range("2012-01-01", periods=4, freq="7D")
    rows = [
        trh._row(t, "hbls", "2d", n_bad=11 if k == 2 else 0, value=np.nan)
        for k, t in enumerate(times)
    ]
    steps = pd.DataFrame(rows, columns=list(run_health._COLUMNS))

    def level(limits):
        (r,) = [
            r
            for r in RunHealth("run", steps, limits=limits).checks()
            if r.id == "health.range"
        ]
        return r.level, r.limit["name"]

    assert level(load()) == ("report", "health.layer_depth")  # 1.1% > 0.1%
    site = _site(
        tmp_path,
        """
        checks:
          health.layer_depth: {stop: {above: 1.0}, basis: deeper than the water}
        """,
    )
    assert level(load(site)) == ("stop", "health.layer_depth")


# -- review fixes: what the counts and the cache depend on ------------------------------


def _counting(monkeypatch):
    calls = []
    real = run_health._scan_step

    def counting(run, step, stamp, zeta):
        calls.append(stamp)
        return real(run, step, stamp, zeta)

    monkeypatch.setattr(run_health, "_scan_step", counting)
    return calls


def test_a_where_rule_recounts_when_the_bottom_depth_changes(
    tmp_path, plant, monkeypatch
):
    calls = _counting(monkeypatch)
    nickname = plant(7, -2.1)  # a cell over 15 m of water
    site = load(_site(tmp_path, D41))
    assert _range(health(nickname, limits=site)).level == "report"
    health(nickname)  # the defaults: no where: rule
    assert len(calls) == 4
    real = run_health._open_run

    def corrected(ds, meta):  # the grid's h corrected in place: 10 m deeper
        run = real(ds, meta)
        run.h = run.h + 10.0
        return run

    monkeypatch.setattr(run_health, "_open_run", corrected)
    assert _range(health(nickname, limits=site)).level == "stop"  # counted again
    assert len(calls) == 6
    health(nickname)  # no rule counts by depth: the cached steps still serve
    assert len(calls) == 6


def test_a_new_basis_or_share_rejudges_without_a_rescan(tmp_path, plant, monkeypatch):
    calls = _counting(monkeypatch)
    nickname = plant(2, -5.0)
    first = "ranges: {temp: {report: {below: -2.0}, basis: one}}"
    second = "ranges: {temp: {report: {below: -2.0, share_pct: 1.0}, basis: two}}"
    assert _range(health(nickname, limits=_site(tmp_path, first))).level == "report"
    assert len(calls) == 2
    again = health(nickname, limits=load(_site(tmp_path, second, "two.yaml")))
    assert len(calls) == 2  # the same bounds: the cached counts, judged anew
    assert _range(again).level == "pass"  # one cell is under 1%


def test_a_stop_only_rule_shows_its_cells_in_the_table(tmp_path, plant):
    text = "ranges: {temp: {stop: {below: -2.0}, basis: x}}"
    result = health(plant(2, -2.1), cache=False, limits=_site(tmp_path, text))
    row = result.table().set_index("variable").loc["temp"]
    assert row["worst_pct_bad"] > 0
    assert _range(result).level == "stop"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("ranges: {t: {report: {below: .nan}, basis: b}}", "finite"),
        ("ranges: {t: {report: {above: .inf}, basis: b}}", "finite"),
        ("ranges: {t: {report: {below: 0, share_pct: .inf}, basis: b}}", "share_pct"),
        ("ranges: {t: {report: {below: 0, share_pct: 150}, basis: b}}", "share_pct"),
        ("ranges: {t: {report: {below: 0, share_pct: 100}, basis: b}}", "never apply"),
        ("ranges: {temp_south: {report: {below: 0}, basis: b}}", "name it 'temp'"),
        ("checks: {health.range: {report: {above: 0}, basis: b}}", "ranges"),
        ("checks: {rivers.range: {report: {above: 0}, basis: b}}", "ranges"),
    ],
)
def test_a_site_file_that_could_never_apply_is_refused(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        load(_site(tmp_path, text))


def test_the_limits_never_make_an_unevaluated_record_a_pass(tmp_path):
    from ocean_metrics.checks import CheckRecord, judge

    site = load(_site(tmp_path, "checks: {p.x: {report: {above: 5}, basis: b}}"))
    said = CheckRecord(
        id="p.x", source="s", quantity="q", value=3.0, level="unevaluated", message="m"
    )
    assert judge(said, site).level == "unevaluated"
    measured = said.model_copy(update={"level": None})
    assert judge(measured, site).level == "pass"
    assert judge(measured.model_copy(update={"value": 7.0}), site).level == "report"


def test_a_limits_file_path_is_taken_where_limits_are(tmp_path, plant):
    path = _site(tmp_path, D41)
    assert _range(health(plant(2, -2.1), cache=False, limits=path)).level == "stop"
    assert _range(health(plant(2, -2.1), cache=False, limits=str(path))).level == "stop"


def test_the_shared_evaluator_picks_the_most_severe_applying_rule():
    from ocean_metrics.limits import Limit, count_cells

    limit = Limit.model_validate(
        {
            "report": {"below": -2.0},
            "stop": [
                {"below": -2.0, "where": {"bottom_deeper_than": 20}},
                {"below": -3.0},
            ],
            "basis": "b",
        }
    )
    x = np.array([[-2.1, -2.1, 0.0, 0.0]])
    h = np.array([[25.0, 15.0, 25.0, 15.0]])
    counts, n_bad = count_cells(limit.rules(), x, np.isfinite(x), h)
    assert counts.tolist() == [[2, 4], [1, 2], [0, 4]]  # report, deep stop, -3 stop
    assert n_bad == 2
    v = limit.evaluate([counts])
    assert (v.level, v.rule.where.bottom_deeper_than, v.share) == ("stop", 20.0, 50.0)
    # no h: the deep rule counts nothing; the report still applies
    counts, _ = count_cells(limit.rules(), x, np.isfinite(x), None)
    assert counts.tolist() == [[2, 4], [0, 0], [0, 4]]
    assert limit.evaluate([counts]).level == "report"


# -- signed quantities: an entry of their own, not the concentration rule --------------


@pytest.mark.parametrize(
    "name",
    [
        # what C-Star's smoke test on ucla-roms 0.17.1 output judged as concentrations
        *("w", "FG_CO2", "FG_ALT_CO2"),
        # and others ucla-roms, MARBL or a tidal file hold, one of each kind
        *("rho", "AOU", "DpCO2", "Jint_Ctot", "DIC_RESTORE_TEND", "ALK_source"),
        *("ssh_Re", "u_Im", "sustr", "shflx", "swflx", "insitu_temp", "sst", "tair"),
    ],
)
def test_a_signed_quantity_has_its_own_entry(name):
    entry, limit = load().range_for(name)
    assert entry == name
    below, above = limit.report_bounds()
    assert below < 0 < above and limit.basis


def test_signed_quantities_pass_and_a_concentration_still_reports(
    tmp_path, isolated_catalogs, monkeypatch
):
    real = trh._fields

    def fields(i, shift):
        f = real(i, shift)
        half = np.where(np.arange(trh.NX) % 2, -1.0, 1.0) * np.ones_like(f["temp"])
        f["w"] = 1e-3 * half  # down in half the columns, up in the rest
        f["AOU"] = 20.0 * half  # supersaturated in half
        f["DOC"] = 10.0 * half  # a concentration: negative is a problem
        f["fs_qd"] = -half  # the implicit free surface's solver state: not scanned
        return f

    monkeypatch.setattr(trh, "_fields", fields)
    result = health(trh.write_run(tmp_path / "run", isolated_catalogs, steps=2))

    ranges = {r.quantity: r for r in result.checks() if r.id == "health.range"}
    for name in ("w", "AOU"):
        assert (ranges[name].level, ranges[name].limit["name"]) == ("pass", name)
    assert (ranges["DOC"].level, ranges["DOC"].limit["name"]) == ("report", "*")
    assert [p["variable"] for p in result.problems() if p["kind"] == "negative"] == [
        "DOC"
    ]
    assert "fs_qd" not in set(result.steps["variable"])
    # the summary counts as tracers what its limits judge as concentrations: the
    # fixture's 11 and DOC, not temp, salt, the velocities, zeta, w or AOU
    (row,) = [
        r for r in result._summary_rows(5, 3) if r[0] == "Negative concentrations"
    ]
    assert row[1].startswith("1 of 12 tracers")


# -- a boundary-layer depth: bounded by the water around its cell, not under it ---------


@pytest.fixture
def layer_run(tmp_path, isolated_catalogs, monkeypatch):
    """Return ``write(xi, value, zeta, bottom)``: the synthetic run with a 10 m ``hbls``.

    Bottom depth is ``bottom``, by default 25 m for ``xi`` under 5 and 15 m from there
    on; ``hbls`` is ``value`` at ``(eta 4, xi)`` at the second restart, and ``zeta``
    everywhere.
    """
    import xarray as xr

    real = trh._write_restart
    state = {}

    def write_restart(path, i, no3_shift=0.0):
        real(path, i, no3_shift)
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        hbls = np.full((1, trh.NY, trh.NX), 10.0)
        if i == 1:
            hbls[0, 4, state["xi"]] = state["value"]
        ds["hbls"] = (("time", "eta_rho", "xi_rho"), hbls)
        ds["zeta"] = ds["zeta"] + state["zeta"]
        ds.to_netcdf(path, unlimited_dims=["time"])

    monkeypatch.setattr(trh, "_write_restart", write_restart)

    def write(xi, value, zeta=0.0, bottom=None):
        if bottom is None:
            bottom = np.where(np.arange(trh.NX) < 5, 25.0, 15.0)
        monkeypatch.setattr(trh, "BOTTOM", bottom)
        state.update(xi=xi, value=value, zeta=zeta)
        return trh.write_run(tmp_path / "run", isolated_catalogs, steps=2)

    return write


def _layer(result: RunHealth):
    (record,) = [
        r for r in result.checks() if r.id == "health.range" and r.quantity == "hbls"
    ]
    assert record.limit["name"] == "health.layer_depth"
    return record


@pytest.mark.parametrize(
    "xi, value, zeta, level",
    [
        (5, 20.0, 0.0, "pass"),  # 15 m deep, beside 25 m water: KPP's smoothing
        (8, 20.0, 0.0, "report"),  # 15 m deep, and so is every neighbor
        (8, 16.5, 2.0, "pass"),  # within the 17 m column the free surface makes
        (8, -1.0, 0.0, "report"),  # never negative
        (8, 15.1, 0.0, "pass"),  # within 1% of the 15 m column: rounding
        (8, 15.3, 0.0, "report"),  # 2% past it
    ],
)
def test_a_boundary_layer_depth_is_bounded_by_the_deepest_water_around_it(
    layer_run, xi, value, zeta, level
):
    assert _layer(health(layer_run(xi, value, zeta), cache=False)).level == level


def _deep_at(*cells):
    """Return a 15 m bottom, 25 m deep at ``cells`` (``(eta, xi)`` pairs)."""
    bottom = np.full((trh.NY, trh.NX), 15.0)
    for cell in cells:
        bottom[cell] = 25.0
    return bottom


@pytest.mark.parametrize(
    "xi, deep, level",
    [
        (4, (3, 3), "pass"),  # the deeper water is a diagonal neighbor
        (4, (4, 2), "report"),  # two cells away: not a neighbor
        # the edge cell holds its inward neighbor's value, smoothed over water two
        # cells in: the edge takes that neighbor's bound
        (0, (4, 2), "pass"),
    ],
)
def test_a_boundary_layer_depth_is_bounded_by_its_eight_neighbors_and_at_an_edge(
    layer_run, xi, deep, level
):
    nickname = layer_run(xi, 20.0, bottom=_deep_at(deep))
    assert _layer(health(nickname, cache=False)).level == level


def test_a_boundary_layer_depth_recounts_when_the_bottom_depth_changes(
    layer_run, monkeypatch
):
    calls = _counting(monkeypatch)
    nickname = layer_run(8, 20.0)  # 15 m deep, every neighbor too: past its bound
    assert _layer(health(nickname)).level == "report"
    assert len(calls) == 2
    real = run_health._open_run

    def corrected(ds, meta):  # the grid's h corrected in place: 10 m deeper
        run = real(ds, meta)
        run.h = run.h + 10.0
        return run

    monkeypatch.setattr(run_health, "_open_run", corrected)
    assert _layer(health(nickname)).level == "pass"  # counted again, not cached
    assert len(calls) == 4

    def masked(ds, meta):  # and the mask: the deeper columns made land
        run = corrected(ds, meta)
        run.mask[:, :5] = False
        return run

    monkeypatch.setattr(run_health, "_open_run", masked)
    health(nickname)
    assert len(calls) == 6


# -- a value that means "not computed": MARBL's pH 0 -----------------------------------

#: The synthetic run's ocean cells on the domain's edge ring, a level: 2 x 10 + 2 x 6.
RING = 32
#: And off it: the 6 x 8 inside, less the one land cell.
INSIDE = 47


@pytest.fixture
def ph_run(tmp_path, isolated_catalogs, monkeypatch):
    """Return ``write(edit=None)``: the synthetic run with MARBL's pH fields.

    ``MARBL_PH_3D`` is 8 inside and 0 on the domain's edge ring, where MARBL does not
    compute; ``MARBL_ABIO_PH_SURF`` is 0 everywhere (the abiotic system off).
    ``edit(ph)`` changes ``MARBL_PH_3D`` at the second restart, or at every one.
    """
    real = trh._fields
    state = {}

    def fields(i, shift):
        f = real(i, shift)
        ph = np.full_like(f["temp"], 8.0)
        ph[:, 0, :] = ph[:, -1, :] = ph[:, :, 0] = ph[:, :, -1] = 0.0
        if state["edit"] is not None and (i == 1 or state["every"]):
            state["edit"](ph)
        f["MARBL_PH_3D"] = ph
        f["MARBL_ABIO_PH_SURF"] = np.zeros_like(f["temp"])
        return f

    monkeypatch.setattr(trh, "_fields", fields)
    n = [0]

    def write(edit=None, every=False):
        state.update(edit=edit, every=every)
        n[0] += 1
        return trh.write_run(tmp_path / f"run{n[0]}", isolated_catalogs, steps=2)

    return write


def _of(result: RunHealth, quantity: str) -> dict:
    records = [r for r in result.checks() if r.quantity == quantity]
    by_id = {r.id: r for r in records}
    assert len(by_id) == len(records)
    return by_id


def test_ph_zero_on_the_edge_ring_is_not_counted(ph_run):
    result = health(ph_run(), cache=False)

    ph = _of(result, "MARBL_PH_3D")
    assert (ph["health.range"].level, ph["health.range"].limit["name"]) == (
        "pass",
        "pH",
    )
    # left out, not taken for NaN or Inf, nor for zeros
    assert (ph["health.nonfinite"].level, ph["health.nonfinite"].value) == ("pass", 0)
    assert ph["health.all_zero"].level == "pass"
    computed = ph["health.not_computed"]
    assert (computed.level, computed.value) == ("pass", 0)
    assert f"at most {trh.NS * RING} cells on the ring hold 0" in computed.message
    row = result.table().set_index("variable").loc["MARBL_PH_3D"]
    assert (row["min"], row["n_missing"], row["n_nonfinite"]) == (8.0, trh.NS * RING, 0)
    assert "not computed" not in row["flags"]  # the ring alone is what MARBL does


def test_a_ph_out_of_range_among_the_computed_cells_still_reports(ph_run):
    def planted(ph):
        ph[-1, 4, 5] = 5.0

    ph = _of(health(ph_run(planted), cache=False), "MARBL_PH_3D")
    # one cell of the computed ones: the edge ring is not in the share
    assert ph["health.range"].level == "report"
    assert ph["health.range"].value == pytest.approx(100.0 / (trh.NS * INSIDE))


def _hole(ph):
    ph[:, 3:5, 5:7] = 0.0  # a 2 x 2 tile MARBL did not run, every level


def _blank(ph):
    ph[:] = 0.0  # a whole restart not computed


@pytest.mark.parametrize("edit, share", [(_hole, 400.0 / INSIDE), (_blank, 100.0)])
def test_ph_zero_off_the_edge_ring_reports_as_not_computed(ph_run, edit, share):
    result = health(ph_run(edit), cache=False)

    ph = _of(result, "MARBL_PH_3D")
    record = ph["health.not_computed"]
    assert (record.level, record.value) == ("report", pytest.approx(share))
    assert record.limit["name"] == "health.not_computed"
    assert "health.never_computed" not in ph  # computed in the other restart
    assert ph["health.range"].level == "pass"  # left out, not out of range
    flags = result.table().set_index("variable").loc["MARBL_PH_3D", "flags"]
    assert "not computed" in flags


def test_nan_beside_the_ring_is_non_finite_not_uncomputed(ph_run):
    def blown_up(ph):
        ph[:, 1:-1, 1:-1] = np.nan

    # NaN inside, MARBL's 0 on the ring, in every restart: a blow-up, not a field off
    ph = _of(health(ph_run(blown_up, every=True), cache=False), "MARBL_PH_3D")
    assert ph["health.nonfinite"].level == "stop"
    assert "health.never_computed" not in ph
    record = ph["health.not_computed"]
    assert (record.level, record.value) == ("pass", 0)


def test_a_field_never_computed_is_said_so_once_and_judged_no_further(ph_run):
    result = health(ph_run(), cache=False)

    abio = _of(result, "MARBL_ABIO_PH_SURF")
    assert sorted(abio) == ["health.never_computed", "health.nonfinite"]
    assert abio["health.nonfinite"].level == "pass"
    record = abio["health.never_computed"]
    assert (record.level, record.value) == ("info", 2)
    assert record.limit["name"] == "health.never_computed"
    assert "in every ocean cell of every restart" in record.message
    assert not [p for p in result.problems() if p["variable"] == "MARBL_ABIO_PH_SURF"]
    flags = result.table().set_index("variable").loc["MARBL_ABIO_PH_SURF", "flags"]
    assert flags == "not computed"


def test_a_changed_missing_value_recounts(tmp_path, ph_run, monkeypatch):
    calls = _counting(monkeypatch)
    nickname = ph_run()
    assert _of(health(nickname), "MARBL_PH_3D")["health.range"].level == "pass"
    assert len(calls) == 2
    every_zero_counts = _site(
        tmp_path,
        "ranges: {pH: {report: {below: 6.5, above: 9.0, share_pct: 0.1}, basis: x}}",
    )
    counted = health(nickname, limits=load(every_zero_counts))
    assert len(calls) == 4  # counted again, not served from the cache
    assert _of(counted, "MARBL_PH_3D")["health.range"].level == "report"


def test_a_missing_value_matches_to_single_precision():
    from ocean_metrics.limits import computed_cells

    fill = 1.0e20
    x = np.array([[fill, float(np.float32(fill)), 3.0, 0.0]])  # float64; float32-held
    fin, missing = computed_cells(x, np.ones_like(x, dtype=bool), fill)
    assert fin.tolist() == [[False, False, True, True]]
    assert missing.n == 2
    _, zero = computed_cells(np.array([[0.0, 1e-30, -0.0]]), np.ones((1, 3), bool), 0.0)
    assert zero.n == 2  # 0 is exact: a tiny value is a value


# -- patterns --------------------------------------------------------------------------

PATTERNS = """
checks:
  a.b.*:
    report: {above: 1}
    basis: the default
  a.b.c.*:
    report: {above: 2}
    basis: the longer
  a.b.own:
    report: {above: 3}
    basis: its own
  health.*:
    stop: {above: 0}
    basis: broad
"""


def _record(id_, value=5.0, level=None):
    return checks.CheckRecord(
        id=id_, source="s", quantity="q", value=value, level=level, message="m"
    )


@pytest.mark.parametrize(
    ("id_", "name", "level"),
    [
        ("a.b.x", "a.b.*", "report"),
        ("a.b.x.y", "a.b.*", "report"),
        ("a.b.c.x", "a.b.c.*", "report"),
        ("a.b.own", "a.b.own", "report"),
        ("a.bx", None, None),  # the dot before the star is part of the start
        ("a.b", None, None),
    ],
)
def test_the_longest_pattern_judges_an_id_without_its_own_entry(
    tmp_path, id_, name, level
):
    site = load(_site(tmp_path, PATTERNS))
    assert site.check_name(id_) == name
    judged = checks.judge(_record(id_), site)
    if name is None:
        assert judged.level == checks.UNEVALUATED
        assert judged.limit is None
    else:
        assert judged.level == level
        assert judged.limit["name"] == name
        assert judged.limit["from"].endswith("site.yaml")
        assert site.describe("checks", id_) == judged.limit


def test_a_pattern_that_judged_is_used_and_an_exact_default_wins(tmp_path):
    site = load(_site(tmp_path, PATTERNS))
    assert "checks: a.b.*" in site.unused()
    checks.judge(_record("a.b.x"), site)
    assert "checks: a.b.*" not in site.unused()
    assert "checks: a.b.c.*" in site.unused()
    # the shipped entry of an exact id is not overridden by a site's pattern
    assert checks.judge(_record("health.nonfinite", 0), site).level == "pass"


@pytest.mark.parametrize("id_", ["health.range", "rivers.page", "check.page"])
def test_a_pattern_never_judges_what_no_entry_may(tmp_path, id_):
    site = load(_site(tmp_path, PATTERNS))
    assert site.check_for(id_) is None
    assert checks.judge(_record(id_, level="info"), site).level == "info"


@pytest.mark.parametrize("name", ["*", ".*", "a*", "a.*.b", "a.*.*", "*.b"])
def test_a_star_anywhere_else_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match="star"):
        load(
            _site(
                tmp_path, f'checks:\n  "{name}": {{report: {{above: 0}}, basis: b}}\n'
            )
        )
