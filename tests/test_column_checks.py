"""Tests of :mod:`ocean_metrics.column_checks` on a made-up box.

The box is 100 m deep with 7 uneven levels and 4 x 4 wet cells. ``hc`` is 100 m, the
depth, and ``Cs`` is ``sigma``, so the interfaces are at ``zeta + (zeta + h) * sigma``.
"""

from __future__ import annotations

import json
import math
import textwrap

import netCDF4
import numpy as np
import pytest
import yaml

from ocean_metrics import build, sources
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED
from ocean_metrics.column_checks import free_convection
from ocean_metrics.config import RefreshSourceConfig
from ocean_metrics.suites.run import run_suite

D0 = 4383  # days from 2000-01-01 to 2012-01-01, the start
DAY = 86400.0
N = 4
INTERFACES = np.array([100.0, 70.0, 45.0, 30.0, 20.0, 12.0, 6.0, 0.0])  # depths
NZ = len(INTERFACES) - 1
# from the surface down, with the surface at rest
CENTERS = np.array([3.0, 9.0, 16.0, 25.0, 37.5, 57.5, 85.0])
THICK = np.array([6.0, 6.0, 8.0, 10.0, 15.0, 25.0, 30.0])
FALL = 0.1
START = 20.0 - FALL * CENTERS
FLUX, RHO0, CP = 100.0, 1000.0, 4000.0
# the temperature of the top three levels, by day; the fourth is 0.02 above its start
MIXED = {
    1: 19.0,
    2: 18.8,
    3: 18.6,
    4: 18.5,
    5: 18.45,
    6: 18.4,
    7: 18.35,
    8: 18.3,
}
HBLS = {n: 15.0 + n for n in MIXED}
RECORDS = (
    "convection.c",
    "convection.c_hbls",
    "convection.c_heat",
    "convection.apart",
    "convection.spread",
    "convection.heat",
)


def profile(n):
    """Return day ``n``'s temperature from the surface down."""
    temp = START.copy()
    temp[:3] = MIXED[n]
    temp[3] += 0.02
    return temp


def cube(column, ny=N, nx=N):
    """Return ``(levels, ny, nx)`` from a column listed from the surface down."""
    return np.broadcast_to(column[::-1, None, None], (NZ, ny, nx)).copy()


def expected(zeta=0.0, days=range(4, 9)):
    """Return the hand calculation of the single records, ``{id: value}``."""
    stretch = (100.0 + zeta) / 100.0
    depth, thick = CENTERS * stretch, THICK * stretch
    c, c_hbls, c_heat, ratio = [], [], [], []
    for n in days:
        temp = profile(n)
        t = (n - 0.5) * DAY
        scale = FALL * RHO0 * CP / (FLUX * t)
        here = np.interp(10.0, depth, temp)
        target = here - 0.02
        # the crossing is between the third and the fourth level
        part = (temp[2] - target) / (temp[2] - temp[3])
        h = depth[2] + part * (depth[3] - depth[2])
        c.append(h**2 * scale)
        c_hbls.append(HBLS[n] ** 2 * scale)
        lost = FLUX * t / (RHO0 * CP)
        gained = sum(max(temp[k] - START[k], 0.0) * thick[k] for k in range(NZ))
        g = gained / lost
        c_heat.append(2 * (math.sqrt(g) + math.sqrt(1 + g)) ** 2)
        ratio.append(sum((START - temp) * thick) / lost)
    means = [float(np.mean(x)) for x in (c, c_hbls, c_heat)]
    return dict(
        zip(
            RECORDS,
            [*means, max(means) - min(means), 0.0, float(np.mean(ratio))],
            strict=True,
        )
    )


def write_grid(path, N=N):
    index = np.arange(N, dtype=float)
    static = {
        "lon_rho": np.broadcast_to(10 + 0.01 * index, (N, N)),
        "lat_rho": np.broadcast_to(0.01 * index[:, None], (N, N)),
        "mask_rho": np.ones((N, N)),
        "h": np.full((N, N), 100.0),
    }
    sigma_w = -INTERFACES / 100.0
    sigma_r = (sigma_w[1:] + sigma_w[:-1]) / 2
    with netCDF4.Dataset(path, "w") as nc:
        for name, size in (("s_rho", NZ), ("s_w", NZ + 1), ("eta_rho", N)):
            nc.createDimension(name, size)
        nc.createDimension("xi_rho", N)
        nc.hc, nc.theta_s, nc.theta_b = 100.0, 5.0, 2.0
        for name, value in static.items():
            nc.createVariable(name, "f8", ("eta_rho", "xi_rho"))[:] = value
        for name, dim, value in (
            ("sigma_w", "s_w", sigma_w),
            ("Cs_w", "s_w", sigma_w),
            ("sigma_r", "s_rho", sigma_r),
            ("Cs_r", "s_rho", sigma_r),
        ):
            nc.createVariable(name, "f8", (dim,))[:] = value
    return path


def write_output(path, days, fields, late, over=0.0, windows="whole"):
    """Write daily means of days ``days`` (1 begins at the start), of ``fields``."""
    begin = (D0 + np.asarray(days, dtype=float) - 1 + late) * DAY
    end = (D0 + np.asarray(days, dtype=float) + over) * DAY
    with netCDF4.Dataset(path, "w") as nc:
        sizes = {"time": None, "s_rho": NZ, "eta_rho": N, "xi_rho": N}
        for name, size in sizes.items():
            nc.createDimension(name, size)
        times = [("ocean_time", (begin + end) / 2)]
        if windows == "fills":
            begin, end = (np.full_like(x, 1e37) for x in (begin, end))
        if windows != "absent":
            times += [("avg_begin_time", begin), ("avg_end_time", end)]
        for name, value in times:
            var = nc.createVariable(name, "f8", ("time",))
            var.long_name, var.units = "Time since 2000/01/01", "second"
            var[:] = value
        for name, value in fields.items():
            dims = ("time", "s_rho") if value.ndim == 4 else ("time",)
            nc.createVariable(name, "f8", (*dims, "eta_rho", "xi_rho"))[:] = value


def write_initial(path, temp, *, omit=(), start=D0 * DAY, kind="f8"):
    with netCDF4.Dataset(path, "w") as nc:
        sizes = dict(
            zip(("ocean_time", "s_rho", "eta_rho", "xi_rho"), (1, *temp.shape))
        )
        for name, size in sizes.items():
            nc.createDimension(name, size)
        if "ocean_time" not in omit:
            var = nc.createVariable("ocean_time", "f8", ("ocean_time",))
            var.long_name = "relative time: seconds since 2000-01-01 00:00:00"
            var.units = "seconds"
            var[:] = start
        if "temp" not in omit:
            nc.createVariable("temp", kind, tuple(sizes))[:] = temp[None]
    return str(path)


@pytest.fixture
def box(tmp_path, isolated_catalogs):
    """Return ``make(**changes) -> (source, initial)``."""
    counter = iter(range(1000))

    def make(
        days=range(1, 9),
        zeta=0.0,
        late=0.0,  # of a day, that each record begins after midnight
        over=0.0,  # of a day, that each record ends after the next midnight
        windows="whole",
        omit=(),
        edit=None,
        initial=None,
        rim=True,
        kind="f8",
    ):
        k = next(counter)
        days = list(days)
        fields = {
            "temp": np.stack([cube(profile(n)) for n in days]),
            "hbls": np.stack([np.full((N, N), HBLS[n]) for n in days]),
            "zeta": np.full((len(days), N, N), zeta),
        }
        if edit:
            edit(fields)
        for name in omit:
            del fields[name]
        path = tmp_path / f"avg{k}.nc"
        write_output(path, days, fields, late, over, windows)
        name = f"box{k}"
        ref = build.make_kerchunk(
            [path],
            tmp_path / f"{name}.json",
            grid=write_grid(tmp_path / f"grid{k}.nc"),
            keep="all",
        )
        cat = build.new_catalog(title="box")
        build.add_source(cat, name, str(ref))
        build.save(cat, isolated_catalogs / f"{name}.yaml")
        sources.read.cache_clear()
        if initial is None:
            temp = cube(START)
            if rim:  # one more cell on every side, which must be left out
                temp = np.full((NZ, N + 2, N + 2), 99.0)
                temp[:, 1:-1, 1:-1] = cube(START)
            initial = write_initial(tmp_path / f"ini{k}.nc", temp, kind=kind)
        return f"{name}:{name}", initial

    yield make
    sources.read.cache_clear()


def check(names, between=(5.0, 30.0), **kw):
    source, initial = names
    return free_convection(source, initial, FLUX, FALL, RHO0, CP, list(between), **kw)


def by_id(records):
    return {r.id: r for r in records if r.id in RECORDS}


def assert_lost(records, ids, *words, cause=None):
    """Assert that exactly ``ids`` are unevaluated, with ``words`` in their messages."""
    found = by_id(records)
    assert {i for i, r in found.items() if r.value is None} == set(ids)
    for check_id in ids:
        record = found[check_id]
        assert (record.level, record.cause) == (UNEVALUATED, cause), record
        for word in words:
            assert word in record.message, record.message


@pytest.mark.parametrize(("zeta", "rim"), [(0.0, True), (0.0, False), (5.0, True)])
def test_the_hand_calculation(box, zeta, rim):
    records = check(box(zeta=zeta, rim=rim))
    assert [(r.id, r.quantity) for r in records[-2:]] == [
        ("convection.layer_thickness", "thinnest"),
        ("convection.layer_thickness", "thickest"),
    ]
    assert [r.id for r in records[:-2]] == list(RECORDS)
    for check_id, value in expected(zeta).items():
        record = by_id(records)[check_id]
        assert record.value == pytest.approx(value, rel=1e-10, abs=1e-10), check_id
        assert record.level is None
        assert ("outer ring" in record.message) == rim
    # centers from 5 to 30 m with the surface at rest, whatever it does in the run
    assert [r.value for r in records[-2:]] == pytest.approx([6.0, 10.0])
    message = by_id(records)["convection.c"].message
    assert all(f"day {n} (t {n - 0.5:g} d)" in message for n in range(4, 9))
    assert "day 3" not in message


def test_the_days_and_depths_are_arguments(box):
    records = by_id(check(box(), days=[5, 6]))
    for check_id, value in expected(days=(5, 6)).items():
        assert records[check_id].value == pytest.approx(value, abs=1e-10)
    deeper = by_id(check(box(), reference_depth=4.0, drop=0.05))["convection.c"]
    part = 0.05 / (np.array([MIXED[n] for n in range(4, 9)]) - profile(4)[3])
    scale = FALL * RHO0 * CP / (FLUX * (np.arange(4, 9) - 0.5) * DAY)
    assert deeper.value == pytest.approx(np.mean((16 + 9 * part) ** 2 * scale))


@pytest.mark.parametrize(
    ("days", "cause", "words"),
    [
        ([1, 2, 3, 4, 5, 7, 8], FAULT, "day 6 (2012-01-06)"),
        (range(2, 8), NOT_DUE, "day 8 (2012-01-08)"),
        (range(5, 9), FAULT, "day 4 (2012-01-04)"),
    ],
)
def test_a_missing_day(box, days, cause, words):
    records = check(box(days=days))
    assert_lost(records, RECORDS, words, cause=cause)
    assert records[-1].value == pytest.approx(10.0)  # needs no day


def deep_warming(fields):
    fields["temp"][:, 0] += 0.01  # the bottom level, 30 m thick with its center at 85 m


@pytest.mark.parametrize(
    ("warmed_above", "extra"),
    [(None, 0.3), (86.0, 0.3), (85.0, 0.0), (50.0, 0.0)],
)
def test_warming_far_below_the_layer(box, warmed_above, extra):
    record = by_id(check(box(edit=deep_warming), warmed_above=warmed_above))[
        "convection.c_heat"
    ]
    c = []
    for n in range(4, 9):
        lost = FLUX * (n - 0.5) * DAY / (RHO0 * CP)
        warmer = np.maximum(profile(n) - START, 0.0)
        gained = sum(warmer * THICK) + extra
        g = gained / lost
        c.append(2 * (math.sqrt(g) + math.sqrt(1 + g)) ** 2)
        said = f"G {gained:.4g} C m, of which {extra:.4g} below 2 h"
        assert said in record.message, record.message
    assert record.value == pytest.approx(np.mean(c), rel=1e-10)
    assert ("G of every level 1.3" in record.message) == (warmed_above is not None)


def test_warmed_above_goes_by_the_days_surface(box):
    """With zeta 5 m the 57.5 m level's center is 60.4 m below the surface."""
    records = [
        by_id(check(box(zeta=5.0, edit=deep_warming), warmed_above=x))[
            "convection.c_heat"
        ]
        for x in (90.0, None)
    ]
    # the bottom center is at 89.25 m, and 2 h is 33 m
    assert records[0].value == pytest.approx(records[1].value)
    assert "of which 0.315 below 2 h" in records[0].message
    cut = by_id(check(box(zeta=5.0, edit=deep_warming), warmed_above=88.0))
    assert "of which 0 below 2 h" in cut["convection.c_heat"].message


@pytest.mark.parametrize("warmed_above", [2.0, 3.0])
def test_a_warmed_above_with_no_level_above_it(box, warmed_above):
    with pytest.raises(ValueError, match="no level center lies above"):
        check(box(), warmed_above=warmed_above)


@pytest.mark.parametrize("warmed_above", [0, -1, True, np.inf, "150"])
def test_a_warmed_above_that_is_not_a_depth(box, warmed_above):
    with pytest.raises(ValueError, match="warmed_above must be a finite number"):
        check(box(), warmed_above=warmed_above)


@pytest.mark.parametrize(
    "off",
    [{"late": 0.25}, {"over": 0.25}, {"over": -1.5 / DAY}],
    ids=["begins late", "ends late", "ends early"],
)
def test_a_record_that_is_not_a_whole_day(box, off):
    assert_lost(check(box(**off)), RECORDS, "not means over the whole day")


@pytest.mark.parametrize("windows", ["absent", "fills"])
def test_records_that_do_not_say_what_they_are_means_over(box, windows):
    records = check(box(windows=windows))
    said = ("does not say over which time", "avg_begin_time", "avg_end_time")
    assert_lost(records, RECORDS, *said, cause=FAULT)
    assert not any(r.message.rstrip().endswith(":") for r in records)
    assert records[-1].value == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("zeta", "warmed_above", "h"),
    [(0.0, 10.0, "16.18"), (0.0, 16.0, "16.18"), (5.0, 3.1, "16.")],
)
def test_a_warmed_above_within_the_layer(box, zeta, warmed_above, h):
    """With zeta 5 m the top center is 3.15 m down, so 3.1 m counts no level."""
    records = check(box(zeta=zeta, days=range(1, 9)), warmed_above=warmed_above)
    said = (f"warmed_above, {warmed_above:g} m", f"layer depth h, {h}")
    assert_lost(records, ["convection.c_heat", "convection.apart"], *said)


def test_no_entrainment_is_an_answer(box):
    def edit(fields):
        fields["temp"][:, -4:] = np.minimum(fields["temp"][:, -4:], cube(START)[-4:])

    record = by_id(check(box(edit=edit)))["convection.c_heat"]
    assert record.value == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("name", "lost"),
    [
        (
            "temp",
            ("c", "c_heat", "apart", "spread", "heat"),
        ),
        ("hbls", ("c_hbls", "apart")),
        ("zeta", ("c", "c_heat", "apart", "heat")),
    ],
)
def test_a_missing_field(box, name, lost):
    records = check(box(omit=(name,)))
    ids = [f"convection.{i}" for i in lost]
    assert_lost(records, ids, f"no variable '{name}'", cause=FAULT)


@pytest.mark.parametrize("bad", [np.nan, 1e37])
@pytest.mark.parametrize(("cells", "cause"), [(1, None), (N, FAULT)])
def test_a_fill(box, bad, cells, cause):
    def edit(fields):
        fields["hbls"][5, :cells, :cells] = bad

    records = check(box(edit=edit))
    lost = ["convection.c_hbls", "convection.apart"]
    assert_lost(records, lost, "hbls is not finite", "day 6", cause=cause)


@pytest.mark.parametrize("omit", [("temp",), ("ocean_time",)])
def test_a_start_that_is_not_there(box, tmp_path, omit):
    initial = write_initial(tmp_path / "bad.nc", cube(START), omit=omit)
    assert_lost(check(box(initial=initial)), RECORDS, omit[0], cause=FAULT)


def test_an_initial_file_that_is_not_there(box, tmp_path):
    records = check(box(initial=str(tmp_path / "none.nc")))
    assert_lost(records, RECORDS, "cannot be read", cause=FAULT)


def test_a_fill_in_the_start(box, tmp_path):
    temp = cube(START)
    temp[2, 1, 1] = np.nan
    initial = write_initial(tmp_path / "nan.nc", temp)
    assert_lost(check(box(initial=initial)), RECORDS, "not finite")


def test_a_layer_to_the_bottom(box):
    def edit(fields):
        fields["temp"][:] = 12.0
        fields["hbls"][:] = 90.0

    records = check(box(edit=edit))
    lost = [f"convection.{i}" for i in ("c", "c_hbls", "c_heat", "apart")]
    assert_lost(records, lost, "reaches the bottom")


def test_a_boundary_layer_depth_at_the_bottom(box):
    def edit(fields):
        fields["hbls"][:] = 85.0  # the deepest level center

    records = check(box(edit=edit))
    lost = ["convection.c_hbls", "convection.apart"]
    assert_lost(records, lost, "reaches the bottom", "hbls")


def test_hbls_at_the_bottom_in_one_cell_declines_c_hbls(box):
    def edit(fields):
        fields["hbls"][3, 1, 2] = 90.0  # day 4; the deepest level center is at 85 m

    records = check(box(edit=edit))
    lost = ["convection.c_hbls", "convection.apart"]
    assert_lost(records, lost, "reaches the bottom", "to 90 m across the box")


@pytest.mark.parametrize("kind", ["f8", "f4"])
def test_no_layer(box, kind):
    """A column as at the start still has a depth 0.02 C colder than at 10 m."""

    def edit(fields):
        fields["temp"][:] = cube(START)

    records = check(box(edit=edit, kind=kind))
    lost = [f"convection.{i}" for i in ("c", "c_hbls", "c_heat", "apart")]
    assert_lost(records, lost, "no layer has formed")
    assert by_id(records)["convection.heat"].value == pytest.approx(0, abs=1e-5)


def test_a_boundary_layer_depth_of_zero(box):
    def edit(fields):
        fields["hbls"][:] = 0.0

    lost = ["convection.c_hbls", "convection.apart"]
    assert_lost(check(box(edit=edit)), lost, "no layer has formed")


@pytest.mark.parametrize(
    ("low", "words"),
    [(0.0, "hbls is from 0 to 19 m across the box"), (-2.0, "from -2 to 19 m")],
)
def test_one_cell_with_no_boundary_layer(box, low, words):
    def edit(fields):
        fields["hbls"][3, 1, 2] = low  # day 4

    lost = ["convection.c_hbls", "convection.apart"]
    assert_lost(check(box(edit=edit)), lost, "no layer has formed", words)


def test_an_uneven_boundary_layer_depth_that_still_reads(box):
    def edit(fields):
        fields["hbls"][3, 1, 2] += 0.5  # day 4

    record = by_id(check(box(edit=edit)))["convection.c_hbls"]
    assert record.value is not None
    assert "(from 19 to 19.5 m across the box)" in record.message
    assert record.message.count("across the box") == 1


def test_a_box_that_is_not_uniform(box):
    def edit(fields):
        fields["temp"][4, 1, 2, 3] += 0.25
        fields["temp"][0, 1, 2, 3] += 9.0  # a day that is not read

    spread = by_id(check(box(edit=edit)))["convection.spread"]
    assert spread.value == pytest.approx(0.25)


@pytest.mark.parametrize("reference_depth", [1.0, 90.0])
def test_a_reference_depth_outside_the_levels(box, reference_depth):
    records = check(box(), reference_depth=reference_depth)
    lost = [f"convection.{i}" for i in ("c", "c_heat", "apart")]
    assert_lost(records, lost, "not between the level centers")
    found = by_id(records)["convection.c_hbls"]
    assert found.value == pytest.approx(expected()["convection.c_hbls"])


def test_no_level_between_the_depths(box):
    records = check(box(), between=(40.0, 50.0))[-2:]
    assert [(r.value, r.level) for r in records] == [(None, UNEVALUATED)] * 2


def test_a_suite_check_page_with_a_limits_file(box, tmp_path):
    source, initial = box()
    (tmp_path / "limits.yaml").write_text(
        textwrap.dedent(
            """
            checks:
              convection.c: {report: {above: 100}, basis: b}
              convection.c_hbls: {report: {above: 100}, basis: b}
              convection.c_heat: {report: {above: 100}, basis: b}
              convection.apart: {report: {above: 0.001}, basis: b}
              convection.spread: {stop: {above: 0.001}, basis: b}
              convection.heat: {report: {below: -100}, basis: b}
              convection.layer_thickness: {report: {above: 8}, basis: b}
            """
        )
    )
    args = {
        "source": source,
        "initial": initial,
        "heat_loss": FLUX,
        "temperature_fall": FALL,
        "rho0": RHO0,
        "cp": CP,
        "between": [5, 30],
    }
    call = "ocean_metrics.column_checks:free_convection"
    suite = {
        "name": "column",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "limits": str(tmp_path / "limits.yaml"),
        "pages": [{"title": "column", "check": {"call": call, "args": args}}],
    }
    (tmp_path / "suite.yaml").write_text(yaml.dump(suite))
    assert run_suite(tmp_path / "suite.yaml").verdict == "report"
    written = json.loads((tmp_path / "out" / "column" / "checks.json").read_text())
    levels = {(r["id"], r["quantity"]): r["level"] for r in written["checks"]}
    assert [v for k, v in levels.items() if k[0] == "convection.apart"] == ["report"]
    assert levels[("convection.layer_thickness", "thinnest")] == "pass"
    assert levels[("convection.layer_thickness", "thickest")] == "report"
    assert sorted(levels.values()) == ["pass"] * 6 + ["report"] * 2


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"heat_loss": -1}, "heat_loss"),
        ({"temperature_fall": 0}, "temperature_fall"),
        ({"rho0": "x"}, "rho0"),
        ({"cp": np.inf}, "cp"),
        ({"between": [30, 5]}, "between"),
        ({"between": 5}, "between"),
        ({"days": [8, 4]}, "days"),
        ({"days": [0, 4]}, "days"),
        ({"days": [4.0, 8]}, "days"),
        ({"reference_depth": 0}, "reference_depth"),
        ({"drop": True}, "drop"),
    ],
)
def test_bad_arguments(change, match):
    args = {
        "source": "no:source",
        "initial": "none.nc",
        "heat_loss": FLUX,
        "temperature_fall": FALL,
        "rho0": RHO0,
        "cp": CP,
        "between": [5, 30],
    }
    with pytest.raises(ValueError, match=match):
        free_convection(**{**args, **change})


@pytest.mark.parametrize(
    ("shape", "start", "match"),
    [
        ((NZ, N + 1, N + 1), D0 * DAY, "neither the output's"),
        ((NZ, N + 2, N), D0 * DAY, "neither the output's"),
        ((NZ - 1, N, N), D0 * DAY, "levels"),
        ((NZ, N, N), D0 * DAY + 3600, "not at midnight"),
        ((NZ, N, N), (D0 + 1) * DAY, "not this run's initial file"),
    ],
)
def test_an_initial_file_that_does_not_fit(box, tmp_path, shape, start, match):
    initial = write_initial(tmp_path / "odd.nc", np.full(shape, 15.0), start=start)
    with pytest.raises(ValueError, match=match):
        check(box(initial=initial))


@pytest.mark.parametrize("rim", [True, False])
def test_a_refreshed_suite_leaves_out_the_grid_rim(tmp_path, isolated_catalogs, rim):
    """A periodic box's grid file has one more cell on every side than its output."""
    days = range(1, 9)
    write_output(
        tmp_path / "avg.nc",
        days,
        {
            "temp": np.stack([cube(profile(n)) for n in days]),
            "hbls": np.stack([np.full((N, N), HBLS[n]) for n in days]),
            "zeta": np.zeros((8, N, N)),
        },
        0.0,
    )
    write_grid(tmp_path / "grid.nc", N + 2)
    initial = write_initial(tmp_path / "ini.nc", cube(START, N + 2, N + 2))
    source = {
        "name": "rimbox",
        "files": str(tmp_path / "avg.nc"),
        "grid": str(tmp_path / "grid.nc"),
        "ref": str(tmp_path / "rimbox.json"),
        "keep": "all",
    }
    if rim:
        source["grid_rim"] = True
    args = {
        "source": "rimbox",
        "initial": initial,
        "heat_loss": FLUX,
        "temperature_fall": FALL,
        "rho0": RHO0,
        "cp": CP,
        "between": [5, 30],
    }
    call = "ocean_metrics.column_checks:free_convection"
    suite = {
        "name": "rim",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "catalog_search_paths": [str(tmp_path)],
        "refresh": {"catalog": str(tmp_path / "cat.yaml"), "sources": [source]},
        "pages": [{"title": "column", "check": {"call": call, "args": args}}],
    }
    (tmp_path / "suite.yaml").write_text(yaml.dump(suite))
    if not rim:
        with pytest.raises(ValueError, match="eta_rho"):
            run_suite(tmp_path / "suite.yaml")
        return
    run_suite(tmp_path / "suite.yaml")
    written = json.loads((tmp_path / "out" / "rim" / "checks.json").read_text())
    values = {r["id"]: r["value"] for r in written["checks"]}
    assert values["convection.c"] == pytest.approx(expected()["convection.c"])


def test_a_grid_rim_needs_a_grid():
    with pytest.raises(ValueError, match="grid_rim: needs grid"):
        RefreshSourceConfig(name="a", files="x.nc", ref="r.json", grid_rim=True)
