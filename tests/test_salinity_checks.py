"""``low_salinity``: the lowest salinity of a run and around places, and the fresh share.

The runs are small made-up ROMS files (3 levels, 6 x 8 cells one degree apart, one land
cell) read through a catalog. Row ``r``, column ``c`` is at latitude ``10 + r``,
longitude ``70 + c``.
"""

from __future__ import annotations

import gc
import json

import matplotlib

matplotlib.use("Agg")

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from xarray.backends.file_manager import FILE_CACHE

from ocean_metrics import build, salinity_checks, sources
from ocean_metrics.align import _haversine_km
from ocean_metrics.checks import FAULT, UNEVALUATED
from ocean_metrics.salinity_checks import low_salinity
from ocean_metrics.suites.run import run_suite

NS, NY, NX = 3, 6, 8
LAND = (2, 3)
WET = NY * NX - 1
TOP = NS - 1


@pytest.fixture(autouse=True)
def _release_netcdf_handles():
    yield
    gc.collect()
    FILE_CACHE.clear()


def at(row, col, turn=0):
    """Return the position of a cell, ``turn`` added to the longitude."""
    return {"lat": 10.0 + row, "lon": 70.0 + col + turn}


def km(a, b):
    pa, pb = at(*a), at(*b)
    return float(_haversine_km(pa["lon"], pa["lat"], pb["lon"], pb["lat"]))


def daily(first, n, stamp=0.5):
    """Return the times, in days since 2000-01-01, of ``n`` daily records.

    ``stamp`` is where in its day a record is stamped: 0.5 the center, 1.0 the end.
    """
    start = (np.datetime64(first) - np.datetime64("2000-01-01")).astype(int)
    return start + np.arange(n) + stamp


def salt_field(n, value=30.0):
    return np.full((n, NS, NY, NX), value)


def windowed(first, lengths):
    """Return the ``(begin, end)`` of windows that join, from the day ``first``."""
    edges = daily(first, 1, 0.0)[0] + np.concatenate([[0], np.cumsum(lengths)])
    return np.stack([edges[:-1], edges[1:]], axis=1)


def write_run(path, times, salt, turn=0, windows=None):
    rho = ("eta_rho", "xi_rho")
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("s_rho", NS)
        nc.createDimension("s_w", NS + 1)
        nc.createDimension("eta_rho", NY)
        nc.createDimension("xi_rho", NX)
        nc.hc, nc.theta_s, nc.theta_b, nc.Vtransform = 20.0, 6.0, 3.0, 2
        lon, lat = np.meshgrid(70.0 + turn + np.arange(NX), 10.0 + np.arange(NY))
        mask = np.ones((NY, NX))
        mask[LAND] = 0.0
        for name, value in (
            ("lon_rho", lon),
            ("lat_rho", lat),
            ("h", np.full((NY, NX), 100.0)),
            ("mask_rho", mask),
            ("angle", np.zeros((NY, NX))),
            ("pm", np.full((NY, NX), 1e-5)),
            ("pn", np.full((NY, NX), 1e-5)),
        ):
            nc.createVariable(name, "f8", rho)[:] = value
        nc.createVariable("sigma_r", "f8", ("s_rho",))[:] = [-5 / 6, -0.5, -1 / 6]
        nc.createVariable("Cs_r", "f8", ("s_rho",))[:] = [-0.7, -0.3, -0.05]
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        t[:] = np.asarray(times) * 86400.0
        if windows is not None:
            for name, values in zip(("avg_begin_time", "avg_end_time"), windows.T):
                var = nc.createVariable(name, "f8", ("time",))
                var.units = "second"
                var[:] = values * 86400.0
        if len(times):
            nc.createVariable("salt", "f8", ("time", "s_rho", *rho))[:] = salt
        else:
            nc.createVariable("salt", "f8", ("time", "s_rho", *rho))
    return path


@pytest.fixture
def register(isolated_catalogs, tmp_path):
    """Return ``register(times, salt, **kw) -> (source name, file)``."""
    counter = iter(range(1000))

    def add(times=None, salt=None, **kw):
        n = next(counter)
        times = daily("2012-01-01", 2) if times is None else times
        salt = salt_field(len(times)) if salt is None else salt
        path = write_run(tmp_path / f"run{n}.nc", times, salt, **kw)
        cat = build.new_catalog(title="low salinity")
        build.add_source(cat, f"src{n}", str(path))
        build.save(cat, isolated_catalogs / f"low{n}.yaml")
        sources.read.cache_clear()
        return f"low{n}:src{n}", path

    yield add
    sources.read.cache_clear()


@pytest.fixture
def places(tmp_path):
    """Return ``write(**content) -> path`` of a list of places."""
    counter = iter(range(1000))

    def write(**content):
        path = tmp_path / f"places{next(counter)}.yaml"
        path.write_text(yaml.safe_dump({"source": "made up", **content}))
        return path

    return write


def point(name, row, col, within=10.0, turn=0):
    return {"name": name, "within_km": within, **at(row, col, turn)}


def sites(*at_, within=10.0, below=(19, 10)):
    return {"within_km": within, "below": list(below), "at": list(at_)}


def site(name, row, col):
    return {"name": name, **at(row, col)}


def by_id(result):
    out = {}
    for r in result.records:
        out.setdefault(r.id, []).append(r)
    return {k: v[0] if len(v) == 1 else v for k, v in out.items()}


# -- the lowest values -------------------------------------------------------------------


def test_the_lowest_of_the_run_is_found_in_a_middle_layer_of_an_early_record(
    register, places
):
    salt = salt_field(3)
    salt[0, 1, 4, 5] = 2.0
    salt[2, TOP, 1, 1] = 3.0
    salt[:, :, LAND[0], LAND[1]] = -99.0  # land is not looked at
    name, _ = register(daily("2012-01-01", 3), salt)
    result = low_salinity(name, places())
    got = by_id(result)
    anywhere = got["low_salinity.anywhere"]
    assert anywhere.value == 2.0
    assert anywhere.level is None
    assert anywhere.when == "2012-01-01T12:00:00"
    assert anywhere.where == {"lon": 75.0, "lat": 14.0}
    assert "layer 2 of 3" in anywhere.message
    assert "row 4, column 5" in anywhere.message
    assert got["low_salinity.unusable"].level == "pass"
    assert got["low_salinity.unusable"].value is None
    assert set(got) == {"low_salinity.anywhere", "low_salinity.unusable"}
    assert result.table is None


def test_of_equal_values_the_first_record_and_then_the_lowest_layer(register, places):
    salt = salt_field(2)
    salt[1, 0, 0, 0] = 1.0
    salt[0, 2, 0, 1] = 1.0
    salt[0, 1, 5, 5] = 1.0
    name, _ = register(salt=salt)
    anywhere = by_id(low_salinity(name, places()))["low_salinity.anywhere"]
    assert anywhere.where == {"lon": 75.0, "lat": 15.0}
    assert "layer 2 of 3" in anywhere.message


@pytest.mark.parametrize("side, value", [(0.01, 4.0), (-0.01, 30.0)])
def test_a_point_takes_the_cells_within_its_distance(register, places, side, value):
    salt = salt_field(2)
    salt[1, TOP, 1, 2] = 4.0  # one cell east of the point
    name, _ = register(salt=salt)
    reach = km((1, 1), (1, 2)) + side
    listed = places(points=[point("mouth", 1, 1, reach)])
    got = by_id(low_salinity(name, listed))
    assert got["low_salinity.surface.mouth"].value == value
    assert got["low_salinity.column.mouth"].value == value


def test_the_surface_and_the_column_of_a_point_and_the_table(register, places):
    salt = salt_field(2)
    salt[0, 0, 1, 1] = 5.0
    salt[1, TOP, 1, 1] = 8.0
    name, _ = register(salt=salt)
    result = low_salinity(
        name, places(within_km=10, points=[{"name": "mouth", **at(1, 1)}])
    )
    got = by_id(result)
    surface = got["low_salinity.surface.mouth"]
    column = got["low_salinity.column.mouth"]
    assert (surface.value, surface.when) == (8.0, "2012-01-02T12:00:00")
    assert (column.value, column.when) == (5.0, "2012-01-01T12:00:00")
    assert "layer 1 of 3" in column.message
    row = result.table.loc["mouth"]
    assert (row["surface_lowest"], row["column_lowest"]) == (8.0, 5.0)
    assert (row["surface_layer"], row["column_layer"]) == (3, 1)
    assert row["wet_cells"] == 1


@pytest.mark.parametrize("grid_turn, list_turn", [(0, -360), (-360, 0)])
def test_longitudes_may_be_in_either_convention(register, places, grid_turn, list_turn):
    salt = salt_field(2)
    salt[0, TOP, 1, 1] = 4.0
    name, _ = register(salt=salt, turn=grid_turn)
    listed = places(points=[point("mouth", 1, 1, turn=list_turn)])
    assert by_id(low_salinity(name, listed))["low_salinity.surface.mouth"].value == 4.0


def test_a_point_on_land_says_how_far_the_water_is(register, places):
    name, _ = register()
    listed = places(points=[point("dry", *LAND), point("wet", 0, 0)])
    got = by_id(low_salinity(name, listed))
    for layer in ("surface", "column"):
        record = got[f"low_salinity.{layer}.dry"]
        assert (record.level, record.cause) == (UNEVALUATED, FAULT)
        assert f"nearest is {km(LAND, (2, 4)):.1f} km" in record.message
        assert got[f"low_salinity.{layer}.wet"].value == 30.0


# -- values that are not usable ----------------------------------------------------------


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e37, -1e37])
def test_a_bad_value_hides_nothing(register, places, bad):
    salt = salt_field(2)
    salt[0, TOP, 1, 1] = bad
    salt[1, TOP, 4, 4] = -0.5
    name, _ = register(salt=salt)
    listed = places(points=[point("hit", 1, 1), point("fine", 4, 4)])
    got = by_id(low_salinity(name, listed))
    assert got["low_salinity.anywhere"].value == -0.5
    assert "not usable" in got["low_salinity.anywhere"].message
    for layer in ("surface", "column"):
        hit = got[f"low_salinity.{layer}.hit"]
        assert (hit.level, hit.cause, hit.value) == (UNEVALUATED, FAULT, None)
        assert "the lowest" in hit.message and "is 30" in hit.message
        assert got[f"low_salinity.{layer}.fine"].value == -0.5
    unusable = got["low_salinity.unusable"]
    assert (unusable.level, unusable.cause, unusable.value) == (UNEVALUATED, FAULT, 1)
    assert "1 cell(s) and 1 record(s)" in unusable.message
    assert "row 1, column 1" in unusable.message
    assert unusable.when == "2012-01-01T12:00:00"


def test_a_bad_value_at_depth_leaves_the_surface_of_a_point_judged(register, places):
    salt = salt_field(2)
    salt[:, 0, 1, 1] = np.nan
    name, _ = register(salt=salt)
    got = by_id(low_salinity(name, places(points=[point("p", 1, 1)])))
    assert got["low_salinity.surface.p"].value == 30.0
    assert got["low_salinity.column.p"].level == UNEVALUATED


def test_a_run_with_no_usable_value_is_not_judged(register, places):
    name, _ = register(salt=salt_field(2, np.nan))
    got = by_id(low_salinity(name, places(points=[point("p", 1, 1)])))
    for check_id in ("low_salinity.anywhere", "low_salinity.surface.p"):
        assert (got[check_id].level, got[check_id].cause) == (UNEVALUATED, FAULT)
    assert got["low_salinity.unusable"].value == 2 * NS * WET


# -- the sites ---------------------------------------------------------------------------


def month_run(register, days=31, first="2012-01-01", stamp=0.5, change=None):
    times = daily(first, days, stamp)
    salt = salt_field(len(times))
    if change is not None:
        change(salt)
    return register(times, salt)[0]


def three_cells(salt):
    """Cell (4, 3) has a mean of 9, (4, 4) of 18, and (4, 5) of 20.6 with days of 5."""
    salt[:, TOP, 4, 3] = 9.0
    salt[:, TOP, 4, 4] = 18.0
    salt[:, TOP, 4, 5] = 30.0
    salt[:12, TOP, 4, 5] = 5.0
    salt[:, 0, 4, 2] = 0.0  # only the surface counts


def test_the_share_is_of_monthly_means(register, places):
    name = month_run(register, change=three_cells)
    reach = km((4, 4), (4, 5)) + 0.01  # columns 3 to 5 of row 4
    listed = places(sites=sites(site("s", 4, 4), within=reach))
    result = low_salinity(name, listed)
    record = by_id(result)["low_salinity.fresh_pct.s"]
    assert (30.0 * 19 + 5.0 * 12) / 31 > 19
    assert record.value == pytest.approx(100 * 2 / 3)
    assert record.level is None
    assert record.when == "2012-01"
    assert "of 3 wet cells" in record.message
    assert "2 below 19, 1 below 10" in record.message
    row = result.table.loc["s"]
    assert (row["below_19"], row["below_10"], row["wet_cells"]) == (2, 1, 3)


def test_each_month_is_its_own(register, places):
    def fresh_in_february(salt):
        salt[31:, TOP, 4, 4] = 1.0

    name = month_run(register, days=60, change=fresh_in_february)
    got = by_id(low_salinity(name, places(sites=sites(site("s", 4, 4)))))
    january, february = got["low_salinity.fresh_pct.s"]
    assert (january.when, january.value) == ("2012-01", 0.0)
    assert (february.when, february.value) == ("2012-02", 100.0)


def fresh_of(register, places, windows=None, times=None, change=None):
    """Return the ``fresh_pct`` records, by month, of a site at cell (4, 4)."""
    if times is None:
        times = windows[:, 1]  # stamped at the end, as some output is
    salt = salt_field(len(times))
    if change is not None:
        change(salt)
    name = register(times, salt, windows=windows)[0]
    result = low_salinity(name, places(sites=sites(site("s", 4, 4))))
    return {r.when: r for r in result.records if r.id == "low_salinity.fresh_pct.s"}


def test_daily_windows_give_a_whole_month(register, places):
    got = fresh_of(register, places, windowed("2012-01-01", [1] * 31))
    assert list(got) == ["2012-01"]
    assert (got["2012-01"].level, got["2012-01"].value) == (None, 0.0)


def test_5_day_windows_that_reach_across_the_months_ends(register, places):
    def fresh_at_the_end_of_december(salt):
        salt[0, TOP, 4, 4] = 1.0

    windows = windowed("2011-12-28", [5] * 7)  # to 1 February
    got = fresh_of(register, places, windows, change=fresh_at_the_end_of_december)
    december, january = got["2011-12"], got["2012-01"]
    assert (december.level, december.value) == ("info", None)
    assert "1 record(s), first 2011-12-30, last 2011-12-30" in december.message
    # January's first day and a half are in December's last window
    assert (january.level, january.value) == (None, 0.0)


def test_one_monthly_window(register, places):
    got = fresh_of(register, places, windowed("2012-01-01", [31]))
    assert got["2012-01"].value == 0.0


@pytest.mark.parametrize("day", [0, 15, 30])
def test_windows_with_a_day_missing(register, places, day):
    windows = np.delete(windowed("2012-01-01", [1] * 31), day, axis=0)
    got = fresh_of(register, places, windows)["2012-01"]
    assert (got.level, got.value) == ("info", None)
    assert "30 record(s)" in got.message


@pytest.mark.parametrize("minutes, level", [(59, None), (61, "info")])
def test_windows_may_leave_an_hour_of_a_month(register, places, minutes, level):
    windows = windowed("2012-01-01", [1] * 31)
    windows[10, 0] += minutes / 1440
    assert fresh_of(register, places, windows)["2012-01"].level == level


def windows_of(*spans):
    """Return windows from ``(first day, days, how many)``, each run joined."""
    return np.concatenate([windowed(first, [n] * many) for first, n, many in spans])


@pytest.mark.parametrize(
    "month, windows",
    [
        ("2012-07", windows_of(("2012-01-01", 366, 1))),
        ("2012-02", windows_of(("2012-01-20", 31, 3))),
        # days 26 to 31 are only in a window that is February's
        ("2012-01", windows_of(("2012-01-01", 1, 25), ("2012-01-26", 31, 1))),
        # its first day would be in a window of December's, which is not there
        ("2012-01", windows_of(("2012-01-02", 5, 6))),
        # joined, but one record stands for 25 days and six for one each
        ("2012-01", windows_of(("2012-01-01", 25, 1), ("2012-01-26", 1, 6))),
        # days 1 to 12 count twice
        (
            "2012-01",
            np.sort(
                np.concatenate(
                    [
                        windowed("2012-01-01", [1] * 31),
                        windowed("2012-01-01", [1] * 12) + 1 / 24,
                    ]
                ),
                axis=0,
            ),
        ),
    ],
    ids=["annual", "mid-month", "beside", "alone", "lengths", "overlap"],
)
def test_windows_that_cover_a_month_but_are_not_its_mean(
    register, places, month, windows
):
    got = fresh_of(register, places, windows)[month]
    assert (got.level, got.value) == ("info", None)


def test_windows_in_any_order(register, places):
    got = fresh_of(register, places, windowed("2012-01-01", [1] * 31)[::-1])
    assert (got["2012-01"].level, got["2012-01"].value) == (None, 0.0)


def test_windows_of_only_fills_are_snapshots(register, places):
    times, fills = daily("2012-01-01", 31), np.full((31, 2), 1e37)
    got = fresh_of(register, places, fills, times=times)["2012-01"]
    assert (got.level, got.value) == (None, 0.0)


def test_extra_instants_do_not_stand_in_for_missing_days(register, places):
    days = daily("2012-01-01", 25)
    times = np.sort(np.concatenate([days, days[:6] + 0.5]))
    got = fresh_of(register, places, times=times)["2012-01"]
    assert "31 record(s)" in got.message
    assert (got.level, got.value) == ("info", None)


@pytest.mark.parametrize("per_day", [1, 4])
def test_instants_at_most_a_day_apart(register, places, per_day):
    start = daily("2012-01-01", 1, 0.0)[0]
    times = start + np.arange(31 * per_day) / per_day  # from 00:00 on
    got = fresh_of(register, places, times=times)["2012-01"]
    assert (got.level, got.value) == (None, 0.0)
    short = fresh_of(register, places, times=np.delete(times, 7))["2012-01"]
    assert short.level == "info"
    assert f"{31 * per_day - 1} record(s), first 2012-01-01" in short.message


def test_monthly_snapshots_never_make_a_month(register, places):
    times = np.array([daily(d, 1, 0.0)[0] for d in ("2012-01-01", "2012-02-01")])
    got = fresh_of(register, places, times=times)
    assert [r.level for r in got.values()] == ["info", "info"]


@pytest.mark.parametrize(
    "first, days, held",
    [
        ("2012-01-01", 10, "10 record(s), first 2012-01-01, last 2012-01-10"),
        ("2012-01-02", 30, "30 record(s), first 2012-01-02, last 2012-01-31"),
        ("2012-01-01", 30, "30 record(s), first 2012-01-01, last 2012-01-30"),
    ],
)
def test_a_month_that_is_not_whole_has_counts_and_no_value(
    register, places, first, days, held
):
    name = month_run(register, days=days, first=first, change=three_cells)
    got = by_id(low_salinity(name, places(sites=sites(site("s", 4, 4)))))
    record = got["low_salinity.fresh_pct.s"]
    assert (record.level, record.value) == ("info", None)
    assert "1 below 19, 0 below 10" in record.message
    assert held in record.message


def test_a_time_held_twice_counts_once_in_the_mean(register, places):
    times = np.insert(daily("2012-01-01", 31), 11, daily("2012-01-11", 1)[0])

    def low_in_the_first(salt):
        salt[:, TOP, 4, 4] = 20.0
        salt[10, TOP, 4, 4] = -1000.0  # would pull the mean below 19

    got = fresh_of(register, places, times=times, change=low_in_the_first)
    record = got["2012-01"]
    assert record.value == 0.0
    assert "1 record(s) at a time already counted are left out" in record.message
    salt = salt_field(len(times))
    low_in_the_first(salt)
    name = register(times, salt)[0]
    anywhere = by_id(low_salinity(name, places()))["low_salinity.anywhere"]
    assert anywhere.value == -1000.0


def test_one_record_does_not_make_a_month(register, places):
    name = month_run(register, days=1)
    got = by_id(low_salinity(name, places(sites=sites(site("s", 4, 4)))))
    assert got["low_salinity.fresh_pct.s"].level == "info"


def test_a_bad_value_spoils_only_its_own_site_and_month(register, places):
    def nan_in_january(salt):
        salt[:, TOP, 4, 3] = 1.0
        salt[3, TOP, 4, 4] = np.nan

    name = month_run(register, days=60, change=nan_in_january)
    reach = km((4, 4), (4, 5)) + 0.01
    listed = places(sites=sites(site("hit", 4, 4), site("fine", 1, 6), within=reach))
    got = by_id(low_salinity(name, listed))
    january, february = got["low_salinity.fresh_pct.hit"]
    assert (january.level, january.cause, january.value) == (UNEVALUATED, FAULT, None)
    assert "of 2 wet cells" in january.message
    assert "1 below 19, 1 below 10" in january.message
    assert "1 more of the 3 wet cells" in january.message
    assert february.value == pytest.approx(100 / 3)
    assert [r.value for r in got["low_salinity.fresh_pct.fine"]] == [0.0, 0.0]


def test_a_site_on_land(register, places):
    name = month_run(register)
    got = by_id(low_salinity(name, places(sites=sites(site("dry", *LAND)))))
    record = got["low_salinity.fresh_pct.dry"]
    assert (record.level, record.cause, record.when) == (UNEVALUATED, FAULT, "2012-01")
    assert "nearest is" in record.message


def test_restarts_as_the_source(register, places):
    """Instantaneous records, two a restart, a month apart."""
    times = []
    for first in ("2012-01-31", "2012-03-01"):
        day = daily(first, 1, 0.0)[0]
        times += [day - 0.01, day]
    salt = salt_field(4)
    salt[1, 1, 4, 4] = 2.0
    name = register(np.array(times), salt)[0]
    got = by_id(low_salinity(name, places(sites=sites(site("s", 4, 4)))))
    assert got["low_salinity.anywhere"].value == 2.0
    records = got["low_salinity.fresh_pct.s"]
    assert [r.level for r in records] == ["info", "info", "info"]


# -- the rivers --------------------------------------------------------------------------


def write_rivers(path, entries, shape=(NY, NX)):
    """Write a river file of ``[{cell: fraction}, ...]``."""
    index, fraction = np.zeros((2, *shape))
    for i, entry in enumerate(entries):
        for cell, part in entry.items():
            index[cell], fraction[cell] = i + 1, part
    both = ("eta_rho", "xi_rho")
    xr.Dataset(
        {
            "river_volume": (("river_time", "nriver"), np.ones((1, len(entries)))),
            "river_index": (both, index),
            "river_fraction": (both, fraction),
        },
        coords={"nriver": np.arange(1, len(entries) + 1)},
    ).to_netcdf(path)
    return path


def write_list(path, *cells):
    rivers = [
        {"name": f"r{i}", "discharge": 1.0, **at(*c)} for i, c in enumerate(cells)
    ]
    path.write_text(
        yaml.safe_dump({"source": "made up", "within_km": 10, "rivers": rivers})
    )
    return path


def test_away_from_rivers_leaves_out_river_cells_and_their_neighbors(
    register, places, tmp_path
):
    salt = salt_field(2)
    salt[0, TOP, 2, 3] = -9.0  # land: the river cell itself
    salt[0, TOP, 3, 4] = 1.0  # its diagonal neighbor
    salt[0, TOP, 0, 7] = 2.0  # beside a river at the edge of the grid
    salt[0, TOP, 4, 3] = 3.0  # two rows away: stays in
    salt[0, TOP, 5, 7] = 4.0  # beside a river that is not listed
    name = register(salt=salt)[0]
    rivers = write_rivers(
        tmp_path / "r.nc", [{LAND: 1.0}, {(0, 7): 1.0}, {(5, 6): 1.0}]
    )
    listed = write_list(tmp_path / "r.yaml", LAND, (0, 7), (5, 0))
    got = by_id(low_salinity(name, places(), rivers=rivers, rivers_listed=listed))
    assert got["low_salinity.anywhere"].value == 1.0
    away = got["low_salinity.away_from_rivers"]
    assert away.value == 3.0
    assert "2 river cell(s)" in away.message
    assert "no cell for the listed river(s) r2" in away.message


def test_the_cells_beside_a_river_do_not_wrap_around_the_grid(
    register, places, tmp_path
):
    salt = salt_field(2)
    salt[0, TOP, 1, 0] = 2.0  # the other side of the grid from (0, 7)
    salt[0, TOP, 5, 7] = 3.0
    name = register(salt=salt)[0]
    rivers = write_rivers(tmp_path / "r.nc", [{(0, 7): 1.0}])
    listed = write_list(tmp_path / "r.yaml", (0, 7))
    got = by_id(low_salinity(name, places(), rivers=rivers, rivers_listed=listed))
    assert got["low_salinity.away_from_rivers"].value == 2.0


@pytest.mark.parametrize("second, judged", [((0, 7), True), ((0, 6), False)])
def test_several_river_files_must_have_the_same_cells(
    register, places, tmp_path, second, judged
):
    name = register()[0]
    files = [
        write_rivers(tmp_path / f"r{i}.nc", [{cell: 1.0}])
        for i, cell in enumerate([(0, 7), second])
    ]
    listed = write_list(tmp_path / "r.yaml", (0, 7))
    got = by_id(low_salinity(name, places(), rivers=files, rivers_listed=listed))
    away = got["low_salinity.away_from_rivers"]
    if judged:
        assert away.value == 30.0
    else:
        assert (away.level, away.cause) == (UNEVALUATED, FAULT)
        assert "same cells" in away.message


@pytest.mark.parametrize("fault", ["missing", "empty", "shape", "nobody"])
def test_rivers_that_cannot_be_had_leave_the_rest_judged(
    register, places, tmp_path, fault
):
    name = register()[0]
    rivers = tmp_path / "r.nc"
    listed = write_list(tmp_path / "r.yaml", (0, 7))
    if fault == "empty":
        rivers.write_bytes(b"")
    elif fault == "shape":
        write_rivers(rivers, [{(0, 0): 1.0}], shape=(NY + 1, NX))
    elif fault == "nobody":
        write_rivers(rivers, [{(5, 0): 1.0}])
    got = by_id(low_salinity(name, places(), rivers=rivers, rivers_listed=listed))
    away = got["low_salinity.away_from_rivers"]
    assert (away.level, away.cause) == (UNEVALUATED, FAULT)
    assert got["low_salinity.anywhere"].value == 30.0


@pytest.mark.parametrize("which", ["rivers", "rivers_listed"])
def test_rivers_and_their_list_go_together(register, places, tmp_path, which):
    with pytest.raises(ValueError, match="or neither"):
        low_salinity(register()[0], places(), **{which: tmp_path / "x"})


# -- left out by distance ------------------------------------------------------------------


def leaving(name, row, col, leave_out):
    return {**point(name, row, col), "leave_out_km": leave_out}


def rivers_at_the_corner(tmp_path):
    """One river at (0, 7): it and (0, 6), (1, 6), (1, 7) are left out."""
    return {
        "rivers": write_rivers(tmp_path / "r.nc", [{(0, 7): 1.0}]),
        "rivers_listed": write_list(tmp_path / "r.yaml", (0, 7)),
    }


@pytest.mark.parametrize(
    "side, value, gone", [(0.01, 30.0, 2), (0.0, 30.0, 2), (-0.01, 4.0, 1)]
)
def test_leave_out_km_takes_the_cells_within_its_distance(
    register, places, tmp_path, side, value, gone
):
    salt = salt_field(2)
    salt[1, TOP, 4, 3] = 4.0  # one cell east of the point
    name = register(salt=salt)[0]
    reach = km((4, 2), (4, 3)) + side
    listed = places(points=[leaving("mouth", 4, 2, reach)])
    got = by_id(low_salinity(name, listed, **rivers_at_the_corner(tmp_path)))
    away = got["low_salinity.away_from_rivers"]
    assert away.value == value
    # one cell beyond the point's own when the neighbor is just inside
    count = 1 if gone == 1 else 3
    assert f"{count} wet cell(s) within the leave_out_km" in away.message
    assert f"mouth ({reach:g} km)" in away.message
    assert f"and {WET - 4 - count} wet cells)" in away.message
    # every other record keeps its cells
    assert got["low_salinity.anywhere"].value == 4.0
    assert got["low_salinity.surface.mouth"].value == 30.0


def test_two_points_that_overlap_count_their_cells_once(register, places, tmp_path):
    name = register()[0]
    reach = km((4, 2), (4, 3)) + 0.01  # columns 1 to 3, and 2 to 4, of row 4
    listed = places(points=[leaving("a", 4, 2, reach), leaving("b", 4, 3, reach)])
    away = by_id(low_salinity(name, listed, **rivers_at_the_corner(tmp_path)))[
        "low_salinity.away_from_rivers"
    ]
    both = {
        (row, col)
        for row in range(NY)
        for col in range(NX)
        if min(km((row, col), (4, 2)), km((row, col), (4, 3))) <= reach
    }
    assert f"{len(both)} wet cell(s) within" in away.message
    assert f"and {WET - 4 - len(both)} wet cells)" in away.message
    assert f"point(s) a ({reach:g} km), b ({reach:g} km) are left out" in away.message


def test_a_leave_out_with_no_wet_cell_leaves_out_nothing(register, places, tmp_path):
    salt = salt_field(2)
    salt[0, TOP, 4, 4] = 4.0
    name = register(salt=salt)[0]
    listed = places(points=[leaving("dry", *LAND, 1.0), leaving("wet", 0, 0, 1.0)])
    away = by_id(low_salinity(name, listed, **rivers_at_the_corner(tmp_path)))[
        "low_salinity.away_from_rivers"
    ]
    assert away.value == 4.0
    assert "1 wet cell(s) within the leave_out_km of the point(s) wet" in away.message
    assert "point(s) dry (1 km), so nothing is left out for them" in away.message


def test_only_dry_points_do_not_read_as_left_out(register, places, tmp_path):
    listed = places(points=[leaving("dry", *LAND, 1.0)])
    away = by_id(low_salinity(register()[0], listed, **rivers_at_the_corner(tmp_path)))[
        "low_salinity.away_from_rivers"
    ]
    assert "the points left out" not in away.message
    assert "so nothing is left out for them" in away.message


def test_everything_left_out_is_not_judged(register, places, tmp_path):
    name = register()[0]
    listed = places(points=[leaving("all", 3, 3, 5000.0)])
    got = by_id(low_salinity(name, listed, **rivers_at_the_corner(tmp_path)))
    away = got["low_salinity.away_from_rivers"]
    assert (away.level, away.cause, away.value) == (UNEVALUATED, FAULT, None)
    assert "no wet cell is left to judge" in away.message
    assert f"{WET} wet cell(s) within" in away.message
    assert got["low_salinity.anywhere"].value == 30.0


def test_leave_out_km_needs_rivers(register, places):
    listed = places(points=[leaving("mouth", 1, 1, 100.0)])
    with pytest.raises(ValueError, match="mouth .*only with rivers"):
        low_salinity(register()[0], listed)


@pytest.mark.parametrize(
    "content",
    [
        {"points": [leaving("a", 1, 1, 0)]},
        {"points": [leaving("a", 1, 1, -5)]},
        {"points": [leaving("a", 1, 1, float("inf"))]},
        {"points": [leaving("a", 1, 1, None)]},
        {"points": [leaving("a", 1, 1, True)]},
        {"leave_out_km": 5},
        {"sites": sites({**site("a", 1, 1), "leave_out_km": 5})},
    ],
)
def test_a_leave_out_km_that_is_refused(register, places, tmp_path, content):
    with pytest.raises(ValueError, match="leave_out_km"):
        low_salinity(register()[0], places(**content), **rivers_at_the_corner(tmp_path))


#: The records and table row of this run without ``leave_out_km``, written out from the
#: code before the key was there.
_AT = "2012-01-01T12:00:00"
_CELL = {"lon": 74.0, "lat": 14.0}
_LOWEST = (
    f"4, at layer 3 of 3 (the top is 3), row 4, column 4 (counted from 0) at {_AT}"
)
_FOUND = {"source": "low0:src0", "quantity": "salt", "value": 4.0, "when": _AT}
AS_BEFORE = [
    {
        "id": "low_salinity.anywhere",
        **_FOUND,
        "where": _CELL,
        "message": f"the lowest salinity of any wet cell at any level is {_LOWEST} "
        "(of 2 records and 47 wet cells)",
    },
    {
        "id": "low_salinity.away_from_rivers",
        **_FOUND,
        "where": _CELL,
        "message": f"the lowest salinity of any wet cell away from the rivers is {_LOWEST} "
        "(of 2 records and 43 wet cells); 1 river cell(s) and the cells around them "
        "are left out",
    },
    {
        "id": "low_salinity.surface.mouth",
        **_FOUND,
        "where": _CELL,
        "message": "within 10 km of mouth (1 wet cells), the lowest surface salinity "
        f"is {_LOWEST}",
    },
    {
        "id": "low_salinity.column.mouth",
        **_FOUND,
        "where": _CELL,
        "message": "within 10 km of mouth (1 wet cells), the lowest salinity at any "
        f"level is {_LOWEST}",
    },
    {
        "id": "low_salinity.unusable",
        "source": "low0:src0",
        "quantity": "salt",
        "where": {},
        "level": "pass",
        "message": "every salinity of the 47 wet cells is usable",
    },
]
AS_BEFORE_ROW = {
    "name": "mouth",
    "kind": "point",
    "lat": 14.0,
    "lon": 74.0,
    "within_km": 10.0,
    "wet_cells": 1,
    **{
        f"{layer}_{key}": value
        for layer in ("surface", "column")
        for key, value in (
            ("lowest", 4.0),
            ("lon", 74.0),
            ("lat", 14.0),
            ("when", _AT),
            ("layer", 3),
        )
    },
}


def test_without_leave_out_km_the_records_are_as_before(register, places, tmp_path):
    salt = salt_field(2)
    salt[0, TOP, 4, 4] = 4.0
    name = register(salt=salt)[0]
    result = low_salinity(
        name,
        places(points=[point("mouth", 4, 4)]),
        **rivers_at_the_corner(tmp_path),
    )
    assert [r.model_dump(exclude_none=True) for r in result.records] == AS_BEFORE
    assert result.table.reset_index().to_dict("records") == [AS_BEFORE_ROW]


def test_a_leave_out_through_a_suite_page(register, places, tmp_path):
    salt = salt_field(2)
    salt[0, TOP, 4, 4] = 20.0  # would report without leave_out_km
    name = register(salt=salt)[0]
    listed = places(points=[leaving("delta", 4, 4, 1.0)])
    args = {k: str(v) for k, v in rivers_at_the_corner(tmp_path).items()}
    result, written = run_page(tmp_path, name, listed, **args)
    records = {r["id"]: r for r in written["checks"]}
    assert records["low_salinity.away_from_rivers"]["level"] == "pass"
    assert result.verdict == "pass"


# -- columns below a number --------------------------------------------------------------


def below_run(register, change, n=3, times=None, **kw):
    times = daily("2012-01-01", n) if times is None else times
    salt = salt_field(len(times))
    change(salt)
    return register(times, salt, **kw)[0]


def column_rows(result, name="anywhere"):
    """Return ``[(when, columns)]`` of a group's rows of the table."""
    if result.table is None or "columns" not in result.table:
        return []
    table = result.table[result.table["kind"] == "columns"]
    table = table[table.index == name]
    return list(zip(table["when"], table["columns"], strict=True))


DAY = ["2012-01-01T12:00:00", "2012-01-02T12:00:00", "2012-01-03T12:00:00"]


def test_a_column_below_at_any_level_counts_once(register, places):
    def change(salt):
        salt[0, TOP, 1, 1] = -1.0  # at the top only
        salt[0, 0, 1, 2] = -1.0  # at the bottom only
        salt[0, 0:2, 4, 4] = -1.0  # at two levels: one column
        salt[0, TOP, 4, 5] = 0.0  # exactly the number: not below
        salt[0, :, LAND[0], LAND[1]] = -5.0  # land

    result = low_salinity(below_run(register, change), places(), columns_below=0)
    record = by_id(result)["low_salinity.columns_below.anywhere"]
    assert (record.value, record.level, record.when) == (3, "info", DAY[0])
    assert record.where == {}
    assert "below 0 at any level" in record.message
    assert "1 of the 3 records read" in record.message
    assert "3 different column(s)" in record.message
    assert column_rows(result) == [(DAY[0], 3)]


def test_the_number_may_be_any_finite_one(register, places):
    def change(salt):
        salt[0, TOP, 1, 1] = 4.9

    name = below_run(register, change)
    result = low_salinity(name, places(), columns_below=np.float32(5))
    assert by_id(result)["low_salinity.columns_below.anywhere"].value == 1


def test_the_largest_number_is_the_first_record_that_has_it(register, places):
    def change(salt):
        salt[0, TOP, 0, 0] = -1.0
        salt[1, TOP, 1, 0:2] = -1.0
        salt[2, TOP, 4, 0:2] = -1.0

    result = low_salinity(below_run(register, change), places(), columns_below=0)
    record = by_id(result)["low_salinity.columns_below.anywhere"]
    assert (record.value, record.when) == (2, DAY[1])
    assert "3 of the 3 records read" in record.message
    assert "5 different column(s)" in record.message
    assert column_rows(result) == [(DAY[0], 1), (DAY[1], 2), (DAY[2], 2)]
    assert str(result.table["columns"].dtype) == "Int64"


def test_no_column_below(register, places):
    listed = places(points=[point("p", 1, 1)])
    result = low_salinity(register()[0], listed, columns_below=0)
    got = by_id(result)
    for name in ("anywhere", "p"):
        record = got[f"low_salinity.columns_below.{name}"]
        assert (record.value, record.level, record.when) == (0, "info", None)
        assert "0 of the 2 records read" in record.message
        assert column_rows(result, name) == []
    table = low_salinity(register()[0], places(), columns_below=0).table
    assert table.empty
    assert table.query("kind == 'columns'")[["when", "columns"]].empty
    assert low_salinity(register()[0], places()).table is None


def test_the_columns_of_a_point_are_those_of_its_circle(register, places):
    def change(salt):
        salt[0, TOP, 4, 4] = -1.0  # in
        salt[1, 0, 4, 5] = -1.0  # in, on another day
        salt[1, TOP, 4, 6] = -1.0  # out
        salt[2, TOP, 0, 0:4] = -1.0  # out

    listed = places(points=[point("p", 4, 4, km((4, 4), (4, 5)) + 0.01)])
    result = low_salinity(below_run(register, change), listed, columns_below=0)
    got = by_id(result)
    near = got["low_salinity.columns_below.p"]
    assert (near.value, near.when) == (1, DAY[0])
    assert near.where == {"lon": 74.0, "lat": 14.0}
    assert "(3 wet cells)" in near.message
    assert "2 of the 3 records read" in near.message
    assert "2 different column(s)" in near.message
    assert column_rows(result, "p") == [(DAY[0], 1), (DAY[1], 1)]
    assert got["low_salinity.columns_below.anywhere"].value == 4
    assert column_rows(result) == [(DAY[0], 1), (DAY[1], 2), (DAY[2], 4)]
    assert result.table.loc["p"]["wet_cells"].iloc[0] == 3
    assert str(result.table["wet_cells"].dtype) == "Int64"


def test_of_two_records_at_one_time_the_last_counts_for_columns(register, places):
    times = daily("2012-01-01", 3)[[0, 1, 1]]

    def change(salt):
        salt[1, TOP, 0, 0:5] = -1.0  # superseded
        salt[2, TOP, 4, 4] = -1.0

    name = below_run(register, change, times=times)
    result = low_salinity(name, places(), columns_below=0)
    record = by_id(result)["low_salinity.columns_below.anywhere"]
    assert (record.value, record.when) == (1, DAY[1])
    assert "1 of the 3 records read" in record.message
    assert "1 different column(s)" in record.message
    assert "1 record(s) at a time already counted" in record.message
    assert column_rows(result) == [(DAY[1], 1)]


def test_a_daily_mean_is_dated_by_the_middle_of_its_day(register, places):
    windows = windowed("2012-01-01", [1] * 3)

    def change(salt):
        salt[1, TOP, 4, 4] = -1.0

    name = below_run(register, change, times=windows[:, 1], windows=windows)
    result = low_salinity(name, places(), columns_below=0)
    assert by_id(result)["low_salinity.columns_below.anywhere"].when == DAY[1]
    assert column_rows(result) == [(DAY[1], 1)]


@pytest.mark.parametrize("bad", [np.nan, -1e37])
def test_a_bad_value_is_not_below(register, places, bad):
    def change(salt):
        salt[0, TOP, 4, 4] = bad
        salt[0, TOP, 4, 5] = -1.0

    listed = places(points=[point("fine", 1, 1), point("hit", 4, 4)])
    result = low_salinity(below_run(register, change), listed, columns_below=0)
    got = by_id(result)
    anywhere = got["low_salinity.columns_below.anywhere"]
    assert (anywhere.value, anywhere.level) == (1, "info")
    assert "not usable" in anywhere.message
    hit = got["low_salinity.columns_below.hit"]
    assert (hit.value, hit.level) == (0, "info")
    assert "not usable" in hit.message
    assert "not usable" not in got["low_salinity.columns_below.fine"].message


def test_a_group_with_nothing_to_judge(register, places):
    def change(salt):
        salt[:, :, 4, 4] = np.nan

    listed = places(points=[point("dry", *LAND), point("lost", 4, 4)])
    result = low_salinity(below_run(register, change), listed, columns_below=0)
    got = by_id(result)
    nearest = f"nearest is {km(LAND, (2, 4)):.1f} km"
    for name, said in (("dry", nearest), ("lost", "no usable salinity")):
        record = got[f"low_salinity.columns_below.{name}"]
        assert (record.level, record.cause, record.value) == (UNEVALUATED, FAULT, None)
        assert said in record.message
    assert got["low_salinity.columns_below.anywhere"].level == "info"


@pytest.mark.parametrize("with_sites", [True, False])
def test_columns_below_changes_no_other_record_or_row(
    register, places, tmp_path, with_sites
):
    salt = salt_field(2)
    salt[0, TOP, 4, 4] = -1.0
    name = register(salt=salt)[0]
    more = {"sites": sites(site("s", 4, 4))} if with_sites else {}
    listed = places(points=[point("mouth", 4, 4)], **more)
    without = low_salinity(name, listed, **rivers_at_the_corner(tmp_path))
    with_ = low_salinity(
        name, listed, columns_below=0, **rivers_at_the_corner(tmp_path)
    )
    added = [
        "low_salinity.columns_below.anywhere",
        "low_salinity.columns_below.mouth",
    ]
    assert [
        r.id for r in with_.records if r.id not in [o.id for o in without.records]
    ] == (added)
    assert [r for r in with_.records if r.id not in added] == without.records
    old = with_.table[with_.table["kind"] != "columns"][without.table.columns]
    assert old.to_csv() == without.table.to_csv()
    assert "columns" not in without.table


@pytest.mark.parametrize(
    "number", [True, False, np.bool_(True), np.nan, np.inf, -np.inf, "0", [0]]
)
def test_a_columns_below_that_is_refused(register, places, number):
    with pytest.raises(ValueError, match="columns_below"):
        low_salinity(register()[0], places(), columns_below=number)


def test_a_point_named_anywhere_is_refused_only_with_columns_below(register, places):
    name = register()[0]
    listed = places(points=[point("anywhere", 1, 1)])
    low_salinity(name, listed)
    with pytest.raises(ValueError, match="named 'anywhere'"):
        low_salinity(name, listed, columns_below=0)


@pytest.mark.parametrize("bad", [np.nan, 1e37])
def test_only_the_records_that_count_say_what_is_usable(register, places, bad):
    times = daily("2012-01-01", 2)[[0, 0]]

    def lost_in_the_counted(salt):
        salt[1, :, 4, 4] = bad

    def bad_only_in_the_superseded(salt):
        salt[0, TOP, 4, 4] = bad

    listed = places(points=[point("p", 4, 4)])
    for change, level, value in (
        (lost_in_the_counted, UNEVALUATED, None),
        (bad_only_in_the_superseded, "info", 0),
    ):
        name = below_run(register, change, times=times)
        record = by_id(low_salinity(name, listed, columns_below=0))[
            "low_salinity.columns_below.p"
        ]
        assert (record.level, record.value) == (level, value)
        if value is None:
            assert "no usable salinity" in record.message
        else:
            assert "not usable" not in record.message


def test_columns_below_through_a_suite_page(register, places, tmp_path):
    def change(salt):
        salt[0, TOP, 4, 4] = 20.0
        salt[1, 0, 1, 1] = -0.5

    name = below_run(register, change)
    listed = places(points=[point("p", 1, 1)])
    result, written = run_page(tmp_path, name, listed, columns_below=0)
    records = {r["id"]: r for r in written["checks"]}
    for group in ("anywhere", "p"):
        record = records[f"low_salinity.columns_below.{group}"]
        assert (record["level"], record["value"]) == ("info", 1)
    assert result.verdict == "stop"  # of anywhere, below 0: the counts judge nothing
    table = written_table(tmp_path)
    rows = table[table["kind"] == "columns"]
    assert list(rows["name"]) == ["anywhere", "p"]
    assert list(rows["when"]) == [DAY[1]] * 2
    assert list(rows["columns"]) == [1, 1]


def written_table(tmp_path):
    (path,) = (tmp_path / "out").rglob("metrics/low_*.csv")
    return pd.read_csv(path)


@pytest.mark.parametrize("how", ["nothing below", "missing output"])
def test_a_table_without_rows_through_a_suite_page(register, places, tmp_path, how):
    name, path = register()
    if how == "missing output":
        path.unlink()
    result, _ = run_page(tmp_path, name, places(), columns_below=0)
    assert result.verdict == ("info" if how == "nothing below" else UNEVALUATED)
    table = written_table(tmp_path)
    assert table.empty
    assert list(table.columns) == ["name", "kind", "when", "columns"]


# -- what cannot be read, and mistakes ---------------------------------------------------


@pytest.mark.parametrize("how", ["missing", "empty"])
def test_a_missing_or_empty_output_could_not_be_evaluated(register, places, how):
    name, path = register()
    if how == "missing":
        path.unlink()
    else:
        path.write_bytes(b"")
    listed = places(points=[point("p", 1, 1)], sites=sites(site("s", 4, 4)))
    ids = [
        "low_salinity.anywhere",
        "low_salinity.surface.p",
        "low_salinity.column.p",
        "low_salinity.fresh_pct.s",
        "low_salinity.unusable",
    ]
    counts = [f"low_salinity.columns_below.{name}" for name in ("anywhere", "p")]
    for number, expected in ((None, ids), (0, ids[:-1] + counts + ids[-1:])):
        result = low_salinity(name, listed, columns_below=number)
        assert [r.id for r in result.records] == expected
        assert {(r.level, r.cause) for r in result.records} == {(UNEVALUATED, FAULT)}


def test_a_read_error_in_the_middle_of_the_pass(register, places, monkeypatch):
    calls = []

    def fails_in_the_second_record(x):
        calls.append(None)
        if len(calls) > NS:
            raise RuntimeError("NetCDF: HDF error")
        return ~np.isfinite(x)

    name = register()[0]
    monkeypatch.setattr(salinity_checks, "unusable", fails_in_the_second_record)
    result = low_salinity(name, places(points=[point("p", 1, 1)]))
    assert len(calls) == NS + 1
    assert {(r.level, r.cause) for r in result.records} == {(UNEVALUATED, FAULT)}
    assert "HDF error" in result.records[0].message


@pytest.mark.parametrize(
    "content, match",
    [
        ({"extra": 1}, "extra"),
        ({"points": [point("a", 1, 1), point("a", 2, 2)]}, "more than once"),
        ({"sites": sites(site("a", 1, 1), site("a", 2, 2))}, "more than once"),
        ({"points": [{"name": "a", **at(1, 1)}]}, "no within_km"),
        ({"points": [{**point("a", 1, 1), "depth": 1}]}, "depth"),
        ({"points": [point("a.b", 1, 1)]}, "name"),
        ({"sites": sites(site("a", 1, 1), below=())}, "below"),
    ],
)
def test_a_mistake_in_the_list_of_places_raises(register, places, content, match):
    with pytest.raises(ValueError, match=match):
        low_salinity(register()[0], places(**content))


def test_a_source_with_no_records_raises(register, places):
    with pytest.raises(ValueError, match="no records"):
        low_salinity(register(np.array([]), salt_field(0))[0], places())


# -- through a suite ---------------------------------------------------------------------

LIMITS = {
    "low_salinity.anywhere": {"stop": {"below": 0}},
    "low_salinity.away_from_rivers": {"report": {"below": 25}},
    "low_salinity.surface.*": {"report": {"below": 10}},
    "low_salinity.surface.mouth": {"report": {"below": 2}},
    "low_salinity.column.*": {"report": {"below": 1}},
    "low_salinity.fresh_pct.*": {"report": {"above": 50}},
}


def run_page(tmp_path, source, listed, **args):
    limits = {k: {**v, "basis": "made up"} for k, v in LIMITS.items()}
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": limits}))
    suite = {
        "name": "low",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "limits": str(tmp_path / "limits.yaml"),
        "pages": [
            {
                "title": "Low salinity",
                "check": {
                    "call": "ocean_metrics.salinity_checks:low_salinity",
                    "args": {"source": source, "places": str(listed), **args},
                },
            }
        ],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    result = run_suite(path)
    return result, json.loads(result.checks_file.read_text())


@pytest.mark.parametrize(
    "lowest, verdict",
    [(30.0, "pass"), (5.0, "report"), (-1.0, "stop"), (np.nan, UNEVALUATED)],
)
def test_each_verdict_through_a_suite_page(register, places, tmp_path, lowest, verdict):
    def change(salt):
        salt[0, TOP, 4, 4] = lowest

    name = month_run(register, change=change)
    listed = places(
        points=[point("other", 4, 4), point("mouth", 4, 4)],
        sites=sites(site("s", 4, 4)),
    )
    result, written = run_page(tmp_path, name, listed)
    assert result.verdict == verdict
    records = {r["id"]: r for r in written["checks"]}
    if verdict == "report":
        assert records["low_salinity.surface.other"]["level"] == "report"
        assert records["low_salinity.surface.other"]["limit"]["name"] == (
            "low_salinity.surface.*"
        )
        assert records["low_salinity.surface.mouth"]["level"] == "pass"


@pytest.mark.parametrize("lowest, level", [(30.0, "pass"), (20.0, "report")])
def test_rivers_through_a_suite_page(register, places, tmp_path, lowest, level):
    salt = salt_field(2)
    salt[0, TOP, 4, 4] = lowest
    name = register(salt=salt)[0]
    rivers = write_rivers(tmp_path / "r.nc", [{(0, 7): 1.0}])
    listed = write_list(tmp_path / "r.yaml", (0, 7))
    result, written = run_page(
        tmp_path, name, places(), rivers=str(rivers), rivers_listed=str(listed)
    )
    records = {r["id"]: r for r in written["checks"]}
    assert records["low_salinity.away_from_rivers"]["level"] == level
    assert result.verdict == level


def test_a_month_not_whole_is_not_judged_by_its_limit(register, places, tmp_path):
    def fresh(salt):
        salt[:, TOP, 4, 4] = 5.0

    name = month_run(register, days=5, change=fresh)
    _, written = run_page(tmp_path, name, places(sites=sites(site("s", 4, 4))))
    records = {r["id"]: r for r in written["checks"]}
    assert records["low_salinity.fresh_pct.s"]["level"] == "info"


@pytest.mark.parametrize("how", ["missing", "empty"])
def test_a_missing_or_empty_output_through_a_suite_page(
    register, places, tmp_path, how
):
    name, path = register()
    if how == "missing":
        path.unlink()
    else:
        path.write_bytes(b"")
    result, written = run_page(tmp_path, name, places())
    assert result.verdict == UNEVALUATED
    assert {r["cause"] for r in written["checks"]} == {FAULT}


def test_a_truncated_output_fails_its_suite_page(register, places, tmp_path):
    name, path = register()
    gc.collect()
    FILE_CACHE.clear()  # or the handle of the whole file is read again
    path.write_bytes(path.read_bytes()[:-200])
    result, written = run_page(tmp_path, name, places())
    assert result.verdict == UNEVALUATED
    assert [(r["id"], r["cause"]) for r in written["checks"]] == [("check.page", FAULT)]


def test_the_scan_reads_each_record_at_the_cost_of_its_chunks(
    register, places, monkeypatch
):
    name, _ = register(daily("2012-01-01", 3))
    read = []
    real = salinity_checks.values_of
    monkeypatch.setattr(
        salinity_checks, "values_of", lambda x: read.append(x.shape) or real(x)
    )
    low_salinity(name, places())
    assert read == [(NS, NY, NX)] * 3
