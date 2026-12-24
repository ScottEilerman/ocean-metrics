"""The rivers that were meant: ``rivers_expected`` and ``stations_adjusted``.

The river files here are small made-up ones in the layout roms-tools writes. The grid has
cells of 0.1 degree at the equator, 11.1 km. Every file has

* ``broad``, listed with 4000 m3/s and spread over four cells: 3000 of it in three cells
  under its own name, and the fourth merged with a small station of 8 m3/s into an entry
  that is named after the small one;
* ``narrow``, listed with 800 m3/s, in one cell;
* a small river of 20 m3/s that is in no list, far from both.

The flow of each has a season, of which the listed discharge is the mean over 2011.
"""

from __future__ import annotations

import gc
import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr
import yaml
from xarray.backends.file_manager import FILE_CACHE

from ocean_metrics import river_checks, river_inputs
from ocean_metrics.checks import FAULT, UNEVALUATED, judge
from ocean_metrics.limits import load
from ocean_metrics.river_checks import rivers_expected, stations_adjusted, total_flow
from ocean_metrics.suites.run import run_suite

NY, NX = 20, 40
LON, LAT = np.meshgrid(10.0 + 0.1 * np.arange(NX), 0.1 * np.arange(NY))
KM = 111.195  # of a degree on a great circle
#: 2011 with a record to spare at each end, as roms-tools pads its files
DAYS = np.arange("2010-12-31", "2012-01-02", dtype="datetime64[D]")
YEAR = {"start": "2011-01-01", "end": "2012-01-01"}
TRACERS = ["temp", "salt", "ALK", "DIC"]
#: alkalinity by month, and DIC the same all year
ALK = [2000.0] * 5 + [1000.0] * 5 + [2000.0] * 2
CARBON = {"ALK": ALK, "DIC": 1500.0}

BROAD = {
    "name": "Station_B",
    "flow": 3000.0,
    "cells": {(15, 5): 0.25, (15, 6): 0.5, (15, 7): 0.25},
    **CARBON,
}
#: the fourth cell of broad: 1000 m3/s of its water and 8 of a small station
MERGED = {"name": "overlap_A", "flow": 1008.0, "cells": {(15, 8): 1.0}, **CARBON}
NARROW = {"name": "Station_N", "flow": 800.0, "cells": {(5, 15): 1.0}}
SMALL = {"name": "Station_S", "flow": 20.0, "cells": {(10, 35): 1.0}}

LISTED_BROAD = {"name": "broad", "lon": 10.6, "lat": 1.5, "discharge": 4000.0}
LISTED_NARROW = {"name": "narrow", "lon": 11.5, "lat": 0.5, "discharge": 800.0}

LIMITS = {
    "rivers.flow_ratio.broad": {"stop": {"below": 0.8, "above": 1.25}},
    "rivers.flow_ratio.narrow": {"stop": {"below": 0.8, "above": 1.25}},
    "rivers.farthest_cell_km.broad": {"stop": {"above": 50}},
    "rivers.farthest_cell_km.narrow": {"stop": {"above": 50}},
    "rivers.largest_cell_flow": {"stop": {"above": 1600}},
    "rivers.largest_unlisted_flow": {"stop": {"above": 100}},
    "rivers.area_flow.gulf": {"stop": {"above": 10}},
    "rivers.tracer_error_pct.broad.ALK": {"stop": {"above": 1}},
    "rivers.tracer_error_pct.broad.DIC": {"stop": {"above": 1}},
}


@pytest.fixture(autouse=True)
def _release_netcdf_handles():
    """Close every file a test left open before the next one (see test_river_inputs)."""
    yield
    gc.collect()
    FILE_CACHE.clear()


def season(days):
    """Return a factor for each day whose mean over 2011 is 1."""

    def wave(x):
        return 1 + 0.5 * np.sin(2 * np.pi * (x - DAYS[0]).astype(float) / 365.25)

    year = np.arange("2011-01-01", "2012-01-01", dtype="datetime64[D]")
    return wave(days) / wave(year).mean()


def month_of(days):
    return days.astype("datetime64[M]").astype(int) % 12


def by_day(value, days):
    """Return a tracer's value, one or one for each month, on each day."""
    return np.broadcast_to(np.array(value, dtype=float), 12)[month_of(days)]


@pytest.fixture
def grid(tmp_path):
    path = tmp_path / "grid.nc"
    both = ("eta_rho", "xi_rho")
    xr.Dataset({"lon_rho": (both, LON), "lat_rho": (both, LAT)}).to_netcdf(path)
    return path


@pytest.fixture
def river_file(tmp_path):
    """Return ``write(entries, days, change, name) -> path`` of a river file.

    ``change`` is called with the dataset before it is written.
    """

    def write(entries, days=DAYS, change=None, name="rivers.nc", tracers=TRACERS):
        n, both = len(entries), ("eta_rho", "xi_rho")
        volume = np.zeros((days.size, n))
        tracer = np.zeros((days.size, len(tracers), n), dtype="float32")
        index, fraction = np.zeros((2, NY, NX), dtype="float32")
        for i, entry in enumerate(entries):
            volume[:, i] = entry["flow"] * season(days)
            for k, tracer_name in enumerate(tracers):
                value = entry.get(tracer_name, 1.0 if tracer_name == "salt" else 100.0)
                tracer[:, k, i] = by_day(value, days)
            for cell, part in entry["cells"].items():
                index[cell], fraction[cell] = i + 1, part
        ds = xr.Dataset(
            {
                "river_volume": (("river_time", "nriver"), volume),
                "river_tracer": (("river_time", "ntracers", "nriver"), tracer),
                "river_index": (both, index),
                "river_fraction": (both, fraction),
            },
            coords={
                "nriver": ("nriver", np.arange(1, n + 1)),
                "river_name": ("nriver", np.array([e["name"] for e in entries])),
                "tracer_name": ("ntracers", np.array(tracers)),
                "abs_time": ("river_time", days.astype("datetime64[ns]")),
                "river_time": (
                    "river_time",
                    (days - np.datetime64("2000-01-01")).astype(float),
                    {
                        "long_name": "relative time: days since 2000-01-01 00:00:00",
                        "units": "days",
                    },
                ),
            },
        )
        if change is not None:
            ds = change(ds)
        ds.to_netcdf(tmp_path / name)
        return tmp_path / name

    return write


@pytest.fixture
def listed(tmp_path):
    """Return ``write(rivers, **fields) -> path`` of a list of rivers."""

    def write(*rivers, **fields):
        content = {"source": "made up", "within_km": 30, "rivers": list(rivers)}
        path = tmp_path / "expected.yaml"
        path.write_text(yaml.safe_dump({**content, **fields}))
        return path

    return write


@pytest.fixture
def check(grid, river_file, listed):
    """Return ``run(entries, rivers, **fields) -> (records by id, table)``."""

    def run(entries, rivers=(LISTED_BROAD, LISTED_NARROW), window=YEAR, **fields):
        result = rivers_expected(
            river_file(entries), grid, listed(*rivers, **fields), **window
        )
        return {r.id: r for r in result.records}, result.table

    return run


ALL = [BROAD, MERGED, NARROW, SMALL]


# -- the water ---------------------------------------------------------------------------


def test_the_rivers_that_were_meant(check):
    records, table = check(ALL, total=5000)
    values = {id_: r.value for id_, r in records.items()}
    assert values == {
        # the merged cell counts for broad, with the 8 m3/s of the other station
        "rivers.flow_ratio.broad": pytest.approx(4008 / 4000),
        "rivers.farthest_cell_km.broad": pytest.approx(0.2 * KM, rel=1e-3),
        "rivers.flow_ratio.narrow": pytest.approx(1.0),
        "rivers.farthest_cell_km.narrow": pytest.approx(0.0, abs=1e-6),
        "rivers.largest_cell_flow": pytest.approx(1500 / 4008 * 4000),
        "rivers.largest_unlisted_flow": pytest.approx(20.0),
        "rivers.total_flow": pytest.approx(4828.0),
        "rivers.without_carbon": 0.0,
    }
    # the limits file judges all but the last two
    assert {id_ for id_, r in records.items() if r.level == "info"} == {
        "rivers.total_flow",
        "rivers.without_carbon",
    }
    assert {r.level for r in records.values()} == {None, "info"}
    assert {r.when for r in records.values()} == {"2011-01-01/2012-01-01"}
    assert "5,000 m3/s are listed, 0.97 times" in records["rivers.total_flow"].message
    assert "365 records" in records["rivers.total_flow"].message

    assert "365 records" in records["rivers.total_flow"].message
    flows = [1500, 1008, 800, 750, 750, 20]
    assert list(table["flow_m3s"]) == pytest.approx(flows)
    assert list(table.index) == ["broad", "broad", "narrow", "broad", "broad", ""]


def test_the_table_has_every_cell(check):
    _, table = check(ALL)
    assert len(table) == 6
    first = table.iloc[0]
    assert (first["eta_rho"], first["xi_rho"], first["entry"]) == (15, 6, 1)
    assert (first["name"], first["area"]) == ("Station_B", "")
    assert first["distance_km"] == pytest.approx(0, abs=1e-5)
    assert first["share_of_river"] == pytest.approx(1500 / 4008)
    assert first["flow_at_listed_m3s"] == pytest.approx(1500 / 4008 * 4000)
    small = table.iloc[-1]
    assert (small.name, small["nearest_listed"]) == ("", "narrow")
    assert np.isnan(small["share_of_river"])
    assert small["flow_at_listed_m3s"] == pytest.approx(20)
    assert table["flow_m3s"].is_monotonic_decreasing


def test_a_missing_river_has_the_ratio_0(check):
    records, _ = check([BROAD, MERGED, SMALL])
    missing = records["rivers.flow_ratio.narrow"]
    assert missing.value == 0
    assert missing.level is None  # so a limit can stop on it
    assert "The nearest water is" in missing.message
    assert "rivers.farthest_cell_km.narrow" not in records


def test_a_halved_river(check):
    records, _ = check([BROAD, MERGED, {**NARROW, "flow": 400.0}, SMALL])
    assert records["rivers.flow_ratio.narrow"].value == pytest.approx(0.5)


def test_a_river_that_enters_too_far_away(check):
    """45 km from its position, with 30 km allowed: missing, and an unlisted one."""
    records, _ = check([BROAD, MERGED, {**NARROW, "cells": {(1, 15): 1.0}}, SMALL])
    assert records["rivers.flow_ratio.narrow"].value == 0
    assert records["rivers.largest_unlisted_flow"].value == pytest.approx(800)
    away = "44.5 km away: 800 m3/s in cell eta_rho=1, xi_rho=15"
    assert away in records["rivers.flow_ratio.narrow"].message


def test_a_distance_of_its_own_brings_it_back(check):
    records, _ = check(
        [BROAD, MERGED, {**NARROW, "cells": {(1, 15): 1.0}}, SMALL],
        (LISTED_BROAD, {**LISTED_NARROW, "within_km": 50}),
    )
    assert records["rivers.flow_ratio.narrow"].value == pytest.approx(1.0)
    far = records["rivers.farthest_cell_km.narrow"]
    assert far.value == pytest.approx(0.4 * KM, rel=1e-3)
    assert far.where == {"lon": pytest.approx(11.5), "lat": pytest.approx(0.1)}


def test_the_share_that_never_enters_does_not_count(check):
    """The fractions of its cells add up to a half."""
    half = {**NARROW, "cells": {(5, 15): 0.5}}
    records, _ = check([BROAD, MERGED, half, SMALL])
    assert records["rivers.flow_ratio.narrow"].value == pytest.approx(0.5)


def test_an_entry_without_a_cell_is_not_in_the_total(check):
    records, _ = check([*ALL, {**SMALL, "name": "nowhere", "flow": 70, "cells": {}}])
    total = records["rivers.total_flow"]
    assert total.value == pytest.approx(4828)
    assert "70 m3/s more are in entries with no cell" in total.message


# -- whose water it is -------------------------------------------------------------------


def test_two_listed_rivers_40_km_apart(check):
    """Each keeps its own water, though both are within 60 km of either position."""
    one = {"name": "s1", "flow": 500.0, "cells": {(5, 10): 1.0}}
    two = {"name": "s2", "flow": 900.0, "cells": {(5, 14): 1.0}}
    at = {"lat": 0.5, "discharge": 1000.0}
    rivers = (
        {"name": "one", "lon": 11.05, **at},
        {"name": "two", "lon": 11.41, **at},
    )
    records, _ = check([one, two], rivers, within_km=60)
    assert records["rivers.flow_ratio.one"].value == pytest.approx(0.5)
    assert records["rivers.flow_ratio.two"].value == pytest.approx(0.9)


def test_a_cell_of_a_spread_river_at_the_mouth_of_another(check):
    """Of the four cells of one entry, three are 22 to 25 km from broad and one is 11 km from narrow.

    All its water belongs to broad, to which it is nearer on the whole.
    """
    cells = dict.fromkeys([(15, 5), (15, 6), (15, 7), (6, 15)], 0.25)
    records, _ = check(
        [{**BROAD, "flow": 4000.0, "cells": cells}, NARROW, SMALL],
        ({**LISTED_BROAD, "lat": 1.7}, LISTED_NARROW),
    )
    assert records["rivers.flow_ratio.broad"].value == pytest.approx(1.0)
    assert records["rivers.flow_ratio.narrow"].value == pytest.approx(1.0)
    assert records["rivers.farthest_cell_km.broad"].value > 140


def test_the_nearest_river_decides_even_when_another_reaches_farther(check):
    """The entry is 33 km from narrow, which takes 30, and 44 km from wide, which takes 60."""
    entry = {**NARROW, "cells": {(5, 18): 1.0}}
    wide = {"name": "wide", "lon": 12.2, "lat": 0.5, "discharge": 1.0, "within_km": 60}
    records, _ = check([BROAD, MERGED, entry], (LISTED_BROAD, LISTED_NARROW, wide))
    assert records["rivers.flow_ratio.narrow"].value == 0
    assert records["rivers.flow_ratio.wide"].value == 0
    assert records["rivers.largest_unlisted_flow"].value == pytest.approx(800)


def test_a_small_neighbor_hides_a_missing_river_only_when_it_is_within_reach(check):
    near = {"name": "neighbor", "flow": 700.0, "cells": {(5, 19): 1.0}}  # 44 km
    entries = [BROAD, MERGED, near]
    records, _ = check(entries)
    assert records["rivers.flow_ratio.narrow"].value == 0
    records, _ = check(entries, within_km=60)
    assert records["rivers.flow_ratio.narrow"].value == pytest.approx(700 / 800)


def test_the_number_of_cells_is_only_said(check):
    records, _ = check(ALL, ({**LISTED_BROAD, "cells": 7}, LISTED_NARROW))
    record = records["rivers.flow_ratio.broad"]
    assert record.value == pytest.approx(1.002)
    assert "4 cell(s) in 2 entries" in record.message
    assert "3,000 m3/s in 3 cell(s); 7 cell(s) are listed" in record.message


# -- too much in one place ---------------------------------------------------------------


def test_a_cell_over_the_limit_only_at_the_listed_flow(check):
    """A dry year: half the listed flow, and 1500 m3/s in the largest cell with all of it."""
    dry = [{**BROAD, "flow": 1500.0}, {**MERGED, "flow": 504.0}, NARROW, SMALL]
    records, table = check(dry)
    record = records["rivers.largest_cell_flow"]
    assert table["flow_m3s"].max() == pytest.approx(800)
    assert record.value == pytest.approx(1500 / 4008 * 4000)
    assert "750 m3/s in the window" in record.message
    assert "eta_rho=15, xi_rho=6" in record.message


def test_a_river_without_flow_has_no_share_to_scale(check):
    records, table = check([BROAD, MERGED, {**NARROW, "flow": 0.0}, SMALL])
    assert records["rivers.flow_ratio.narrow"].value == 0
    assert "rivers.farthest_cell_km.narrow" in records  # its entry is there
    assert records["rivers.largest_cell_flow"].value == pytest.approx(1500 / 1.002)
    assert np.isnan(table.loc["narrow", "flow_at_listed_m3s"])


def test_a_large_unlisted_river(check):
    stray = {"name": "stray", "flow": 1300.0, "cells": {(2, 30): 0.4, (2, 31): 0.6}}
    records, _ = check([*ALL, stray])
    record = records["rivers.largest_unlisted_flow"]
    assert record.value == pytest.approx(1300)  # the entry, not its largest cell
    assert record.where == {"lon": pytest.approx(13.1), "lat": pytest.approx(0.2)}
    assert "'stray'" in record.message
    assert "1 smaller one(s)" in record.message


def test_no_unlisted_river_is_0_and_not_a_gap(check):
    records, _ = check([BROAD, MERGED, NARROW])
    record = records["rivers.largest_unlisted_flow"]
    assert (record.value, record.level) == (0, None)


CIRCLE = {"name": "gulf", "lon": 13.4, "lat": 1.1, "within_km": 20}
SQUARE = {
    "name": "gulf",
    "polygon": [[13.3, 0.8], [13.7, 0.8], [13.7, 1.2], [13.3, 1.2]],
}


@pytest.mark.parametrize("area", [CIRCLE, SQUARE])
@pytest.mark.parametrize("turn", [0, -360])
def test_an_area_where_no_water_may_enter(check, area, turn):
    area = json.loads(json.dumps(area))
    if "polygon" in area:
        area["polygon"] = [[lon + turn, lat] for lon, lat in area["polygon"]]
    else:
        area["lon"] += turn
    records, table = check(ALL, areas=[area])
    assert records["rivers.area_flow.gulf"].value == pytest.approx(20)
    assert list(table["area"]) == [""] * 5 + ["gulf"]
    for cell in ((13, 35), (10, 31)):  # north of the area, and west of it
        elsewhere = {**SMALL, "cells": {cell: 1.0}}
        records, _ = check([BROAD, MERGED, NARROW, elsewhere], areas=[area])
        assert records["rivers.area_flow.gulf"].value == 0


def test_an_entry_with_one_cell_in_an_area_counts_whole(check):
    both = {**SMALL, "cells": {(10, 35): 0.25, (10, 31): 0.75}}
    records, _ = check([BROAD, MERGED, NARROW, both], areas=[CIRCLE])
    assert records["rivers.area_flow.gulf"].value == pytest.approx(20)


def test_a_listed_river_may_enter_in_an_area(check):
    area = {"name": "gulf", "lon": 11.5, "lat": 0.5, "within_km": 20}
    records, _ = check(ALL, areas=[area])
    assert records["rivers.area_flow.gulf"].value == 0


def test_a_grid_from_0_to_360_and_a_list_from_minus_180(tmp_path, river_file, listed):
    grid = tmp_path / "east.nc"
    both = ("eta_rho", "xi_rho")
    xr.Dataset({"lon_rho": (both, LON + 290), "lat_rho": (both, LAT)}).to_netcdf(grid)
    rivers = [{**r, "lon": r["lon"] - 70} for r in (LISTED_BROAD, LISTED_NARROW)]
    result = rivers_expected(river_file(ALL), grid, listed(*rivers), **YEAR)
    values = {r.id: r.value for r in result.records}
    assert values["rivers.flow_ratio.broad"] == pytest.approx(1.002)
    assert values["rivers.farthest_cell_km.narrow"] == pytest.approx(0, abs=1e-6)


# -- the tracers -------------------------------------------------------------------------

WITH_TRACERS = {**LISTED_BROAD, "tracers": CARBON}
ALK_ID, DIC_ID = (f"rivers.tracer_error_pct.broad.{t}" for t in ("ALK", "DIC"))


def test_the_tracers_by_month_and_the_same_all_year(check):
    records, table = check(ALL, (WITH_TRACERS, LISTED_NARROW))
    assert records[ALK_ID].value == pytest.approx(0, abs=1e-4)
    assert records[DIC_ID].value == pytest.approx(0, abs=1e-4)
    assert records[ALK_ID].level is None
    assert list(table.columns[-2:]) == ["ALK_error_pct", "DIC_error_pct"]
    assert table.loc["broad", "ALK_error_pct"].max() < 1e-4
    assert np.isnan(table.loc["narrow", "ALK_error_pct"])


def test_one_wrong_month(check):
    alk = [*ALK[:7], 1100.0, *ALK[8:]]
    entries = [{**e, "ALK": alk} for e in (BROAD, MERGED)]
    records, _ = check([*entries, NARROW, SMALL], (WITH_TRACERS, LISTED_NARROW))
    assert records[ALK_ID].value == pytest.approx(10, abs=1e-3)
    assert "1100 in Aug" in records[ALK_ID].message
    assert "1000 is listed" in records[ALK_ID].message
    assert records[DIC_ID].value == pytest.approx(0, abs=1e-4)


def test_the_mean_is_weighted_by_the_flow_and_the_table_has_the_cell(check):
    """The merged cell has the other station's water: 25 % of the flow is 8 % too high."""
    merged = {**MERGED, "DIC": 1620.0}
    records, table = check(
        [BROAD, merged, NARROW, SMALL], (WITH_TRACERS, LISTED_NARROW)
    )
    assert records[DIC_ID].value == pytest.approx(8 * 1008 / 4008, rel=1e-4)
    cells = table.set_index("name")["DIC_error_pct"]
    assert cells["overlap_A"] == pytest.approx(8, rel=1e-4)
    assert cells["Station_B"].max() < 1e-4


def test_the_records_of_a_month_are_weighted_by_the_flow(check, monkeypatch):
    """Two values in one month, at different flows: the mean is over the water."""
    real = river_inputs.RiverInputs._read
    march = month_of(DAYS) == 2
    late = march & (np.cumsum(march) > 10)

    def read(self, name, **index):
        out = real(self, name, **index)
        days = np.arange(DAYS.size)[index["river_time"]]
        if name == "river_volume":
            out[late[days], :2] *= 3
        elif index["ntracers"] == [3]:
            out[late[days]] *= 1.2
        return out

    monkeypatch.setattr(river_inputs.RiverInputs, "_read", read)
    river = {**LISTED_BROAD, "tracers": {"DIC": 1500.0}}
    records, _ = check(ALL, (river, LISTED_NARROW))
    q = season(DAYS) * np.where(late, 3, 1)
    high = 20 * q[late].sum() / q[march].sum()
    assert records[DIC_ID].value == pytest.approx(high, rel=1e-4)


def test_a_distance_for_the_tracers(check):
    """All cells within it count, also those of no river, and none beyond it."""
    other = {
        "name": "s",
        "flow": 4008.0,
        "cells": {(12, 5): 1.0},
        "ALK": ALK,
        "DIC": 1800,
    }
    river = {**WITH_TRACERS, "tracers_within_km": 40}
    records, _ = check([BROAD, MERGED, NARROW, other], (river, LISTED_NARROW))
    assert records[DIC_ID].value == pytest.approx(10, rel=1e-4)
    assert "5 cell(s) within 40 km" in records[DIC_ID].message
    river["tracers_within_km"] = 15
    records, _ = check(
        [BROAD, {**MERGED, "DIC": 9.0}, NARROW, other], (river, LISTED_NARROW)
    )
    assert records[DIC_ID].value == pytest.approx(0, abs=1e-4)
    beyond = "with no cell there are not judged: 1 cell(s), 1,008 m3/s"
    assert beyond in records[DIC_ID].message
    # an entry with one of its three cells within the distance is judged as a whole
    river["tracers_within_km"] = 5
    records, _ = check([BROAD, MERGED, NARROW, other], (river, LISTED_NARROW))
    assert "1 cell(s) within 5 km" in records[DIC_ID].message
    assert beyond in records[DIC_ID].message


def test_the_table_compares_a_cell_with_the_nearer_river(check):
    """The cell is 11 km from narrow and 22 km from the other, which is listed first."""
    entry = {**NARROW, "cells": {(5, 16): 1.0}, "DIC": 1100.0}
    near = {**LISTED_NARROW, "tracers": {"DIC": 1000.0}, "tracers_within_km": 40}
    far = {**near, "name": "far", "lon": 11.8, "tracers": {"DIC": 2200.0}}
    for rivers in ((far, near), (near, far)):
        _, table = check([BROAD, MERGED, entry], (LISTED_BROAD, *rivers))
        row = table[table["name"] == "Station_N"].iloc[0]
        assert row["nearest_listed"] == "narrow"
        assert row["distance_km"] == pytest.approx(0.1 * KM, rel=1e-3)
        assert row["DIC_error_pct"] == pytest.approx(10, rel=1e-4)


def test_a_window_for_the_tracers(check):
    """Only June: it matches, and the other months are named as not judged."""
    wrong = [0.0] * 5 + [1000.0] + [0.0] * 6
    window = {**YEAR, "tracers_start": "2011-06-01", "tracers_end": "2011-07-01"}
    entries = [{**e, "ALK": wrong} for e in (BROAD, MERGED)]
    records, _ = check([*entries, NARROW], (WITH_TRACERS, LISTED_NARROW), window)
    assert records[ALK_ID].value == pytest.approx(0, abs=1e-4)
    assert records[ALK_ID].when == "2011-06-01/2011-07-01"
    assert "not judged, without records or water: Jan, Feb" in records[ALK_ID].message
    assert records["rivers.flow_ratio.broad"].when == "2011-01-01/2012-01-01"


def test_the_tracers_of_a_missing_river_are_not_a_pass(check):
    records, _ = check([NARROW, SMALL], (WITH_TRACERS, LISTED_NARROW))
    assert records["rivers.flow_ratio.broad"].value == 0
    assert (records[ALK_ID].level, records[ALK_ID].cause) == (UNEVALUATED, FAULT)
    assert "no water" in records[ALK_ID].message


def test_a_tracer_the_file_does_not_have(check):
    river = {**LISTED_BROAD, "tracers": {"Alk": 2000.0, "DIC": 1500.0}}
    records, _ = check(ALL, (river, LISTED_NARROW))
    record = records["rivers.tracer_error_pct.broad.Alk"]
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert "no tracer 'Alk'" in record.message
    assert records[DIC_ID].value == pytest.approx(0, abs=1e-4)


def test_entries_without_carbon(check):
    bare = {"ALK": 0.0, "DIC": 0.0}
    late = [0.0] * 11 + [5.0]  # some in December: not bare
    entries = [
        BROAD,
        MERGED,
        {**NARROW, **bare},
        {**SMALL, **bare},
        {**SMALL, "name": "dry", "flow": 0.0, "cells": {(10, 30): 1.0}, **bare},
        {**SMALL, "name": "late", "cells": {(10, 20): 1.0}, "ALK": 0.0, "DIC": late},
    ]
    records, _ = check(entries)
    record = records["rivers.without_carbon"]
    assert record.value == pytest.approx(820)
    assert record.level == "info"
    assert "2 entries with flow" in record.message
    assert "'Station_N'" in record.message
    for one in ("ALK", "DIC"):  # either of the two is carbon
        records, _ = check([BROAD, MERGED, NARROW, {**SMALL, **bare, one: 5.0}])
        assert records["rivers.without_carbon"].value == 0


@pytest.mark.parametrize("day", [1, 364])
@pytest.mark.parametrize("elements", [24, 10**8])
def test_a_missing_value_is_found_in_every_slab(
    grid, river_file, listed, monkeypatch, day, elements
):
    """Also in an entry of no listed river, and after a day on which it has carbon."""
    monkeypatch.setattr(river_inputs, "SLAB_ELEMENTS", elements)
    change = at("river_tracer", np.nan, river_time=day, ntracers=3, nriver=3)
    path = river_file(ALL, change=change)
    result = rivers_expected(path, grid, listed(LISTED_BROAD, LISTED_NARROW), **YEAR)
    assert_a_fault(result, "DIC is nan in 'Station_S'")


def test_a_file_without_both_carbon_tracers(grid, river_file, listed):
    path = river_file(ALL, tracers=["temp", "salt", "ALK"])
    result = rivers_expected(path, grid, listed(LISTED_BROAD, LISTED_NARROW), **YEAR)
    ids = {r.id for r in result.records}
    assert "rivers.total_flow" in ids
    assert "rivers.without_carbon" not in ids


def test_the_file_is_only_ever_read_in_slabs(check, monkeypatch):
    whole, _ = check(ALL, (WITH_TRACERS, LISTED_NARROW))
    real = river_inputs.RiverInputs._read
    sizes = []

    def spy(self, name, **index):
        out = real(self, name, **index)
        sizes.append((name, out.size))
        return out

    monkeypatch.setattr(river_inputs.RiverInputs, "_read", spy)
    monkeypatch.setattr(river_inputs, "SLAB_ELEMENTS", 60)
    slabs, _ = check(ALL, (WITH_TRACERS, LISTED_NARROW))
    assert {name for name, _ in sizes} == {"river_volume", "river_tracer"}
    assert max(size for _, size in sizes) <= 60
    assert {i: r.value for i, r in slabs.items()} == pytest.approx(
        {i: r.value for i, r in whole.items()}
    )


# -- several files -----------------------------------------------------------------------


def test_two_files_are_joined_and_a_shared_day_counts_once(grid, river_file, listed):
    rivers = (WITH_TRACERS, LISTED_NARROW)
    whole = rivers_expected(river_file(ALL), grid, listed(*rivers), **YEAR)
    middle = int(np.flatnonzero(np.datetime64("2011-07-01") == DAYS)[0])
    river_file(ALL, DAYS[: middle + 2], name="part_b.nc")  # not in the order of time
    river_file(ALL, DAYS[middle:], name="part_a.nc")
    for files in (
        [grid.parent / "part_b.nc", grid.parent / "part_a.nc"],
        str(grid.parent / "part_*.nc"),
    ):
        joined = rivers_expected(files, grid, listed(*rivers), **YEAR)
        assert [r.value for r in joined.records] == pytest.approx(
            [r.value for r in whole.records], abs=1e-9
        )
        total = next(r for r in joined.records if r.id == "rivers.total_flow")
        assert "2 time(s) are in two files" in total.message
        assert "365 records" in total.message


def halves(river_file, second, **kw):
    river_file(ALL, DAYS[:200], name="half_1.nc")
    river_file(second, DAYS[199:], name="half_2.nc", **kw)


def test_two_files_of_different_runs_are_a_fault(grid, river_file, listed):
    halves(river_file, [BROAD, MERGED, {**NARROW, "flow": 700.0}, SMALL])
    pattern = grid.parent / "half_*.nc"
    result = rivers_expected(pattern, grid, listed(LISTED_BROAD), **YEAR)
    assert_a_fault(result, "with different flows")


def test_a_river_set_to_0_in_one_of_two_files_is_none(grid, river_file, listed):
    """roms-tools does so by the mean of the file's own dates."""
    halves(river_file, [BROAD, MERGED, NARROW, {**SMALL, "flow": 0.0}])
    pattern = grid.parent / "half_*.nc"
    result = rivers_expected(pattern, grid, listed(LISTED_BROAD), **YEAR)
    assert result.records[0].value == pytest.approx(1.002)


def test_two_files_with_other_cells_are_a_fault(grid, river_file, listed):
    halves(river_file, [BROAD, MERGED, {**NARROW, "cells": {(5, 16): 1.0}}, SMALL])
    pattern = grid.parent / "half_*.nc"
    result = rivers_expected(pattern, grid, listed(LISTED_BROAD), **YEAR)
    assert_a_fault(result, "do not have the same rivers")


# -- what could not be evaluated -----------------------------------------------------------


def assert_a_fault(result, match):
    """Every record is there, none has a value, and each gives the reason."""
    assert result.table is None
    assert {r.level for r in result.records} == {UNEVALUATED}
    assert {r.cause for r in result.records} == {FAULT}
    assert {r.value for r in result.records} == {None}
    assert all(match in r.message for r in result.records), result.records[0].message
    ids = [r.id for r in result.records]
    assert "rivers.flow_ratio.broad" in ids
    assert "rivers.total_flow" in ids


def climatology(ds):
    """Give the file the time axis roms-tools' ``add_time_info_to_ds`` does.

    Its ``abs_time`` still looks like dates of a year.
    """
    ds.attrs["climatology"] = "True"
    ds["river_time"].attrs["cycle_length"] = 365.25
    return ds.assign_coords(month=("river_time", np.arange(1, 13)))


def only_the_cycle(ds):
    ds["river_time"].attrs["cycle_length"] = 365.25
    return ds


def at(name, value, **where):
    """Return a change that sets one value of a variable."""

    def change(ds):
        ds[name][where] = value
        return ds

    return change


MIDDLE = np.arange("2011-01", "2012-01", dtype="datetime64[M]").astype("datetime64[D]")
MIDDLE = MIDDLE + np.timedelta64(14, "D")


@pytest.mark.parametrize(
    ("change", "days", "match"),
    [
        (climatology, MIDDLE, "is a climatology"),
        (only_the_cycle, DAYS, "is a climatology"),
        (None, DAYS[:200], "its end is not covered"),
        (None, DAYS[:-2], "its end is not covered"),
        (None, DAYS[2:], "its beginning is not covered"),
        (None, DAYS + np.timedelta64(1000, "D"), "and the check needs 2011-01-01"),
        (None, np.delete(DAYS, 100), "no record between 2011-04-09"),
        (None, DAYS[:0], "has no records"),
        (None, DAYS[5:6], "one record"),
        (None, DAYS[::-1], "do not increase"),
        (lambda ds: ds.drop_vars("river_volume"), DAYS, "has no river_volume"),
        (lambda ds: ds.drop_vars("river_tracer"), DAYS, "no 'river_tracer'"),
        (lambda ds: ds.drop_vars("river_index"), DAYS, "no 'river_index'"),
        (lambda ds: ds.drop_vars("river_fraction"), DAYS, "no 'river_fraction'"),
        (
            lambda ds: ds.drop_vars(["abs_time", "river_time"]),
            DAYS,
            "cannot be read as dates",
        ),
        (lambda ds: ds.isel(xi_rho=slice(1, None)), DAYS, "and the grid (20, 40)"),
        (lambda ds: ds.assign(river_index=0 * ds["river_index"]), DAYS, "in any cell"),
        (at("river_index", 9, eta_rho=0, xi_rho=0), DAYS, "has river 9, and"),
        (at("river_fraction", np.nan, eta_rho=5, xi_rho=15), DAYS, "river_fraction"),
        (at("river_volume", np.nan, river_time=50, nriver=3), DAYS, "in 'Station_S'"),
        (at("river_volume", -1.0, river_time=50, nriver=0), DAYS, "is -1 m3/s"),
        (
            lambda ds: ds.assign(river_volume=ds["river_volume"].expand_dims("extra")),
            DAYS,
            "cannot be read",
        ),
        (
            lambda ds: ds.assign(river_tracer=ds["river_tracer"].isel(river_time=0)),
            DAYS,
            "cannot be read",
        ),
        (at("river_volume", 1e37, river_time=50, nriver=0), DAYS, "is 1e+37 m3/s"),
        (
            at("river_tracer", np.nan, river_time=50, ntracers=2, nriver=1),
            DAYS,
            "ALK is nan in 'overlap_A'",
        ),
    ],
)
def test_a_file_that_cannot_be_judged(grid, river_file, listed, change, days, match):
    path = river_file(ALL, days, change)
    rivers = listed(WITH_TRACERS, LISTED_NARROW, areas=[CIRCLE])
    result = rivers_expected(path, grid, rivers, **YEAR)
    assert_a_fault(result, match)
    assert {r.id for r in result.records} == {*LIMITS, "rivers.total_flow"} | {
        "rivers.without_carbon"
    }


def test_a_value_outside_the_window_is_not_looked_at(grid, river_file, listed):
    path = river_file(ALL, change=at("river_volume", np.nan, river_time=0, nriver=0))
    result = rivers_expected(path, grid, listed(LISTED_BROAD), **YEAR)
    assert result.records[0].value == pytest.approx(1.002)


def test_months_are_not_gaps(grid, river_file, listed):
    path = river_file(ALL, MIDDLE)
    result = rivers_expected(path, grid, listed(LISTED_BROAD), **YEAR)
    assert result.records[0].value == pytest.approx(1.002, abs=0.01)
    result = rivers_expected(
        river_file(ALL, np.delete(MIDDLE, 11)), grid, listed(LISTED_BROAD), **YEAR
    )
    assert_a_fault(result, "its end is not covered")


def test_a_climatology_put_on_real_dates_is_said(grid, river_file, listed):
    path = river_file(
        ALL, change=lambda ds: ds.assign_attrs(discharge_climatology="True")
    )
    result = rivers_expected(path, grid, listed(LISTED_BROAD), **YEAR)
    total = next(r for r in result.records if r.id == "rivers.total_flow")
    assert "a climatology repeated on these dates" in total.message


def test_a_missing_or_broken_file(tmp_path, grid, river_file, listed):
    rivers = listed(LISTED_BROAD)
    for files, match in (
        (tmp_path / "none.nc", "there is no river file"),
        (str(tmp_path / "none_*.nc"), "there is no river file"),
        ([], "there is no river file"),
        ([tmp_path / "none.nc"], "none.nc"),
    ):
        assert_a_fault(rivers_expected(files, grid, rivers, **YEAR), match)
    (tmp_path / "empty.nc").write_bytes(b"")
    assert_a_fault(
        rivers_expected(tmp_path / "empty.nc", grid, rivers, **YEAR), "empty.nc"
    )
    path = river_file(ALL)
    assert_a_fault(
        rivers_expected(path, tmp_path / "no_grid.nc", rivers, **YEAR), "no_grid.nc"
    )
    path.write_bytes(path.read_bytes()[:20000])
    assert_a_fault(rivers_expected(path, grid, rivers, **YEAR), "rivers.nc")


# -- mistakes in the list or the arguments -------------------------------------------------


@pytest.mark.parametrize(
    ("river", "fields", "match"),
    [
        ({"discharg": 1}, {}, "discharg"),
        ({"discharge": 0}, {}, "greater than 0"),
        ({"name": "the broad one"}, {}, "pattern"),
        ({"name": "narrow"}, {}, r"river name\(s\) given more than once: \['narrow'\]"),
        ({"tracers": {"ALK": [1.0] * 11}}, {}, "at least 12"),
        ({"tracers": {"ALK": 0}}, {}, "greater than 0"),
        ({"tracers_within_km": 10}, {}, "and no tracers"),
        ({}, {"within_km": None}, r"no within_km for \['broad', 'narrow'\]"),
        ({}, {"areas": [{"name": "a", "lat": 1, "lon": 1}]}, "or a polygon"),
        ({}, {"areas": [{**CIRCLE, **SQUARE}]}, "or a polygon"),
        ({}, {"areas": [CIRCLE, SQUARE]}, "area name"),
        ({}, {"rivers": []}, "at least 1"),
        ({}, {"limit": 3}, "limit"),
    ],
)
def test_a_mistake_in_the_list_raises(grid, river_file, listed, river, fields, match):
    path = listed({**LISTED_BROAD, **river}, LISTED_NARROW, **fields)
    with pytest.raises(ValueError, match=match):
        rivers_expected(river_file(ALL), grid, path, **YEAR)


def test_an_empty_list_or_a_key_given_twice_raises(tmp_path, grid):
    path = tmp_path / "list.yaml"
    for text, match in (("", "it is empty"), ("source: a\nsource: b\n", "given twice")):
        path.write_text(text)
        with pytest.raises(ValueError, match=match):
            rivers_expected("rivers.nc", grid, path, **YEAR)


@pytest.mark.parametrize(
    ("window", "match"),
    [
        ({"start": "2012-01-01"}, "not after its start"),
        ({"end": "someday"}, "end is not an ISO time"),
        ({"tracers_start": "2013-01-01"}, "not after its start"),
    ],
)
def test_a_mistake_in_the_window_raises(grid, listed, window, match):
    with pytest.raises(ValueError, match=match):
        rivers_expected("rivers.nc", grid, listed(LISTED_BROAD), **{**YEAR, **window})


# -- the flows from the dataset's stations ---------------------------------------------------

#: What the check gave before it knew of stations, word for word.
RECORDS_WITHOUT_STATIONS = """
rivers.flow_ratio.broad | river_volume | 1.002 | None | None | 2011-01-01/2012-01-01 | {'lon': 10.6, 'lat': 1.5} | 4,008 m3/s, and 4,000 m3/s are listed: 4 cell(s) in 2 entries within 30 km, the largest entry 3,000 m3/s in 3 cell(s)
rivers.farthest_cell_km.broad | distance | 22.231 | None | None | 2011-01-01/2012-01-01 | {'lon': 10.8, 'lat': 1.5} | 22.2 km from its position to cell eta_rho=15, xi_rho=8 (lon 10.80, lat 1.50) of entry 'overlap_A', with 1,008 m3/s
rivers.flow_ratio.narrow | river_volume | 1 | None | None | 2011-01-01/2012-01-01 | {'lon': 11.5, 'lat': 0.5} | 800 m3/s, and 800 m3/s are listed: 1 cell(s) in 1 entries within 30 km, the largest entry 800 m3/s in 1 cell(s)
rivers.farthest_cell_km.narrow | distance | 0 | None | None | 2011-01-01/2012-01-01 | {'lon': 11.5, 'lat': 0.5} | 0.0 km from its position to cell eta_rho=5, xi_rho=15 (lon 11.50, lat 0.50) of entry 'Station_N', with 800 m3/s
rivers.flow_ratio.lost | river_volume | 0 | None | None | 2011-01-01/2012-01-01 | {'lon': 13.0, 'lat': 1.9} | no water: no entry within 9 km belongs to it, and 800 m3/s are listed; 2 cell(s) are listed. The nearest water is 114.5 km away: 20 m3/s in cell eta_rho=10, xi_rho=35 (lon 13.50, lat 1.00) of entry 'Station_S'
rivers.largest_cell_flow | river_volume | 1497 | None | None | 2011-01-01/2012-01-01 | {'lon': 10.6, 'lat': 1.5} | 1,497 m3/s into cell eta_rho=15, xi_rho=6 (lon 10.60, lat 1.50) of entry 'Station_B', 37.4% of broad, when that carries its listed flow; 1,500 m3/s in the window
rivers.largest_unlisted_flow | river_volume | 20 | None | None | 2011-01-01/2012-01-01 | {'lon': 13.5, 'lat': 1.0} | 20 m3/s, the largest entry of no listed river: cell eta_rho=10, xi_rho=35 (lon 13.50, lat 1.00) of entry 'Station_S', 114 km from lost, the nearest listed river; 0 smaller one(s)
rivers.area_flow.gulf | river_volume | 20 | None | None | 2011-01-01/2012-01-01 | {'lon': 13.5, 'lat': 1.0} | 20 m3/s, the largest entry of no listed river with a cell in gulf: cell eta_rho=10, xi_rho=35 (lon 13.50, lat 1.00) of entry 'Station_S', 114 km from lost, the nearest listed river; 0 smaller one(s)
rivers.total_flow | river_volume | 4828 | info | None | 2011-01-01/2012-01-01 | {} | 4,828 m3/s in 4 entries; 5,000 m3/s are listed, 0.97 times that; 365 records, 2011-01-01 to 2011-12-31; list: made up
rivers.tracer_error_pct.broad.ALK | ALK | 9.0909 | None | None | 2011-01-01/2012-01-01 | {'lon': 10.6, 'lat': 1.5} | 1000 in Aug, the month that differs most, and 1100 is listed; mean of the 4 cell(s) of its entries, weighted by their flow
rivers.without_carbon | river_volume | 0 | info | None | 2011-01-01/2012-01-01 | {} | 0 entries with flow have no ALK and no DIC
"""
TABLE_WITHOUT_STATIONS = """
river,area,entry,name,eta_rho,xi_rho,lon,lat,nearest_listed,distance_km,share_of_river,flow_m3s,flow_at_listed_m3s,ALK_error_pct
broad,,1,Station_B,15,6,10.6,1.5,broad,0,0.3743,1500,1497,9.091
broad,,2,overlap_A,15,8,10.8,1.5,broad,22.23,0.2515,1008,1006,9.091
narrow,,3,Station_N,5,15,11.5,0.5,narrow,0,1,800,800,
broad,,1,Station_B,15,5,10.5,1.5,broad,11.12,0.1871,750,748.5,9.091
broad,,1,Station_B,15,7,10.7,1.5,broad,11.12,0.1871,750,748.5,9.091
,gulf,4,Station_S,10,35,13.5,1,lost,114.5,,20,20,
"""


def test_without_stations_nothing_changes(grid, river_file, listed):
    alk = [*ALK[:7], 1100.0, *ALK[8:]]
    lost = {"name": "lost", "lon": 13.0, "lat": 1.9, "discharge": 800.0, "cells": 2}
    rivers = (
        {**LISTED_BROAD, "tracers": {"ALK": alk}},
        LISTED_NARROW,
        {**lost, "within_km": 9},
    )
    path = listed(*rivers, total=5000, areas=[CIRCLE])
    result = rivers_expected(river_file(ALL), grid, path, **YEAR)
    records = [
        f"{r.id} | {r.quantity} | {abs(r.value):.5g} | {r.level} | {r.cause} | "
        f"{r.when} | {r.where} | {r.message}"
        for r in result.records
    ]
    assert records == RECORDS_WITHOUT_STATIONS.strip().splitlines()
    table = result.table.to_csv(float_format="%.4g")
    assert table.splitlines() == TABLE_WITHOUT_STATIONS.strip().splitlines()


def station(flow, lon, lat, **more):
    return {"flow": flow, "lon": lon, "lat": lat, **more}


#: The dataset ALL was made from: three stations of broad, 4008 m3/s together, narrow's,
#: and one of no listed river, 117 km from broad's nearest.
STATIONS = [
    station(3000.0, 10.6, 1.5),
    station(1000.0, 10.8, 1.5),
    station(8.0, 10.82, 1.5),
    station(800.0, 11.5, 0.5),
    station(20.0, 13.5, 1.0),
]
#: Three years, of which the check needs the second.
LONG = np.arange("2010-01-01", "2013-01-01", dtype="datetime64[D]")
JUNE = int(np.flatnonzero(np.datetime64("2011-06-01") == LONG)[0])
BARE_BROAD, BARE_NARROW = (
    {k: v for k, v in river.items() if k != "discharge"}
    for river in (LISTED_BROAD, LISTED_NARROW)
)
#: The records that need the stations; the others do not.
NEED_STATIONS = {
    "rivers.flow_ratio.broad",
    "rivers.flow_ratio.narrow",
    "rivers.largest_cell_flow",
    "rivers.total_flow",
}


@pytest.fixture
def stations_file(tmp_path):
    """Return ``write(stations, days, change, name) -> path`` of a dataset's file.

    The flow of 2011 has the mean each station says; the other years have twice that.
    """

    def write(stations=STATIONS, days=LONG, change=None, name="stations.nc"):
        year = days.astype("datetime64[Y]").astype(int) + 1970
        by_time = season(days) * np.where(year == 2011, 1, 2)
        flow = by_time[:, None] * np.array([s["flow"] for s in stations])
        ds = xr.Dataset(
            {
                "lat_mou": ("station", np.array([s["lat"] for s in stations])),
                "lon_mou": ("station", np.array([s["lon"] for s in stations])),
                "FLOW": (("time", "station"), flow.astype("float32")),
            },
            coords={"time": ("time", days.astype("datetime64[ns]"))},
        )
        if any("ratio" in s for s in stations):
            ratio = [s.get("ratio", 1.0) for s in stations]
            ds["ratio_m2s"] = ("station", np.array(ratio, dtype="float32"))
        if change is not None:
            ds = change(ds)
        ds.to_netcdf(tmp_path / name)
        return tmp_path / name

    return write


@pytest.fixture
def compare(grid, river_file, stations_file, listed):
    """Return ``run(stations, rivers, entries, **fields) -> (records by id, table)``."""

    def run(stations=STATIONS, rivers=(BARE_BROAD, BARE_NARROW), entries=ALL, **fields):
        if isinstance(stations, list):
            stations = stations_file(stations)
        result = rivers_expected(
            river_file(entries),
            grid,
            listed(*rivers, **fields),
            stations=stations,
            **YEAR,
        )
        return {r.id: r for r in result.records}, result.table

    return run


def total_of(records, river):
    """Return the station total a record says, in m3/s."""
    _, _, rest = records[f"rivers.flow_ratio.{river}"].message.partition(", and ")
    return float(rest.split(" m3/s at ")[0].replace(",", ""))


def test_the_expected_flow_from_the_stations(compare):
    records, table = compare(total=5000)
    values = {id_: r.value for id_, r in records.items()}
    assert values == {
        "rivers.flow_ratio.broad": pytest.approx(4008 / 4008),
        "rivers.farthest_cell_km.broad": pytest.approx(0.2 * KM, rel=1e-3),
        "rivers.flow_ratio.narrow": pytest.approx(1.0),
        "rivers.farthest_cell_km.narrow": pytest.approx(0.0, abs=1e-6),
        "rivers.largest_cell_flow": pytest.approx(1500),
        "rivers.largest_unlisted_flow": pytest.approx(20.0),
        "rivers.total_flow": pytest.approx(4828.0),
        "rivers.without_carbon": 0.0,
    }
    assert {r.level for r in records.values()} == {None, "info"}
    said = "4,008 m3/s, and 4,008 m3/s at 3 station(s) of the dataset, 0 of them with"
    assert records["rivers.flow_ratio.broad"].message.startswith(said)
    assert "listed" not in records["rivers.flow_ratio.broad"].message
    largest = records["rivers.largest_cell_flow"].message
    assert "when that carries the flow of its stations" in largest
    total = records["rivers.total_flow"].message
    assert "5,000 m3/s are listed, 0.97 times" in total
    assert "4,808 m3/s at the stations of the listed rivers;" in total
    assert "365 records, 0 missing value(s) at the 4 stations that count" in total

    assert list(table["station_total_m3s"][:5]) == pytest.approx(
        [4008, 4008, 800, 4008, 4008]
    )
    assert np.isnan(table["station_total_m3s"].iloc[5])  # of no listed river


def test_a_listed_flow_is_said_and_not_used(compare):
    listed_too = {**BARE_BROAD, "discharge": 9000.0}
    records, _ = compare(rivers=(listed_too, BARE_NARROW))
    record = records["rivers.flow_ratio.broad"]
    assert record.value == pytest.approx(1.0)
    assert "4,008 m3/s at 3 station(s)" in record.message
    assert "; 9,000 m3/s are listed:" in record.message
    assert records["rivers.largest_cell_flow"].value == pytest.approx(1500)


@pytest.mark.parametrize(
    ("entries", "ratio"),
    [([BROAD, MERGED, SMALL], 0), ([BROAD, MERGED, {**NARROW, "flow": 400.0}], 0.5)],
)
def test_a_missing_and_a_halved_river_against_the_stations(compare, entries, ratio):
    records, _ = compare(entries=entries)
    record = records["rivers.flow_ratio.narrow"]
    assert (record.value, record.level) == (pytest.approx(ratio), None)
    assert "800 m3/s at 1 station(s) of the dataset" in record.message


def test_a_station_belongs_to_the_nearest_river(compare):
    """It is 28 km from one and 12 km from two, and both take 60 km."""
    at = {"lat": 0.5}
    rivers = ({"name": "one", "lon": 11.05, **at}, {"name": "two", "lon": 11.41, **at})
    stations = [
        station(500, 11.05, 0.5),
        station(900, 11.41, 0.5),
        station(70, 11.3, 0.5),
    ]
    records, _ = compare(stations, rivers, [NARROW], within_km=60)
    assert total_of(records, "one") == 500
    assert total_of(records, "two") == 970


def test_a_station_beyond_the_distance_belongs_to_none(compare):
    """30 km are allowed: one is 29.9 km away, and one 30.1 km."""
    near, far = (station(100, 11.5, 0.5 - km / KM) for km in (29.9, 30.1))
    assert total_of(compare([*STATIONS, near])[0], "narrow") == 900
    assert total_of(compare([*STATIONS, far])[0], "narrow") == 800
    # nor to a river farther away that would reach it
    wide = {"name": "wide", "lon": 11.5, "lat": -0.5, "within_km": 500}
    stations = [*STATIONS, station(100, 11.5, 0.5 - 40 / KM), station(5, 11.5, -0.5)]
    records, _ = compare(stations, (BARE_BROAD, BARE_NARROW, wide))
    assert total_of(records, "wide") == 5


HALF = {"name": "half of it", "lon": 10.8, "lat": 1.5, "within_km": 10, "factor": 0.5}


def test_the_factors_come_before_the_sum(compare):
    """Two of broad's stations, 1008 m3/s, were halved, and one of no river doubled."""
    twice = {"name": "2", "lon": 13.5, "lat": 1.0, "within_km": 10, "factor": 2.0}
    entries = [BROAD, {**MERGED, "flow": 504.0}, NARROW, SMALL]
    records, _ = compare(entries=entries, factors=[HALF, twice])
    record = records["rivers.flow_ratio.broad"]
    assert record.value == pytest.approx(1.0)
    assert "3,504 m3/s at 3 station(s) of the dataset, 2 of them with" in record.message
    assert "4,304 m3/s at the stations" in records["rivers.total_flow"].message


@pytest.mark.parametrize("built", [1.0, 0.25])
def test_a_wrong_factor_in_the_file_is_found(compare, built):
    """The file has narrow with another factor than the list, or without one."""
    factor = {**HALF, "lon": 11.5, "lat": 0.5}
    entries = [BROAD, MERGED, {**NARROW, "flow": 800 * built}, SMALL]
    records, _ = compare(entries=entries, factors=[factor])
    assert records["rivers.flow_ratio.narrow"].value == pytest.approx(built / 0.5)


@pytest.mark.parametrize("of_stations", [-70, 290])
@pytest.mark.parametrize("of_the_list", [-70, 290])
def test_the_files_may_count_longitudes_differently(
    tmp_path, river_file, stations_file, listed, of_stations, of_the_list
):
    """All of it lies 70 degrees farther west: around 60 W, or 300 E."""
    grid = tmp_path / "west.nc"
    both = ("eta_rho", "xi_rho")
    xr.Dataset({"lon_rho": (both, LON - 70), "lat_rho": (both, LAT)}).to_netcdf(grid)
    stations = stations_file([{**s, "lon": s["lon"] + of_stations} for s in STATIONS])
    broad, narrow, factor = (
        {**x, "lon": x["lon"] + of_the_list} for x in (BARE_BROAD, BARE_NARROW, HALF)
    )
    path = listed(broad, narrow, factors=[factor])
    result = rivers_expected(river_file(ALL), grid, path, stations=stations, **YEAR)
    records = {r.id: r for r in result.records}
    assert total_of(records, "broad") == 3504
    assert total_of(records, "narrow") == 800
    assert records["rivers.flow_ratio.broad"].value == pytest.approx(4008 / 3504)


def test_the_ratio_of_mouth_to_station(compare):
    stations = [{**STATIONS[0], "ratio": 1.2}, *STATIONS[1:]]
    records, _ = compare(stations)
    assert total_of(records, "broad") == 4608


@pytest.mark.parametrize(("days", "gone"), [(JUNE, 1), (slice(None), 365)])
def test_a_river_with_a_missing_value_in_the_dataset_is_not_judged(
    compare, stations_file, days, gone
):
    """The river file has lost the same water, and the two would agree."""
    path = stations_file(change=at("FLOW", np.nan, time=days, station=0))
    entries = [{**BROAD, "flow": 0.0}, *(e for e in ALL if e is not BROAD)]
    records, table = compare(path, entries=entries)
    ids = {"rivers.flow_ratio.broad", "rivers.largest_cell_flow"}
    said = f"{gone} value(s) are missing in the window at its 3 station(s)"
    assert_not_judged(records, ids, said)
    assert records["rivers.flow_ratio.narrow"].value == pytest.approx(1.0)
    assert np.isnan(table.loc["broad", "station_total_m3s"]).all()
    total = records["rivers.total_flow"].message
    assert f"{gone} missing value(s) at the 4 stations that count" in total
    assert "(none for broad)" in total


def test_a_missing_value_outside_the_window_does_not_matter(compare, stations_file):
    records, _ = compare(stations_file(change=at("FLOW", np.nan, time=0, station=0)))
    assert records["rivers.flow_ratio.broad"].value == pytest.approx(1.0)


def test_a_station_with_a_missing_ratio_is_not_judged(compare):
    records, _ = compare([{**STATIONS[1], "ratio": np.nan}, *STATIONS])
    ids = {"rivers.flow_ratio.broad", "rivers.largest_cell_flow"}
    assert_not_judged(records, ids, "365 value(s) are missing")


def test_the_flow_is_only_ever_read_in_slabs(compare, monkeypatch):
    """The four stations that count are one block of 4: 12 records in a slab of 50."""
    whole, _ = compare()
    real, sizes = river_checks.unusable, []

    def spy(x):
        if x.ndim == 2 and x.shape[1] == 4:
            sizes.append(x.shape[0])
        return real(x)

    monkeypatch.setattr(river_checks, "unusable", spy)
    monkeypatch.setattr(river_inputs, "SLAB_ELEMENTS", 50)
    slabs, _ = compare(entries=[BROAD, MERGED, NARROW])
    assert sizes == [12] * 30 + [5]
    for river in ("broad", "narrow"):
        id_ = f"rivers.flow_ratio.{river}"
        assert slabs[id_].value == pytest.approx(whole[id_].value)


def assert_not_judged(records, ids, match):
    """The records ``ids`` give the reason and no value, and the others are judged."""
    for id_, r in records.items():
        if id_ in ids:
            assert (r.level, r.cause, r.value) == (UNEVALUATED, FAULT, None), id_
            assert match in r.message
        else:
            assert (r.level in (None, "info"), r.value is None) == (True, False), id_


def test_a_listed_river_without_a_station(compare):
    """It is not judged, nor the largest cell, which would be one of its own."""
    records, table = compare([s for s in STATIONS if s["flow"] != 800])
    why = "no station of the dataset belongs to it: the nearest is"
    ids = {"rivers.flow_ratio.narrow", "rivers.largest_cell_flow"}
    assert_not_judged(records, ids, why)
    assert "and 30 km are allowed" in records["rivers.flow_ratio.narrow"].message
    assert records["rivers.flow_ratio.broad"].value == pytest.approx(1.0)
    total = records["rivers.total_flow"].message
    assert "4,008 m3/s at the stations of the listed rivers (none for narrow)" in total
    assert np.isnan(table.loc["narrow", "station_total_m3s"])


def test_a_river_neither_in_the_file_nor_in_the_dataset(compare):
    """Its ratio is not 0, which a limit could judge. It has no cell to be the largest."""
    stations = [s for s in STATIONS if s["flow"] != 800]
    records, _ = compare(stations, entries=[BROAD, MERGED, SMALL])
    assert_not_judged(
        records, {"rivers.flow_ratio.narrow"}, "no water: no entry within"
    )
    assert records["rivers.largest_cell_flow"].value == pytest.approx(1500)


def test_the_largest_cell_is_not_judged_for_a_dry_river_with_no_expected_flow(compare):
    """Its cell has no water, so nothing says how much it should be."""
    stations = [s for s in STATIONS if s["flow"] != 800]
    dry = [{**e, "flow": 0.0} if e is NARROW else e for e in ALL]
    records, _ = compare(stations, entries=dry)
    ids = {"rivers.flow_ratio.narrow", "rivers.largest_cell_flow"}
    assert_not_judged(records, ids, "no station of the dataset belongs to it")


def test_a_station_nearer_to_another_river(compare):
    twin = {"name": "twin", "lon": 11.6, "lat": 0.5}
    records, _ = compare(rivers=(BARE_BROAD, BARE_NARROW, twin))
    message = records["rivers.flow_ratio.twin"].message
    assert records["rivers.flow_ratio.twin"].level == UNEVALUATED
    assert "the nearest is 11.1 km away, and belongs to another river" in message


def test_stations_that_carry_nothing_in_the_window(compare):
    stations = [{**s, "flow": s["flow"] * (s["flow"] != 800)} for s in STATIONS]
    records, _ = compare(stations)
    ids = {"rivers.flow_ratio.narrow", "rivers.largest_cell_flow"}
    assert_not_judged(records, ids, "have no flow in the window")


def yyyymm(ds):
    """Give the times as one of roms-tools' datasets has them: 201101 for January 2011."""
    months = np.arange("2010-01", "2013-01", dtype="datetime64[M]").astype(int)
    ds = ds.isel(time=slice(months.size))
    return ds.assign_coords(time=100.0 * (1970 + months // 12) + months % 12 + 1)


def without(*names):
    return lambda ds: ds.drop_vars(names)


@pytest.mark.parametrize(
    ("change", "days", "match"),
    [
        (without("lat_mou"), LONG, "has no lat_mou"),
        (without("lon_mou"), LONG, "has no lon_mou"),
        (without("FLOW"), LONG, "has no FLOW"),
        (without("time"), LONG, "has no time"),
        (yyyymm, LONG, "cannot be read as dates"),
        (None, LONG[::-1], "do not increase"),
        (None, LONG[:0], "has no records"),
        (None, LONG[JUNE : JUNE + 1], "one record"),
        (None, LONG[:JUNE], "its end is not covered"),
        (None, LONG[JUNE:], "its beginning is not covered"),
        (None, LONG[:300], "and the check needs 2011-01-01"),
        (None, np.delete(LONG, JUNE), "no record between 2011-05-31"),
        (lambda ds: ds.isel(station=slice(0)), LONG, "has no stations"),
        (
            lambda ds: ds.assign(lat_mou=ds.lat_mou * np.nan),
            LONG,
            "have no usable position",
        ),
        (lambda ds: ds.assign(FLOW=ds["FLOW"].isel(time=0)), LONG, "FLOW is over"),
        (at("FLOW", -1.0, time=JUNE, station=3), LONG, "FLOW is -1 at the station at"),
        (at("FLOW", np.inf, time=JUNE, station=0), LONG, "FLOW is inf at the station"),
        (at("FLOW", 1e37, time=JUNE, station=0), LONG, "FLOW is 1e+37 at the station"),
    ],
)
def test_a_dataset_that_cannot_be_read(compare, stations_file, change, days, match):
    """What needs it is not judged; distances, unlisted rivers and tracers are."""
    path = stations_file(days=days, change=change)
    rivers = ({**BARE_BROAD, "tracers": CARBON}, LISTED_NARROW)
    records, table = compare(path, rivers, areas=[CIRCLE])
    assert set(records) == {*LIMITS, "rivers.total_flow", "rivers.without_carbon"}
    assert_not_judged(records, NEED_STATIONS, match)
    assert all("stations file" in records[id_].message for id_ in NEED_STATIONS)
    assert "; 800 m3/s are listed" in records["rivers.flow_ratio.narrow"].message
    assert "4,828 m3/s in 4 entries" in records["rivers.total_flow"].message
    assert table["station_total_m3s"].isna().all()


def test_a_dataset_that_is_missing_empty_or_cut_short(compare, stations_file, tmp_path):
    path = stations_file()
    cut, empty = tmp_path / "cut.nc", tmp_path / "empty.nc"
    cut.write_bytes(path.read_bytes()[:9000])
    empty.write_bytes(b"")
    for file in (tmp_path / "none.nc", cut, empty):
        records, _ = compare(file)
        assert_not_judged(records, NEED_STATIONS, file.name)


def test_a_dataset_that_fails_while_it_is_read(compare, monkeypatch):
    real = xr.DataArray.isel

    def isel(self, *args, **kwargs):
        if self.name == "FLOW":
            raise RuntimeError("NetCDF: HDF error")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "isel", isel)
    records, _ = compare()
    assert_not_judged(records, NEED_STATIONS, "cannot be read: NetCDF: HDF error")


def test_a_flow_that_does_not_count_is_not_looked_at(compare, stations_file):
    """At a station of no listed river, and outside the window."""

    def change(ds):
        ds = at("FLOW", -1.0, time=JUNE, station=4)(ds)
        return at("FLOW", np.inf, time=0, station=0)(ds)

    records, _ = compare(stations_file(change=change))
    assert records["rivers.flow_ratio.broad"].value == pytest.approx(1.0)


@pytest.mark.parametrize("lon, lat", [(np.nan, 0.5), (11.5, 1e36), (11.5, 179.5)])
def test_a_station_without_a_position_is_a_fault(compare, lon, lat):
    """It can be the main one of any river, which is then lost in the river file too."""
    records, _ = compare([station(9.0, lon, lat), *STATIONS])
    said = f"1 of its {len(STATIONS) + 1} stations have no usable position"
    assert_not_judged(records, NEED_STATIONS, said)


def test_a_dataset_with_the_stations_first(compare, stations_file):
    path = stations_file(change=lambda ds: ds.transpose("station", "time"))
    records, _ = compare(path)
    assert total_of(records, "broad") == 4008
    assert total_of(records, "narrow") == 800


def test_an_infinite_flow_is_a_fault_also_with_a_ratio_of_0(compare, stations_file):
    stations = [{**STATIONS[0], "ratio": 0.0}, *STATIONS[1:]]
    path = stations_file(stations, change=at("FLOW", np.inf, time=JUNE, station=0))
    records, _ = compare(path)
    assert_not_judged(records, NEED_STATIONS, "FLOW is inf, times a ratio_m2s of 0")


def test_a_bad_ratio_is_named(compare):
    records, _ = compare([{**STATIONS[0], "ratio": -1.0}, *STATIONS[1:]])
    assert_not_judged(records, NEED_STATIONS, "times a ratio_m2s of -1, at the station")


@pytest.mark.parametrize(
    ("factors", "match"),
    [
        ([{**HALF, "lat": -5}], "no station of the dataset is within 10 km of the fac"),
        (
            [HALF, {**HALF, "name": "again", "within_km": 1}],
            "lon 10.80, lat 1.50 is in two factors, 'half of it' and 'again'",
        ),
        ([HALF, HALF], "factor name"),
        ([{**HALF, "factor": 0}], "greater than 0"),
        ([{k: v for k, v in HALF.items() if k != "within_km"}], "Field required"),
    ],
)
@pytest.mark.parametrize("days", [LONG, LONG[:JUNE]])
def test_a_mistake_in_the_factors_raises(compare, stations_file, factors, match, days):
    """Also when the dataset does not cover the window."""
    with pytest.raises(ValueError, match=match):
        compare(stations_file(days=days), factors=factors)


@pytest.mark.parametrize(
    ("rivers", "fields", "match"),
    [
        ((BARE_BROAD, LISTED_NARROW), {}, r"no discharge for \['broad'\]"),
        ((LISTED_BROAD, LISTED_NARROW), {"factors": [HALF]}, "factors does nothing"),
        ((LISTED_BROAD, LISTED_NARROW), {"coast_km": 50}, "coast_km does nothing"),
    ],
)
def test_a_list_for_stations_needs_them(compare, rivers, fields, match):
    with pytest.raises(ValueError, match=match):
        compare(None, rivers, **fields)


def masked(grid):
    """Give the grid a land mask: land south of row 3, and one island cell at (12, 30)."""
    with xr.open_dataset(grid) as ds:
        ds = ds.load()
    mask = np.ones((NY, NX))
    mask[:3] = 0
    mask[12, 30] = 0
    ds["mask_rho"] = (("eta_rho", "xi_rho"), mask)
    ds.to_netcdf(grid)


def test_all_stations_near_the_coast(compare, grid):
    """The coast is row 2, at 0.2 N, and the island. Row 0 is land with no wet neighbor.

    Within 15 km of them are 700, 60 and 5 m3/s; 90 m3/s are 35 km south of the coast,
    and 13 km from the southernmost land cell.
    """
    masked(grid)
    stations = [
        *STATIONS,
        station(700.0, 12.0, 0.2 + 14 / KM),
        station(60.0, 13.0, 1.2 - 14 / KM),
        station(5.0, 13.9 + 14 / KM, 0.2),
        station(90.0, 12.0, 0.2 - 35 / KM),
    ]
    records, _ = compare(stations, coast_km=15)
    record = records["rivers.total_flow"]
    assert (record.value, record.level) == (pytest.approx(4828), "info")
    assert "; 765 m3/s at all 3 station(s) within 15 km of the coast;" in record.message
    # one of them is narrow's, 33 km from the coast, and none is counted twice
    records, _ = compare(stations, coast_km=34)
    message = records["rivers.total_flow"].message
    assert "; 1,565 m3/s at all 4 station(s) within 34 km of the coast;" in message


@pytest.mark.parametrize(
    ("land", "coast", "wet"),
    [
        (np.s_[:10], (9, 20), (10, 20)),
        (np.s_[10:], (10, 20), (9, 20)),
        (np.s_[:, :20], (10, 19), (10, 20)),
        (np.s_[:, 20:], (10, 20), (10, 19)),
    ],
)
def test_the_coast_is_the_land_beside_water_on_any_side(
    compare, grid, land, coast, wet
):
    masked(grid)
    with xr.open_dataset(grid) as ds:
        ds = ds.load()
    ds["mask_rho"][:] = 1
    ds["mask_rho"].values[land] = 0
    ds.to_netcdf(grid)
    stations = [
        *STATIONS[:4],
        station(700.0, LON[coast], LAT[coast]),
        station(60.0, LON[wet], LAT[wet]),
    ]
    records, _ = compare(stations, coast_km=1)
    message = records["rivers.total_flow"].message
    assert "; 700 m3/s at all 1 station(s) within 1 km of the coast;" in message


def test_the_factors_count_near_the_coast_too(compare, grid, stations_file):
    masked(grid)
    stations = [*STATIONS, station(700.0, 12.0, 0.2)]
    factor = {**HALF, "lon": 12.0, "lat": 0.2}
    path = stations_file(stations, change=at("FLOW", np.nan, time=JUNE, station=5))
    records, _ = compare(path, coast_km=15, factors=[factor])
    lost = 350 * season(LONG)[JUNE] / 365
    said = f"{350 - lost:,.0f} m3/s at all 1 station(s) within 15 km of the coast, 1 missing"
    assert said in records["rivers.total_flow"].message


def without_mask(grid):
    pass


def all_wet(grid):
    masked(grid)
    with xr.open_dataset(grid) as ds:
        ds = ds.load()
    ds["mask_rho"][:] = 1
    ds.to_netcdf(grid)


@pytest.mark.parametrize(
    ("prepare", "flow", "match"),
    [
        (without_mask, 700.0, "has no mask_rho"),
        (all_wet, 700.0, "has no land cell beside a wet one"),
        (masked, -700.0, "FLOW is -"),
    ],
)
def test_a_coast_that_is_not_known_is_a_fault_of_the_total_alone(
    compare, grid, prepare, flow, match
):
    prepare(grid)
    records, _ = compare([*STATIONS, station(flow, 12.0, 0.2)], coast_km=15)
    assert_not_judged(records, {"rivers.total_flow"}, match)
    message = records["rivers.total_flow"].message
    assert "4,808 m3/s at the stations of the listed rivers" in message


# -- the stations that were adjusted -------------------------------------------------------


def adjust(factor=0.5, alk=1500.0, before=(600.0, 60.0), dic=np.nan):
    """Return a change that adds roms-tools' record of two adjusted stations."""

    def change(ds):
        before_ = np.array(before)
        for name, values in {
            "entry": np.array(["big", "big"]),
            "station": np.array(["Station_N", "Station_M"]),
            "lat": np.array([0.5, 0.6]),
            "lon": np.array([11.5, 11.6]),
            "distance": np.array([0.0, 15.7]),
            "discharge_factor": np.array([factor, factor]),
            "discharge_before": before_,
            "discharge_after": before_ * factor,
        }.items():
            ds[f"adjusted_{name}"] = ("nadjusted", values)
        for name, value in (("alk", alk), ("dic", dic)):
            values = np.full((2, 12), value)
            ds[f"adjusted_{name}"] = (("nadjusted", "adjusted_month"), values)
        return ds

    return change


def values_of(result):
    return {r.id.removeprefix("rivers.adjusted_"): r.value for r in result.records}


def test_the_stations_that_were_adjusted(river_file):
    result = stations_adjusted(river_file(ALL, change=adjust()))
    assert values_of(result) == {
        "stations": 2,
        "flow_before": pytest.approx(660),
        "flow_after": pytest.approx(330),
    }
    assert {r.level for r in result.records} == {"info"}
    assert "big: 2 station(s), 660 m3/s before" in result.records[0].message
    table = result.table
    assert list(table.index) == ["big", "big"]
    assert list(table["station"]) == ["Station_N", "Station_M"]
    assert list(table["discharge_after"]) == [300, 30]
    assert table["alk_12"].eq(1500).all()
    assert table["dic_01"].isna().all()


def test_the_table_has_the_concentrations_of_each_month(river_file):
    alk, dic = 1000.0 + np.arange(12), 2000.0 + np.arange(12)
    table = stations_adjusted(river_file(ALL, change=adjust(alk=alk, dic=dic))).table
    for m in range(12):
        assert table[f"alk_{m + 1:02d}"].eq(alk[m]).all()
        assert table[f"dic_{m + 1:02d}"].eq(dic[m]).all()


@pytest.mark.parametrize("missing", [np.nan, 1e36])
def test_a_flow_of_a_station_that_is_missing_is_a_fault(river_file, missing):
    path = river_file(ALL, change=adjust(before=(missing, 60.0)))
    result = stations_adjusted(path)
    assert {(r.level, r.cause) for r in result.records} == {(UNEVALUATED, FAULT)}
    assert "adjusted_discharge_before is not finite" in result.records[0].message
    assert "'Station_N'" in result.records[0].message


def test_nothing_was_adjusted(river_file):
    result = stations_adjusted(river_file(ALL))
    assert values_of(result) == {"stations": 0, "flow_before": 0, "flow_after": 0}
    assert {(r.level, r.message) for r in result.records} == {
        ("info", "nothing was adjusted")
    }


def test_files_of_two_years_have_their_own_means(river_file, tmp_path):
    """3 records with a mean of 660 m3/s before, and 1 record with 1100."""
    river_file(ALL, DAYS[:3], adjust(), name="y1.nc")
    river_file(ALL, DAYS[3:4], adjust(before=(1000.0, 100.0)), name="y2.nc")
    result = stations_adjusted(tmp_path / "y?.nc")
    assert values_of(result)["flow_before"] == pytest.approx((3 * 660 + 1100) / 4)
    assert list(result.table["discharge_before"]) == pytest.approx([700, 70])


@pytest.mark.parametrize("other", [adjust(0.4), adjust(alk=1400.0), None])
def test_files_adjusted_differently_are_a_fault(river_file, tmp_path, other):
    river_file(ALL, DAYS[:3], adjust(), name="y1.nc")
    river_file(ALL, DAYS[3:6], other, name="y2.nc")
    result = stations_adjusted([tmp_path / "y1.nc", tmp_path / "y2.nc"])
    assert result.table is None
    assert {(r.level, r.cause) for r in result.records} == {(UNEVALUATED, FAULT)}
    assert "do not have the same stations" in result.records[0].message


def test_an_unreadable_record_of_stations_is_a_fault(river_file, tmp_path, grid):
    def part(ds):
        return adjust()(ds).drop_vars("adjusted_lat")

    for files, match in (
        (river_file(ALL, change=part), "no ['adjusted_lat']"),
        (tmp_path / "none.nc", "there is no river file"),
        (grid, "has no river_volume"),
        (river_file(ALL, DAYS[:0], name="empty.nc"), "has no records"),
    ):
        result = stations_adjusted(files)
        assert {(r.level, r.cause) for r in result.records} == {(UNEVALUATED, FAULT)}
        assert len(result.records) == 3
        assert match in result.records[0].message


# -- in a suite ----------------------------------------------------------------------------


@pytest.fixture
def suite(tmp_path, grid, listed, monkeypatch):
    """Return ``run(files, stations, rivers) -> result`` of a suite with both checks."""
    monkeypatch.chdir(tmp_path)

    def run(files, stations=None, rivers=(WITH_TRACERS, LISTED_NARROW), **fields):
        checks = {k: {**v, "basis": "made up"} for k, v in LIMITS.items()}
        (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": checks}))
        rivers = listed(*rivers, areas=[{**CIRCLE, "lon": 12.0}], **fields)
        more = {} if stations is None else {"stations": str(stations)}
        pages = [
            {
                "title": "The rivers",
                "check": {
                    "call": "ocean_metrics.river_checks:rivers_expected",
                    "args": {
                        "files": str(files),
                        "grid": str(grid),
                        "expected": str(rivers),
                        **YEAR,
                        **more,
                    },
                },
            },
            {
                "title": "Adjusted stations",
                "check": {
                    "call": "ocean_metrics.river_checks:stations_adjusted",
                    "args": {"files": str(files)},
                },
            },
        ]
        config = {
            "name": "rivers",
            "output_dir": str(tmp_path / "out"),
            "cover": False,
            "pdf": False,
            "limits": str(tmp_path / "limits.yaml"),
            "pages": pages,
        }
        (tmp_path / "suite.yaml").write_text(yaml.safe_dump(config))
        return run_suite(tmp_path / "suite.yaml")

    return run


def test_a_suite_passes_the_rivers_that_were_meant(suite, river_file):
    result = suite(river_file(ALL, change=adjust()))
    assert result.exit_code == 0, result.problems
    assert result.verdict == "info"
    levels = {r.id: r.level for r in result.checks}
    assert {id_ for id_, level in levels.items() if level == "pass"} == set(LIMITS)
    metrics = result.checks_file.parent / "metrics"
    rivers, stations = sorted(metrics.glob("*.csv"), reverse=True)
    lines = rivers.read_text().splitlines()
    assert lines[0].startswith("river,area,entry,name,eta_rho,xi_rho,lon,lat,")
    assert len(lines) == 1 + 6
    assert stations.read_text().startswith("entry,station,lat,lon,distance,")


def test_a_suite_stops_on_a_missing_river(suite, river_file):
    result = suite(river_file([BROAD, MERGED, SMALL]))
    assert result.verdict == "stop"
    assert [r.id for r in result.checks if r.level == "stop"] == [
        "rivers.flow_ratio.narrow"
    ]


def test_a_suite_does_not_pass_what_it_cannot_evaluate(suite, tmp_path):
    result = suite(tmp_path / "none.nc")
    assert result.verdict == UNEVALUATED
    assert {(r.level, r.cause) for r in result.checks} == {(UNEVALUATED, FAULT)}
    assert len(result.checks) == len(LIMITS) + 2 + 3


BARE = ({**BARE_BROAD, "tracers": CARBON}, BARE_NARROW)


def test_a_suite_passes_the_flows_of_the_stations(suite, river_file, stations_file):
    entries = [BROAD, {**MERGED, "flow": 504.0}, NARROW, SMALL]
    path = river_file(entries, change=adjust())
    result = suite(path, stations_file(), BARE, factors=[HALF])
    assert result.exit_code == 0, result.problems
    assert {r.id for r in result.checks if r.level == "pass"} == set(LIMITS)
    metrics = result.checks_file.parent / "metrics"
    rivers = sorted(metrics.glob("*.csv"), reverse=True)[0]
    assert ",station_total_m3s,ALK_error_pct" in rivers.read_text().splitlines()[0]


def test_a_suite_stops_on_a_factor_that_was_not_applied(
    suite, river_file, stations_file
):
    factor = {**HALF, "lon": 11.5, "lat": 0.5}
    result = suite(river_file(ALL), stations_file(), BARE, factors=[factor])
    assert result.verdict == "stop"
    assert [r.id for r in result.checks if r.level == "stop"] == [
        "rivers.flow_ratio.narrow"
    ]


def test_a_suite_does_not_pass_a_river_without_a_flow_to_compare_with(
    suite, river_file, stations_file, tmp_path
):
    path = river_file(ALL, change=adjust())
    lost = [s for s in STATIONS if s["flow"] != 800]
    some = {"rivers.flow_ratio.narrow", "rivers.largest_cell_flow"}
    for stations, ids in (
        (tmp_path / "none.nc", NEED_STATIONS),
        (stations_file(lost), some),
    ):
        result = suite(path, stations, BARE)
        assert result.verdict == UNEVALUATED
        not_judged = {r.id: r.cause for r in result.checks if r.level == UNEVALUATED}
        assert not_judged == dict.fromkeys(ids, FAULT)


def test_a_suite_fails_the_page_for_a_mistake_in_the_factors(
    suite, river_file, stations_file
):
    why = "no station of the dataset is within 10 km"
    factors = [{**HALF, "lat": 9}]
    with pytest.warns(UserWarning, match=why):
        result = suite(river_file(ALL), stations_file(), BARE, factors=factors)
    assert result.exit_code != 0
    assert why in str(result.problems)


def test_without_a_limit_nothing_passes(check):
    records, _ = check(ALL, (WITH_TRACERS, LISTED_NARROW), areas=[CIRCLE])
    shipped = load()
    judged = {id_: judge(r, shipped).level for id_, r in records.items()}
    assert {i for i, level in judged.items() if level == UNEVALUATED} == set(LIMITS)
    assert river_checks.__all__ == [
        "rivers_expected",
        "stations_adjusted",
        "total_flow",
    ]


# -- the same water in two files -----------------------------------------------------------

#: 3800 m3/s as a mean over 2011, and 3820 with the small river
TWO = [BROAD, NARROW]
THREE = [BROAD, NARROW, SMALL]


def year_record(result):
    (record,) = result.records
    assert record.id == "river_total_flow.difference_pct"
    assert record.quantity == "river_volume" and record.when == "2011"
    return record


def not_evaluated(result, *said):
    record = year_record(result)
    assert (record.level, record.cause, record.value) == (UNEVALUATED, FAULT, None)
    for words in said:
        assert words in record.message
    return record


def test_total_flow_up_and_down(river_file):
    two = river_file(TWO, name="two.nc")
    three = river_file(THREE, name="three.nc")  # one entry more
    up = year_record(total_flow(three, two, [2011]))
    assert up.value == pytest.approx(100 * 20 / 3800) and up.level is None
    assert "3820 m3/s in 365 records of 3 entries" in up.message
    assert "3800 m3/s in 365 records of 2 entries" in up.message
    down = year_record(total_flow(two, three, [2011]))
    assert down.value == pytest.approx(100 * 20 / 3820)


def test_total_flow_of_a_file_beside_itself(tmp_path, river_file):
    path, other = river_file(TWO, name="a.nc"), river_file(TWO, name="b.nc")
    link = tmp_path / "link.nc"
    link.symlink_to(path)
    for one, reference in ((path, path), (link, path), ([path], [other, path])):
        not_evaluated(total_flow(one, reference, [2011]), "the same file on both sides")
    assert year_record(total_flow(path, other, [2011])).value == 0


@pytest.mark.parametrize("label", ["m^3/s", "m3 s-1", "meter3 second-1", "", "?", None])
def test_total_flow_takes_the_flow_as_m3_a_second(river_file, label):
    def labeled(ds):
        ds["river_volume"].attrs = {} if label is None else {"units": label}
        return ds

    one = river_file(TWO, name="one.nc", change=labeled)
    record = year_record(total_flow(one, river_file(TWO, name="a.nc"), [2011]))
    assert record.value == 0


@pytest.mark.parametrize("label", ["km^3/yr", "kg/s", "m/s"])
def test_total_flow_in_another_unit(river_file, label):
    def labeled(ds):
        ds["river_volume"].attrs["units"] = label
        return ds

    odd, good = river_file(TWO, name="odd.nc", change=labeled), river_file(TWO)
    not_evaluated(total_flow(odd, good, [2011]), "odd.nc", f"in '{label}', not in m3/s")
    not_evaluated(total_flow(good, odd, [2011]), "odd.nc")


def test_total_flow_of_the_year_alone(river_file):
    def flood(ds):
        ds["river_volume"][0] = 1e6  # 2010-12-31
        return ds

    plain = river_file(TWO, name="a.nc")
    padded = river_file(TWO, name="b.nc", change=flood)
    assert year_record(total_flow(padded, plain, [2011])).value == 0


def test_total_flow_of_a_file_that_starts_later(river_file):
    early = np.arange("2010-01-01", "2012-01-02", dtype="datetime64[D]")
    long = river_file(TWO, days=early, name="long.nc")
    short = river_file(TWO, days=DAYS, name="short.nc")
    result = total_flow(short, long, [2010, 2011])
    first, second = result.records
    assert (first.when, first.level) == ("2010", UNEVALUATED)
    assert "the file: " in first.message and "not covered" in first.message
    assert second.when == "2011"
    assert second.value == pytest.approx(0, abs=1e-9)


def test_total_flow_of_files_joined_along_time(river_file):
    whole = river_file(TWO, name="whole.nc")
    parts = [
        river_file(
            TWO,
            days=DAYS,
            name="late.nc",
            change=lambda d: d.isel(river_time=slice(180, None)),
        ),
        river_file(
            TWO,
            days=DAYS,
            name="early.nc",
            change=lambda d: d.isel(river_time=slice(None, 190)),
        ),
    ]
    assert year_record(total_flow(parts, whole, [2011])).value == 0
    other = river_file(
        THREE, name="other.nc", change=lambda d: d.isel(river_time=slice(180, None))
    )
    not_evaluated(total_flow([parts[1], other], whole, [2011]), "cannot be joined")

    def more(ds):
        ds["river_volume"] *= 2
        return ds.isel(river_time=slice(180, None))

    twice = river_file(TWO, name="twice.nc", change=more)
    not_evaluated(total_flow([parts[1], twice], whole, [2011]), "different flows")


@pytest.mark.parametrize("side", [0, 1])
def test_total_flow_of_a_year_cut_short(river_file, side):
    files = [river_file(TWO, name="whole.nc")] * 2
    files[side] = river_file(TWO, days=DAYS[:200], name="short.nc")
    who = ("the file: ", "the reference: ")[side]
    not_evaluated(total_flow(*files, [2011]), who, "end is not covered")


def test_total_flow_needs_the_same_record_times(river_file):
    noon = DAYS.astype("datetime64[h]") + np.timedelta64(12, "h")

    def later(ds):
        return ds.assign_coords(abs_time=("river_time", noon.astype("datetime64[ns]")))

    result = total_flow(
        river_file(TWO, name="a.nc", change=later), river_file(TWO, name="b.nc"), [2011]
    )
    not_evaluated(result, "not the same record times")


@pytest.mark.parametrize("value", [np.nan, np.inf, -1.0])
def test_total_flow_with_a_value_no_river_has(river_file, value):
    def spoil(ds):
        ds["river_volume"][100, 1] = value
        return ds

    bad = river_file(TWO, name="bad.nc", change=spoil)
    not_evaluated(total_flow(bad, river_file(TWO, name="a.nc"), [2011]), "bad.nc")


def test_total_flow_that_cannot_be_read(tmp_path, river_file):
    good = river_file(TWO, name="a.nc")
    (tmp_path / "junk.nc").write_text("junk")
    for bad in (tmp_path / "gone.nc", tmp_path / "junk.nc"):
        not_evaluated(total_flow(bad, good, [2011]), bad.name)
        not_evaluated(total_flow(good, bad, [2011]), bad.name)
    dry = river_file([{**NARROW, "flow": 0.0}], name="dry.nc")
    not_evaluated(total_flow(good, dry, [2011]), "the reference has no flow")

    def repeating(ds):
        return ds.assign_attrs(climatology="True")

    cycle = river_file(TWO, name="cycle.nc", change=repeating)
    not_evaluated(total_flow(cycle, good, [2011]), "climatology")

    def turned(ds):
        return ds.isel(nriver=0)

    one = river_file(TWO, name="one.nc", change=turned)
    not_evaluated(total_flow(one, good, [2011]), "nriver")


@pytest.mark.parametrize("years", [[], 2011, "2011", ["2011"], [True]])
def test_total_flow_wants_a_list_of_years(river_file, years):
    path = river_file(TWO)
    with pytest.raises(ValueError, match="years"):
        total_flow(path, path, years)


@pytest.mark.parametrize(("above", "verdict"), [(1, "info"), (0.1, "stop")])
def test_total_flow_in_a_suite(tmp_path, river_file, above, verdict):
    two = river_file(TWO, name="two.nc")
    three = river_file(THREE, name="three.nc")
    limit = {"stop": {"above": above}, "report": {"above": above}, "basis": "made up"}
    limits = {"checks": {"river_total_flow.difference_pct": limit}}
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump(limits))
    args = {"files": str(three), "reference": "{earlier}", "years": [2011]}
    call = "ocean_metrics.river_checks:total_flow"
    doc = {
        "name": "water",
        "output_dir": str(tmp_path / "out"),
        "limits": "limits.yaml",
        "defaults": {"earlier": str(two)},
        "pages": [{"title": "Water", "check": {"call": call, "args": args}}],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(doc))
    result = run_suite(tmp_path / "suite.yaml")
    assert result.verdict == ("pass" if verdict == "info" else verdict)


def test_total_flow_of_a_file_without_dates(river_file):
    bare = river_file(
        TWO, name="bare.nc", change=lambda d: d.drop_vars(["abs_time", "river_time"])
    )
    not_evaluated(total_flow(bare, river_file(TWO), [2011]), "cannot be read as dates")


def test_total_flow_takes_a_shared_day_from_the_earlier_file(river_file):
    """roms-tools can set a small river to 0 in one file and not in the next."""

    def dry(ds):
        ds["river_volume"][:, 2] = 0
        return ds.isel(river_time=slice(180, None))

    late = river_file(THREE, name="a_later.nc", change=dry)
    early = river_file(
        THREE, name="b_earlier.nc", change=lambda d: d.isel(river_time=slice(None, 190))
    )
    whole = river_file(THREE, name="whole.nc")
    mean = year_record(total_flow([late, early], whole, [2011]))
    small = 20 * season(DAYS)
    lost = small[190:-1].sum() / 365  # the late file alone has these days
    assert mean.value == pytest.approx(100 * lost / 3820)
