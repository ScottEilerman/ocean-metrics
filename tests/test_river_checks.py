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
from ocean_metrics.river_checks import rivers_expected, stations_adjusted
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
    """Return ``run(files) -> result`` of a suite with both checks."""
    monkeypatch.chdir(tmp_path)

    def run(files):
        checks = {k: {**v, "basis": "made up"} for k, v in LIMITS.items()}
        (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": checks}))
        rivers = listed(WITH_TRACERS, LISTED_NARROW, areas=[{**CIRCLE, "lon": 12.0}])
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


def test_without_a_limit_nothing_passes(check):
    records, _ = check(ALL, (WITH_TRACERS, LISTED_NARROW), areas=[CIRCLE])
    shipped = load()
    judged = {id_: judge(r, shipped).level for id_, r in records.items()}
    assert {i for i, level in judged.items() if level == UNEVALUATED} == set(LIMITS)
    assert river_checks.__all__ == ["rivers_expected", "stations_adjusted"]
