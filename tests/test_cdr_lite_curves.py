"""The curves of a CDR-Lite run by calendar month, and the width test.

The files are those of ``tests/test_cdr_lite.py`` (its grid, forcing and ``_cdrtrc``
writers), with daily windows over three months of a leap year, and ``_uscl`` files with
the layout of roms-marbl-gpu's writer: fluxes positive out of the domain, in mmol/s.
"""

import itertools
import json
import os
from pathlib import Path

import netCDF4  # noqa: F401  (imported before xarray opens a file)
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from ocean_metrics import limits
from ocean_metrics.cdr_lite_curves import (
    _csv_columns,
    beside,
    monthly,
    pair_ratios,
    width_test,
)
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, judge
from ocean_metrics.suites.run import run_suite
from tests.test_cdr_lite import FG_DOR, FG_OAE, Run, _time_vars

ALK, DIC, DOR = "CDR_OAE_ALK1", "CDR_OAE_DIC1", "CDR_DOR_DIC1"
SIDES = ("north", "south", "east", "west")
BETA = 0.8

#: Days since 2012-01-01: the alkalinity from day 10.5, inside a window, to day 40, and
#: the removal of DIC from day 35 to day 50.
TIMES = (0, 10.5, 35, 40, 50, 400)
RATES = (
    ("alkaline", ALK, (0, 1000, 1000, 0, 0, 0)),
    ("removal", DOR, (0, 0, -500, -500, 0, 0)),
)
#: The month ends of 2012 that the output reaches, in days: February has 29.
FEB_1, MAR_1, APR_1 = 31, 60, 91
DAYS = 93  # two days into April


def _steps(day, *steps):
    """Return the value of the last ``(from_day, value)`` at or before ``day``, else 0."""
    return next((v for at, v in reversed(steps) if day >= at), 0.0)


#: Each ``_cdrtrc`` field in the daily window that starts on ``day``.
FIELDS = {
    FG_OAE: lambda d: _steps(d, (10, 1e-6), (31, 2e-6), (60, 3e-6)),
    FG_DOR: lambda d: _steps(d, (35, 4e-6), (60, 5e-6)),
    "int_z_CDR_OAE_ALK1": lambda d: _steps(d, (10, 1.2)),
    "int_z_CDR_OAE_DIC1": lambda d: _steps(d, (10, 0.04)),
    "int_z_CDR_DOR_DIC1": lambda d: _steps(d, (35, -0.8)),
}
#: What leaves through all four sides in that window, mmol/s.
LEAVES = {
    ALK: lambda d: _steps(d, (10, 8.0), (31, 16.0), (60, 24.0)),
    DIC: lambda d: _steps(d, (10, 2.0), (31, 4.0), (60, 6.0)),
    DOR: lambda d: _steps(d, (35, -5.0), (60, -10.0)),
}

#: By hand, at the ends of January, February and March. Uptake: a flux of 1e-6 over
#: 9 km2 is 777.6 mol a day; export: 1 mmol/s is 86.4 mol a day.
_UPTAKE = [21 * 777.6, 21 * 777.6 + 29 * 1555.2]
_UPTAKE.append(_UPTAKE[1] + 31 * 2332.8)
_EXPORT = [21 * 8 * 86.4, 21 * 8 * 86.4 + 29 * 16 * 86.4]
_EXPORT.append(_EXPORT[1] + 31 * 24 * 86.4)
HAND = {
    "alkaline": {
        "co2_uptake": _UPTAKE,
        "alkalinity_added": [20.5 * 86400, 29.5 * 86400, 29.5 * 86400],
        "amount_added": [20.5 * 86400, 29.5 * 86400, 29.5 * 86400],
        "exported_alk": _EXPORT,
        "exported_dic": [v / 4 for v in _EXPORT],
    },
    "removal": {
        "co2_uptake": [0, 25 * 3110.4, 25 * 3110.4 + 31 * 3888],
        "alkalinity_added": [0, 0, 0],
        "amount_added": [0, 15 * 43200, 15 * 43200],
        "exported_dic": [0, -25 * 5 * 86.4, -25 * 5 * 86.4 - 31 * 10 * 86.4],
    },
}
E_ALK, E_DIC, A = (
    np.array(HAND["alkaline"][n])
    for n in ("exported_alk", "exported_dic", "amount_added")
)
BOUND = (BETA * E_ALK - E_DIC) / A


class Curves:
    """A run in segments, each with its ``_cdrtrc`` and ``_uscl`` file."""

    def __init__(
        self,
        folder,
        *,
        days=DAYS,
        width=1,
        cuts=(45,),
        times=TIMES,
        rates=RATES,
        fields=FIELDS,
        leaves=LEAVES,
        tracers=("temp", "salt", ALK, DIC, DOR),
    ):
        folder.mkdir(parents=True, exist_ok=True)
        self.run = Run(folder)
        self.run.write_forcing(days=times, rates=rates, tracers=tracers)
        self.output = self.run.output
        self.table = folder / "tables" / "monthly"
        self.fields = fields
        self.leaves = leaves
        windows = [(a, a + width) for a in range(0, days, width)]
        cuts = [0, *(c // width for c in cuts if c < days), len(windows)]
        self.segments = []
        for n, (a, b) in enumerate(itertools.pairwise(cuts)):
            segment = self.output / f"segment{n}"
            segment.mkdir()
            self.segments.append(segment)
            self.write(segment, windows[a:b])

    def write(self, segment, spans):
        self.run.output = segment
        values = {name: [f(a) for a, _ in spans] for name, f in self.fields.items()}
        self.run.write(range(len(spans)), values, spans)
        self.run.output = self.output
        self.write_uscl(segment, spans)

    def write_uscl(self, segment, spans, sides=SIDES):
        data = _time_vars([e for _, e in spans], [b for b, _ in spans])
        for n, side in enumerate(SIDES):
            if side not in sides:
                continue
            along = "xi_rho" if side in ("north", "south") else "eta_rho"
            size = 5 if along == "xi_rho" else 4
            dims = ("time", "s_rho", along)
            data[f"h_{side}"] = (dims, np.ones((len(spans), 1, size)))
            for tracer, leaving in self.leaves.items():
                line = np.zeros((len(spans), 1, size))
                line[:, 0, 1] = [(1, 2, 3, 2)[n] / 8 * leaving(a) for a, _ in spans]
                data[f"{tracer}_add_{side}"] = (dims, line)
        stamp = pd.Timestamp("2012-01-01") + pd.Timedelta(days=spans[0][0])
        xr.Dataset(data).to_netcdf(
            segment / f"toy_uscl.{stamp:%Y%m%d%H%M%S}.nc", unlimited_dims=["time"]
        )

    def file(self, segment, stream):
        (path,) = self.segments[segment].glob(f"*_{stream}.*.nc")
        return path

    def edit(self, segment, stream, change):
        """Rewrite a file as ``change(dataset)``."""
        path = self.file(segment, stream)
        with xr.open_dataset(path, decode_times=False, mask_and_scale=False) as ds:
            out = change(ds.load())
        path.unlink()
        out.to_netcdf(path, unlimited_dims=["time"])

    def drop_day(self, day, stream):
        segment = 0 if day < 45 else 1
        first = 0 if segment == 0 else 45
        self.edit(
            segment,
            stream,
            lambda ds: ds.isel(
                time=np.delete(np.arange(ds.sizes["time"]), day - first)
            ),
        )

    def monthly(self, **kwargs):
        kwargs = {"beta_ref": BETA} | kwargs
        return monthly(
            self.segments, self.run.grid, self.run.forcing, self.table, **kwargs
        )

    def result(self, **kwargs):
        """Return the records by ``(check, release)``, and the table."""
        records = self.monthly(**kwargs)
        found = {(r.id.split(".")[-1], r.quantity): r for r in records}
        path = self.table.with_name("monthly.nc")
        table = None
        if path.exists():
            with xr.open_dataset(path, decode_timedelta=False) as ds:
                table = ds.load()
        return found, table


@pytest.fixture
def toy(tmp_path):
    return Curves(tmp_path / "toy")


def _row(table, release):
    return table.isel(release=list(table["release"].values).index(release))


def _have(table, release="alkaline", name="efficiency"):
    """Return which months of a release have a number."""
    return [bool(np.isfinite(v)) for v in _row(table, release)[name].values]


# -- the numbers ---------------------------------------------------------------------------


@pytest.mark.parametrize("release", list(HAND))
def test_the_months_are_the_hand_calculation(toy, release):
    found, table = toy.result()
    assert list(table["month"].values) == ["2012-01", "2012-02", "2012-03"]
    ends = [np.datetime64(f"2012-0{m}-01", "ns") for m in (2, 3, 4)]
    assert list(table["time"].values) == ends
    row = _row(table, release)
    assert not any(row["problem"].values)
    for name, by_hand in HAND[release].items():
        np.testing.assert_allclose(row[name], by_hand, rtol=1e-6, err_msg=name)
    by = HAND[release]
    with np.errstate(invalid="ignore"):
        efficiency = np.array(by["co2_uptake"]) / by["amount_added"]
    np.testing.assert_allclose(row["efficiency"], efficiency, rtol=1e-6)
    assert "repeated" not in table and "uptake_repeated" not in table
    for name in table.data_vars:
        if name != "problem":
            assert table[name].attrs["units"] and table[name].attrs["long_name"]


def test_what_left_and_the_bound_of_a_pair(toy):
    found, table = toy.result()
    row = _row(table, "alkaline")
    np.testing.assert_allclose(row["share_left"], E_ALK / A)
    np.testing.assert_allclose(row["bound"], BOUND)
    np.testing.assert_allclose(row["days_since_start"], [20.5, 49.5, 80.5])
    record = found["bound", "alkaline"]
    assert record.value == pytest.approx(BOUND.max())
    assert record.when == table["month"].values[np.argmax(BOUND)]
    assert record.level is None
    share = found["share_left", "alkaline"]
    assert share.level == "info" and share.value == pytest.approx(E_ALK[-1] / A[-1])


def test_a_removal_that_leaves_has_a_positive_share_and_bound(toy):
    found, table = toy.result()
    row = _row(table, "removal")
    by_hand = -np.array(HAND["removal"]["exported_dic"][1:]) / (15 * 43200)
    assert (by_hand > 0).all()
    np.testing.assert_allclose(row["share_left"][1:], by_hand)
    np.testing.assert_allclose(row["bound"][1:], by_hand)
    assert np.isnan(row["exported_alk"]).all()
    # January is before the release: nothing added, nothing left, and no bound
    assert row["exported_dic"][0] == 0 and np.isnan(row["bound"][0])
    assert found["bound", "removal"].value == pytest.approx(by_hand.max())


@pytest.mark.parametrize(
    "leaves, sign",
    [
        ({**LEAVES, ALK: lambda d: -LEAVES[ALK](d)}, "share_left"),  # inward
        ({**LEAVES, DIC: lambda d: 10 * LEAVES[DIC](d)}, "bound"),
    ],
    ids=["inward", "more-dic-than-beta-alk"],
)
def test_a_negative_number_is_reported_as_it_is(tmp_path, leaves, sign):
    found, table = Curves(tmp_path / "a", leaves=leaves).result()
    assert (_row(table, "alkaline")[sign] < 0).all()
    record = found["bound", "alkaline"]
    assert record.value < 0
    largest = _row(table, "alkaline")["bound"].values
    assert record.value == pytest.approx(largest.max())
    assert record.when == table["month"].values[np.argmax(largest)]
    if sign == "share_left":
        np.testing.assert_allclose(_row(table, "alkaline")["exported_alk"], -E_ALK)


def test_the_read_record_and_the_csv(toy):
    found, table = toy.result()
    read = found["read", "(all)"]
    assert read.level == "info" and read.value == 3
    assert "93 _cdrtrc and 93 _uscl windows of 2 segment(s)" in read.message
    assert "ends inside 2012-04, which has no row" in read.message
    frame = pd.read_csv(toy.table.with_name("monthly.csv"))
    assert len(frame) == 6
    assert list(frame.columns[:4]) == ["release", "kind", "tracers", "lon"]
    assert {"month", "exported_alk", "bound", "problem"} <= set(frame.columns)
    assert "repeated" not in frame.columns and "alkalinity_left" not in frame.columns


def test_a_chain_of_two_segments_is_one_run(tmp_path):
    chain = Curves(tmp_path / "chain").result()[1]
    whole = Curves(tmp_path / "whole", cuts=()).result()[1]
    for name in chain.data_vars:
        np.testing.assert_array_equal(chain[name], whole[name], err_msg=name)


# -- repeated sensitivities ----------------------------------------------------------------


def test_months_that_end_after_repeated_from_are_marked(toy):
    found, table = toy.result(repeated_from="2012-02-01")
    row = _row(table, "alkaline")
    assert list(row["repeated"].values) == [0, 1, 1]
    uptake = np.array(HAND["alkaline"]["co2_uptake"])
    np.testing.assert_allclose(
        row["uptake_repeated"], (uptake - uptake[0]) / A * [0, 1, 1], rtol=1e-6
    )
    # the removal begins after the date: all its uptake is since then
    removal = _row(table, "removal")
    np.testing.assert_allclose(
        removal["uptake_repeated"][1:], removal["efficiency"][1:]
    )
    assert "repeated" in pd.read_csv(toy.table.with_name("monthly.csv")).columns
    # and a table without the two columns replaces one with them, and back
    assert "repeated" not in toy.result()[1]
    later = toy.result(repeated_from=np.datetime64("2012-03-01"))[1]
    assert "repeated" in later
    # the months up to the date have nothing since it
    assert (_row(later, "alkaline")["uptake_repeated"].values[:2] == 0).all()


def test_a_repeated_from_inside_a_window_is_not_interpolated(toy):
    found, table = toy.result(repeated_from="2012-02-01T12:00")
    row = _row(table, "alkaline")
    assert np.isnan(row["uptake_repeated"][1:]).all()
    assert "no window ends at repeated_from" in str(row["problem"].values[1])
    assert "no window ends at repeated_from" in found["read", "(all)"].message
    assert np.isfinite(row["efficiency"]).all()  # the rest stands
    assert found["bound", "alkaline"].value == pytest.approx(BOUND.max())


# -- what cannot be evaluated --------------------------------------------------------------


def _lost(found, release="alkaline", cause=FAULT):
    for check in ("bound", "share_left"):
        record = found[check, release]
        assert (record.level, record.cause, record.value) == (UNEVALUATED, cause, None)
    return found["bound", release].message


@pytest.mark.parametrize("stream", ["cdrtrc", "uscl"])
def test_a_day_missing_takes_its_month_and_the_later_ones(toy, stream):
    toy.drop_day(50, stream)
    found, table = toy.result()
    assert _have(table) == [True, False, False]
    assert _have(table, name="bound") == [True, False, False]
    for release in ("alkaline", "removal"):
        assert _lost(found, release).startswith("could not evaluate: 2012-02: ")
    assert np.isfinite(_row(table, "alkaline")["amount_added"][0])


@pytest.mark.parametrize("stream", ["cdrtrc", "uscl"])
def test_the_last_day_of_a_month_missing(toy, stream):
    toy.drop_day(FEB_1 - 1, stream)
    assert _have(toy.result()[1]) == [False, False, False]


@pytest.mark.parametrize("stream", ["cdrtrc", "uscl"])
def test_the_last_segment_lacking_a_stream_leaves_rows(toy, stream):
    toy.file(1, stream).unlink()
    (toy.segments[1] / f"keep_{stream}.txt").write_text("")
    toy.segments = [toy.output / "segment0", *toy.segments[1].glob("*.nc")]
    found, table = toy.result()
    assert len(table["month"]) == 3 and _have(table) == [True, False, False]
    _lost(found)


def test_an_export_window_that_runs_across_a_month_end_takes_that_month(tmp_path):
    run = Curves(tmp_path / "a", days=95, cuts=())
    run.file(0, "uscl").unlink()
    run.write_uscl(run.segments[0], [(a, a + 5) for a in range(0, 95, 5)])
    found, table = run.result()
    assert _have(table) == [False, True, False]
    problem = str(_row(table, "alkaline")["problem"].values[2])
    assert "ends inside the _uscl window" in problem
    _lost(found)


@pytest.mark.parametrize("stream", ["cdrtrc", "uscl"])
def test_a_fault_in_the_unfinished_last_month_takes_no_month(toy, stream):
    toy.drop_day(DAYS - 2, stream)
    found, table = toy.result()
    assert _have(table) == [True, True, True]
    assert found["bound", "alkaline"].value == pytest.approx(BOUND.max())
    said = "after the last month, alkaline: the output has a gap"
    assert (said in found["read", "(all)"].message) == (stream == "cdrtrc")


def test_a_record_that_was_not_written_takes_the_later_months(toy):
    def blank(ds):
        for name in ds.data_vars:
            if ds[name].ndim == 3:
                ds[name][5] = 0  # day 50
        return ds

    toy.edit(1, "cdrtrc", blank)
    found, table = toy.result()
    assert _have(table) == [True, False, False]
    assert "not written" in _lost(found)


def test_an_export_record_that_was_not_written_takes_the_later_months(toy):
    def blank(ds):
        ds["h_west"][5] = 0  # day 50
        return ds

    toy.edit(1, "uscl", blank)
    found, table = toy.result()
    assert _have(table) == [True, False, False]
    assert "was not written" in _lost(found)


def test_a_release_that_exchanged_no_gas_has_no_cause(tmp_path):
    nothing = {FG_OAE: lambda d: 0.0, "int_z_CDR_OAE_DIC1": lambda d: 0.0}
    fields = {**FIELDS, **nothing}
    found, table = Curves(tmp_path / "a", fields=fields).result()
    assert _have(table) == [False, False, False]
    assert "exchanged no gas" in _lost(found, cause=None)


def test_a_fault_is_said_before_any_month_has_ended(tmp_path):
    rates = (*RATES[:1], ("second", ALK, (0, 500, 500, 0, 0, 0)))
    found, _ = Curves(tmp_path / "a", days=25, rates=rates).result()
    assert "share its tracers" in _lost(found, "alkaline + second", cause=None)


def test_an_unreadable_integral_takes_the_months_from_it(toy):
    def spoil(ds):
        ds["int_z_CDR_OAE_DIC1"][5, 1, 1] = np.nan  # day 50
        return ds

    toy.edit(1, "cdrtrc", spoil)
    found, table = toy.result()
    assert _have(table) == [True, False, False]
    assert "int_z_CDR_OAE_DIC1" in _lost(found)
    assert found["bound", "removal"].value is not None


def test_a_file_without_a_side_that_others_have(toy):
    toy.file(1, "uscl").unlink()
    spans = [(a, a + 1) for a in range(45, DAYS)]
    toy.write_uscl(toy.segments[1], spans, sides=SIDES[:3])
    found, table = toy.result()
    assert _have(table) == [True, False, False]
    assert "h_west" in _lost(found)


def test_an_export_window_given_twice(toy):
    toy.edit(1, "uscl", lambda ds: ds.isel(time=[0, *range(ds.sizes["time"])]))
    found, table = toy.result()
    assert _have(table) == [True, False, False]
    assert "overlap" in _lost(found)


def test_overlapping_cdrtrc_windows_take_everything(toy):
    toy.edit(1, "cdrtrc", lambda ds: ds.isel(time=[0, *range(ds.sizes["time"])]))
    found, table = toy.result()
    assert table is None
    assert all(r.cause == FAULT and r.level == UNEVALUATED for r in found.values())
    assert "overlap" in found["read", "(all)"].message


def test_a_month_that_ends_inside_a_window_has_no_value(tmp_path):
    # five-day windows: February ends on a window's end, January and March do not
    found, table = Curves(tmp_path / "five", days=95, width=5).result()
    assert _have(table) == [False, True, False]
    row = _row(table, "alkaline")
    assert "ends inside the _cdrtrc window" in str(row["problem"].values[0])
    # to the end of February: five windows at 8 mmol/s and five at 16, of five days
    left = 5 * 5 * 8 * 86.4 + 5 * 5 * 16 * 86.4
    assert row["exported_alk"].values[1] == pytest.approx(left)
    _lost(found)


@pytest.mark.parametrize("stream", ["cdrtrc", "uscl"])
def test_a_stream_that_is_not_there(toy, stream):
    for segment in range(2):
        toy.file(segment, stream).unlink()
    toy.segments = [toy.output / f"segment{n}" for n in range(2)]
    found, table = toy.result()
    assert table is None and len(found) == 4
    assert f"there is no _{stream} file" in found["read", "(all)"].message
    assert all(r.cause == FAULT and r.level == UNEVALUATED for r in found.values())


def test_a_tracer_the_export_lacks(tmp_path):
    leaves = {k: v for k, v in LEAVES.items() if k != DOR}
    found, table = Curves(tmp_path / "a", leaves=leaves).result()
    assert "no _uscl file has CDR_DOR_DIC1_add_" in _lost(found, "removal")
    assert found["bound", "alkaline"].value == pytest.approx(BOUND.max())


def test_an_export_of_a_release_that_has_not_begun_is_a_fault(tmp_path):
    times = (0, 10.5, 200, 205, 210, 400)
    run = Curves(tmp_path / "a", times=times, fields=_without_dor())
    record = run.result()[0]["bound", "removal"]
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert "before the forcing starts the release" in record.message


def test_a_release_that_has_not_begun_is_info(tmp_path):
    times = (0, 10.5, 200, 205, 210, 400)
    leaves = {**LEAVES, DOR: lambda d: 0.0}
    run = Curves(tmp_path / "a", times=times, fields=_without_dor(), leaves=leaves)
    found, table = run.result()
    record = found["bound", "removal"]
    assert (record.level, record.value) == ("info", None)
    assert "not applicable" in record.message
    assert found["bound", "alkaline"].value is not None


def _without_dor():
    return {**FIELDS, FG_DOR: lambda d: 0.0, "int_z_CDR_DOR_DIC1": lambda d: 0.0}


def test_no_month_has_ended_yet(tmp_path):
    found, table = Curves(tmp_path / "a", days=25, fields=_without_dor()).result()
    assert table.sizes["time"] == 0
    assert "no month has ended" in _lost(found, cause=NOT_DUE)
    assert found["read", "(all)"].value == 0


def test_releases_that_share_a_tracer_have_no_cause(tmp_path):
    rates = (*RATES, ("second", ALK, (0, 500, 500, 0, 0, 0)))
    found, _ = Curves(tmp_path / "a", rates=rates).result()
    assert "share its tracers" in _lost(found, "alkaline + second", cause=None)


def test_a_wrong_argument_raises_and_leaves_no_table(toy):
    toy.monthly()
    with pytest.raises(ValueError, match="beta_ref"):
        toy.monthly(beta_ref=0)
    assert not toy.table.with_name("monthly.nc").exists()
    with pytest.raises(ValueError, match="repeated_from"):
        toy.monthly(repeated_from="soon")


def test_a_run_that_fails_leaves_no_earlier_table(toy):
    toy.monthly()
    toy.run.forcing.unlink()
    found, table = toy.result()
    assert table is None and not toy.table.with_name("monthly.csv").exists()
    assert found["read", "(all)"].cause == FAULT


@pytest.mark.parametrize("suffix", ["nc", "csv"])
def test_a_file_that_is_not_such_a_table_is_left_alone(toy, suffix):
    toy.table.parent.mkdir()
    other = toy.table.with_name(f"monthly.{suffix}")
    other.write_bytes(toy.run.grid.read_bytes() if suffix == "nc" else b"a,b\n1,2\n")
    before = other.read_bytes()
    assert toy.monthly()[0].level == UNEVALUATED
    assert other.read_bytes() == before


def test_the_limits_file_judges_the_bound(toy, tmp_path):
    path = tmp_path / "limits.yaml"
    records = toy.monthly()
    bound = next(r for r in records if r.id == "cdr.monthly.bound")
    assert judge(bound, limits.load()).level == UNEVALUATED
    for above, level in ((1.0, "pass"), (BOUND.max() / 2, "stop")):
        entry = {"stop": {"above": float(above)}, "basis": "a test"}
        path.write_text(yaml.safe_dump({"checks": {"cdr.monthly.bound": entry}}))
        assert judge(bound, limits.load(path)).level == level


def test_a_release_that_adds_alkalinity_and_takes_dic_at_once(tmp_path):
    rates = (*RATES, ("alkaline", DIC, (0, -250, -250, 0, 0, 0)))
    found, table = Curves(tmp_path / "a", rates=rates).result()
    row = _row(table, "alkaline")
    np.testing.assert_allclose(row["amount_added"], 1.25 * A)
    np.testing.assert_allclose(row["bound"], BOUND / 1.25)
    np.testing.assert_allclose(row["share_left"], E_ALK / A)


def test_the_lowest_month_has_a_record_of_its_own(tmp_path):
    leaves = {**LEAVES, DIC: lambda d: 10 * LEAVES[DIC](d)}
    found, table = Curves(tmp_path / "a", leaves=leaves).result()
    bound = _row(table, "alkaline")["bound"].values
    low = found["bound_lowest", "alkaline"]
    assert low.value == pytest.approx(bound.min()) and low.value < 0
    assert (low.level, low.when) == (None, "2012-03")
    assert judge(low, limits.load()).level == UNEVALUATED  # never passes unread
    assert "beta_ref is too small or the input is wrong" in low.message
    assert found["bound", "alkaline"].value == pytest.approx(bound.max())
    assert "beta_ref" not in found["bound_lowest", "removal"].message
    path = tmp_path / "limits.yaml"
    entry = {"report": {"below": -0.001}, "basis": "a test"}
    path.write_text(yaml.safe_dump({"checks": {"cdr.monthly.bound_lowest": entry}}))
    assert judge(low, limits.load(path)).level == "report"


@pytest.mark.parametrize("value, fault", [(3.0, True), (np.nan, False)])
def test_an_export_before_the_release(tmp_path, value, fault):
    leaves = {**LEAVES, DIC: lambda d: value if d == 2 else LEAVES[DIC](d)}
    found, table = Curves(tmp_path / "a", leaves=leaves).result()
    if not fault:  # an unwritten record before the start enters no sum
        assert _have(table) == [True, True, True]
        assert found["bound", "alkaline"].value == pytest.approx(BOUND.max())
        return
    assert _have(table) == [False, False, False]
    assert np.isnan(_row(table, "alkaline")["bound"]).all()
    message = _lost(found)
    assert "is not 0" in message and "before the forcing starts" in message
    assert found["bound_lowest", "alkaline"].level == UNEVALUATED
    assert found["bound", "removal"].value is not None


def test_an_earlier_segment_without_the_tracers_is_no_fault(tmp_path):
    run = Curves(tmp_path / "a", cuts=(7,))
    run.edit(
        0,
        "uscl",
        lambda ds: ds.drop_vars(
            [v for v in ds if v.startswith((f"{ALK}_add", f"{DIC}_add"))]
        ),
    )
    found, table = run.result()
    assert _have(table) == [True, True, True]
    assert found["bound", "alkaline"].value == pytest.approx(BOUND.max())


@pytest.mark.parametrize("other, ours", [("nc", "csv"), ("csv", "nc")])
def test_an_old_table_beside_another_file_is_removed(toy, other, ours):
    toy.monthly()
    kept = toy.table.with_name(f"monthly.{other}")
    kept.write_bytes(b"a,b\n1,2\n")
    assert toy.monthly()[0].level == UNEVALUATED
    assert kept.read_bytes() == b"a,b\n1,2\n"
    assert not toy.table.with_name(f"monthly.{ours}").exists()


def test_a_table_that_cannot_be_written_whole_is_not_left(toy, monkeypatch):
    replace = os.replace

    def fail_the_csv(source, target):
        if str(target).endswith(".csv"):
            raise OSError("no room")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_the_csv)
    records = toy.monthly()
    assert all(r.level == UNEVALUATED for r in records)
    assert "no room" in records[0].message
    assert list(toy.table.parent.iterdir()) == []


@pytest.mark.parametrize("sides", [SIDES, SIDES[1:]])
def test_the_read_record_names_the_open_sides(tmp_path, sides):
    run = Curves(tmp_path / "a", cuts=())
    run.file(0, "uscl").unlink()
    run.write_uscl(run.segments[0], [(a, a + 1) for a in range(DAYS)], sides=sides)
    message = run.result()[0]["read", "(all)"].message
    assert f"open sides counted: {', '.join(sides)}" in message


# -- by side -------------------------------------------------------------------------------

#: What :class:`Curves` lets out through each side, of what leaves.
SHARES = {"north": 1 / 8, "south": 2 / 8, "east": 3 / 8, "west": 2 / 8}
NEW = [
    f"{name}_{side}"
    for side in SIDES
    for name in ("exported_alk", "exported_dic", "left_lat", "left_lon", "left_depth")
]


def _place(run):
    """Give every side two layers and places, and let part of what leaves come back.

    Of each unit that leaves, 1.5 cross in the top layer (10 m thick, at 5 m) at point 1,
    and from day 31 on at point 0; 0.5 cross in the bottom layer (30 m, at 25 m) at
    point 2; and 1 comes back there at point 3.
    """

    def change(ds):
        ds = ds.isel(s_rho=[0, 0]).copy(deep=True)
        begin = ds["avg_begin_time"].values / 86400  # days since 2000-01-01
        late = begin - 4383 >= FEB_1
        for side in SIDES:
            lon = side in ("north", "south")  # across the date line
            size = 5 if lon else 4
            along = "xi_rho" if lon else "eta_rho"
            ds[f"lat_{side}"] = along, [-3.0] * 5 if lon else [10.0, 11.0, 12.0, 13.0]
            ds[f"lon_{side}"] = (
                along,
                [178.0, 179.0, -180.0, -179.0, -178.0] if lon else [60.0] * 4,
            )
            ds[f"h_{side}"][:] = np.array([30.0, 10.0])[:, None]
            for tracer in run.leaves:
                flux = ds[f"{tracer}_add_{side}"]
                unit = flux.values[:, 0, 1].copy()
                values = np.zeros((len(unit), 2, size))
                values[:, 1, 1] = np.where(late, 0, 1.5 * unit)
                values[:, 1, 0] = np.where(late, 1.5 * unit, 0)
                values[:, 0, 2], values[:, 0, 3] = 0.5 * unit, -unit
                flux[:] = values
        return ds

    for segment in range(len(run.segments)):
        run.edit(segment, "uscl", change)


def test_by_side_adds_columns_and_changes_no_other(toy):
    _, plain = toy.result()
    text = pd.read_csv(toy.table.with_name("monthly.csv"), dtype=str)
    assert not set(NEW) & {*plain.variables, *text}
    _, table = toy.result(by_side=True)
    sided = pd.read_csv(toy.table.with_name("monthly.csv"), dtype=str)
    assert set(table.variables) - set(plain.variables) == set(NEW)
    xr.testing.assert_identical(table.drop_vars(NEW), plain)
    assert [c for c in sided if c not in NEW] == list(text)
    pd.testing.assert_frame_equal(sided[list(text)], text)
    assert set(NEW) < set(sided)


@pytest.mark.parametrize("side", SIDES)
def test_what_left_through_a_side_is_the_hand_calculation(toy, side):
    _place(toy)
    _, table = toy.result(by_side=True)
    pair, removal = (_row(table, name) for name in HAND)
    for name, by_hand in (("exported_alk", E_ALK), ("exported_dic", E_DIC)):
        np.testing.assert_allclose(pair[f"{name}_{side}"], SHARES[side] * by_hand)
    out = SHARES[side] * np.array(HAND["removal"]["exported_dic"])
    np.testing.assert_allclose(removal[f"exported_dic_{side}"], out)
    assert np.isnan(removal[f"exported_alk_{side}"]).all()

    # by hand: 21 days of 8, 29 of 16 and 31 of 24 mmol/s, the first at point 1 of the
    # top layer and the rest at point 0; the removal is all of the second kind
    size = np.cumsum([21 * 8, 29 * 16, 31 * 24])
    first = np.array([1, 21 * 8 / size[1], 21 * 8 / size[2]])
    at_1, at_0 = (1.5 * 11 + 0.5 * 12) / 2, (1.5 * 10 + 0.5 * 12) / 2
    lat = first * at_1 + (1 - first) * at_0
    if side in ("north", "south"):  # point 0 at 178 E, where the others have 10 N
        want = {"lat": [-3.0] * 3, "lon": lat + 168}
        late = {"lat": -3.0, "lon": at_0 + 168}
    else:
        want, late = {"lat": lat, "lon": [60.0] * 3}, {"lat": at_0, "lon": 60.0}
    for what, values in (want | {"depth": [(1.5 * 5 + 0.5 * 25) / 2] * 3}).items():
        np.testing.assert_allclose(pair[f"left_{what}_{side}"], values, err_msg=what)
    for what, value in (late | {"depth": 10.0}).items():
        found = removal[f"left_{what}_{side}"]
        np.testing.assert_allclose(found, [np.nan, value, value], err_msg=what)


def _uneven(run):
    """Give every tracer, side, window, layer and point its own flux and place.

    Three layers, whose thickness changes in time and along the side, and one window of
    two days. A flux is either way, and 0 where the tracer has not left yet.
    """
    rng = np.random.default_rng(1)

    def change(ds):
        if ds.sizes["time"] == 45:  # days 20 and 21 of the first file in one window
            ds["avg_end_time"][20] = ds["avg_end_time"].values[21]
            ds = ds.isel(time=np.delete(np.arange(45), 21))
        ds = ds.isel(s_rho=[0, 0, 0]).copy(deep=True)
        for side in SIDES:
            shape = ds[f"h_{side}"].shape
            ds[f"h_{side}"][:] = rng.uniform(1, 50, shape)
            for name in (f"lat_{side}", f"lon_{side}"):
                ds[name] = ds[f"h_{side}"].dims[2:], rng.uniform(-50, 50, shape[2])
            for tracer in run.leaves:
                flux = ds[f"{tracer}_add_{side}"]
                flux[:] = flux.values[:, :1, 1:2] * rng.uniform(-1, 2, shape)
        return ds

    for segment in range(len(run.segments)):
        run.edit(segment, "uscl", change)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("release, sign", [("alkaline", 1), ("removal", -1)])
def test_uneven_files_by_side_against_plain_loops(toy, release, sign, side):
    _uneven(toy)
    _, table = toy.result(by_side=True)
    released = ALK if sign > 0 else DOR
    net, size, placed = dict.fromkeys((ALK, DIC, DOR), 0.0), 0.0, np.zeros(3)
    by_month = {}
    for segment in range(2):
        with xr.open_dataset(toy.file(segment, "uscl"), decode_times=False) as ds:
            begin, end = ds["avg_begin_time"].values, ds["avg_end_time"].values
            h, lat, lon = (ds[f"{n}_{side}"].values for n in ("h", "lat", "lon"))
            flux = {t: ds[f"{t}_add_{side}"].values * 1e-3 for t in net}
        for w in range(len(begin)):
            seconds = end[w] - begin[w]
            for k, p in np.ndindex(h.shape[1:]):
                for tracer in net:
                    net[tracer] += flux[tracer][w, k, p] * seconds
                out = max(sign * flux[released][w, k, p], 0) * seconds
                depth = h[w, k + 1 :, p].sum() + h[w, k, p] / 2
                size += out
                placed += out * np.array([lat[p], lon[p], depth])
            place = placed / size if size else np.full(3, np.nan)
            by_month[end[w] / 86400 - 4383] = (net.copy(), place)
    row = _row(table, release)
    for i, day in enumerate((FEB_1, MAR_1, APR_1)):
        left, place = by_month[day]
        if sign > 0:
            assert row[f"exported_alk_{side}"][i] == pytest.approx(left[ALK])
        dic = left[DIC if sign > 0 else DOR]
        assert row[f"exported_dic_{side}"][i] == pytest.approx(dic)
        for what, value in zip(("lat", "lon", "depth"), place, strict=True):
            found = float(row[f"left_{what}_{side}"][i])
            assert found == pytest.approx(value, nan_ok=True), what
    for name in ("exported_alk", "exported_dic"):
        total = sum(row[f"{name}_{s}"] for s in SIDES)
        np.testing.assert_allclose(total, row[name], rtol=1e-12)


def test_a_side_that_the_files_lack_is_empty_and_the_others_add_up(tmp_path):
    run = Curves(tmp_path / "toy", cuts=())
    spans = [(day, day + 1) for day in range(DAYS)]
    run.write_uscl(run.segments[0], spans, sides=SIDES[1:])
    _, table = run.result(by_side=True)
    for release in HAND:
        row = _row(table, release)
        for name in ("exported_alk", "exported_dic"):
            assert np.isnan(row[f"{name}_north"]).all()
            total = sum(row[f"{name}_{side}"] for side in SIDES[1:])
            np.testing.assert_allclose(total, row[name], rtol=1e-14)


@pytest.mark.parametrize("fault", ["absent", "by time", "fill", "nan"])
def test_a_place_that_cannot_be_used_takes_the_mean_place_alone(toy, fault):
    _place(toy)

    def change(ds):
        lat = ds["lat_east"]
        if fault == "absent":
            return ds.drop_vars("lat_east")
        if fault == "by time":  # as a join of files over time can make it
            return ds.assign(lat_east=lat.expand_dims(time=ds.sizes["time"]))
        lat[3] = np.nan if fault == "nan" else 9.96920996838687e36
        return ds

    toy.edit(0, "uscl", change)
    found, table = toy.result(by_side=True)
    row = _row(table, "alkaline")
    assert np.isnan(row["left_lat_east"]).all()
    np.testing.assert_allclose(row["left_lon_east"], 60)
    np.testing.assert_allclose(row["left_depth_east"], 10)
    np.testing.assert_allclose(row["exported_alk_east"], SHARES["east"] * E_ALK)
    np.testing.assert_allclose(row["exported_alk"], E_ALK)
    message = found["read", "(all)"].message
    assert "no usable lat_east or lon_east" in message and "lat_west" not in message


def test_a_day_missing_takes_what_left_by_side_too(toy):
    toy.drop_day(40, "uscl")
    _, table = toy.result(by_side=True)
    for name in ("exported_alk_east", "exported_dic_east", "left_depth_east"):
        assert _have(table, name=name) == [True, False, False]


def test_a_record_that_was_not_written_is_no_fault_of_the_places(toy):
    _place(toy)

    def blank(ds):
        ds["h_west"][5] = 0  # day 50
        return ds

    toy.edit(1, "uscl", blank)
    found, table = toy.result(by_side=True)
    assert _have(table, name="exported_alk_east") == [True, False, False]
    assert _have(table, name="left_lat_east") == [True, False, False]
    assert "usable" not in found["read", "(all)"].message


def test_a_table_by_side_is_replaced_by_one_without(toy):
    toy.monthly(by_side=True)
    assert toy.monthly()[0].level != UNEVALUATED
    assert "exported_alk_east" not in toy.table.with_name("monthly.csv").read_text()


# -- the width test ------------------------------------------------------------------------

#: The uptake of the narrow, standard and wide release, over that of the toy.
SCALE = {"narrow": 1.0, "standard": 0.9, "wide": 0.6}
RADII = [0.5e8, 1e8, 2e8]
GROUP = {"name": "site", "releases": list(SCALE), "mean_square_radius": RADII}


def _release(folder, name, scale=1.0, rate=1000, times=TIMES, days=DAYS, **kwargs):
    """Return the run of one release called ``name``, with its table written."""
    fields = {
        k: (lambda f, s: lambda d: s * f(d))(f, scale if k == FG_OAE else 1)
        for k, f in FIELDS.items()
        if "OAE" in k
    }
    run = Curves(
        folder / name,
        times=times,
        rates=((name, ALK, (0, rate, rate, 0, 0, 0)),),
        fields=fields,
        leaves={k: v for k, v in LEAVES.items() if k != DOR},
        tracers=("temp", "salt", ALK, DIC),
        days=days,
        **kwargs,
    )
    run.monthly()
    return run


def _tables(folder, **changes):
    """Return the three tables; ``changes`` are keywords of :func:`_release` by name."""
    return [
        _release(folder, name, **{"scale": s} | changes.get(name, {})).table.with_name(
            "monthly.nc"
        )
        for name, s in SCALE.items()
    ]


def _width(tables, groups=(GROUP,), from_month=1):
    result = width_test(tables, list(groups), from_month=from_month)
    return {r.id: r for r in result.records}, result.table


SHAPE, SENSITIVITY = "cdr.width.shape.site", "cdr.width.sensitivity.site"


def test_the_width_test_is_the_hand_calculation(tmp_path):
    tables = _tables(tmp_path)
    found, table = _width(tables)
    uptake = np.array(HAND["alkaline"]["co2_uptake"])
    base = (uptake / A)[1:]  # from February, one month after the start
    e1, e2, e3 = (base * s for s in SCALE.values())
    shape = np.abs(e3 - 3 * e2 + 2 * e1) / 4.5
    sensitivity = np.maximum(np.abs(e1 - e2), np.abs(e3 - e2))
    assert list(table["month"]) == ["2012-02", "2012-03"]
    np.testing.assert_allclose(table["shape"], shape, rtol=1e-5)
    np.testing.assert_allclose(table["sensitivity"], sensitivity, rtol=1e-5)
    for name, by_hand in ((SHAPE, shape), (SENSITIVITY, sensitivity)):
        record = found[name]
        assert record.value == pytest.approx(by_hand.max(), rel=1e-5)
        assert record.when == "2012-03" and record.level is None
    # from two months after the start on, only March
    assert list(_width(tables, from_month=2)[1]["month"]) == ["2012-03"]


def test_the_width_test_of_a_removal(tmp_path):
    """Negative tracers and amounts, in one table of three releases."""
    tables = []
    for name, scale in SCALE.items():
        fields = {
            FG_DOR: (lambda s: lambda d: s * FIELDS[FG_DOR](d))(scale),
            "int_z_CDR_DOR_DIC1": FIELDS["int_z_CDR_DOR_DIC1"],
        }
        run = Curves(
            tmp_path / name,
            rates=((name, DOR, (0, 0, -500, -500, 0, 0)),),
            fields=fields,
            leaves={DOR: LEAVES[DOR]},
        )
        run.monthly()
        tables.append(run.table.with_name("monthly.nc"))
    table = _width(tables, from_month=0)[1]
    base = np.array(HAND["removal"]["co2_uptake"][1:]) / (15 * 43200)
    assert list(table["month"]) == ["2012-02", "2012-03"]
    np.testing.assert_allclose(table["sensitivity"], 0.3 * base, rtol=1e-5)
    np.testing.assert_allclose(table["shape"], 0.1 / 4.5 * base * 1, rtol=1e-4)


def _unjudged(found, cause=FAULT):
    for name in (SHAPE, SENSITIVITY):
        record = found[name]
        assert (record.level, record.cause, record.value) == (UNEVALUATED, cause, None)
    return found[SHAPE].message


@pytest.mark.parametrize(
    "change, said",
    [
        ({"wide": {"rate": 2000}}, "amounts added"),
        ({"wide": {"times": (0, 11.5, 35, 40, 50, 400)}}, "release_start"),
        ({"wide": {"times": (0, 10.5, 35, 41, 50, 400)}}, "release_end"),
    ],
    ids=["amount", "start", "end"],
)
def test_releases_that_differ_in_more_than_width(tmp_path, change, said):
    assert said in _unjudged(_width(_tables(tmp_path, **change))[0])


def test_releases_at_different_places(tmp_path):
    tables = _tables(tmp_path)
    with xr.open_dataset(tables[2], decode_times=False) as ds:
        ds = ds.load()
    ds["lon"] = ds["lon"] + 1
    ds.to_netcdf(tables[2])
    assert "lon" in _unjudged(_width(tables)[0])


def test_a_release_that_is_in_no_table_or_in_two(tmp_path):
    tables = _tables(tmp_path)
    assert "0 releases named 'wide'" in _unjudged(_width(tables[:2])[0])
    assert "2 releases named 'wide'" in _unjudged(_width([*tables, tables[2]])[0])


@pytest.mark.parametrize("day", [40, FEB_1 + 4, APR_1 - 4])
def test_a_month_one_release_lacks(tmp_path, day):
    """Also at the end: a curve that failed there must not shorten the comparison."""
    run = _release(tmp_path, "wide", 0.6)
    run.drop_day(day, "uscl")
    run.monthly()
    tables = [*_tables(tmp_path / "others")[:2], run.table.with_name("monthly.nc")]
    assert "no efficiency for 2012-0" in _unjudged(_width(tables)[0])


def test_the_comparison_ends_where_the_shortest_run_does(tmp_path):
    found, table = _width(_tables(tmp_path, wide={"days": 70}))
    assert list(table["month"]) == ["2012-02"] and found[SHAPE].value > 0
    _unjudged(_width(_tables(tmp_path / "short", wide={"days": 40}), from_month=2)[0],
              NOT_DUE)  # fmt: skip


@pytest.mark.parametrize("content", [None, b"not netCDF", "another"])
def test_a_table_that_cannot_be_used(tmp_path, content):
    tables = _tables(tmp_path)
    if content == "another":  # sound in every way but what it says it is
        with xr.open_dataset(tables[2], decode_times=False) as ds:
            ds.load().assign_attrs(title="another").to_netcdf(tmp_path / "x.nc")
        tables = tables[:2]
    elif content:
        (tmp_path / "x.nc").write_bytes(content)
    assert "cannot be used" in _unjudged(_width([*tables, tmp_path / "x.nc"])[0])


@pytest.mark.parametrize(
    "change",
    [
        {"releases": ["narrow", "wide"]},
        {"releases": ["narrow", "narrow", "wide"]},
        {"mean_square_radius": [2e8, 1e8, 0.5e8]},
        {"mean_square_radius": [0, 1e8, 2e8]},
        {"name": ""},
        {"extra": 1},
    ],
)
def test_a_wrong_group_raises(tmp_path, change):
    with pytest.raises(ValueError):
        width_test(tmp_path / "x.nc", [GROUP | change])


def test_a_wrong_from_month_or_no_groups_raises(tmp_path):
    with pytest.raises(ValueError, match="from_month"):
        width_test(tmp_path / "x.nc", [GROUP], from_month=-1)
    with pytest.raises(ValueError, match="groups"):
        width_test(tmp_path / "x.nc", [])
    with pytest.raises(ValueError, match="one name"):
        width_test(tmp_path / "x.nc", [GROUP, GROUP])


# -- in a suite ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "limit, verdict", [(1.0, "info"), (1e-6, "stop"), (None, UNEVALUATED)]
)
def test_both_in_a_suite(tmp_path, limit, verdict):
    """``None``: the files of one release are not there."""
    runs = [_release(tmp_path, name, s) for name, s in SCALE.items()]
    for run in runs:
        run.table.with_name("monthly.nc").unlink()
    entry = {"stop": {"below": 0, "above": limit or 1.0}, "basis": "a test"}
    ids = (
        "cdr.monthly.bound",
        "cdr.monthly.bound_lowest",
        "cdr.width.shape.site",
        "cdr.width.sensitivity.site",
    )
    checks = tmp_path / "limits.yaml"
    checks.write_text(yaml.safe_dump({"checks": {i: entry for i in ids}}))
    if limit is None:
        runs[2].run.forcing.unlink()
    pages = [
        {
            "title": f"Months {name}",
            "check": {
                "call": "ocean_metrics.cdr_lite_curves:monthly",
                "args": {
                    "files": [str(s) for s in run.segments],
                    "grid": str(run.run.grid),
                    "forcing": str(run.run.forcing),
                    "output": str(run.table),
                    "beta_ref": BETA,
                    "repeated_from": "2012-03-01",
                    "by_side": True,
                },
            },
        }
        for name, run in zip(SCALE, runs)
    ]
    pages.append(
        {
            "title": "Width",
            "check": {
                "call": "ocean_metrics.cdr_lite_curves:width_test",
                "args": {
                    "tables": [str(r.table.with_name("monthly.nc")) for r in runs],
                    "groups": [GROUP],
                    "from_month": 1,
                },
            },
        }
    )
    suite = {
        "name": "curves",
        "output_dir": str(tmp_path / "out"),
        "limits": str(checks),
        "cover": False,
        "pdf": False,
        "pages": pages,
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    run_suite(path)
    (written,) = (tmp_path / "out").rglob("checks.json")
    data = json.loads(written.read_text())
    assert data["verdict"] == verdict
    assert "exported_alk_east" in pd.read_csv(runs[0].table.with_name("monthly.csv"))
    width = [r["level"] for r in data["checks"] if r["id"].startswith("cdr.width.")]
    assert width == [{"info": "pass"}.get(verdict, verdict)] * 2


def test_from_month_0_does_not_ask_for_the_month_before_the_start(tmp_path):
    times = (0, 31, 35, 40, 50, 400)  # from 00:00 on 1 February
    leaves = {ALK: lambda d: _steps(d, (31, 16.0)), DIC: lambda d: _steps(d, (31, 4.0))}
    tables = []
    for name, scale in SCALE.items():
        fields = {
            k: (lambda f, s: lambda d: s * _steps(d, (31, f(d))))(
                f, scale if k == FG_OAE else 1
            )
            for k, f in FIELDS.items()
            if "OAE" in k
        }
        run = Curves(
            tmp_path / name,
            times=times,
            rates=((name, ALK, (0, 1000, 1000, 0, 0, 0)),),
            fields=fields,
            leaves=leaves,
            tracers=("temp", "salt", ALK, DIC),
        )
        run.monthly()
        tables.append(run.table.with_name("monthly.nc"))
    found, table = _width(tables, from_month=0)
    assert list(table["month"]) == ["2012-02", "2012-03"]
    assert found[SHAPE].value is not None


# -- beside a published source's curves ----------------------------------------------------

READ, TOP = "cdr.beside.read", "cdr.beside.efficiency"
JAN, FEB = "2013-01", "2013-02"

#: Made-up efficiencies at the four month ends from January 2013, ours and theirs.
OURS = {
    "a": [0.10, 0.20, 0.30, 0.40],
    "b": [0.20, 0.30, 0.50, 0.60],
    "c": [0.05, 0.10, 0.20, 0.30],
    "d": [0.30, 0.40, 0.45, 0.50],
}
THEIRS = {
    "a": [0.05, 0.10, 0.20, 0.30],
    "b": [0.40, 0.50, 0.60, 0.70],
    "c": [0.03, 0.05, 0.07, 0.09],
    "d": [0.20, 0.25, 0.35, 0.45],
}


def _made(path, releases, months=4, title="CDR-Lite monthly curves"):
    """Write a table of curves from January 2013 with made-up numbers.

    ``releases``: ``(name, {start, efficiency, bound, problem})`` pairs; the lists are
    by the table's months.
    """
    month = np.timedelta64(1, "M")
    axis = np.datetime64(JAN, "M") + np.arange(months) * month
    names = [n for n, _ in releases]
    ds = xr.Dataset(
        coords={
            "release": np.array(names, dtype=object),
            "time": (axis + month).astype("datetime64[ns]"),
            "month": ("time", np.array([str(m) for m in axis], dtype=object)),
        }
    )
    starts = [r.get("start", "2013-01-01") for _, r in releases]
    ds["release_start"] = ("release", np.array(starts, dtype="datetime64[ns]"))
    ends = [r.get("end", start) for (_, r), start in zip(releases, starts)]
    ds["release_end"] = ("release", np.array(ends, dtype="datetime64[ns]"))
    for name, first in (("lon", 10.0), ("lat", -20.0)):
        values = [r.get(name, first + j) for j, (_, r) in enumerate(releases)]
        ds[name] = ("release", np.array(values, dtype=float))
    for name in ("kind", "tracers", "depth"):
        ds[name] = ("release", np.zeros(len(names)))
    zero = np.zeros((len(names), months))
    for name in (*_csv_columns(False), "problem"):
        if name not in ds.variables:
            ds[name] = (("release", "time"), zero.copy())
    for name, default in (("efficiency", np.nan), ("bound", 0.0), ("problem", "")):
        values = [r.get(name, [default] * months)[:months] for _, r in releases]
        kind = object if name == "problem" else float
        ds[name] = (("release", "time"), np.array(values, dtype=kind))
    ds.attrs["title"] = title
    ds.to_netcdf(path)
    return path


def _ours(path, names="abcd", **changes):
    return _made(
        path, [(n, {"efficiency": OURS[n]} | changes.get(n, {})) for n in names]
    )


def _published(path, curves=THEIRS, second=None):
    """``curves``: values of the nearest area by release; ``second``: of another."""
    rows = [
        (release, area, flag, m, value)
        for area, flag, found in (("7", "yes", curves), ("8", "no", second or {}))
        for release, values in found.items()
        for m, value in enumerate(values, 1)
    ]
    columns = ["release", "area", "nearest", "months_since_start", "efficiency"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


def _beside(curves, published, at=(2,), range_from=0.1, apart=0.12, **kwargs):
    result = beside(
        curves, published, at=list(at), range_from=range_from, apart=apart, **kwargs
    )
    return {r.id: r for r in result.records}, result.table


def _ids(m=2, start=JAN):
    return f"cdr.beside.ratio.{m}.{start}", f"cdr.beside.apart.{m}.{start}"


RATIO, APART = _ids()


def _could_not(record, cause, *said):
    assert (record.level, record.cause, record.value) == (UNEVALUATED, cause, None)
    assert record.message.startswith("could not evaluate: ")
    for text in said:
        assert text in record.message
    return record.message


def test_beside_is_the_hand_calculation_from_two_tables(tmp_path):
    tables = [_ours(tmp_path / "1.nc", "ab"), _ours(tmp_path / "2.nc", "cd")]
    published = _published(tmp_path / "p.csv", second={"a": [0.9] * 4})
    found, table = _beside(tables, published)
    assert list(found) == [READ, TOP, RATIO, APART]
    assert all(r.level is None and r.cause is None for r in found.values())
    # ours / theirs at month 2: 2, 0.6, 2, 1.6, and the median of an even number
    ratio = found[RATIO]
    assert ratio.value == pytest.approx(1.8) and ratio.when == "2013-02"
    for said in (
        "from 0.6 (b) to 2 (",
        "medians 0.25 ours and 0.175 theirs",
        "ours higher at 3",
    ):
        assert said in ratio.message
    assert "left out" not in ratio.message
    # ours - theirs: 0.1, -0.2, 0.05, 0.15
    assert found[APART].value == 0.25
    assert "at 1 of 4" in found[APART].message
    assert "is 0.15 (d)" in found[APART].message
    top = found[TOP]
    assert (top.value, top.quantity, top.when) == (0.6, "b", "2013-04")
    assert top.where == {"lon": 11.0, "lat": -19.0}
    read = found[READ]
    assert read.value == 4
    assert "the latest month 2013-04, the most months since a start 4;" in read.message
    assert found[RATIO].quantity == JAN and found[APART].quantity == JAN
    assert "values at a month's end" in read.message
    assert "0 release(s) of the curves not in published" in read.message
    assert "lacking" not in read.message
    assert list(table.columns) == [
        "release",
        "lon",
        "lat",
        "release_start",
        "months_since_start",
        "month",
        "efficiency",
        "bound",
        "area",
        "nearest",
        "published",
    ]
    # two areas for release a
    assert len(table) == 20
    a = table[(table.release == "a") & (table.months_since_start == 3)]
    assert list(a.area) == ["7", "8"] and list(a.nearest) == ["yes", "no"]
    assert list(a.published) == [0.2, 0.9] and list(a.efficiency) == [0.3, 0.3]
    assert list(a.month) == ["2013-03"] * 2


def test_beside_leaves_ranges_out(tmp_path):
    # d's bound at month 2 is range_from itself; c's is under it; a's later one counts
    # for its month alone
    curves = _ours(
        tmp_path / "o.nc",
        c={"bound": [0, 0.0999, 0, 0]},
        d={"bound": [0, 0.1, 0, 0]},
        a={"bound": [0, 0, 0.5, 0]},
    )
    found, table = _beside(curves, _published(tmp_path / "p.csv"), apart=0.08)
    assert found[RATIO].value == pytest.approx(2.0)
    assert found[APART].value == pytest.approx(1 / 3)
    for record in (found[RATIO], found[APART]):
        assert record.message.endswith("left out as ranges: d")
    assert len(table) == 16  # a range is in the table


def test_beside_a_group_of_ranges_alone(tmp_path):
    curves = _ours(tmp_path / "o.nc", "ab", a={"bound": [0, 1, 0, 0]},
                   b={"bound": [0, 1, 0, 0]})  # fmt: skip
    theirs = {k: THEIRS[k] for k in "ab"}
    found, _ = _beside(curves, _published(tmp_path / "p.csv", theirs))
    for name in (RATIO, APART):
        _could_not(found[name], None, "every release of the group is a range", "a, b")


def test_beside_orders_the_records_and_counts_months_from_each_start(tmp_path):
    late = {"start": "2013-02-01", "efficiency": [np.nan, 0.2, 0.6, 0.7]}
    curves = _made(
        tmp_path / "o.nc", [("late", late), ("a", {"efficiency": OURS["a"]})]
    )
    published = _published(
        tmp_path / "p.csv", {"late": [0.1, 0.2, 0.3], "a": THEIRS["a"]}
    )
    found, table = _beside(curves, published, at=(3, 2))
    assert list(found) == [
        READ,
        TOP,
        *_ids(2, JAN),
        *_ids(2, FEB),
        *_ids(3, JAN),
        *_ids(3, FEB),
    ]
    # month 2 of the release that starts in February is March
    assert found[_ids(2, FEB)[0]].value == pytest.approx(3.0)
    assert found[_ids(2, FEB)[0]].when == "2013-03"
    assert list(table[table.release == "late"].month) == [
        "2013-02",
        "2013-03",
        "2013-04",
    ]
    assert "month(s)" not in found[READ].message


def test_beside_a_start_month_whose_curves_are_too_short(tmp_path):
    short = {"start": "2013-04-01", "efficiency": [np.nan, np.nan, np.nan, 0.2]}
    curves = _made(tmp_path / "o.nc", [("a", {"efficiency": OURS["a"]}), ("e", short)])
    published = _published(tmp_path / "p.csv", {"a": THEIRS["a"], "e": [0.1, 0.2, 0.3]})
    found, table = _beside(curves, published)
    for name in _ids(2, "2013-04"):
        _could_not(found[name], NOT_DUE, "e: not reached")
    assert found[RATIO].value == pytest.approx(2.0)
    assert "e: 2 month(s), the first month 2 (2013-05), not reached" in (
        found[READ].message
    )
    assert found[READ].level is None and list(table.release).count("e") == 1


@pytest.mark.parametrize(
    "b, cause, said",
    [
        (
            {"efficiency": [0.2, np.nan, np.nan, np.nan]},
            FAULT,
            "b: what was added adds up to 0",
        ),
        (
            {"efficiency": [0.2, np.nan, 0.5, 0.6], "problem": ["", "a gap", "", ""]},
            FAULT,
            "b: a gap",
        ),
        ({"bound": [0, np.nan, 0, 0]}, FAULT, "b: no bound beside an efficiency"),
    ],
    ids=["nothing added", "problem", "bound"],
)
def test_beside_a_number_that_a_group_lacks(tmp_path, b, cause, said):
    curves = _ours(tmp_path / "o.nc", b=b)
    found, table = _beside(curves, _published(tmp_path / "p.csv"))
    for name in (RATIO, APART):
        _could_not(found[name], cause, said)
    assert "b: " in found[READ].message and found[READ].level is None
    month = table[(table.release == "b") & (table.months_since_start == 2)]
    assert month.empty
    assert not table[["efficiency", "bound", "published"]].isna().any().any()


def test_beside_one_fault_beats_not_due(tmp_path):
    published = _published(tmp_path / "p.csv", {k: [0.1] * 5 for k in "abcd"})
    # a problem in an earlier month alone: month 5 is simply not reached
    curves = _ours(tmp_path / "o.nc", b={"problem": ["", "a gap", "", ""]})
    found, _ = _beside(curves, published, at=(5,))
    for name in _ids(5):
        _could_not(found[name], NOT_DUE, "a, b, c, d: not reached")
    # monthly blanks every month after a lost record: waiting does not help
    lost = {"efficiency": [0.2, 0.3, 0.5, np.nan], "problem": ["", "", "", "a gap"]}
    curves = _ours(tmp_path / "f.nc", b=lost)
    found, _ = _beside(curves, published, at=(5,))
    for name in _ids(5):
        _could_not(found[name], FAULT, "a, c, d: not reached", "b: a gap")


@pytest.mark.parametrize(
    "last, cause, said",
    [
        # monthly writes this beside a good efficiency, and later months do come
        (
            {"problem": ["", "", "", "uptake_repeated: no window ends"]},
            NOT_DUE,
            "a: not reached",
        ),
        (
            {"efficiency": [0.1, 0.2, 0.3, np.nan]},
            FAULT,
            "a: what was added adds up to 0",
        ),
    ],
    ids=["problem beside a number", "no number and no problem"],
)
def test_beside_a_month_after_the_last_row(tmp_path, last, cause, said):
    curves = _ours(tmp_path / "o.nc", "a", a=last)
    published = _published(tmp_path / "p.csv", {"a": [0.1] * 5})
    found, _ = _beside(curves, published, at=(5,))
    for name in _ids(5):
        _could_not(found[name], cause, said)


def test_beside_a_problem_before_the_start_says_nothing_about_later_months(tmp_path):
    release = {
        "start": "2013-05-01",
        "efficiency": [np.nan] * 4,
        "problem": ["", "", "", "a gap"],
    }
    curves = _made(tmp_path / "o.nc", [("a", release)])
    found, _ = _beside(curves, _published(tmp_path / "p.csv", {"a": THEIRS["a"]}))
    for name in _ids(2, "2013-05"):
        _could_not(found[name], NOT_DUE, "a: not reached")


def test_beside_a_month_before_the_tables_first_row_is_a_fault(tmp_path):
    early = {"start": "2012-12-01", "efficiency": OURS["a"]}
    curves = _made(tmp_path / "o.nc", [("a", early)])
    published = _published(tmp_path / "p.csv", {"a": THEIRS["a"]})
    found, _ = _beside(curves, published, at=(1,))
    for name in _ids(1, "2012-12"):
        _could_not(found[name], FAULT, "a: the table has no row for it")


def test_beside_a_published_curve_that_ends_early_is_a_fault(tmp_path):
    theirs = THEIRS | {"b": [0.4]}
    found, table = _beside(
        _ours(tmp_path / "o.nc"), _published(tmp_path / "p.csv", theirs)
    )
    for name in (RATIO, APART):
        _could_not(found[name], FAULT, "b: the published curve has no month 2")
    assert (
        "b: 3 month(s), the first month 2 (2013-02), no published value of area 7"
        in (found[READ].message)
    )
    assert list(table.release).count("b") == 1


def test_beside_nothing_to_compare(tmp_path):
    published = _published(tmp_path / "p.csv", {"a": THEIRS["a"]})
    nothing = {"efficiency": [np.nan] * 4}
    cases = [
        ({"start": "2013-05-01"}, NOT_DUE),  # not begun where the table ends
        ({"problem": ["lost"] * 4}, FAULT),
    ]
    for release, cause in cases:
        curves = _made(tmp_path / f"{cause}.nc", [("a", nothing | release)])
        found, table = _beside(curves, published)
        _could_not(found[TOP], cause, "no release has a month with a number")
        assert found[READ].value == 0 and table is None


def test_beside_a_table_without_rows(tmp_path):
    curves = _made(tmp_path / "o.nc", [("a", {})], months=0)
    published = _published(tmp_path / "p.csv", {"a": THEIRS["a"]})
    found, table = _beside(curves, published)
    for name in (RATIO, APART):
        _could_not(found[name], NOT_DUE, "a: not reached")
    assert table is None


def test_beside_the_largest_efficiency_is_of_every_month(tmp_path):
    # theirs ends at month 2, and month 3 of a has no bound: ours counts all the same
    high = {"efficiency": [0.1, 0.2, 0.9, 0.4], "bound": [0, 0, np.nan, 0]}
    curves = _ours(tmp_path / "o.nc", "ab", a=high)
    theirs = {"a": [0.05, 0.1], "b": [0.4, 0.5], "z": [0.1, 0.2]}
    found, table = _beside(curves, _published(tmp_path / "p.csv", theirs))
    top = found[TOP]
    assert (top.value, top.quantity, top.when) == (0.9, "a", "2013-03")
    assert top.where == {"lon": 10.0, "lat": -20.0}
    assert top.message.endswith("of 2 release(s); missing from every curves table: z")
    assert table.efficiency.max() < 0.9


def test_beside_months_past_the_published_curves_are_not_asked_of_ours(tmp_path):
    lost = {"efficiency": [0.1, 0.2, np.nan, np.nan], "problem": ["", "", "x", "x"]}
    curves = _made(tmp_path / "o.nc", [("a", lost)])
    published = _published(tmp_path / "p.csv", {"a": [0.05, 0.1]})
    found, _ = _beside(curves, published)
    assert "lacking" not in found[READ].message


def test_beside_takes_the_order_of_the_published_file(tmp_path):
    curves = _ours(tmp_path / "o.nc", "ba")
    theirs = {k: THEIRS[k] for k in "ab"}
    _, table = _beside(curves, _published(tmp_path / "p.csv", theirs))
    assert list(dict.fromkeys(table.release)) == ["a", "b"]


def test_beside_blanks_after_commas(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text(
        "release, area, nearest, months_since_start, efficiency\n"
        "a, 7, yes, 1, 0.05\n\na, 7, yes, 2, 0.1\n"
    )
    found, _ = _beside(_ours(tmp_path / "o.nc", "a"), path)
    assert found[RATIO].value == pytest.approx(2.0)


def test_beside_a_published_file_with_a_byte_order_mark(tmp_path):
    path = _published(tmp_path / "p.csv", {"a": THEIRS["a"]})
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    found, _ = _beside(_ours(tmp_path / "o.nc", "a"), path)
    assert found[RATIO].value == pytest.approx(2.0)


def test_beside_a_tie_and_a_difference_of_apart_itself(tmp_path):
    # numbers that are exact in binary: a's difference is apart itself, b's is 0
    curves = _ours(
        tmp_path / "o.nc",
        "ab",
        a={"efficiency": [0.5] * 4},
        b={"efficiency": [0.25] * 4},
    )
    theirs = {"a": [0.25] * 4, "b": [0.25] * 4}
    found, _ = _beside(curves, _published(tmp_path / "p.csv", theirs), apart=0.25)
    assert "ours higher at 1" in found[RATIO].message
    assert found[APART].value == 0.0


def test_beside_the_ratio_fault_names_the_ranges(tmp_path):
    curves = _ours(tmp_path / "o.nc", d={"bound": [0, 1, 0, 0]})
    theirs = THEIRS | {"c": [0.03, -0.1, 0.07, 0.09]}
    found, _ = _beside(curves, _published(tmp_path / "p.csv", theirs))
    message = _could_not(found[RATIO], FAULT, "c (-0.1)")
    assert message.endswith("left out as ranges: d")


def test_beside_a_short_published_curve_is_a_fault_also_before_ours_is_due(tmp_path):
    published = _published(tmp_path / "p.csv", {"a": [0.1] * 4})
    found, _ = _beside(_ours(tmp_path / "o.nc", "a"), published, at=(5,))
    for name in _ids(5):
        _could_not(
            found[name],
            FAULT,
            "a: not reached",
            "a: the published curve has no month 5",
        )


@pytest.mark.parametrize("start", ["2013-01-01T00:00:01", "2012-12-31T23:59:59"])
def test_beside_a_start_within_a_second_of_a_month(tmp_path, start):
    release = {"start": start, "efficiency": OURS["a"]}
    curves = _made(tmp_path / "o.nc", [("a", release)])
    found, _ = _beside(curves, _published(tmp_path / "p.csv", {"a": THEIRS["a"]}))
    assert found[RATIO].value == pytest.approx(2.0)


def test_beside_a_release_that_no_table_holds(tmp_path):
    curves = _ours(tmp_path / "o.nc", "abc")
    found, _ = _beside(curves, _published(tmp_path / "p.csv"))
    read = found[READ]
    assert (read.level, read.cause, read.value) == (UNEVALUATED, FAULT, 3)
    assert read.message.startswith("could not evaluate: ")
    assert "in published and in no curves table: d" in read.message
    assert found[RATIO].value == pytest.approx(2.0) and found[RATIO].level is None
    for name in (RATIO, APART):
        assert found[name].message.endswith("missing from every curves table: d")


def test_beside_no_published_release_in_any_table(tmp_path):
    curves = _ours(tmp_path / "o.nc", "ab")
    published = _published(tmp_path / "p.csv", {"z": THEIRS["a"]})
    found, table = _beside(curves, published)
    assert list(found) == [READ, TOP, *_ids(2, "(all)")]
    for name in _ids(2, "(all)"):
        _could_not(found[name], FAULT, "no published release", ": z")
    _could_not(found[TOP], FAULT)
    assert "2 release(s) of the curves not in published" in found[READ].message
    assert table is None


def test_beside_passes_over_what_published_does_not_name(tmp_path):
    # also a release that is there twice, or starts inside a month
    odd = {"start": "2013-01-02", "efficiency": OURS["a"]}
    tables = [
        _made(tmp_path / "1.nc", [("a", {"efficiency": OURS["a"]}), ("x", odd)]),
        _made(tmp_path / "2.nc", [("x", odd)]),
    ]
    found, _ = _beside(tables, _published(tmp_path / "p.csv", {"a": THEIRS["a"]}))
    assert "2 release(s) of the curves not in published" in found[READ].message
    assert found[RATIO].value == pytest.approx(2.0)


def test_beside_a_published_value_of_0_takes_the_ratio_alone(tmp_path):
    theirs = THEIRS | {"c": [0.03, 0.0, 0.07, 0.09]}
    found, _ = _beside(_ours(tmp_path / "o.nc"), _published(tmp_path / "p.csv", theirs))
    _could_not(found[RATIO], FAULT, "a published value above 0: c (0)")
    assert found[APART].value == 0.25 and found[APART].level is None


def test_beside_means_of_a_month(tmp_path):
    curves = _ours(tmp_path / "o.nc")
    published = _published(tmp_path / "p.csv")
    found, table = _beside(curves, published, at=(2, 4), published_are_means=True)
    a = table[table.release == "a"]
    assert list(a.months_since_start) == [1, 2, 3]  # their last month has no value
    np.testing.assert_allclose(a.published, [0.075, 0.15, 0.25])
    assert table.columns[-1] == "published_mean"
    assert list(a.published_mean) == THEIRS["a"][:3]
    # theirs at month 2: 0.15, 0.55, 0.06, 0.30
    assert found[RATIO].value == pytest.approx((0.2 / 0.15 + 0.4 / 0.3) / 2)
    assert "means of a month" in found[READ].message
    for name in _ids(4):
        _could_not(found[name], FAULT, "the published curve has no month 4")


HEADER = "release,area,nearest,months_since_start,efficiency\n"


@pytest.mark.parametrize(
    "text, said",
    [
        ("release,area,nearest,efficiency\na,7,yes,0.1\n", "no column months_since"),
        (HEADER + "a,7,yes,1.5,0.1\n", "row 1 (release 'a', area '7'): months_since"),
        (HEADER + "a,7,yes,0,0.1\n", "whole number of 1 or more"),
        (HEADER + "a,7,yes,one,0.1\n", "whole number of 1 or more"),
        (HEADER + "a,7,Y,1,0.1\n", "nearest is not yes or no"),
        (HEADER + "a,7,no,1,0.1\n", "'a' has 0 areas marked nearest"),
        (HEADER + "a,7,yes,1,0.1\na,8,yes,1,0.1\n", "'a' has 2 areas marked"),
        (HEADER + "a,7,yes,1,0.1\na,7,no,2,0.1\n", "nearest in some months only"),
        (HEADER + "a,7,yes,1,0.1\na,7,yes,1,0.2\n", "row 2 (release 'a', area '7'): m"),
        (HEADER + "a,7,yes,1,0.1\na,7,yes,3,0.2\n", "has a gap"),
        (HEADER + "a,7,yes,2,0.1\n", "has a gap"),
        (HEADER + "a,7,yes,1,inf\n", "the efficiency is not finite"),
        (HEADER + "a,7,yes,1,\n", "the efficiency is not finite"),
        (HEADER + ",7,yes,1,0.1\n", "without a name"),
        (HEADER, "has no rows"),
        (HEADER + "a,7,yes,1,0,05\n", "row 1: 6 field(s), and the header has 5"),
        (HEADER + "a,7,yes,1,0.1\na,7,yes,2\n", "row 2: 4 field(s)"),
        (
            HEADER.strip() + ",efficiency\na,7,yes,1,0.1,0.2\n",
            "names a column twice: 'efficiency'",
        ),
        ("", "has no rows"),
        (HEADER + "a" * 200_000 + ",7,yes,1,0.1\n", "cannot be read"),
        (None, "cannot be read"),
    ],
    # not the whole of a long field in the test's name
    ids=lambda value: "long" if value and len(value) > 500 else None,
)
def test_beside_a_published_file_that_is_refused(tmp_path, text, said):
    if text is not None:
        (tmp_path / "p.csv").write_text(text)
    found, table = _beside(_ours(tmp_path / "o.nc"), tmp_path / "p.csv", at=(3, 2))
    assert list(found) == [READ, TOP, *_ids(2, "(all)"), *_ids(3, "(all)")]
    assert table is None
    for record in found.values():
        _could_not(record, FAULT, said)


@pytest.mark.parametrize(
    "content, said",
    [
        ("absent", "cannot be used"),
        ("text", "cannot be used"),
        ("another", "not a table of monthly curves"),
        ("two tables", "'a' is in the curves tables twice"),
        ("one table", "'a' is in the curves tables twice"),
        ("mid-month", "'a' starts at 2013-01-02T00:00:00, not at the first instant"),
        ("no start", "'a' has no release_start"),
    ],
)
def test_beside_curves_that_cannot_be_used(tmp_path, content, said):
    path = tmp_path / "x.nc"
    release = ("a", {"efficiency": OURS["a"]})
    paths = [path]
    if content == "text":
        path.write_text("not netCDF")
    elif content == "another":
        _made(path, [release], title="another")
    elif content == "two tables":
        _made(path, [release])
        paths = [path, path]
    elif content == "one table":
        _made(path, [release, release])
    elif content == "mid-month":
        _made(path, [("a", release[1] | {"start": "2013-01-02"})])
    elif content == "no start":
        _made(path, [("a", release[1] | {"start": "NaT"})])
    found, table = _beside(paths, _published(tmp_path / "p.csv", {"a": THEIRS["a"]}))
    assert list(found) == [READ, TOP, *_ids(2, "(all)")] and table is None
    for record in found.values():
        _could_not(record, FAULT, said)


@pytest.mark.parametrize(
    "change",
    [
        {"at": []},
        {"at": 2},
        {"at": [0]},
        {"at": [1.5]},
        {"at": [True]},
        {"at": [2, 2]},
        {"range_from": 0},
        {"range_from": float("inf")},
        {"range_from": "0.1"},
        {"apart": -0.1},
        {"apart": float("nan")},
        {"apart": True},
        {"published_are_means": "no"},
        {"curves": []},
    ],
)
def test_beside_a_wrong_argument_raises(tmp_path, change):
    kwargs = {"curves": "o.nc", "at": [2], "range_from": 0.1, "apart": 0.1} | change
    with pytest.raises(ValueError, match=next(iter(change)).split("_")[0]):
        beside(published="p.csv", **kwargs)


def test_beside_takes_apart_0(tmp_path):
    found, _ = _beside(
        _ours(tmp_path / "o.nc"), _published(tmp_path / "p.csv"), apart=0
    )
    assert found[APART].value == 0.75


# -- how much of the difference a second release closes ------------------------------------

CLOSES = "cdr.beside.closes.2.x"

#: Lines that binary numbers meet exactly.
LINES = {"suffix": "-wide", "least_apart": 0.125, "least_difference": 0.0625}
FIRST, WIDE = [0.25] * 4, [0.375] * 4


def _two(path, first=None, second=None, names=("x", "x-wide")):
    """A release and its second one, at one place; ``None`` leaves one out."""
    given = (first or {}, {"efficiency": WIDE} | (second or {}))
    releases = [
        (name, {"efficiency": FIRST, "lon": 10.0, "lat": -20.0} | changes)
        for name, changes in zip(("x", "x-wide"), given)
        if name in names
    ]
    return _made(path, releases)


def _closing(tmp_path, first=None, second=None, theirs=0.5, at=(2,), **kwargs):
    curves = _two(tmp_path / "o.nc", first, second)
    published = _published(tmp_path / "p.csv", {"x": [theirs] * 4})
    kwargs = {"range_from": 0.25, "closes": LINES} | kwargs
    return _beside(curves, published, at=at, **kwargs)


def _no_g(record, *said):
    assert (record.level, record.cause, record.value) == ("info", None, None)
    assert record.message.startswith("no g at month 2: ")
    for text in said:
        assert text in record.message


@pytest.mark.parametrize(
    "wide, g",
    [(0.375, 0.5), (0.625, 1.5), (0.125, -0.5)],
    ids=["towards", "past", "away"],
)
def test_closes_is_the_hand_calculation(tmp_path, wide, g):
    found, table = _closing(tmp_path, second={"efficiency": [wide] * 4})
    record = found[CLOSES]
    assert list(found)[-1] == CLOSES
    assert (record.value, record.level, record.cause) == (g, None, None)
    assert (record.quantity, record.when) == ("x", "2013-02")
    assert record.where == {"lon": 10.0, "lat": -20.0}
    assert record.message == f"g {g:.3g} at month 2; against the published area 7"
    assert list(table.columns)[-1] == "g"
    assert list(table.g) == [g] * 4


@pytest.mark.parametrize(
    "theirs, g",
    [
        (0.375, 1.0),
        (0.390625, 0.125 / 0.140625),
        (0.359375, None),
        (0.125, -1.0),
        (0.140625, None),
        (0.25, None),
    ],
    ids=["at", "over", "under", "at, below", "under, below", "equal"],
)
def test_closes_needs_published_and_first_apart(tmp_path, theirs, g):
    found, table = _closing(tmp_path, theirs=theirs)
    if g is None:
        _no_g(found[CLOSES], "lie less than 0.125 apart")
        assert table.g.isna().all()
    else:
        assert found[CLOSES].value == g


@pytest.mark.parametrize(
    "wide, given",
    [
        ([0.3125, 0.25, 0.25, 0.25], True),  # at the line, in an earlier month
        ([0.25, 0.3125, 0.25, 0.25], True),
        ([0.1875, 0.25, 0.25, 0.25], True),  # below the first
        ([0.328125, 0.25, 0.25, 0.25], True),
        ([0.296875, 0.296875, 0.25, 0.25], False),
        ([0.25, 0.25, 0.5, 0.5], False),  # a later month does not count
    ],
)
def test_closes_needs_the_releases_to_differ(tmp_path, wide, given):
    found, _ = _closing(tmp_path, second={"efficiency": wide})
    if given:
        assert found[CLOSES].value == (wide[1] - 0.25) / 0.25
    else:
        _no_g(found[CLOSES], "x and x-wide differ by less than 0.0625", "up to month 2")


@pytest.mark.parametrize(
    "first, second, ranges",
    [
        (0.25, 0.0, "x"),
        (0.0, 0.25, "x-wide"),
        (0.5, 0.375, "x, x-wide"),
        (0.234375, 0.234375, None),
    ],
)
def test_closes_leaves_ranges_out(tmp_path, first, second, ranges):
    found, _ = _closing(
        tmp_path,
        first={"bound": [0, first, 0, 0]},
        second={"bound": [0, second, 0, 0]},
    )
    if ranges:
        _no_g(found[CLOSES], f"of 0.25 or more): {ranges}")
        assert found[CLOSES].message.count(ranges) == 1
    else:
        assert found[CLOSES].value == 0.5


def test_closes_names_every_reason(tmp_path):
    found, _ = _closing(
        tmp_path,
        second={"efficiency": FIRST, "bound": [0, 0.5, 0, 0]},
        theirs=0.25,
    )
    _no_g(found[CLOSES], "apart", "differ by less", "a range")


def test_closes_against_two_areas(tmp_path):
    curves = _two(tmp_path / "o.nc")
    published = _published(
        tmp_path / "p.csv", {"x": [0.5] * 4}, second={"x": [0.75] * 4}
    )
    found, table = _beside(curves, published, closes=LINES)
    assert found[CLOSES].value == 0.5
    assert found[CLOSES].message.endswith("published area 7; area 8: g 0.25")
    assert list(table[table.months_since_start == 2].g) == [0.5, 0.25]
    published = _published(tmp_path / "q.csv", {"x": [0.25] * 4}, second={"x": [0.5]})
    found, _ = _beside(curves, published, closes=LINES)
    assert found[CLOSES].value is None and found[CLOSES].level == "info"
    assert found[CLOSES].message.endswith(
        "area 8: could not evaluate, published: the curve has no month 2"
    )
    published = _published(tmp_path / "r.csv", {"x": [0.5] * 4}, second={"x": [0.5]})
    found, _ = _beside(curves, published, closes=LINES)
    assert found[CLOSES].value == 0.5 and found[CLOSES].level is None
    assert "area 8: could not evaluate" in found[CLOSES].message


@pytest.mark.parametrize(
    "first, second, cause, said",
    [
        ({}, {"lon": 10.5}, FAULT, "not of one time and place: lon"),
        ({}, {"end": "2013-03-01"}, FAULT, "release_end"),
        ({}, {"efficiency": [0.3, np.nan, 0.3, 0.3]}, FAULT, "x-wide: what was"),
        ({}, {"bound": [0, np.nan, 0, 0]}, FAULT, "x-wide: no bound"),
        ({"efficiency": [0.2, np.nan, 0.2, 0.2]}, {}, FAULT, "x: what was"),
        ({}, {"efficiency": [np.nan, 0.25, 0.3, 0.3]}, FAULT, "month 1: what was"),
    ],
    ids=["place", "end", "second lacks", "no bound", "first lacks", "earlier month"],
)
def test_closes_could_not_evaluate(tmp_path, first, second, cause, said):
    found, table = _closing(tmp_path, first, second)
    _could_not(found[CLOSES], cause, said)
    assert table[table.months_since_start == 2].g.isna().all()


def test_closes_an_earlier_month_lacking_beside_one_that_differs(tmp_path):
    found, _ = _closing(tmp_path, second={"efficiency": [np.nan, 0.375, 0.3, 0.3]})
    # month 2 differs by the line or more, so month 1 does not matter
    assert found[CLOSES].value == 0.5


@pytest.mark.parametrize(
    "bound, theirs, said",
    [(0.5, 0.5, "a range"), (0.0, 0.25, "lie less than")],
    ids=["range", "close"],
)
def test_closes_another_reason_settles_it_beside_an_earlier_month_lacking(
    tmp_path, bound, theirs, said
):
    second = {"efficiency": [np.nan, 0.25, 0.25, 0.25], "bound": [0, bound, 0, 0]}
    found, _ = _closing(tmp_path, second=second, theirs=theirs)
    _no_g(found[CLOSES], said)
    assert "differ by less" not in found[CLOSES].message


def test_closes_takes_the_published_means(tmp_path):
    curves = _two(tmp_path / "o.nc")
    # means at months 1, 2, 3: 0.375, 0.5, 0.75; the file's own at month 2 is 0.375
    published = _published(tmp_path / "p.csv", {"x": [0.375, 0.375, 0.625, 0.875]})
    found, table = _beside(curves, published, published_are_means=True, closes=LINES)
    assert found[CLOSES].value == 0.5
    assert list(table.g) == [1.0, 0.5, 0.25]


@pytest.mark.parametrize(
    "first, second, said",
    [
        (
            [np.nan, 0.25, 0.25, 0.25],
            [np.nan, 0.25, 0.25, 0.25],
            "x month 1: first gap; x-wide month 1: second gap",
        ),
        (FIRST, [np.nan, 0.25, 0.25, 0.25], "x-wide month 1: second gap"),
    ],
    ids=["both", "second"],
)
def test_closes_says_which_release_lacks_an_earlier_month(
    tmp_path, first, second, said
):
    found, _ = _closing(
        tmp_path,
        first={"efficiency": first, "problem": ["first gap", "", "", ""]},
        second={"efficiency": second, "problem": ["second gap", "", "", ""]},
    )
    assert _could_not(found[CLOSES], FAULT).endswith(f"against area 7: {said}")


def test_closes_a_month_not_reached_and_a_curve_that_ends(tmp_path):
    curves = _two(tmp_path / "o.nc")
    published = _published(tmp_path / "p.csv", {"x": [0.5] * 5})
    found, _ = _beside(curves, published, at=(5,), closes=LINES)
    _could_not(found["cdr.beside.closes.5.x"], NOT_DUE, "x, x-wide: not reached")
    published = _published(tmp_path / "q.csv", {"x": [0.5]})
    found, _ = _beside(curves, published, closes=LINES)
    _could_not(found[CLOSES], FAULT, "the curve has no month 2")


@pytest.mark.parametrize("names, lacks", [(("x",), "x-wide"), (("x-wide",), "x")])
def test_closes_a_release_in_no_table(tmp_path, names, lacks):
    curves = _two(tmp_path / "o.nc", names=names)
    published = _published(tmp_path / "p.csv", {"x": [0.5] * 4})
    found, _ = _beside(curves, published, closes=LINES)
    _could_not(found[CLOSES], FAULT, f"in no curves table: {lacks}")


def test_closes_changes_nothing_else(tmp_path):
    curves = _two(tmp_path / "o.nc")
    published = _published(tmp_path / "p.csv", {"x": [0.5] * 4})
    off, plain = _beside(curves, published, at=(3, 2), published_are_means=True)
    on, table = _beside(
        curves, published, at=(3, 2), published_are_means=True, closes=LINES
    )
    added = ["cdr.beside.closes.2.x", CLOSES.replace(".2.", ".3.")]
    assert list(on) == [*off, *added]
    assert [on[k] for k in off] == list(off.values())
    assert list(table.columns) == [*plain.columns, "g"]
    pd.testing.assert_frame_equal(table.drop(columns="g"), plain)


def test_closes_a_second_release_twice_spoils_its_records_alone(tmp_path):
    curves = [
        _two(tmp_path / "1.nc"),
        _two(tmp_path / "2.nc", names=("x-wide",)),
    ]
    published = _published(tmp_path / "p.csv", {"x": [0.5] * 4})
    off, _ = _beside(curves, published)
    on, table = _beside(curves, published, closes=LINES)
    assert [on[k] for k in off] == list(off.values())
    _could_not(on[CLOSES], FAULT, "'x-wide' is in the curves tables twice")
    assert "g" in table and table.g.isna().all()


def test_closes_when_a_file_cannot_be_used(tmp_path):
    curves = _two(tmp_path / "o.nc")
    found, _ = _beside(curves, tmp_path / "none.csv", closes=LINES)
    assert list(found)[-1] == "cdr.beside.closes.2.(all)"
    _could_not(found["cdr.beside.closes.2.(all)"], FAULT, "cannot be read")


@pytest.mark.parametrize(
    "closes",
    [
        "-wide",
        {"suffix": "-wide", "least_apart": 0.1},
        LINES | {"more": 1},
        LINES | {"suffix": ""},
        LINES | {"least_apart": 0},
        LINES | {"least_apart": np.nan},
        LINES | {"least_difference": -0.1},
        LINES | {"least_difference": True},
    ],
)
def test_closes_a_wrong_argument_raises(tmp_path, closes):
    with pytest.raises(ValueError, match="closes"):
        _closing(tmp_path, closes=closes)


def test_closes_takes_least_difference_0(tmp_path):
    found, _ = _closing(
        tmp_path, second={"efficiency": FIRST}, closes=LINES | {"least_difference": 0}
    )
    assert found[CLOSES].value == 0.0


def test_closes_in_a_suite_with_a_limits_file(tmp_path):
    curves = _two(tmp_path / "o.nc")
    published = _published(tmp_path / "p.csv", {"x": [0.5, 0.5, 0.3, 0.5]})
    checks = tmp_path / "limits.yaml"
    entry = {"report": {"above": 0.25}, "basis": "a test"}
    checks.write_text(yaml.safe_dump({"checks": {"cdr.beside.closes.*": entry}}))
    args = {
        "curves": str(curves),
        "published": str(published),
        "at": [2, 3],
        "range_from": 0.25,
        "apart": 0.1,
        "closes": LINES,
    }
    call = "ocean_metrics.cdr_lite_curves:beside"
    suite = {
        "name": "closes",
        "output_dir": str(tmp_path / "out"),
        "limits": str(checks),
        "cover": False,
        "pdf": False,
        "pages": [{"title": "Closes", "check": {"call": call, "args": args}}],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    run_suite(path)
    (written,) = (tmp_path / "out").rglob("checks.json")
    records = {r["id"]: r for r in json.loads(written.read_text())["checks"]}
    given, none = (records[f"cdr.beside.closes.{m}.x"] for m in (2, 3))
    assert (given["value"], given["level"]) == (0.5, "report")
    assert (none["value"], none["level"], none["cause"]) == (None, "info", None)
    (csv,) = (tmp_path / "out").rglob("metrics/*.csv")
    assert list(pd.read_csv(csv).g.notna()) == [True, True, False, True]


def test_the_sample_limits_of_beside_load(tmp_path):
    guide = Path(__file__).parent.parent / "docs" / "guide" / "cdr-lite.md"
    section = guide.read_text().split("## Beside a published source's curves")[1]
    block = section.split("```yaml\nchecks:")[1].split("```")[0]
    path = tmp_path / "limits.yaml"
    path.write_text("checks:" + block)
    loaded = limits.load(path)
    for name in (READ, TOP, RATIO, APART, CLOSES):
        assert loaded.check_for(name) is not None


def test_beside_in_a_suite(tmp_path):
    """Tables that ``monthly`` wrote, one release each, from 1 February 2012."""
    times = (0, 31, 35, 40, 50, 400)
    tables = []
    for name in ("north", "south"):
        fields = {
            k: (lambda f: lambda d: _steps(d, (31, f(d))))(f)
            for k, f in FIELDS.items()
            if "OAE" in k
        }
        run = Curves(
            tmp_path / name,
            times=times,
            rates=((name, ALK, (0, 1000, 1000, 0, 0, 0)),),
            fields=fields,
            leaves={ALK: lambda d: 0.0, DIC: lambda d: 0.0},
            tracers=("temp", "salt", ALK, DIC),
        )
        run.monthly()
        tables.append(str(run.table.with_name("monthly.nc")))
    published = _published(
        tmp_path / "p.csv", {"north": [0.001, 0.001], "south": [0.001, 0.001]}
    )
    checks = tmp_path / "limits.yaml"
    entry = {"report": {"above": 0.5}, "basis": "a test"}
    checks.write_text(yaml.safe_dump({"checks": {"cdr.beside.apart.2.*": entry}}))
    args = {
        "curves": tables,
        "published": str(published),
        "at": [2],
        "range_from": 0.5,
        "apart": 0.01,
    }
    call = "ocean_metrics.cdr_lite_curves:beside"
    suite = {
        "name": "beside",
        "output_dir": str(tmp_path / "out"),
        "limits": str(checks),
        "cover": False,
        "pdf": False,
        "pages": [{"title": "Beside", "check": {"call": call, "args": args}}],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    run_suite(path)
    (written,) = (tmp_path / "out").rglob("checks.json")
    records = {r["id"]: r for r in json.loads(written.read_text())["checks"]}
    apart = records["cdr.beside.apart.2.2012-02"]
    assert (apart["value"], apart["level"]) == (1.0, "report")
    (csv,) = (tmp_path / "out").rglob("metrics/*.csv")
    table = pd.read_csv(csv)
    assert list(table["month"]) == ["2012-02", "2012-03"] * 2
    # month 1 is February: 29 days of a flux of 2e-6 over 9 km2, 1555.2 mol a day, for
    # 9 days of 1000 mmol/s added
    assert table["efficiency"][0] == pytest.approx(29 * 1555.2 / (9 * 86400), rel=1e-5)


# -- one release over another --------------------------------------------------------------

#: Made-up efficiencies at the four month ends from January 2013: release, other.
PAIRS = {
    "a": ([0.10, 0.20, 0.30, 0.40], [0.20, 0.25, 0.50, 0.80]),
    "b": ([0.30, 0.30, 0.30, 0.30], [0.30, 0.40, 0.60, 0.50]),
    "c": ([0.20, 0.45, 0.50, 0.60], [0.40, 0.50, 0.40, 0.30]),
}
THREE = [["a", "A"], ["b", "B"], ["c", "C"]]
PREAD = "cdr.pairs.read"


def _lowest(m=2, start=JAN):
    return f"cdr.pairs.lowest.{m}.{start}", f"cdr.pairs.highest.{m}.{start}"


LOW, HIGH = _lowest()


def _paired(path, names="abc", months=4, **changes):
    """Write the releases ``x`` and ``X`` of each of ``names``, at one place."""
    releases = []
    for j, name in enumerate(names):
        for release, values in zip((name, name.upper()), PAIRS[name]):
            made = {"efficiency": values, "lon": 10.0 + j, "lat": -20.0 - j}
            releases.append((release, made | changes.get(release, {})))
    return _made(path, releases, months=months)


def _ratios(curves, pairs=THREE, at=(2,)):
    result = pair_ratios(curves, pairs, at=list(at))
    return {r.id: r for r in result.records}, result.table


def test_pair_ratios_are_the_hand_calculation(tmp_path):
    curves = _paired(tmp_path / "o.nc")
    found, table = _ratios(curves)
    assert list(found) == [PREAD, LOW, HIGH]
    assert all(r.level is None and r.cause is None for r in found.values())
    # at month 2: 0.8, 0.75 and 0.9
    low, high = found[LOW], found[HIGH]
    assert low.value == pytest.approx(0.75) and high.value == pytest.approx(0.9)
    assert low.message == (
        "lowest ratio 0.75 at month 2, b over B; 3 pair(s), median 0.8"
    )
    assert high.message.startswith("highest ratio 0.9 at month 2, c over C;")
    assert (low.quantity, low.when) == (JAN, "2013-02")
    assert low.where == {"lon": 11.0, "lat": -21.0}
    assert high.where == {"lon": 12.0, "lat": -22.0}
    read = found[PREAD]
    assert read.value == 3
    assert read.message == (
        "3 pair(s) compared, the latest month 2013-04, the most months since a start 4"
    )
    assert list(table.columns) == [
        "release",
        "other",
        "lon",
        "lat",
        "release_start",
        "months_since_start",
        "month",
        "efficiency",
        "other_efficiency",
        "bound",
        "other_bound",
        "ratio",
    ]
    assert len(table) == 12
    b = table[table.release == "b"]
    assert list(b.months_since_start) == [1, 2, 3, 4]
    assert list(b.month) == ["2013-01", "2013-02", "2013-03", "2013-04"]
    np.testing.assert_allclose(b.ratio, [1.0, 0.75, 0.5, 0.6])
    assert list(b.efficiency) == PAIRS["b"][0]
    assert list(b.other_efficiency) == PAIRS["b"][1]


def test_pair_ratios_bounds_are_each_releases_own(tmp_path):
    curves = _paired(
        tmp_path / "o.nc", "a", a={"bound": [0.1] * 4}, A={"bound": [0.2] * 4}
    )
    table = _ratios(curves, [["a", "A"]])[1]
    assert list(table.bound) == [0.1] * 4 and list(table.other_bound) == [0.2] * 4


def test_pair_ratios_of_two_tables_and_a_release_in_two_pairs(tmp_path):
    b = {"efficiency": PAIRS["b"][0], "lon": 10.0, "lat": -20.0}
    tables = [_paired(tmp_path / "1.nc", "a"), _made(tmp_path / "2.nc", [("b", b)])]
    found, table = _ratios(tables, [["a", "A"], ["b", "A"]])
    # b over A at month 2 is 1.2
    assert found[HIGH].value == pytest.approx(1.2)
    assert found[LOW].value == pytest.approx(0.8) and found[PREAD].value == 2
    assert len(table) == 8


def test_pair_ratios_of_a_single_path(tmp_path):
    found, _ = _ratios(str(_paired(tmp_path / "o.nc", "a")), [["a", "A"]])
    assert found[LOW].value == pytest.approx(0.8)


def test_pair_ratios_take_the_place_from_the_release(tmp_path):
    curves = _paired(tmp_path / "o.nc", "a", A={"lon": 10.005, "lat": -20.005})
    found, table = _ratios(curves, [["a", "A"]])
    assert found[LOW].where == {"lon": 10.0, "lat": -20.0}
    assert set(table.lon) == {10.0} and set(table.lat) == {-20.0}


def test_pair_ratios_order_by_month_since_start_and_start_month(tmp_path):
    feb = {"start": "2013-02-01", "efficiency": [np.nan, 0.2, 0.3, 0.4]}
    other = feb | {"efficiency": [np.nan, 0.4, 0.4, 0.4]}
    place = {"lon": 1.0, "lat": 2.0}
    curves = _made(
        tmp_path / "o.nc",
        [("late", feb | place), ("LATE", other | place)]
        + [(n, {"efficiency": v} | place) for n, v in zip("aA", PAIRS["a"])],
    )
    found, _ = _ratios(curves, [["late", "LATE"], ["a", "A"]], at=(3, 2))
    assert list(found) == [
        PREAD,
        *_lowest(2, JAN),
        *_lowest(2, FEB),
        *_lowest(3, JAN),
        *_lowest(3, FEB),
    ]
    # month 2 of the pair that starts in February is March
    late = found[_lowest(2, FEB)[0]]
    assert late.value == pytest.approx(0.75) and late.when == "2013-03"


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"A": {"end": "2013-01-01T00:00:02"}}, "release_end (2013-01-01T00:00:00, "),
        ({"A": {"end": "NaT"}}, "release_end"),
        ({"a": {"end": "NaT"}}, "release_end (NaT, "),
        ({"A": {"lon": 10.02}}, "lon (10, 10.02)"),
        ({"A": {"lat": -20.02}}, "lat (-20, -20.02)"),
        ({"A": {"lon": np.nan}}, "lon (10, nan)"),
    ],
    ids=["end", "one end", "other end", "lon", "lat", "no place"],
)
def test_pair_ratios_of_two_times_or_places(tmp_path, changes, said):
    curves = _paired(tmp_path / "o.nc", "ab", **changes)
    found, table = _ratios(curves, THREE[:2])
    for name in (LOW, HIGH):
        _could_not(found[name], FAULT, "a over A: not of one time and place: ", said)
    assert found[PREAD].value == 1 and found[PREAD].level is None
    assert "lacking: a over A: not of one time and place" in found[PREAD].message
    assert set(table.release) == {"b"}


@pytest.mark.parametrize(
    "changes",
    [
        {"A": {"end": "2013-01-01T00:00:01"}},
        {"a": {"end": "NaT"}, "A": {"end": "NaT"}},
        {"A": {"lon": 10.005, "lat": -20.005}},
        {"a": {"lon": 179.999}, "A": {"lon": -179.999}},
        {"A": {"lon": 370.0}},
    ],
    ids=["a second", "no ends", "near", "date line", "turned"],
)
def test_pair_ratios_of_one_time_and_place(tmp_path, changes):
    curves = _paired(tmp_path / "o.nc", "a", **changes)
    found, _ = _ratios(curves, [["a", "A"]])
    assert found[LOW].value == pytest.approx(0.8) and found[LOW].level is None


def test_pair_ratios_of_two_start_months_are_a_fault_in_both(tmp_path):
    feb = {"start": "2013-02-01", "efficiency": [np.nan, 0.2, 0.3, 0.4]}
    curves = _paired(tmp_path / "o.nc", "a", A=feb)
    found, _ = _ratios(curves, [["a", "A"]])
    assert list(found) == [PREAD, *_lowest(2, JAN), *_lowest(2, FEB)]
    for name in (*_lowest(2, JAN), *_lowest(2, FEB)):
        _could_not(found[name], FAULT, "release_start (2013-01-01T00:00:00, ")


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"B": {"efficiency": [0.3, np.nan, 0.6, 0.5]}}, "B: what was added"),
        (
            {
                "b": {
                    "problem": ["", "a gap", "", ""],
                    "efficiency": [0.3] + [np.nan] * 3,
                }
            },
            "b: a gap",
        ),
        ({"b": {"bound": [0, np.nan, 0, 0]}}, "b: no bound"),
        ({"B": {"efficiency": [0.3, 0.0, 0.6, 0.5]}}, "B: the efficiency is "),
        ({"B": {"efficiency": [0.3, -0.1, 0.6, 0.5]}}, "not above 0 at month 2"),
    ],
    ids=["no number", "problem", "bound", "zero", "negative"],
)
def test_pair_ratios_a_group_with_a_pair_that_lacks(tmp_path, changes, said):
    found, _ = _ratios(_paired(tmp_path / "o.nc", **changes))
    for name in (LOW, HIGH):
        _could_not(found[name], FAULT, said)
    # of the two others at month 2: a over A is 0.8, c over C 0.9
    assert found[LOW].message.endswith(
        "; of the 2 pair(s) compared, the lowest is 0.8 (a over A)"
    )
    assert found[HIGH].message.endswith(
        "; of the 2 pair(s) compared, the highest is 0.9 (c over C)"
    )


@pytest.mark.parametrize("side", ["b", "B"])
def test_pair_ratios_a_month_without_a_number_is_no_row(tmp_path, side):
    values = [0.3, 0.4, np.nan, 0.5]
    curves = _paired(tmp_path / "o.nc", "b", **{side: {"efficiency": values}})
    _, table = _ratios(curves, [["b", "B"]])
    assert list(table.months_since_start) == [1, 2, 4]


def test_pair_ratios_not_above_0_is_said_also_when_the_release_lacks(tmp_path):
    # the release's table ends a month before the other's zero
    short = {"efficiency": [0.1, 0.2], "lon": 10.0, "lat": -20.0}
    other = short | {"efficiency": [0.2, 0.4, 0.0, 0.8]}
    tables = [
        _made(tmp_path / "1.nc", [("a", short)], months=2),
        _made(tmp_path / "2.nc", [("A", other)]),
    ]
    found, _ = _ratios(tables, [["a", "A"]], at=(3,))
    for name in _lowest(3):
        message = _could_not(
            found[name],
            FAULT,
            "a: not reached",
            "A: the efficiency is not above 0 at month 3",
        )
        assert "compared" not in message
    assert "1 month(s), the first month 3 (2013-03), with an efficiency of A" in (
        found[PREAD].message
    )


def test_pair_ratios_name_a_pair_with_no_month_to_compare(tmp_path):
    curves = _paired(tmp_path / "o.nc", "ab", B={"efficiency": [np.nan] * 4})
    found, _ = _ratios(curves, THREE[:2])
    assert found[PREAD].message.endswith("; lacking: b over B: no month to compare")
    assert found[PREAD].value == 1


def test_pair_ratios_months_not_reached_and_every_reason(tmp_path):
    curves = _paired(tmp_path / "o.nc", "ab")
    found, _ = _ratios(curves, [["a", "A"], ["A", "a"], ["b", "B"]], at=(5,))
    for name in _lowest(5):
        message = _could_not(found[name], NOT_DUE, "a, A, b, B: not reached")
        assert message.count("not reached") == 1
    # one fault beats not due
    curves = _paired(tmp_path / "f.nc", "ab", B={"efficiency": [0.3, 0.4, 0.6, np.nan]})
    found, _ = _ratios(curves, THREE[:2], at=(5,))
    for name in _lowest(5):
        _could_not(found[name], FAULT, "a, A, b: not reached", "B: what was added")


def test_pair_ratios_leave_months_not_above_0_out_of_the_table(tmp_path):
    curves = _paired(
        tmp_path / "o.nc",
        "a",
        a={"efficiency": [0.1, 0.0, 0.3, 0.4]},
        A={"efficiency": [0.0, 0.25, -0.5, 0.8]},
    )
    found, table = _ratios(curves, [["a", "A"]])
    assert list(table.months_since_start) == [2, 4]
    assert found[LOW].value == 0.0 and found[LOW].level is None
    assert found[PREAD].message.endswith(
        "lacking: a over A: 2 month(s), the first month 1 (2013-01), with an "
        "efficiency of A not above 0"
    )


@pytest.mark.parametrize("gone", ["b", "B"])
def test_pair_ratios_of_a_release_that_no_table_holds(tmp_path, gone):
    releases = [
        (name, {"efficiency": values, "lon": 1.0, "lat": 2.0})
        for x in "ab"
        for name, values in zip((x, x.upper()), PAIRS[x])
        if name != gone
    ]
    found, table = _ratios(_made(tmp_path / "o.nc", releases), THREE[:2])
    said = f"; no curves table holds {gone}: left out, b over B"
    read = found[PREAD]
    assert (read.level, read.cause, read.value) == (UNEVALUATED, FAULT, 1)
    assert read.message.startswith("could not evaluate: ") and said in read.message
    for name in (LOW, HIGH):
        assert found[name].value == pytest.approx(0.8)
        assert found[name].message.endswith(said) and found[name].level is None
    assert set(table.release) == {"a"}


def test_pair_ratios_a_group_that_lacks_also_names_what_no_table_holds(tmp_path):
    curves = _paired(tmp_path / "o.nc", "a")
    found, _ = _ratios(curves, THREE[:2], at=(5,))
    for name in _lowest(5):
        _could_not(found[name], NOT_DUE, "no curves table holds b, B")


def test_pair_ratios_no_pair_in_any_table(tmp_path):
    found, table = _ratios(_paired(tmp_path / "o.nc", "a"), THREE[1:], at=(3, 2))
    ids = [*_lowest(2, "(all)"), *_lowest(3, "(all)")]
    assert list(found) == [PREAD, *ids] and table is None
    for name in ids:
        _could_not(found[name], FAULT, "no pair has both", "holds b, B, c, C")
    assert found[PREAD].value == 0 and found[PREAD].cause == FAULT


def test_pair_ratios_of_a_table_without_rows(tmp_path):
    curves = _paired(tmp_path / "o.nc", "a", months=0, a={}, A={})
    found, table = _ratios(curves, [["a", "A"]])
    for name in (LOW, HIGH):
        _could_not(found[name], NOT_DUE, "a, A: not reached")
    assert table is None


@pytest.mark.parametrize(
    "content, said",
    [("absent", "cannot be used"), ("twice", "'a' is in the curves tables twice")],
)
def test_pair_ratios_of_tables_that_cannot_be_used(tmp_path, content, said):
    path = tmp_path / "o.nc"
    if content == "twice":
        _paired(path, "a")
    found, table = _ratios([path, path], [["a", "A"]])
    assert list(found) == [PREAD, *_lowest(2, "(all)")] and table is None
    for record in found.values():
        _could_not(record, FAULT, said)


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        5,
        ["ab"],
        [["a"]],
        [["a", "b", "c"]],
        [["a", "a"]],
        [["a", ""]],
        [["a", 1]],
        [["a", "b"], ("a", "b")],
    ],
)
def test_pair_ratios_wrong_pairs_raise(tmp_path, pairs):
    with pytest.raises(ValueError, match="pairs: "):
        pair_ratios("o.nc", pairs, at=[1])


def test_pair_ratios_wrong_at_or_no_tables_raise():
    with pytest.raises(ValueError, match="at: "):
        pair_ratios("o.nc", [["a", "b"]], at=[0])
    with pytest.raises(ValueError, match="no curves tables"):
        pair_ratios([], [["a", "b"]], at=[1])


def test_the_sample_limits_of_pair_ratios_load(tmp_path):
    guide = Path(__file__).parent.parent / "docs" / "guide" / "cdr-lite.md"
    section = guide.read_text().split("## One release over another")[1]
    block = section.split("```yaml\nchecks:")[1].split("```")[0]
    path = tmp_path / "limits.yaml"
    path.write_text("checks:" + block)
    loaded = limits.load(path)
    for name in (PREAD, LOW, HIGH):
        assert loaded.check_for(name) is not None


def test_pair_ratios_in_a_suite(tmp_path):
    """Tables that ``monthly`` wrote: one release each, the second with half the uptake."""
    tables = []
    for name, scale in (("whole", 1.0), ("half", 0.5)):
        fields = {
            k: (lambda f, s: lambda d: s * _steps(d, (31, f(d))))(f, scale)
            for k, f in FIELDS.items()
            if "OAE" in k
        }
        run = Curves(
            tmp_path / name,
            times=(0, 31, 35, 40, 50, 400),
            rates=((name, ALK, (0, 1000, 1000, 0, 0, 0)),),
            fields=fields,
            leaves={ALK: lambda d: 0.0, DIC: lambda d: 0.0},
            tracers=("temp", "salt", ALK, DIC),
        )
        run.monthly()
        tables.append(str(run.table.with_name("monthly.nc")))
    checks = tmp_path / "limits.yaml"
    entry = {"report": {"above": 1.5}, "basis": "a test"}
    checks.write_text(yaml.safe_dump({"checks": {"cdr.pairs.highest.2.*": entry}}))
    args = {"curves": tables, "pairs": [["whole", "half"]], "at": [2]}
    call = "ocean_metrics.cdr_lite_curves:pair_ratios"
    suite = {
        "name": "pairs",
        "output_dir": str(tmp_path / "out"),
        "limits": str(checks),
        "cover": False,
        "pdf": False,
        "pages": [{"title": "Pairs", "check": {"call": call, "args": args}}],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    run_suite(path)
    (written,) = (tmp_path / "out").rglob("checks.json")
    records = {r["id"]: r for r in json.loads(written.read_text())["checks"]}
    high = records["cdr.pairs.highest.2.2012-02"]
    assert high["value"] == pytest.approx(2.0) and high["level"] == "report"
    (csv,) = (tmp_path / "out").rglob("metrics/*.csv")
    table = pd.read_csv(csv)
    assert list(table["month"]) == ["2012-02", "2012-03"]
    np.testing.assert_allclose(table["ratio"], 2.0)
