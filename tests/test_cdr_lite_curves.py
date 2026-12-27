"""The curves of a CDR-Lite run by calendar month, and the width test.

The files are those of ``tests/test_cdr_lite.py`` (its grid, forcing and ``_cdrtrc``
writers), with daily windows over three months of a leap year, and ``_uscl`` files with
the layout of roms-marbl-gpu's writer: fluxes positive out of the domain, in mmol/s.
"""

import itertools
import json
import os

import netCDF4  # noqa: F401  (imported before xarray opens a file)
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from ocean_metrics import limits
from ocean_metrics.cdr_lite_curves import monthly, width_test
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
