"""``region_checks.salt_restoring``: the fresh water the salinity restoring puts in.

The runs are the small synthetic ROMS files of ``test_region_checks`` (3 levels, a 3 x 4
grid with one land cell), and the targets forcing files with ``sss`` on ``sss_time``.
"""

from __future__ import annotations

import json

import netCDF4
import numpy as np
import pandas as pd
import pytest
import yaml

from ocean_metrics import build, region_checks, sources
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED
from ocean_metrics.region_checks import salt_restoring
from ocean_metrics.run_reading import Run
from ocean_metrics.suites.run import run_suite
from tests.test_region_checks import (
    ALL_WET,
    LAND,
    NS,
    NX,
    NY,
    by_id,
    write_mask,
    write_run,
)
from tests.test_region_checks import register as register  # a fixture

LON, LAT = np.meshgrid(200.0 + np.arange(NX), 10.0 + np.arange(NY))
WET = np.ones((NY, NX), bool)
WET[LAND] = False
# cells of unequal area: pm is 1/5000 everywhere
PN = 1 / (5000.0 * (1.0 + np.arange(NY * NX).reshape(NY, NX)))
AREA = 5000.0 / PN
BOTTOM = 10.0  # the salinity below the top layer, which the check must not read
SCALE = 365.25 / 100.0


def days_of(first, last):
    return [str(d.date()) for d in pd.date_range(first, last)]


JAN = days_of("2012-01-01", "2012-01-31")


def number(when):
    """Return the days from 2000-01-01 to ``when``."""
    return (pd.Timestamp(when) - pd.Timestamp("2000-01-01")) / pd.Timedelta(days=1)


def write_target(
    path,
    times,
    values,
    time_attrs=None,
    attrs=None,
    time_name="sss_time",
    coords=None,
):
    """Write ``sss`` at ``times``; ``values`` is one scalar or field for each time."""
    if time_attrs is None:
        time_attrs = {"units": "days", "long_name": "days since 2000-01-01 00:00:00"}
    with netCDF4.Dataset(path, "w") as nc:
        nc.setncatts(attrs or {})
        nc.createDimension("sss_time", len(times))
        shape = np.shape(values[0]) if np.ndim(values[0]) == 2 else (NY, NX)
        nc.createDimension("eta_rho", shape[0])
        nc.createDimension("xi_rho", shape[1])
        t = nc.createVariable(time_name, "f8", ("sss_time",))
        t.setncatts(time_attrs)
        t[:] = [number(x) for x in times]
        for name, value in (coords or {}).items():
            nc.createVariable(name, "f8", ("eta_rho", "xi_rho"))[:] = value
        var = nc.createVariable("sss", "f8", ("sss_time", "eta_rho", "xi_rho"))
        var[:] = np.stack([np.broadcast_to(v, shape) for v in values])
    return str(path)


def levels(top):
    """Return ``salt`` of a record from that of its top layer."""

    def salt(i):
        out = np.full((NS, NY, NX), BOTTOM)
        out[-1] = top(i) if callable(top) else top
        return out

    return salt


@pytest.fixture
def model(tmp_path, register):
    """Return ``make(days, top) -> source``; ``top`` is S or a function of the record."""
    count = iter(range(1000))

    def make(days, top=35.0, **kw):
        path = tmp_path / f"run{next(count)}.nc"
        return register(write_run(path, days, salt=levels(top), pn=PN, **kw))

    return make


@pytest.fixture
def target(tmp_path):
    """Return ``make(values=34.0, times=...) -> path``, covering 2012 by default."""
    count = iter(range(1000))

    def make(values=34.0, times=("2011-12-01", "2013-02-01"), **kw):
        if np.ndim(values) == 0:
            values = [values] * len(times)
        return write_target(tmp_path / f"sss{next(count)}.nc", times, values, **kw)

    return make


def mask(tmp_path, cells=ALL_WET):
    return write_mask(tmp_path / "region.nc", cells)


def check(tmp_path, source, target, rate=0.1, cells=ALL_WET):
    return by_id(salt_restoring(source, target, rate, mask(tmp_path, cells)))


def month_of(got, when):
    (one,) = [r for r in got["salt_restoring.month"] if r.when == when]
    return one


def by_hand(rate, s, star, cells=WET):
    """Return flux and size from S and S* of ``(days, NY, NX)``."""
    area = np.where(cells & WET, AREA, 0.0)
    area = area / area.sum()
    s = np.broadcast_to(s, np.broadcast_shapes(np.shape(s), np.shape(star)))
    difference = (s - star).mean(axis=0)
    salt = float((s.mean(axis=0) * area).sum())
    scale = rate / 100 * 365.25 / salt
    return (
        scale * float((difference * area).sum()),
        scale * float((np.abs(difference) * area).sum()),
    )


def size_of(record):
    return float(record.message.split("the flux averages ")[1].split()[0])


# -- the numbers --------------------------------------------------------------------------


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_flux_is_as_by_hand_with_a_target_linear_in_time(
    tmp_path, model, target, sign
):
    cell = np.arange(NY * NX).reshape(NY, NX) / 10.0
    s = np.stack([34.0 + sign * (1.0 + cell) + 0.05 * i for i in range(len(JAN))])
    # records well off the middle of the month, so the nearest one is not the line
    times = ("2011-12-20", "2012-02-25")
    ends = [33.0, 35.0]
    got = check(tmp_path, model(JAN, lambda i: s[i]), target(ends, times), rate=0.25)
    noon = [number(d) + 0.5 for d in JAN]
    star = np.interp(noon, [number(t) for t in times], ends)[:, None, None]
    flux, size = by_hand(0.25, s, star)
    record = month_of(got, "2012-01")
    assert record.value == pytest.approx(flux, rel=1e-10)
    assert size_of(record) == pytest.approx(size, rel=1e-3)
    assert np.sign(record.value) == sign
    assert ("adds fresh" if sign > 0 else "removes fresh") in record.message
    assert (record.level, record.quantity) == (None, "salt")
    assert "31 days" in record.message and "m/yr" in record.message
    salt = float((s.mean(axis=0) * AREA)[WET].sum() / AREA[WET].sum())
    assert f"{salt:.6g} in the model" in record.message


def test_the_rate_scales_the_flux(tmp_path, model, target):
    source, forcing = model(JAN), target(34.0)
    one = month_of(check(tmp_path, source, forcing, rate=1), "2012-01")
    assert one.value == pytest.approx(1 * SCALE * 1.0 / 35.0)
    two = month_of(check(tmp_path, source, forcing, rate=np.float64(3.5)), "2012-01")
    assert two.value == pytest.approx(3.5 * one.value)


def test_a_region_that_cancels_in_itself_has_a_size(tmp_path, model, target):
    cells = [(1, 0), (1, 1)]
    s = np.full((NY, NX), 34.0)
    s[1, 0] += 2.0 * AREA[1, 1] / AREA[1, 0]
    s[1, 1] -= 2.0
    got = check(tmp_path, model(JAN, s), target(34.0), cells=cells)
    record = month_of(got, "2012-01")
    assert record.value == pytest.approx(0.0, abs=1e-12)
    wet = np.zeros((NY, NX), bool)
    wet[1, :2] = True
    assert size_of(record) == pytest.approx(by_hand(0.1, s[None], 34.0, wet)[1], 1e-3)
    assert size_of(record) > 0.01


def test_the_size_is_of_each_cells_mean_over_the_days(tmp_path, model, target):
    # one cell, above its target one day and as far below it the next
    source = model(JAN, lambda i: 34.0 + (0.0 if i == 30 else (-1.0) ** i))
    record = month_of(check(tmp_path, source, target(34.0)), "2012-01")
    assert size_of(record) == pytest.approx(0.0, abs=1e-10)


def test_a_river_mouth_cell_does_not_run_away(tmp_path, model, target):
    s = np.full((NY, NX), 34.0)
    s[1, 0] = 1e-6
    record = month_of(check(tmp_path, model(JAN, s), target(30.0)), "2012-01")
    assert record.value == pytest.approx(by_hand(0.1, s[None], 30.0)[0])
    assert abs(record.value) < 1.0


def test_land_is_left_out(tmp_path, model, target):
    s, star = np.full((NY, NX), 35.0), np.full((NY, NX), 34.0)
    s[LAND], star[LAND] = np.nan, np.nan
    record = month_of(check(tmp_path, model(JAN, s), target([star, star])), "2012-01")
    assert record.value == pytest.approx(0.1 * SCALE / 35.0)


def test_each_day_and_target_record_is_read_once_and_no_other(
    tmp_path, model, target, monkeypatch
):
    days = days_of("2012-01-01", "2012-03-10")
    # the first and last records are of no use to January and February, and hold NaN
    times = ["2011-01-01", "2011-12-31", "2012-01-16", "2012-02-15", "2012-03-01"]
    times += ["2012-04-01"]
    values = [np.nan, 34.0, 34.0, 34.0, 34.0, np.nan]
    source, forcing = model(days), target(values, times)
    reads, records = [], []
    read, record = Run.read, region_checks._Target._record

    def counted(self, name, i, level=None):
        reads.append((name, i, level))
        return read(self, name, i, level=level)

    def asked(self, j):
        if j not in self._held:
            records.append(j)
        return record(self, j)

    monkeypatch.setattr(Run, "read", counted)
    monkeypatch.setattr(region_checks._Target, "_record", asked)
    got = check(tmp_path, source, forcing)
    assert [r.level for r in got["salt_restoring.month"]] == [None, None, UNEVALUATED]
    assert reads == [("salt", i, -1) for i in range(60)]
    assert records == [1, 2, 3, 4]


# -- the target's files -------------------------------------------------------------------


def test_a_target_in_two_files_is_one_series(tmp_path, model):
    # the line from 33 to 35 passes through the record the two files share
    one = write_target(
        tmp_path / "a_sss.nc", ["2011-12-22", "2012-01-11"], [33.0, 33.5]
    )
    two = write_target(
        tmp_path / "b_sss.nc", ["2012-01-11", "2012-03-01"], [33.5, 34.75]
    )
    other = tmp_path / "c_other.nc"
    with netCDF4.Dataset(other, "w") as nc:
        nc.createDimension("x", 1)
    source = model(JAN)
    noon = [number(d) + 0.5 for d in JAN]
    star = np.interp(noon, [number("2011-12-22"), number("2012-03-01")], [33.0, 34.75])
    flux, _ = by_hand(0.1, np.full((31, NY, NX), 35.0), star[:, None, None])
    for given in (str(tmp_path / "*_*.nc"), [two, one], [str(tmp_path / "*_sss.nc")]):
        record = month_of(check(tmp_path, source, given), "2012-01")
        assert record.value == pytest.approx(flux)


def test_two_files_with_one_time_and_different_values_raise(tmp_path, model, target):
    times = ("2011-12-01", "2012-01-11", "2013-02-01")
    one, two = target(34.0, times), target([34.0, 34.5, 34.0], times)
    with pytest.raises(ValueError, match="with different values"):
        check(tmp_path, model(JAN), [one, two])


def test_the_date_to_count_from_may_be_the_files(tmp_path, model, target):
    forcing = target(
        34.0,
        time_attrs={"units": "days"},
        attrs={"model_reference_date": "2000-01-01 00:00:00"},
    )
    record = month_of(check(tmp_path, model(JAN), forcing), "2012-01")
    assert record.value == pytest.approx(0.1 * SCALE / 35.0)


@pytest.mark.parametrize(
    "time_attrs, attrs",
    [
        ({"units": "seconds"}, {}),
        ({"units": "seconds since 2000-01-01 00:00:00"}, {}),
        ({}, {}),
    ],
    ids=["seconds", "seconds since", "no unit"],
)
def test_a_target_that_is_not_in_days_raises(
    tmp_path, model, target, time_attrs, attrs
):
    with pytest.raises(ValueError, match="the model reads it as days"):
        check(tmp_path, model(JAN), target(time_attrs=time_attrs, attrs=attrs))


@pytest.mark.parametrize(
    "time_attrs, attrs",
    [
        ({"units": "days since 1999-01-01"}, {}),
        ({"units": "days since 2000-01-01 12:00:00"}, {}),
        ({"units": "days", "long_name": "days since 2000-01-01 12:00"}, {}),
        ({"units": "days since 2000-01-01  12:00"}, {}),
        ({"units": "days"}, {"model_reference_date": "2000-01-01 12:00:00"}),
        ({"units": "days"}, {"model_reference_date": "1999-01-01"}),
        ({"units": "days since 1999-1-1"}, {}),
    ],
    ids=[
        "another date",
        "units",
        "long_name",
        "two spaces",
        "file at noon",
        "file another date",
        "one-digit month",
    ],
)
def test_a_target_counting_from_another_date_or_hour_raises(
    tmp_path, model, target, time_attrs, attrs
):
    forcing = target(time_attrs=time_attrs, attrs=attrs)
    with pytest.raises(
        ValueError, match="counts from (1999|2000).*source, 2000-01-01 00"
    ):
        check(tmp_path, model(JAN), forcing)


@pytest.mark.parametrize(
    "time_attrs, attrs",
    [
        ({"units": "days since the start"}, {"model_reference_date": "2000-01-01"}),
        ({"units": "days"}, {"model_reference_date": "the start"}),
        ({"units": "days since 2000-13-01"}, {}),
        ({"units": "days", "long_name": "days from 2000-13-01"}, {}),
    ],
    ids=["after since", "of the file", "month 13", "month 13 without since"],
)
def test_a_date_that_cannot_be_read_raises(tmp_path, model, target, time_attrs, attrs):
    with pytest.raises(ValueError, match="sss.*cannot be read in '.*(start|13-01)'"):
        check(tmp_path, model(JAN), target(time_attrs=time_attrs, attrs=attrs))


def test_a_target_that_states_no_date_counts_from_the_sources(tmp_path, model, target):
    forcing = target(
        [33.0, 35.0], ("2011-12-20", "2012-02-25"), time_attrs={"units": "days"}
    )
    record = month_of(check(tmp_path, model(JAN), forcing), "2012-01")
    noon = [number(d) + 0.5 for d in JAN]
    star = np.interp(noon, [number("2011-12-20"), number("2012-02-25")], [33.0, 35.0])
    flux, _ = by_hand(0.1, np.full((31, NY, NX), 35.0), star[:, None, None])
    assert record.value == pytest.approx(flux)


def test_the_sources_reference_date_may_have_its_hour(
    tmp_path, target, isolated_catalogs
):
    path = write_run(tmp_path / "run.nc", JAN, salt=levels(35.0), pn=PN)
    cat = build.new_catalog(title="region")
    build.add_source(cat, "a", str(path), reference_date="2000-01-01 00:00:00")
    build.save(cat, isolated_catalogs / "hour.yaml")
    sources.read.cache_clear()
    record = month_of(check(tmp_path, "hour:a", target()), "2012-01")
    sources.read.cache_clear()
    assert record.value == pytest.approx(0.1 * SCALE / 35.0)


def test_the_message_counts_the_targets_records_from_the_first_day_to_the_last(
    tmp_path, model, target
):
    # the second and the fourth are at noon of the month's first and last day
    noons = ("2012-01-01 12:00", "2012-01-05 12:00", "2012-01-31 12:00")
    forcing = target(times=("2011-01-01", *noons, "2013-01-01"))
    record = month_of(check(tmp_path, model(JAN), forcing), "2012-01")
    assert "from 3 records at most 26 days apart" in record.message


def test_the_message_says_how_far_apart_the_targets_records_were(tmp_path, model):
    # a year of the target is missing between the two files
    one = write_target(tmp_path / "a.nc", ["2011-01-01", "2011-02-01"], [34.0] * 2)
    two = write_target(tmp_path / "b.nc", ["2012-03-01", "2012-04-01"], [34.0] * 2)
    record = month_of(check(tmp_path, model(JAN), [one, two]), "2012-01")
    assert "from 2 records at most 394 days apart" in record.message


def test_salinity_36_against_35_is_the_rate_over_36(tmp_path, model, target):
    days = days_of("2012-01-01", "2012-12-31")
    got = check(tmp_path, model(days, 36.0), target(35.0), rate=7.777)
    (year,) = got["salt_restoring.year"]
    for record in (month_of(got, "2012-01"), year):
        assert record.value == pytest.approx(7.777 / 100 * 365.25 / 36, rel=1e-6)
    assert year.value == pytest.approx(0.789, abs=5e-4)


def test_one_level_of_salt_is_read_not_the_column(tmp_path, model, target, monkeypatch):
    chunks = set()
    read = Run.read

    def seen(self, name, i, level=None):
        chunks.add(self.variable(name).variable.chunksizes["s_rho"])
        return read(self, name, i, level=level)

    monkeypatch.setattr(Run, "read", seen)
    check(tmp_path, model(JAN), target())
    assert chunks == {(1,) * NS}


def test_a_fill_in_the_target_raises(tmp_path, model, target):
    star = np.full((NY, NX), 34.0)
    star[1, 1] = 1e37
    with pytest.raises(ValueError, match="is a fill"):
        check(tmp_path, model(JAN), target([star, star]))


@pytest.mark.parametrize(
    "rate", [0, -0.1, float("nan"), float("inf"), True, "0.1", None]
)
def test_a_rate_that_is_no_positive_number_raises(tmp_path, model, target, rate):
    with pytest.raises(ValueError, match="rate"):
        check(tmp_path, model(JAN), target(), rate=rate)


def test_no_file_and_no_sss_raise_naming_what_was_looked_for(tmp_path, model, target):
    source = model(JAN)
    with pytest.raises(ValueError, match="nowhere"):
        check(tmp_path, source, str(tmp_path / "nowhere*.nc"))
    with pytest.raises(ValueError, match="absent.nc"):
        check(tmp_path, source, [target(), str(tmp_path / "absent.nc")])
    with pytest.raises(ValueError, match="no file with 'sss'"):
        check(tmp_path, source, write_mask(tmp_path / "other.nc", ALL_WET))
    with pytest.raises(ValueError, match="no file with 'sss'"):
        check(tmp_path, source, [])


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"time_name": "other_time"}, "no 'sss_time'"),
        ({"attrs": {"climatology": "True"}}, "climatology"),
        (
            {
                "time_attrs": {
                    "units": "days",
                    "long_name": "days since 2000-01-01",
                    "cycle_length": 365.25,
                }
            },
            "climatology",
        ),
        ({"coords": {"lon_rho": LON, "lat_rho": LAT + 1}}, "latitude"),
    ],
)
def test_a_target_that_cannot_be_used_raises(tmp_path, model, target, kw, match):
    with pytest.raises(ValueError, match=match):
        check(tmp_path, model(JAN), target(**kw))


def test_a_target_with_the_grids_coordinates_is_read(tmp_path, model, target):
    forcing = target(coords={"lon_rho": LON, "lat_rho": LAT})
    got = check(tmp_path, model(JAN), forcing)
    assert month_of(got, "2012-01").value is not None


def test_a_target_of_another_shape_raises(tmp_path, model, target):
    field = np.full((NY + 1, NX), 34.0)
    with pytest.raises(ValueError, match=r"\(4, 4\).*\(3, 4\)"):
        check(tmp_path, model(JAN), target([field, field]))


@pytest.mark.parametrize("side", ["salt", "sss"])
def test_a_value_that_is_not_finite_in_the_region_raises(tmp_path, model, target, side):
    s, star = np.full((NY, NX), 35.0), np.full((NY, NX), 34.0)
    (s if side == "salt" else star)[1, 1] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        check(tmp_path, model(JAN, s), target([star, star]))


# -- periods ------------------------------------------------------------------------------


def test_a_year_is_of_all_its_days(tmp_path, model, target):
    days = days_of("2012-01-01", "2012-12-31")
    months = pd.DatetimeIndex(days).month
    s = np.array([34.0 + 0.1 * m + (m == 2) * 3.0 for m in months])
    got = check(tmp_path, model(days, lambda i: s[i]), target(34.0))
    monthly = [r.value for r in got["salt_restoring.month"]]
    assert [r.when for r in got["salt_restoring.month"]] == [
        f"2012-{m:02d}" for m in range(1, 13)
    ]
    (year,) = got["salt_restoring.year"]
    flux, _ = by_hand(0.1, s[:, None, None] * np.ones((NY, NX)), 34.0)
    assert (year.when, year.level) == ("2012", None)
    assert year.value == pytest.approx(flux, rel=1e-10)
    assert min(monthly) < year.value < max(monthly)
    assert "366 days" in year.message


def test_a_year_that_the_source_ends_in_is_not_due(tmp_path, model, target):
    got = check(tmp_path, model(days_of("2012-01-01", "2012-03-10")), target())
    assert month_of(got, "2012-02").value is not None
    (year,) = got["salt_restoring.year"]
    for record in (month_of(got, "2012-03"), year):
        assert (record.level, record.cause, record.value) == (
            UNEVALUATED,
            NOT_DUE,
            None,
        )


@pytest.mark.parametrize("how", ["missing", "more than once"])
def test_a_day_missing_or_twice_is_a_fault_of_its_month_and_year(
    tmp_path, model, target, how
):
    days = days_of("2012-01-01", "2012-12-31")
    days = [d for d in days if d != "2012-02-05"] if how == "missing" else days
    if how == "more than once":
        days = sorted([*days, "2012-02-05"])
    got = check(tmp_path, model(days), target())
    bad = month_of(got, "2012-02")
    (year,) = got["salt_restoring.year"]
    for record in (bad, year):
        assert (record.level, record.cause) == (UNEVALUATED, FAULT)
        assert how in record.message and "2012-02-05" in record.message
    others = [r for r in got["salt_restoring.month"] if r.when != "2012-02"]
    assert len(others) == 11 and all(r.value is not None for r in others)


def test_the_target_covers_from_noon_of_the_first_day_to_noon_of_the_last(
    tmp_path, model, target
):
    forcing = target(34.0, ("2012-01-01 12:00", "2012-01-31 12:00"))
    got = check(tmp_path, model(JAN), forcing)
    assert month_of(got, "2012-01").value == pytest.approx(0.1 * SCALE / 35.0)


@pytest.mark.parametrize(
    "times",
    [("2011-12-01", "2012-02-20"), ("2012-02-02", "2013-02-01")],
    ids=["ends early", "starts late"],
)
def test_a_period_the_target_does_not_cover_is_a_fault(tmp_path, model, target, times):
    # February is also partial: the target's fault outranks the source's not_due
    got = check(
        tmp_path, model(days_of("2012-01-01", "2012-02-25")), target(34.0, times)
    )
    early = times[0] < "2012"
    bad = month_of(got, "2012-02" if early else "2012-01")
    (year,) = got["salt_restoring.year"]
    for record in (bad, year):
        assert (record.level, record.cause) == (UNEVALUATED, FAULT)
        assert f"{times[0]}T00:00:00" in record.message
        assert f"{times[1]}T00:00:00" in record.message
    if early:
        assert month_of(got, "2012-01").value is not None


def test_a_region_with_no_salt_could_not_be_evaluated(tmp_path, model, target):
    got = check(tmp_path, model(JAN, 0.0), target())
    record = month_of(got, "2012-01")
    assert (record.level, record.cause, record.value) == (UNEVALUATED, FAULT, None)


def test_a_region_table_names_the_ids(tmp_path, model, target):
    table = tmp_path / "table.yaml"
    regions = [{"name": "low", "lat": [9.5, 10.5]}]
    table.write_text(yaml.safe_dump({"source": "made up", "regions": regions}))
    got = by_id(salt_restoring(model(JAN), target(), 0.1, table, "low"))
    assert sorted(got) == ["salt_restoring.month.low", "salt_restoring.year.low"]


# -- in a suite ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name, top, verdict",
    [
        ("pass", 34.0, "pass"),
        ("adds too much", 36.0, "report"),
        ("removes too much", 32.0, "report"),
        ("no days", 34.0, UNEVALUATED),
    ],
)
def test_a_suite_judges_the_flux_by_its_limits(
    tmp_path, model, target, case_name, top, verdict
):
    days = days_of("2012-01-01", "2012-12-31")
    if case_name == "no days":
        del days[40]
    limit = {"report": {"below": -0.01, "above": 0.01}, "basis": "made up"}
    (tmp_path / "limits.yaml").write_text(
        yaml.safe_dump({"checks": {"salt_restoring.*": limit}})
    )
    args = {
        "source": model(days, top),
        "target": target(34.0),
        "rate": 0.1,
        "region_mask": str(mask(tmp_path)),
    }
    call = "ocean_metrics.region_checks:salt_restoring"
    page = {"title": "restoring", "check": {"call": call, "args": args}}
    suite = tmp_path / "suite.yaml"
    doc = {"name": "restoring", "limits": "limits.yaml", "pages": [page]}
    doc["output_dir"] = str(tmp_path / "out")
    suite.write_text(yaml.safe_dump(doc))
    result = run_suite(suite)
    assert result.verdict == verdict
    records = json.loads(result.checks_file.read_text())["checks"]
    assert len(records) == 13
