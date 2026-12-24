"""Tests of :func:`ocean_metrics.cdr_lite.repeated_year` on small made-up files."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import yaml

from ocean_metrics import cdr_lite
from ocean_metrics.cdr_lite import repeated_year
from ocean_metrics.suites.run import run_suite

REFERENCE = datetime(2000, 1, 1)
IDS = (
    "cdr_repeat.different",
    "cdr_repeat.missing",
    "cdr_repeat.unmatched",
    "cdr_repeat.read",
)


def _day(when):
    return (when - REFERENCE).total_seconds() / 86400


def _values(when, name):
    """A field that tells the records and the two variables apart, NaN on land."""
    base = np.arange(20.0).reshape(4, 5) + _day(when) + (name == "ddic_dalk") / 2
    base[0, 0] = np.nan
    return base


def _segment(start, days):
    """The record times of a segment: an instant at each end and daily means."""
    means = [start + timedelta(days=d, hours=12) for d in range(days)]
    return [start, *means, start + timedelta(days=days)]


class Files:
    """A grid, the files of a source year and copies, under one folder."""

    def __init__(self, folder):
        self.folder = folder
        self.grid = folder / "grid.nc"
        self.source = folder / "source"
        self.copy = folder / "copy"
        self.source.mkdir()
        self.copy.mkdir()
        with netCDF4.Dataset(self.grid, "w") as ds:
            ds.createDimension("eta_rho", 4)
            ds.createDimension("xi_rho", 5)
            mask = np.ones((4, 5))
            mask[1, 1] = 0
            rows, cols = np.indices((4, 5))
            for name, data in (
                ("mask_rho", mask),
                ("pm", np.full((4, 5), 1e-3)),
                ("pn", np.full((4, 5), 1e-3)),
                ("lon_rho", cols * 1.0),
                ("lat_rho", rows * 1.0),
            ):
                ds.createVariable(name, "f8", ("eta_rho", "xi_rho"))[:] = data

    def write(self, folder, times, values=None, *, name=None, fmt="NETCDF4"):
        """Write records at ``times`` with the values of the dates in ``values``."""
        values = values or times
        path = folder / (name or f"toy_cdrgas.{times[0]:%Y%m%d%H%M%S}.nc")
        with netCDF4.Dataset(path, "w", format=fmt) as ds:
            ds.createDimension("time", None)
            ds.createDimension("eta_rho", 4)
            ds.createDimension("xi_rho", 5)
            ocean = ds.createVariable("ocean_time", "f8", ("time",))
            ocean.long_name = "Time since 2000/01/01"
            ocean.units = "second"
            ocean[:] = [_day(t) * 86400 for t in times]
            for field in ("ddic_dco2", "ddic_dalk"):
                clock = ds.createVariable(f"{field}_time", "f8", ("time",))
                clock.units = "days"
                clock[:] = [_day(t) for t in times]
                var = ds.createVariable(field, "f8", ("time", "eta_rho", "xi_rho"))
                var[:] = np.stack([_values(v, field) for v in values])
        return path

    def edit(self, path, name, index, value):
        with netCDF4.Dataset(path, "a") as ds:
            ds[name][index] = value

    def check(self, source_year=2014, **kwargs):
        given = {
            "files": self.copy,
            "source_files": self.source,
            "years": [2015, 2016],
        } | kwargs
        result = repeated_year(grid=self.grid, source_year=source_year, **given)
        return {r.id: r for r in result.records}


@pytest.fixture
def toy(tmp_path):
    """2014 around 28 February and at its end, in two segments, and copies of 2015
    and 2016 with the values of 2014.
    """
    files = Files(tmp_path)
    one = _segment(datetime(2014, 1, 1), 70)
    two = _segment(datetime(2014, 3, 12), 295)
    files.write(files.source, one)
    files.write(files.source, two)
    year = [*one[1:], *two[1:]]
    for target in (2015, 2016):
        times, origin = [], []
        for when in year:
            if when == datetime(2015, 1, 1):
                times.append(datetime(target + 1, 1, 1))
                origin.append(when)
                continue
            times.append(when.replace(year=target))
            origin.append(when)
            if target == 2016 and (when.month, when.day) == (2, 28):
                times.append(when.replace(year=target, day=29))
                origin.append(when)
        files.write(files.copy, times, origin)
    return files


def _levels(found):
    return {i: (found[i].value, found[i].level) for i in IDS}


def test_copies_that_repeat_the_year_pass(toy):
    found = toy.check()

    assert found["cdr_repeat.different"].value == 0
    assert found["cdr_repeat.unmatched"].value == 0
    assert found["cdr_repeat.missing"].value == 0
    read = found["cdr_repeat.read"]
    # each copy holds 365 means, the 12 March instant and the closing one, and the
    # copy of 2016 a 29 February
    assert (read.level, read.value) == ("info", 2 * 367 + 1)
    assert "of 2015, 2016 were compared" in read.message
    assert "1 source record(s) at the time of an earlier one" in read.message
    assert "0 of which differ" in read.message


def _copies(toy):
    return sorted(toy.copy.iterdir())


def test_one_cell_changed(toy):
    toy.edit(_copies(toy)[0], "ddic_dalk", (3, 2, 3), 1.25)
    toy.edit(_copies(toy)[1], "ddic_dco2", (7, 2, 3), 1.25)

    found = toy.check()

    different = found["cdr_repeat.different"]
    assert different.value == 2
    assert different.when == "2015-01-04T12:00:00"
    assert different.where == {"lon": 3.0, "lat": 2.0}
    assert found["cdr_repeat.unmatched"].value == 0


def test_a_change_of_the_last_bit_is_seen(toy):
    path = _copies(toy)[0]
    with netCDF4.Dataset(path) as ds:
        value = float(ds["ddic_dco2"][3, 2, 3])
    toy.edit(path, "ddic_dco2", (3, 2, 3), np.nextafter(value, np.inf))

    assert toy.check()["cdr_repeat.different"].value == 1


def test_land_and_the_outer_ring_do_not_count(toy):
    toy.edit(_copies(toy)[0], "ddic_dco2", (3, 1, 1), 1.25)  # land
    toy.edit(_copies(toy)[0], "ddic_dco2", (3, 0, 2), 1.25)  # the ring

    assert toy.check()["cdr_repeat.different"].value == 0


def test_one_record_moved_by_a_day(toy):
    path = _copies(toy)[0]
    for name in ("ddic_dco2_time", "ddic_dalk_time"):
        toy.edit(path, name, 3, _day(datetime(2015, 1, 5, 12)))

    found = toy.check()

    assert found["cdr_repeat.different"].value == 1
    assert found["cdr_repeat.different"].when == "2015-01-05T12:00:00"


def test_a_source_record_missing(toy):
    """The source has no 10 June: the record of each copy that repeats it is unmatched."""
    two = _segment(datetime(2014, 3, 12), 295)
    two.remove(datetime(2014, 6, 10, 12))
    toy.write(toy.source, two)

    found = toy.check()

    assert found["cdr_repeat.unmatched"].value == 2
    assert found["cdr_repeat.different"].value == 0
    assert found["cdr_repeat.read"].value == 2 * 367 + 1 - 2


def test_the_end_of_a_year_repeats_the_end_of_the_source_year(tmp_path):
    """Both 1 January instants of a copy are compared with 2015-01-01 00:00, not with
    the instant that opens 2014.
    """
    files = Files(tmp_path)
    opening, closing = datetime(2014, 1, 1), datetime(2015, 1, 1)
    files.write(files.source, [opening, datetime(2014, 7, 1, 12), closing])
    files.write(
        files.copy, [datetime(2015, 1, 1), datetime(2016, 1, 1)], [closing, closing]
    )

    found = files.check()

    assert found["cdr_repeat.different"].value == 0
    assert found["cdr_repeat.read"].value == 2
    assert "of 2014, 2015 were" in found["cdr_repeat.read"].message


@pytest.mark.parametrize(
    "source_year, then", [(2014, datetime(2014, 2, 28)), (2012, datetime(2012, 2, 29))]
)
def test_29_february_by_the_source_year(tmp_path, source_year, then):
    files = Files(tmp_path)
    times = [datetime(source_year, 2, 28, 12), then.replace(hour=12)]
    files.write(files.source, sorted(set(times)))
    files.write(files.copy, [datetime(2016, 2, 29, 12)], [then.replace(hour=12)])

    found = files.check(source_year)

    assert found["cdr_repeat.different"].value == 0
    assert found["cdr_repeat.read"].value == 1


@pytest.mark.parametrize("segment, index", [(0, 0), (1, -1)])
def test_a_midnight_a_rounding_late_is_still_midnight(toy, segment, index):
    """The opening instant stays out of the source year and the closing one in it."""
    path = sorted(toy.source.iterdir())[segment]
    with netCDF4.Dataset(path, "a") as ds:
        i = index % len(ds.dimensions["time"])
        for name in ("ddic_dco2_time", "ddic_dalk_time"):
            ds[name][i] += 1e-8  # days: about a millisecond

    found = toy.check()

    assert found["cdr_repeat.unmatched"].value == 0


@pytest.mark.parametrize("change, differing", [(None, 0), (1.25, 1)])
def test_the_first_of_doubled_source_records_is_used(toy, change, differing):
    """The second segment opens at the time the first one closes."""
    one = _segment(datetime(2014, 1, 1), 70)
    two = _segment(datetime(2014, 3, 12), 295)
    assert one[-1] == two[0]
    if change:
        toy.edit(sorted(toy.source.iterdir())[1], "ddic_dco2", (0, 2, 3), change)

    found = toy.check()

    assert found["cdr_repeat.different"].value == 0
    message = found["cdr_repeat.read"].message
    assert (
        "1 source record(s) at the time of an earlier one were left out, "
        f"{differing} of which differ" in message
    )


def test_records_outside_the_source_year_are_not_counted_as_doubles(toy):
    """The year before closes at the instant that opens the source year."""
    toy.write(toy.source, _segment(datetime(2013, 12, 30), 2))

    message = toy.check()["cdr_repeat.read"].message

    assert "1 source record(s) at the time of an earlier one" in message


def test_cdf5_source_and_netcdf4_copy_are_alike(tmp_path):
    files = Files(tmp_path)
    when = datetime(2014, 5, 1, 12)
    files.write(files.source, [when], fmt="NETCDF3_64BIT_DATA")
    files.write(files.copy, [when.replace(year=2015)], [when])

    assert files.check()["cdr_repeat.different"].value == 0


def test_no_record_compared_is_not_a_pass(toy):
    found = toy.check(2011)

    for name in ("cdr_repeat.different", "cdr_repeat.read"):
        assert (found[name].level, found[name].cause) == ("unevaluated", "fault")
    assert found["cdr_repeat.unmatched"].value == 2 * 367 + 1
    missing = found["cdr_repeat.missing"]
    assert (missing.level, missing.cause) == ("unevaluated", "fault")


def _garbage(toy):
    (toy.copy / "toy_cdrgas.20170101000000.nc").write_bytes(b"not netCDF")


def _empty_source(toy):
    for path in toy.source.iterdir():
        path.write_bytes(b"")


def _no_files(toy):
    for path in toy.copy.iterdir():
        path.unlink()


def _no_records(toy):
    path = toy.copy / "toy_cdrgas.20170101000000.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("eta_rho", 4)
        ds.createDimension("xi_rho", 5)
        ds.createVariable(
            "ocean_time", "f8", ("time",)
        ).long_name = "Time since 2000/01/01"
        for name in ("ddic_dco2", "ddic_dalk"):
            ds.createVariable(f"{name}_time", "f8", ("time",)).units = "days"
            ds.createVariable(name, "f8", ("time", "eta_rho", "xi_rho"))


def _other_alk_time(toy):
    toy.edit(_copies(toy)[0], "ddic_dalk_time", 3, 1.0)


def _no_reference(toy):
    with netCDF4.Dataset(_copies(toy)[0], "a") as ds:
        ds["ocean_time"].delncattr("long_name")


def _no_field(toy):
    with netCDF4.Dataset(_copies(toy)[0], "a") as ds:
        ds.renameVariable("ddic_dalk", "other")


@pytest.mark.parametrize(
    "spoil, why",
    [
        (_garbage, "cannot be read"),
        (_empty_source, "cannot be read"),
        (_no_files, "no *_cdrgas.*.nc file"),
        (_no_records, "has no records"),
        (_other_alk_time, "are not the same times"),
        (_no_reference, "no date to count from"),
        (_no_field, "has no ddic_dalk"),
    ],
)
def test_files_that_cannot_be_read(toy, spoil, why):
    spoil(toy)

    found = toy.check()

    assert _levels(found) == dict.fromkeys(IDS, (None, "unevaluated"))
    for record in found.values():
        assert record.cause == "fault"
        assert why in record.message


# -- the records that the copies lack ------------------------------------------------------


def _rewrite(toy, number, keep):
    """Write one copy again with the records that ``keep`` says to."""
    path = _copies(toy)[number]
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        data = {n: np.asarray(ds[n][:]) for n in ds.variables}
    kept = [i for i, d in enumerate(data["ddic_dco2_time"]) if keep(i, _when(d))]
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("eta_rho", 4)
        ds.createDimension("xi_rho", 5)
        for name, values in data.items():
            dims = ("time", "eta_rho", "xi_rho")[: values.ndim]
            var = ds.createVariable(name, values.dtype, dims)
            var[:] = values[kept]
            if name == "ocean_time":
                var.long_name = "Time since 2000/01/01"
            if name.startswith("ddic") and name.endswith("_time"):
                var.units = "days"


def _when(days):
    return REFERENCE + timedelta(seconds=round(float(days) * 86400))


@pytest.mark.parametrize(
    "number, keep, count, first",
    [
        (0, lambda i, when: not 10 <= i < 40, 30, "2015-01-11T12"),
        (0, lambda i, when: (when.month, when.day) != (6, 10), 1, "2015-06-10T12"),
        (1, lambda i, when: (when.month, when.day) != (2, 29), 1, "2016-02-29T12"),
        (0, lambda i, when: when != datetime(2016, 1, 1), 1, "2016-01-01T00"),
    ],
    ids=["thirty", "a day", "29 February", "the closing instant"],
)
def test_records_cut_from_a_copy_are_missing(toy, number, keep, count, first):
    _rewrite(toy, number, keep)

    found = toy.check()

    missing = found["cdr_repeat.missing"]
    assert missing.value == count
    assert f"the first is {first}" in missing.message
    assert f"{count} of {2015 + number}" in missing.message
    assert found["cdr_repeat.unmatched"].value == 0
    assert found["cdr_repeat.different"].value == 0


def test_a_whole_year_is_missing(toy):
    _copies(toy)[1].unlink()

    missing = toy.check()["cdr_repeat.missing"]

    assert missing.value == 368
    assert "(368 of 2016); the first is 2016-01-01T12" in missing.message


@pytest.mark.parametrize("source_year, asked", [(2012, 3), (2014, 3)])
def test_what_a_leap_and_a_common_source_year_ask_for(tmp_path, source_year, asked):
    """28 February, 29 February where the source has one, and the closing instant."""
    files = Files(tmp_path)
    times = [datetime(source_year, 2, 28, 12), datetime(source_year + 1, 1, 1)]
    if source_year == 2012:
        times.insert(1, datetime(2012, 2, 29, 12))
    files.write(files.source, times)
    files.write(files.copy, [datetime(2015, 6, 1)])

    for year, count in ((2015, 2), (2016, asked)):
        found = files.check(source_year, years=[year])
        assert found["cdr_repeat.missing"].value == count


def test_a_file_given_twice_under_another_name(toy):
    path = _copies(toy)[0]
    (toy.copy / "toy_cdrgas.20170101000000.nc").write_bytes(path.read_bytes())

    found = toy.check()

    unmatched = found["cdr_repeat.unmatched"]
    assert unmatched.value == 367
    assert "367 at the time of an earlier one, 0 of a year" in unmatched.message
    assert found["cdr_repeat.missing"].value == 0


def test_a_year_not_asked_for_is_unmatched(toy):
    found = toy.check(years=[2015])

    unmatched = found["cdr_repeat.unmatched"]
    # the instant at 2016-01-01 00:00 ends 2015
    assert unmatched.value == 368
    assert "0 at the time of an earlier one, 368 of a year not" in unmatched.message
    assert found["cdr_repeat.missing"].value == 0


def test_the_instant_that_opens_a_year_asked_for_is_matched(tmp_path):
    files = Files(tmp_path)
    files.write(files.source, [datetime(2014, 7, 1), datetime(2015, 1, 1)])
    files.write(files.copy, [datetime(2016, 1, 1)], [datetime(2015, 1, 1)])

    assert files.check(years=[2016])["cdr_repeat.unmatched"].value == 0


@pytest.mark.parametrize(
    "years", [[], [2015, 2015], [2014], [2013, 2015], [2015.5], 2015, None]
)
def test_years_that_are_refused(toy, years):
    with pytest.raises(ValueError, match="different years after 2014"):
        toy.check(years=years)


# -- the values and the times as the model reads them --------------------------------------


def _one(tmp_path, source, copy, *, dtype=("f8", "f8"), **options):
    """Compare one record that holds ``source`` with a copy of it that holds ``copy``
    in one ocean cell.
    """
    files = Files(tmp_path)
    when = datetime(2014, 5, 1, 12)
    for folder, at, value, kind, extra in (
        (files.source, when, source, dtype[0], {}),
        (files.copy, when.replace(year=2015), copy, dtype[1], options),
    ):
        path = folder / f"toy_cdrgas.{at:%Y%m%d%H%M%S}.nc"
        with netCDF4.Dataset(path, "w") as ds:
            ds.createDimension("time", None)
            ds.createDimension("eta_rho", 4)
            ds.createDimension("xi_rho", 5)
            ocean = ds.createVariable("ocean_time", "f8", ("time",))
            ocean.long_name = "Time since 2000/01/01"
            ocean[:] = [_day(at) * 86400]
            data = np.ones((1, 4, 5))
            data[0, 2, 3] = value
            for name in ("ddic_dco2", "ddic_dalk"):
                clock = ds.createVariable(f"{name}_time", "f8", ("time",))
                clock.units = "days"
                clock[:] = [_day(at)]
                dims = ("time", "eta_rho", "xi_rho")
                var = ds.createVariable(name, kind, dims, **extra)
                var.set_auto_maskandscale(False)
                var[:] = data.astype(kind)
    return files.check(years=[2015])["cdr_repeat.different"].value


FILL = -999.0


@pytest.mark.parametrize(
    "source, copy, different",
    [
        (np.nan, np.nan, 0),
        (np.nan, 1.0, 1),
        (0.0, -0.0, 1),
        (FILL, FILL, 0),
        (FILL, np.nan, 1),
    ],
)
def test_cells_are_compared_as_stored(tmp_path, source, copy, different):
    assert _one(tmp_path, source, copy, fill_value=FILL) == different


def test_another_dtype_differs(tmp_path):
    assert _one(tmp_path, 1.0, 1.0, dtype=("f8", "f4")) == 1


def test_the_other_byte_order_is_equal(tmp_path):
    assert _one(tmp_path, 1.5, 1.5, dtype=("f8", ">f8"), endian="big") == 0


def _times(toy, value):
    for name in ("ddic_dco2_time", "ddic_dalk_time"):
        toy.edit(_copies(toy)[0], name, 3, value)


def _not_finite(toy):
    _times(toy, np.inf)


def _not_a_number(toy):
    _times(toy, np.nan)


def _other_grid(toy):
    path = _copies(toy)[0]
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("eta_rho", 4)
        ds.createDimension("xi_rho", 6)
        ds.createVariable(
            "ocean_time", "f8", ("time",)
        ).long_name = "Time since 2000/01/01"
        for name in ("ddic_dco2", "ddic_dalk"):
            clock = ds.createVariable(f"{name}_time", "f8", ("time",))
            clock.units = "days"
            clock[:] = [_day(datetime(2015, 3, 1))]
            ds.createVariable(name, "f8", ("time", "eta_rho", "xi_rho"))[:] = np.ones(
                (1, 4, 6)
            )


def _seconds(toy):
    with netCDF4.Dataset(_copies(toy)[0], "a") as ds:
        ds["ddic_dalk_time"].units = "second"


def _no_units(toy):
    with netCDF4.Dataset(_copies(toy)[0], "a") as ds:
        ds["ddic_dco2_time"].delncattr("units")


def _other_reference(toy):
    with netCDF4.Dataset(_copies(toy)[1], "a") as ds:
        ds["ocean_time"].long_name = "Time since 2001/01/01"


@pytest.mark.parametrize(
    "spoil, why",
    [
        (_not_finite, "not finite"),
        (_not_a_number, "not finite"),
        (_other_grid, "is not on the grid"),
        (_seconds, "ddic_dalk_time is not in days"),
        (_no_units, "ddic_dco2_time is not in days"),
        (_other_reference, "counts from 2001-01-01 and"),
    ],
)
def test_times_and_grids_that_are_refused(toy, spoil, why):
    spoil(toy)

    found = toy.check()

    assert _levels(found) == dict.fromkeys(IDS, (None, "unevaluated"))
    assert why in found["cdr_repeat.missing"].message


def test_files_are_held_open(toy, monkeypatch):
    """A file is opened again only when the records read move to it."""
    opened = []
    real = netCDF4.Dataset
    # read before the patch: xarray needs the class itself
    cells = cdr_lite._read_grid(toy.grid)
    monkeypatch.setattr(cdr_lite, "_read_grid", lambda grid: cells)

    def counting(path, *args, **kwargs):
        opened.append(Path(path).parent)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", counting)

    toy.check()

    # two files a side, and the source files read again for the second year
    assert 0 < opened.count(toy.copy) <= 2
    assert 0 < opened.count(toy.source) <= 8


@pytest.mark.parametrize("changed, verdict", [(False, "info"), (True, "stop")])
def test_a_suite_judges_the_repeated_year(toy, tmp_path, changed, verdict):
    if changed:
        toy.edit(_copies(toy)[0], "ddic_dalk", (3, 2, 3), 1.25)
    entry = {"stop": {"above": 0}, "basis": "a test"}
    limits = tmp_path / "limits.yaml"
    limits.write_text(yaml.safe_dump({"checks": dict.fromkeys(IDS[:3], entry)}))
    args = {
        "files": [str(toy.copy)],
        "years": [2015, 2016],
        "source_files": [str(toy.source)],
        "grid": str(toy.grid),
        "source_year": 2014,
    }
    call = {"call": "ocean_metrics.cdr_lite:repeated_year", "args": args}
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        yaml.safe_dump(
            {
                "name": "repeat",
                "cover": False,
                "pdf": False,
                "limits": str(limits),
                "output_dir": str(tmp_path / "report"),
                "pages": [{"title": "Repeated year", "check": call}],
            }
        )
    )

    result = run_suite(suite)

    assert result.verdict == verdict
    assert "cdr_repeat.different" in result.checks_file.read_text()
