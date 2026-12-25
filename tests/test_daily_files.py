"""``daily_files``: daily netCDF files joined into one, with the stored numbers copied.

The made-up files are packed as NCEI's daily OISST is: int16 with a scale of 0.01, a
``zlev`` of 1, ``_FillValue`` -999 declared while the HDF5 fill value is another, and
``time`` a float32 at 12:00 in days since 1978.
"""

from __future__ import annotations

import os
import weakref
from datetime import date, timedelta

import h5py
import netCDF4
import numpy as np
import pytest
import xarray as xr

import ocean_metrics as om
from ocean_metrics import build, daily_files, sources
from ocean_metrics.daily_files import join_daily_files, main
from ocean_metrics.region_checks import sst
from tests.test_region_checks import ROW1, TOP, by_id, write_mask, write_run

FILL = -999
HDF5_FILL = -32767
LAT = np.array([10.5, 12.5], "f4")
LON = np.array([200.5, 202.5], "f4")
START = date(2012, 1, 1)
LAST = date(2012, 1, 6)


def day_of(n):
    return START + timedelta(days=n)


def stored_field(day):
    """Return a day's stored integers; one cell is land."""
    n = (day - START).days
    return np.array([[2000 + n, 2100 + n], [FILL, 2300 + n]], "i2")


def write_day(
    folder,
    day,
    name=None,
    *,
    field=None,
    dtype="i2",
    fill=FILL,
    scale=0.01,
    offset=0.0,
    units="Celsius",
    lat=LAT,
    lon=LON,
    nz=1,
    zlev=0.0,
    time_units="days since 1978-01-01 12:00:00",
    time_type="f4",
    records=1,
    variable="sst",
    dims=("time", "zlev", "lat", "lon"),
    endian="native",
):
    """Write one daily file and return its path."""
    folder.mkdir(exist_ok=True)
    path = folder / (name or f"oisst.{day:%Y%m%d}.nc")
    with netCDF4.Dataset(path, "w") as nc:
        nc.title = "Made-up daily SST"
        nc.history = "not to be copied"
        nc.createDimension("time", None)
        nc.createDimension("zlev", nz)
        nc.createDimension("lat", len(lat))
        nc.createDimension("lon", len(lon))
        t = nc.createVariable("time", time_type, ("time",), endian=endian)
        t.units = time_units
        since = (day - date(1978, 1, 1)).days
        t[:] = [since + i for i in range(records)]
        for n, values, attrs in (
            ("zlev", np.full(nz, zlev), {"units": "meters", "positive": "down"}),
            ("lat", lat, {"units": "degrees_north"}),
            ("lon", lon, {"units": "degrees_east"}),
        ):
            var = nc.createVariable(n, "f4", (n,), endian=endian)
            var.setncatts(attrs)
            var[:] = values
        # the variable's own HDF5 fill is HDF5_FILL; the attribute is changed below
        var = nc.createVariable(
            variable, dtype, dims, fill_value=HDF5_FILL, zlib=True, endian=endian
        )
        var.set_auto_maskandscale(False)
        var.setncatts({"long_name": "Daily sea surface temperature", "units": units})
        var.scale_factor = np.float32(scale)
        var.add_offset = np.float32(offset)
        data = stored_field(day) if field is None else field
        record = np.broadcast_to(data, (records, nz, len(lat), len(lon)))
        order = ("time", "zlev", "lat", "lon")
        var[:] = record.transpose([order.index(d) for d in dims])
        extra = nc.createVariable("anom", "i2", dims)
        extra[:] = 0
    with h5py.File(path, "a") as f:
        f[variable].attrs.modify("_FillValue", np.array([fill], f[variable].dtype))
    return path


def write_days(folder, days=range(6), **kw):
    return [write_day(folder, day_of(n), **kw) for n in days]


def join(tmp_path, folders=None, first=START, last=LAST, **kw):
    return join_daily_files(
        folders or tmp_path / "days",
        tmp_path / "joined.nc",
        variable="sst",
        first=first,
        last=last,
        **kw,
    )


def stored(path, variable="sst"):
    with netCDF4.Dataset(path) as nc:
        nc[variable].set_auto_maskandscale(False)
        return nc[variable][...]


def decoded(path):
    with xr.open_dataset(path) as ds:
        return ds["sst"].values


def assert_nothing_written(tmp_path):
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == []


def test_the_made_up_files_have_two_fills(tmp_path):
    (path,) = write_days(tmp_path / "days", range(1))
    with h5py.File(path) as f:
        assert f["sst"].fillvalue == HDF5_FILL
        assert f["sst"].attrs["_FillValue"][0] == FILL
    assert np.isnan(decoded(path)[0, 0, 1, 0])


def test_the_joined_file_equals_each_day(tmp_path):
    files = write_days(tmp_path / "days")
    out = join(tmp_path)
    assert out == tmp_path / "joined.nc"
    for i, path in enumerate(files):
        np.testing.assert_array_equal(stored(out)[i], stored(path)[0])
        np.testing.assert_array_equal(decoded(out)[i], decoded(path)[0])
        assert np.isnan(decoded(out)[i, 0, 1, 0])
        assert stored(out, "time")[i] == stored(path, "time")[0]
    with netCDF4.Dataset(out) as nc, netCDF4.Dataset(files[0]) as src:
        assert list(nc.variables) == ["time", "zlev", "lat", "lon", "sst"]
        assert nc.dimensions["time"].isunlimited()
        assert len(nc.dimensions["time"]) == 6
        var = nc["sst"]
        assert var.dtype == np.int16
        assert var.chunking() == [1, 1, 2, 2]
        assert var.filters()["zlib"]
        assert var.__dict__ == src["sst"].__dict__
        for name in ("time", "zlev", "lat", "lon"):
            assert nc[name].__dict__ == src[name].__dict__
        for name in ("zlev", "lat", "lon"):
            np.testing.assert_array_equal(nc[name][:], src[name][:])
        assert nc.title == "Made-up daily SST"
        assert nc.ncattrs() == ["title", "source_files"]
        assert "2012-01-01 to 2012-01-06" in nc.source_files
        assert "6 daily files" in nc.source_files
    with h5py.File(out) as f:
        assert f["sst"].fillvalue == FILL


def test_folders_whose_days_interleave_join_in_order(tmp_path):
    write_days(tmp_path / "even", (0, 2, 4))
    write_days(tmp_path / "odd", (1, 3, 5))
    out = join(tmp_path, [tmp_path / "even", str(tmp_path / "odd")])
    assert list(stored(out)[:, 0, 0, 0]) == [2000 + n for n in range(6)]
    assert list(np.diff(stored(out, "time"))) == [1] * 5


def test_the_day_is_that_of_the_time_not_of_the_name(tmp_path):
    folder = tmp_path / "days"
    # names in the reverse order of the days
    for n in range(6):
        write_day(folder, day_of(n), f"oisst.{day_of(5 - n):%Y%m%d}.nc")
    out = join(tmp_path, first="2012-01-01", last="2012-01-03")
    assert list(stored(out)[:, 0, 0, 0]) == [2000, 2001, 2002]


@pytest.mark.parametrize("gone", [2, 0, 5], ids=["middle", "start", "end"])
def test_a_missing_day_is_named(tmp_path, gone):
    write_days(tmp_path / "days", [n for n in range(6) if n != gone])
    with pytest.raises(ValueError, match=f"no file has 1 of the days: {day_of(gone)}"):
        join(tmp_path)
    assert_nothing_written(tmp_path)


def test_many_missing_days_are_counted_and_the_first_named(tmp_path):
    write_days(tmp_path / "days", range(1))
    with pytest.raises(ValueError, match="has 8 of the days: 2012-01-02") as exc:
        join(tmp_path, last=day_of(8))
    assert "2012-01-06, ..." in str(exc.value)
    assert "2012-01-07" not in str(exc.value)


def test_a_doubled_day_names_its_files(tmp_path):
    write_days(tmp_path / "days")
    write_day(tmp_path / "days", day_of(3), "oisst.20120104_preliminary.nc")
    with pytest.raises(ValueError, match="more than one file has 1 of the days") as exc:
        join(tmp_path)
    assert "oisst.20120104.nc" in str(exc.value)
    assert "oisst.20120104_preliminary.nc" in str(exc.value)
    assert_nothing_written(tmp_path)


def test_no_files_are_no_evaluation_of_any_day(tmp_path):
    (tmp_path / "days").mkdir()
    with pytest.raises(ValueError, match="no file in .* matches"):
        join(tmp_path)
    with pytest.raises(FileNotFoundError, match="no folder"):
        join(tmp_path, tmp_path / "absent")
    with pytest.raises(ValueError, match="no folder of daily files"):
        join_daily_files([], tmp_path / "j.nc", variable="sst", first=START, last=START)
    with pytest.raises(ValueError, match="is after the last"):
        join(tmp_path, first=LAST, last=START)


@pytest.mark.parametrize(
    ("change", "what"),
    [
        ({"dtype": "i4"}, "the variable's type"),
        ({"scale": 0.02}, "the variable's scale_factor"),
        ({"offset": 1.0}, "the variable's add_offset"),
        ({"fill": -998}, "the variable's _FillValue"),
        ({"units": "kelvin"}, "the variable's units"),
        ({"nz": 2}, "the dimensions"),
        ({"lat": LAT + 0.25}, "the values of 'lat'"),
        ({"lon": LON + 0.25}, "the values of 'lon'"),
        ({"zlev": 1.0}, "the values of 'zlev'"),
        ({"time_units": "days since 1970-01-01 12:00:00"}, None),
        ({"lat_units": "degrees"}, "the units of 'lat'"),
        ({"calendar": "proleptic_gregorian"}, "the time's calendar"),
    ],
)
def test_a_file_that_disagrees_is_named(tmp_path, change, what):
    folder = tmp_path / "days"
    write_days(folder, (0, 1, 3, 4, 5))
    if what is None:  # another epoch: the day must still be the third
        what = "the time's units"
        path = write_day(folder, day_of(2))
        with netCDF4.Dataset(path, "a") as nc:
            nc["time"].units = change["time_units"]
            nc["time"][0] = (day_of(2) - date(1970, 1, 1)).days
    elif "lat_units" in change or "calendar" in change:
        with netCDF4.Dataset(write_day(folder, day_of(2)), "a") as nc:
            if "calendar" in change:
                nc["time"].calendar = change["calendar"]
            else:
                nc["lat"].units = change["lat_units"]
    else:
        write_day(folder, day_of(2), **change)
    with pytest.raises(ValueError, match=rf"20120103\.nc' differs .* in {what}"):
        join(tmp_path)
    assert_nothing_written(tmp_path)


def test_a_file_of_another_day_need_not_agree(tmp_path):
    write_days(tmp_path / "days")
    write_day(tmp_path / "days", day_of(9), scale=0.5)
    assert len(stored(join(tmp_path))) == 6


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"variable": "ice"}, "has no variable 'sst'"),
        ({"records": 2}, "holds 2 records"),
        ({"records": 0}, "holds 0 records"),
    ],
)
def test_a_file_without_one_record_of_the_variable_is_named(tmp_path, bad, message):
    write_days(tmp_path / "days")
    write_day(tmp_path / "days", day_of(9), **bad)
    with pytest.raises(ValueError, match=rf"20120110\.nc.*{message}"):
        join(tmp_path)
    assert_nothing_written(tmp_path)


@pytest.mark.parametrize("content", [b"", b"not a netCDF file"])
def test_a_file_that_cannot_be_read_is_named(tmp_path, content):
    write_days(tmp_path / "days")
    (tmp_path / "days" / "broken.nc").write_bytes(content)
    with pytest.raises(ValueError, match=r"broken\.nc.*cannot be read"):
        join(tmp_path)
    assert_nothing_written(tmp_path)


def test_a_truncated_classic_file_is_not_read_as_zeros(tmp_path):
    folder = tmp_path / "days"
    folder.mkdir()
    path = folder / "classic.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("time", None)
        nc.createDimension("x", 1000)
        t = nc.createVariable("time", "f8", ("time",))
        t.units = "days since 2012-01-01"
        t[:] = [0]
        nc.createVariable("sst", "i2", ("time", "x"))[:] = np.ones((1, 1000))
    os.truncate(path, path.stat().st_size - 1000)
    with pytest.raises(ValueError, match=r"classic\.nc.*cannot be read"):
        join(tmp_path, last=START)
    assert_nothing_written(tmp_path)


def add_auxiliary(path, value, dims=("lat", "lon")):
    with netCDF4.Dataset(path, "a") as nc:
        nc.createVariable("area", "f4", dims)[:] = value
        nc["sst"].coordinates = "area"


def test_a_coordinate_the_variable_names_is_written_and_compared(tmp_path):
    files = write_days(tmp_path / "days", range(2))
    for path in files:
        add_auxiliary(path, 7.0)
    with netCDF4.Dataset(join(tmp_path, last=day_of(1))) as nc:
        np.testing.assert_array_equal(nc["area"][:], np.full((2, 2), 7.0))
    (tmp_path / "joined.nc").unlink()
    with netCDF4.Dataset(files[1], "a") as nc:
        nc["area"][:] = 8.0
    with pytest.raises(ValueError, match="in the values of 'area'"):
        join(tmp_path, last=day_of(1))
    assert_nothing_written(tmp_path)


def test_a_coordinate_named_by_one_file_only_is_a_disagreement(tmp_path):
    files = write_days(tmp_path / "days", range(2))
    add_auxiliary(files[1], 7.0)
    with pytest.raises(ValueError, match="in which coordinates it has"):
        join(tmp_path, last=day_of(1))


@pytest.mark.parametrize(
    ("dims", "message"),
    [(None, "has no \\['area'\\]"), (("time", "lat", "lon"), "changes in time")],
)
def test_a_coordinate_that_cannot_be_written_is_an_error(tmp_path, dims, message):
    (path,) = write_days(tmp_path / "days", range(1))
    if dims:
        add_auxiliary(path, 7.0, dims)
    else:
        with netCDF4.Dataset(path, "a") as nc:
            nc["sst"].coordinates = "area"
    with pytest.raises(ValueError, match=message):
        join(tmp_path, last=START)
    assert_nothing_written(tmp_path)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("calendar", "noleap", "calendar 'noleap'"),
        ("units", "days", "needs one dimension with a time coordinate"),
        ("units", "fortnights since 1978-01-01", "time 'fortnights since"),
        (None, np.nan, "no value of its time"),
    ],
)
def test_a_time_that_gives_no_day_is_an_error(tmp_path, name, value, message):
    (path,) = write_days(tmp_path / "days", range(1))
    with netCDF4.Dataset(path, "a") as nc:
        if name:
            nc["time"].setncattr(name, value)
        else:
            nc["time"][0] = value
    with pytest.raises(ValueError, match=message):
        join(tmp_path, last=START)
    assert_nothing_written(tmp_path)


def test_a_coordinate_of_other_dimensions_is_a_disagreement(tmp_path):
    files = write_days(tmp_path / "days", range(2))
    add_auxiliary(files[0], 7.0)
    add_auxiliary(files[1], 7.0, ("lat",))
    with pytest.raises(ValueError, match="in the dimensions of 'area'"):
        join(tmp_path, last=day_of(1))


def test_one_day_is_in_memory_at_a_time(tmp_path, monkeypatch):
    write_days(tmp_path / "days")
    real = daily_files._read_day
    seen = []

    def read(path, variable):
        assert [ref() is None for ref in seen] == [True] * len(seen)
        one = real(path, variable)
        seen.append(weakref.ref(one["data"]))
        return one

    monkeypatch.setattr(daily_files, "_read_day", read)
    join(tmp_path)
    assert len(seen) == 6


def test_float32_times_then_float64_ones_are_written_as_float64(tmp_path):
    folder = tmp_path / "days"
    write_days(folder, range(3), time_type="f4")
    write_days(folder, range(3, 6), time_type="f8")
    out = join(tmp_path)
    with netCDF4.Dataset(out) as nc:
        assert nc["time"].dtype == np.float64
    first = (START - date(1978, 1, 1)).days
    assert list(stored(out, "time")) == [first + n for n in range(6)]
    with xr.open_dataset(out) as ds:
        days = ds["time"].values.astype("datetime64[h]")
    assert list(days) == [np.datetime64(f"2012-01-0{n}T12", "h") for n in range(1, 7)]
    assert list(stored(out)[:, 0, 0, 0]) == [2000 + n for n in range(6)]


@pytest.mark.parametrize(
    ("variable", "name", "value"),
    [
        ("sst", "_Unsigned", "true"),
        ("sst", "missing_value", np.int16(5)),
        ("sst", "valid_min", np.int16(5)),
        ("sst", "valid_max", np.int16(5)),
        ("sst", "valid_range", np.array([0, 5], "i2")),
        ("sst", "standard_name", "sea_surface_foundation_temperature"),
        ("sst", "long_name", "Daily sea surface temperature anomaly"),
        ("sst", "cell_methods", "time: maximum"),
        ("zlev", "positive", "up"),
    ],
)
def test_a_file_that_means_something_else_is_named(tmp_path, variable, name, value):
    files = write_days(tmp_path / "days", range(2))
    with netCDF4.Dataset(files[1], "a") as nc:
        nc[variable].setncattr(name, value)
    of = "the variable's " if variable == "sst" else "the "
    what = f"{of}{name}" + ("" if variable == "sst" else f" of '{variable}'")
    with pytest.raises(ValueError, match=rf"20120102\.nc' differs .* in {what}"):
        join(tmp_path, last=day_of(1))
    assert_nothing_written(tmp_path)


def test_a_file_of_another_title_is_named_with_both_titles(tmp_path):
    files = write_days(tmp_path / "days", range(2))
    with netCDF4.Dataset(files[1], "a") as nc:
        nc.title = "Made-up daily SST, Interim"
    with pytest.raises(ValueError, match="in the title") as exc:
        join(tmp_path, last=day_of(1))
    assert "20120102.nc" in str(exc.value)
    assert "'Made-up daily SST, Interim', not 'Made-up daily SST'" in str(exc.value)
    assert_nothing_written(tmp_path)


def test_time_need_not_be_the_first_axis(tmp_path):
    files = write_days(tmp_path / "days", dims=("zlev", "lat", "lon", "time"))
    out = join(tmp_path)
    for i, path in enumerate(files):
        np.testing.assert_array_equal(stored(out)[..., i], stored(path)[..., 0])
    with netCDF4.Dataset(out) as nc:
        assert nc["sst"].dimensions == ("zlev", "lat", "lon", "time")
        assert nc["sst"].chunking() == [1, 2, 2, 1]


@pytest.mark.parametrize("first", ["big", "little"])
def test_files_of_another_byte_order_join(tmp_path, first):
    other = {"big": "little", "little": "big"}[first]
    write_days(tmp_path / "days", range(3), endian=first)
    write_days(tmp_path / "days", range(3, 6), endian=other)
    out = join(tmp_path)
    assert list(stored(out)[:, 0, 0, 0]) == [2000 + n for n in range(6)]
    np.testing.assert_array_equal(stored(out, "lat"), LAT)


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_an_error_while_writing_names_the_file(tmp_path, monkeypatch, error):
    write_days(tmp_path / "days")

    def fail(*args):
        raise error("NetCDF: HDF error")

    monkeypatch.setattr(daily_files, "_define", fail)
    with pytest.raises(OSError, match=r"cannot write .*joined\.nc.*HDF error"):
        join(tmp_path)
    assert_nothing_written(tmp_path)


def test_an_interrupt_as_the_temporary_file_is_made_leaves_nothing(
    tmp_path, monkeypatch
):
    write_days(tmp_path / "days")
    real = netCDF4.Dataset

    def dataset(path, mode="r", **kw):
        if mode != "w":
            return real(path, mode, **kw)
        real(path, mode, **kw).close()
        raise KeyboardInterrupt

    monkeypatch.setattr(netCDF4, "Dataset", dataset)
    with pytest.raises(KeyboardInterrupt):
        join(tmp_path)
    assert_nothing_written(tmp_path)


def damage(path):
    """Overwrite the compressed bytes of the record, leaving the header readable."""
    with h5py.File(path) as f:
        chunk = f["sst"].id.get_chunk_info(0)
    with open(path, "r+b") as f:
        f.seek(chunk.byte_offset)
        f.write(b"\xff" * chunk.size)


def test_an_error_halfway_leaves_no_file(tmp_path):
    files = write_days(tmp_path / "days")
    damage(files[3])
    other = tmp_path / "joined.nc.other.part"
    other.write_text("someone else's")
    with pytest.raises(ValueError, match=r"20120104\.nc.*cannot be read"):
        join(tmp_path)
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == [other.name]


def test_each_run_has_a_temporary_file_of_its_own(tmp_path, monkeypatch):
    """With one name for all, a run would take away the file of another still at work."""
    write_days(tmp_path / "days")
    names, real = [], os.rename

    def rename(source, target):
        names.append(str(source))
        real(source, target)

    monkeypatch.setattr(os, "rename", rename)
    for _ in range(2):
        join(tmp_path).unlink()
    assert len(set(names)) == 2


@pytest.mark.parametrize("link", [False, True], ids=["file", "broken link"])
def test_nothing_that_exists_is_overwritten(tmp_path, link):
    out = tmp_path / "joined.nc"
    if link:
        out.symlink_to(tmp_path / "nowhere")
    else:
        out.write_text("keep")
    # said before anything is read: there is no folder of days at all
    with pytest.raises(FileExistsError, match="nothing is overwritten"):
        join(tmp_path)
    assert out.is_symlink() if link else out.read_text() == "keep"


def test_a_file_made_while_joining_is_not_replaced(tmp_path, monkeypatch):
    write_days(tmp_path / "days")
    real = netCDF4.Dataset

    def dataset(path, mode="r", **kw):
        if mode == "w":
            (tmp_path / "joined.nc").write_text("keep")
        return real(path, mode, **kw)

    monkeypatch.setattr(netCDF4, "Dataset", dataset)
    with pytest.raises(FileExistsError):
        join(tmp_path)
    assert (tmp_path / "joined.nc").read_text() == "keep"
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == ["joined.nc"]


def test_the_folder_of_the_output_must_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match="no folder .* to write"):
        join_daily_files(
            tmp_path, tmp_path / "no" / "j.nc", variable="sst", first=START, last=LAST
        )


# -- the command ---------------------------------------------------------------------


def command(tmp_path, *extra, last="2012-01-02"):
    return main(
        [
            str(tmp_path / "days"),
            "--variable=sst",
            "--first=2012-01-01",
            f"--last={last}",
            f"--out={tmp_path / 'joined.nc'}",
            *extra,
        ]
    )


def catalog_args(path, standard_name=True):
    args = [f"--catalog={path}", "--name=daily", "--title=Daily SST"]
    if standard_name:
        args.append("--standard-name=sea_surface_temperature")
    return args


def test_the_command_prints_one_line(tmp_path, capsys):
    write_days(tmp_path / "days")
    assert command(tmp_path) == 0
    captured = capsys.readouterr()
    assert captured.out == (
        f"{tmp_path / 'joined.nc'}: 2 days, 2012-01-01 to 2012-01-02, "
        "4 files left out\n"
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["days", "joined.nc"]


def test_the_commands_catalog_is_read_by_read_and_by_sst(
    tmp_path, capsys, isolated_catalogs
):
    files = write_days(tmp_path / "days", range(2))
    catalog = isolated_catalogs / "made.yaml"
    assert command(tmp_path, *catalog_args(catalog)) == 0
    assert capsys.readouterr().out.count("\n") == 1
    sources.read.cache_clear()
    ds = om.read("made:daily")
    np.testing.assert_array_equal(
        ds["sea_surface_temperature"].values[1], decoded(files[1])[0]
    )
    assert (
        ds["sea_surface_temperature"].attrs["standard_name"]
        == "sea_surface_temperature"
    )
    assert sources.resolve("made:daily").metadata["title"] == "Daily SST"

    days = ["2012-01-01", "2012-01-02"]
    run = write_run(tmp_path / "run.nc", days, temp=TOP)
    cat = build.new_catalog(title="run")
    build.add_source(cat, "run", str(run))
    build.save(cat, isolated_catalogs / "therun.yaml")
    mask = write_mask(tmp_path / "region.nc", ROW1)
    got = by_id(sst("therun:run", "made:daily", mask, min_days=2))
    # row 1 is in the cells at 10.5 N: model 21 and 26, observed 20.005 and 21.005
    assert got["sst.bias"][0].value == pytest.approx(2.995, abs=1e-4)
    sources.read.cache_clear()


def test_a_catalog_without_a_title_or_a_standard_name(tmp_path, isolated_catalogs):
    write_days(tmp_path / "days", range(2))
    catalog = isolated_catalogs / "bare.yaml"
    assert command(tmp_path, f"--catalog={catalog}", "--name=daily") == 0
    sources.read.cache_clear()
    meta = sources.resolve("bare:daily").metadata
    assert meta["axes"]["T"] == "time"
    sources.read.cache_clear()


def test_the_command_says_why_and_exits_2(tmp_path, capsys):
    write_days(tmp_path / "days", range(1))
    assert command(tmp_path, *catalog_args(tmp_path / "c.yaml")) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no file has 1 of the days: 2012-01-02" in captured.err
    assert_nothing_written(tmp_path)


def test_a_catalog_that_exists_is_an_error_before_anything_is_read(tmp_path, capsys):
    catalog = tmp_path / "c.yaml"
    catalog.write_text("keep")
    assert command(tmp_path, *catalog_args(catalog)) == 2
    assert "nothing is overwritten" in capsys.readouterr().err
    assert catalog.read_text() == "keep"
    assert not (tmp_path / "joined.nc").exists()


@pytest.mark.parametrize(
    ("catalog", "out", "why"),
    [
        ("made.yml", "joined.nc", "--catalog must end in .yaml"),
        ("joined.nc", "joined.nc", "--catalog must end in .yaml"),
        ("made.yaml", "joined.nc4", "--out must end in .nc"),
    ],
)
def test_a_name_nobody_could_read_is_refused_first(tmp_path, capsys, catalog, out, why):
    # said before anything is read: there is no folder of days at all
    with pytest.raises(SystemExit) as exc:
        command(tmp_path, *catalog_args(tmp_path / catalog), f"--out={tmp_path / out}")
    assert exc.value.code == 2
    assert why in capsys.readouterr().err
    assert_nothing_written(tmp_path)


def test_a_catalog_name_with_a_space_is_refused_first(tmp_path, capsys):
    assert command(tmp_path, *catalog_args(tmp_path / "two words.yaml")) == 2
    assert "two words" in capsys.readouterr().err
    assert_nothing_written(tmp_path)


def test_any_output_name_will_do_without_a_catalog(tmp_path):
    write_days(tmp_path / "days", range(2))
    assert command(tmp_path, f"--out={tmp_path / 'joined.nc4'}") == 0


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_a_catalog_that_cannot_be_written_leaves_neither_file(
    tmp_path, capsys, monkeypatch, error
):
    write_days(tmp_path / "days", range(2))

    def fail(cat, path):
        path.write_text("half")
        raise error("disk full")

    monkeypatch.setattr(build, "save", fail)
    assert command(tmp_path, *catalog_args(tmp_path / "c.yaml")) == 2
    assert "disk full" in capsys.readouterr().err
    assert_nothing_written(tmp_path)


def test_a_source_that_cannot_be_probed_gets_no_catalog(tmp_path, monkeypatch):
    """``add_source`` only warns, and keeps an entry that says nothing."""
    write_days(tmp_path / "days", range(2))

    def fail(*args, **kwargs):
        raise OSError("cannot open")

    monkeypatch.setattr(build, "_probe", fail)
    with pytest.warns(UserWarning):
        assert command(tmp_path, *catalog_args(tmp_path / "c.yaml")) == 2
    assert_nothing_written(tmp_path)


@pytest.mark.parametrize("probe_fails", [False, True])
def test_a_catalog_made_while_joining_is_left_alone(tmp_path, monkeypatch, probe_fails):
    write_days(tmp_path / "days", range(2))
    catalog = tmp_path / "c.yaml"
    real = daily_files._read_day

    def read(path, variable):  # someone else writes it during the join
        catalog.write_text("keep")
        return real(path, variable)

    def fail(*args, **kwargs):
        raise OSError("cannot open")

    monkeypatch.setattr(daily_files, "_read_day", read)
    if probe_fails:
        monkeypatch.setattr(build, "_probe", fail)
        with pytest.warns(UserWarning):
            assert command(tmp_path, *catalog_args(catalog)) == 2
    else:
        assert command(tmp_path, *catalog_args(catalog)) == 2
    assert catalog.read_text() == "keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c.yaml", "days"]


def test_a_relative_output_is_cataloged_by_its_whole_path(
    tmp_path, monkeypatch, isolated_catalogs
):
    write_days(tmp_path / "days", range(2))
    monkeypatch.chdir(tmp_path)
    catalog = isolated_catalogs / "relative.yaml"
    status = main(
        [
            "days",
            "--variable=sst",
            "--first=2012-01-01",
            "--last=2012-01-02",
            "--out=joined.nc",
            f"--catalog={catalog}",
            "--name=daily",
        ]
    )
    assert status == 0
    monkeypatch.chdir(tmp_path / "days")
    sources.read.cache_clear()
    assert om.read("relative:daily")["time"].size == 2
    sources.read.cache_clear()


@pytest.mark.parametrize(
    "extra",
    [["--catalog=c.yaml"], ["--name=daily"], ["--title=t"], ["--nonsense"]],
)
def test_a_wrong_command_line_is_argparses_2(tmp_path, extra):
    with pytest.raises(SystemExit) as exc:
        command(tmp_path, *extra)
    assert exc.value.code == 2
    assert not os.listdir(tmp_path)
