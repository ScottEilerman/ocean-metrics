"""Region checks: ``salinity``, ``salinity_minimum`` and ``sst`` over a mask file's or a table's cells.

The runs here are small synthetic ROMS files (3 levels, a 3 x 4 grid with one land cell)
read through a catalog, with a local daily SST product registered in the same way a site
registers its own.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest
import xarray as xr
import yaml

from ocean_metrics import build, region_checks, sources
from ocean_metrics.checks import UNEVALUATED
from ocean_metrics.region_checks import (
    _outline,
    salinity,
    salinity_beside,
    salinity_minimum,
    sst,
)
from ocean_metrics.run_reading import Run
from ocean_metrics.suites.run import run_suite

NS, NY, NX = 3, 3, 4
H, HC = 100.0, 20.0
LAND = (0, 0)
DAY = 86400.0
EPOCH = np.datetime64("2000-01-01")
SIGMA_W = np.linspace(-1.0, 0.0, NS + 1)
CS_W = (np.exp(2.0 * SIGMA_W) - np.exp(-2.0)) / (1.0 - np.exp(-2.0)) - 1.0


def _days_since_epoch(date: str) -> float:
    return float((np.datetime64(date) - EPOCH) / np.timedelta64(1, "D"))


def _per_record(value, i):
    return value(i) if callable(value) else value


def write_run(
    path,
    days,
    salt=34.0,
    temp=20.0,
    zeta=0.0,
    lon0=200.0,
    vtransform=2,
    pn=None,
    stamp="window",
    fmt="NETCDF4",
    omit=(),
):
    """Write one record per entry of ``days`` (the date a daily window starts).

    ``salt``, ``temp`` and ``zeta`` are a scalar, an array of the field's shape, or a
    function of the record number returning one. ``stamp="window"`` writes the
    averaging windows (so a record is stamped at its center); a number writes no windows
    and stamps ``ocean_time`` that many days after a window's start (1.0 is its end).
    ``fmt`` is the netCDF format (``NETCDF3_64BIT_DATA`` is CDF5, which is not stored in
    chunks); ``omit`` names variables to leave out.
    """
    rho = ("eta_rho", "xi_rho")
    begins = np.array([_days_since_epoch(d) * DAY for d in days])
    n = len(days)
    with netCDF4.Dataset(path, "w", format=fmt) as nc:
        nc.createDimension("time", None)
        nc.createDimension("s_rho", NS)
        nc.createDimension("s_w", NS + 1)
        nc.createDimension("eta_rho", NY)
        nc.createDimension("xi_rho", NX)
        nc.hc, nc.theta_s, nc.theta_b = HC, 6.0, 3.0
        nc.Vtransform = vtransform
        lon, lat = np.meshgrid(lon0 + np.arange(NX), 10.0 + np.arange(NY))
        mask = np.ones((NY, NX))
        mask[LAND] = 0.0
        for name, value in (
            ("lon_rho", lon),
            ("lat_rho", lat),
            ("h", np.full((NY, NX), H)),
            ("mask_rho", mask),
            ("angle", np.zeros((NY, NX))),
            ("pm", np.full((NY, NX), 1 / 5000.0)),
            ("pn", np.full((NY, NX), 1 / 5000.0) if pn is None else pn),
        ):
            nc.createVariable(name, "f8", rho)[:] = value
        sigma_r = (SIGMA_W[1:] + SIGMA_W[:-1]) / 2
        cs_r = (CS_W[1:] + CS_W[:-1]) / 2
        nc.createVariable("sigma_r", "f8", ("s_rho",))[:] = sigma_r
        nc.createVariable("Cs_r", "f8", ("s_rho",))[:] = cs_r
        for name, value in (("sigma_w", SIGMA_W), ("Cs_w", CS_W)):
            if name not in omit:
                nc.createVariable(name, "f8", ("s_w",))[:] = value
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        if stamp == "window":
            t[:] = begins + DAY
            for name, values in (
                ("avg_begin_time", begins),
                ("avg_end_time", begins + DAY),
            ):
                var = nc.createVariable(name, "f8", ("time",))
                var.units = "second"
                var[:] = values
        else:
            t[:] = begins + stamp * DAY
        for name, value, shape in (
            ("salt", salt, (NS, NY, NX)),
            ("temp", temp, (NS, NY, NX)),
            ("zeta", zeta, (NY, NX)),
        ):
            if name in omit:
                continue
            var = nc.createVariable(
                name, "f8", ("time", *(("s_rho",) if len(shape) == 3 else ()), *rho)
            )
            var[:] = np.stack(
                [np.broadcast_to(_per_record(value, i), shape) for i in range(n)]
            )
    return path


def write_obs(
    path,
    days,
    field,
    lon=(200.5, 202.5),
    lat=(10.5, 12.5),
    nz=1,
    time_units="days since 2000-01-01 00:00:00",
    fmt="NETCDF4",
):
    """Write a daily SST product: ``field(i)`` is day ``i``'s ``(len(lat), len(lon))``.

    ``nz`` is the length of the ``zlev`` axis, ``time_units`` the units of ``time`` (none
    if ``None``) and ``fmt`` the netCDF format.
    """
    with netCDF4.Dataset(path, "w", format=fmt) as nc:
        nc.createDimension("time", None)
        nc.createDimension("zlev", nz)
        nc.createDimension("latitude", len(lat))
        nc.createDimension("longitude", len(lon))
        t = nc.createVariable("time", "f8", ("time",))
        if time_units:
            t.units = time_units
        t.standard_name = "time"
        t[:] = [_days_since_epoch(d) for d in days]
        for name, values, std in (
            ("latitude", lat, "latitude"),
            ("longitude", lon, "longitude"),
        ):
            var = nc.createVariable(name, "f8", (name,))
            var.standard_name = std
            var.units = f"degrees_{'north' if name == 'latitude' else 'east'}"
            var[:] = values
        var = nc.createVariable(
            "sst", "f4", ("time", "zlev", "latitude", "longitude"), fill_value=-999.0
        )
        var.standard_name = "sea_surface_temperature"
        var.units = "degree_C"
        arr = np.ma.masked_invalid(
            np.stack(
                [
                    np.broadcast_to(
                        np.asarray(field(i), float), (nz, len(lat), len(lon))
                    )
                    for i in range(len(days))
                ]
            )
        )
        var[:] = arr
    return path


def write_mask(path, selected, name="mask", shape=(NY, NX), flip_coords=None):
    """Write a 0/1 mask of ``shape`` with ``1`` at the ``(row, col)`` of ``selected``.

    ``flip_coords`` adds the grid's ``lon_rho`` and ``lat_rho`` to the file, reversed
    along ``0`` (rows) or ``1`` (columns) if that is given as ``"rows"``/``"columns"``,
    as they are for ``"none"``.
    """
    mask = np.zeros(shape)
    for r, c in selected:
        mask[r, c] = 1.0
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("y", shape[0])
        nc.createDimension("x", shape[1])
        nc.createVariable(name, "f8", ("y", "x"))[:] = mask
        if flip_coords:
            lon, lat = np.meshgrid(
                200.0 + np.arange(shape[1]), 10.0 + np.arange(shape[0])
            )
            axis = {"rows": 0, "columns": 1}.get(flip_coords)
            for coord, value in (("lon_rho", lon), ("lat_rho", lat)):
                nc.createVariable(coord, "f8", ("y", "x"))[:] = (
                    value if axis is None else np.flip(value, axis)
                )
    return path


@pytest.fixture
def register(isolated_catalogs):
    """Return ``register(path) -> source name`` for a file in its own catalog."""
    counter = iter(range(1000))

    def add(path):
        name = f"src{next(counter)}"
        cat = build.new_catalog(title="region")
        build.add_source(cat, name, str(path))
        build.save(cat, isolated_catalogs / f"reg{name}.yaml")
        sources.read.cache_clear()
        return f"reg{name}:{name}"

    yield add
    sources.read.cache_clear()


ROW1 = [(1, 0), (1, 1), (1, 2), (1, 3)]
ALL_WET = [(r, c) for r in range(NY) for c in range(NX)]


def region(tmp_path, cells=ROW1, **kw):
    return write_mask(tmp_path / "region.nc", cells, **kw)


def by_id(records):
    out = {}
    for r in records:
        out.setdefault(r.id, []).append(r)
    return out


# -- the region mask ----------------------------------------------------------------------


def test_a_mask_of_another_shape_raises_naming_both_shapes(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"]))
    mask = write_mask(tmp_path / "m.nc", [(0, 0)], shape=(NY + 1, NX))
    with pytest.raises(ValueError, match=r"\(4, 4\).*\(3, 4\)"):
        salinity(name, mask)


def test_a_mask_with_no_wet_cell_raises(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"]))
    with pytest.raises(ValueError, match="selects no wet cell"):
        salinity(name, write_mask(tmp_path / "m.nc", [LAND]))


def test_a_missing_mask_variable_raises_naming_it(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"]))
    with pytest.raises(ValueError, match="'region'"):
        salinity(name, region(tmp_path), mask_variable="region")


def test_a_mask_file_that_is_not_whole_raises(tmp_path, register):
    """Read as it is, a truncated netCDF-3 mask is a smaller region."""
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"]))
    with xr.open_dataset(region(tmp_path, ALL_WET)) as ds:
        ds.load().to_netcdf(tmp_path / "m.nc", format="NETCDF3_64BIT")
    mask = tmp_path / "m.nc"
    assert salinity(name, mask)[0].value is not None
    data = mask.read_bytes()
    mask.write_bytes(data[: -8 * NX])
    with xr.open_dataset(mask) as ds:
        assert 0 < ds["mask"].values.sum() < NY * NX
    with pytest.raises(ValueError, match="region mask .* cannot be read: truncated"):
        salinity(name, mask)
    mask.write_bytes(b"")
    with pytest.raises(ValueError, match="region mask .* cannot be read: empty"):
        salinity(name, mask)
    mask.unlink()
    with pytest.raises(FileNotFoundError):
        salinity(name, mask)


def test_a_mask_variable_is_read_by_its_name(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"]))
    mask = region(tmp_path, name="area")
    assert salinity(name, mask, mask_variable="area")[0].value == pytest.approx(34.0)


def test_a_mask_that_is_not_zero_and_one_raises(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"]))
    path = tmp_path / "labels.nc"
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("y", NY)
        nc.createDimension("x", NX)
        nc.createVariable("mask", "f8", ("y", "x"))[:] = np.full((NY, NX), 2.0)
    with pytest.raises(ValueError, match="only 0 and 1"):
        salinity(name, path)


def test_land_the_mask_selects_is_ignored(tmp_path, register):
    name = register(
        write_run(tmp_path / "run.nc", ["2012-01-01"], salt=np.full((NS, NY, NX), 34.0))
    )
    land_salt = np.full((NS, NY, NX), 34.0)
    land_salt[:, 0, 0] = 1e30  # a fill on land would poison the mean if read
    name2 = register(write_run(tmp_path / "run2.nc", ["2012-01-01"], salt=land_salt))
    only = write_mask(tmp_path / "a.nc", [(1, 1)])
    with_land = write_mask(tmp_path / "b.nc", [(1, 1), LAND])
    a = salinity(name, only)[0].value
    b = salinity(name2, with_land)[0].value
    assert a == b == pytest.approx(34.0)


# -- salinity.level -----------------------------------------------------------------------


def test_the_level_weights_by_thickness_from_zeta_and_by_area(tmp_path, register):
    salt = np.full((NS, NY, NX), 0.0)
    salt[:, 1, 1] = 34.0
    salt[:, 1, 2] = 35.0
    zeta = np.zeros((NY, NX))
    zeta[1, 2] = 10.0
    pn = np.full((NY, NX), 1 / 5000.0)
    pn[1, 2] = 1 / 10000.0  # twice the area
    name = register(
        write_run(tmp_path / "run.nc", ["2012-01-01"], salt=salt, zeta=zeta, pn=pn)
    )
    mask = write_mask(tmp_path / "m.nc", [(1, 1), (1, 2)])
    got = by_id(salinity(name, mask))["salinity.level"][0]
    # columns of 100 m and 110 m, the second twice as wide
    assert got.value == pytest.approx((34 * 100 + 35 * 110 * 2) / (100 + 110 * 2))
    assert got.level is None
    assert got.when == "2012-01-01T12:00:00"


def test_the_level_is_that_of_the_last_record(tmp_path, register):
    name = register(
        write_run(
            tmp_path / "run.nc", ["2012-01-01", "2012-01-02"], salt=lambda i: 34.0 + i
        )
    )
    assert salinity(name, region(tmp_path))[0].value == pytest.approx(35.0)


def test_the_levels_are_averaged_by_thickness(tmp_path, register):
    salt = np.zeros((NS, NY, NX))
    for k, v in enumerate((30.0, 34.0, 38.0)):
        salt[k] = v
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"], salt=salt))
    mask = write_mask(tmp_path / "m.nc", [(1, 1)])
    from tests.test_release_checks import DZ

    expected = (salt[:, 1, 1] * DZ).sum() / DZ.sum()
    assert salinity(name, mask)[0].value == pytest.approx(expected)


def test_a_non_finite_salt_in_the_region_raises_but_outside_it_does_not(
    tmp_path, register
):
    salt = np.full((NS, NY, NX), 34.0)
    salt[1, 2, 3] = np.nan
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"], salt=salt))
    with pytest.raises(ValueError, match="not finite"):
        salinity(name, write_mask(tmp_path / "a.nc", [(2, 3)]))
    assert salinity(name, write_mask(tmp_path / "b.nc", [(1, 1)]))[0].value == 34.0


def test_another_vtransform_raises(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"], vtransform=1))
    with pytest.raises(ValueError, match="Vtransform"):
        salinity(name, region(tmp_path))


# -- salinity.rise ------------------------------------------------------------------------


def two_records(tmp_path, register, gap, a=34.0, b=34.5):
    from datetime import date, timedelta

    second = (date(2012, 1, 1) + timedelta(days=gap)).isoformat()
    return register(
        write_run(
            tmp_path / f"run{gap}.nc",
            ["2012-01-01", second],
            salt=lambda i: (a, b)[i],
        )
    )


@pytest.mark.parametrize("gap", [27, 30, 32])
def test_the_rise_is_the_last_mean_minus_the_first(tmp_path, register, gap):
    name = two_records(tmp_path, register, gap)
    rise = by_id(salinity(name, region(tmp_path)))["salinity.rise"][0]
    assert rise.value == pytest.approx(0.5)
    assert rise.level is None


@pytest.mark.parametrize("gap, span", [(1, 1), (26, 26), (33, 0), (100, 0)])
def test_a_span_under_27_days_leaves_the_rise_unevaluated(
    tmp_path, register, gap, span
):
    # a record more than 32 days back is not used: with two records only the last is
    # within 32 days of it
    name = two_records(tmp_path, register, gap)
    rise = by_id(salinity(name, region(tmp_path)))["salinity.rise"][0]
    assert rise.level == UNEVALUATED
    assert rise.value is None
    assert f"is {span:.1f} days before it" in rise.message


@pytest.mark.parametrize(
    ("gap", "cause"), [(1, "not_due"), (26, "not_due"), (33, None), (100, None)]
)
def test_the_rise_is_not_due_only_while_the_whole_source_is_short(
    tmp_path, register, gap, cause
):
    name = two_records(tmp_path, register, gap)
    rise = by_id(salinity(name, region(tmp_path)))["salinity.rise"][0]
    assert rise.cause == cause


def test_a_year_of_daily_records_gives_the_rise_of_its_last_month(tmp_path, register):
    from datetime import date, timedelta

    days = [(date(2012, 1, 1) + timedelta(d)).isoformat() for d in range(365)]
    name = register(
        write_run(tmp_path / "year.nc", days, salt=lambda i: 30.0 + i / 100)
    )
    rise = by_id(salinity(name, region(tmp_path)))["salinity.rise"][0]
    # the earliest record within 32 days of the last (record 364) is record 332
    assert rise.value == pytest.approx(0.32)
    assert rise.when == f"{days[332]}T12:00:00/{days[364]}T12:00:00"


def test_a_twenty_day_source_leaves_the_rise_unevaluated(tmp_path, register):
    from datetime import date, timedelta

    days = [(date(2012, 1, 1) + timedelta(d)).isoformat() for d in range(21)]
    name = register(write_run(tmp_path / "short.nc", days))
    rise = by_id(salinity(name, region(tmp_path)))["salinity.rise"][0]
    assert rise.level == UNEVALUATED
    assert "20.0 days before it" in rise.message


def test_one_record_leaves_the_rise_unevaluated(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"]))
    got = by_id(salinity(name, region(tmp_path)))
    assert got["salinity.rise"][0].level == UNEVALUATED
    assert got["salinity.level"][0].value == pytest.approx(34.0)


def test_only_the_records_a_value_needs_are_read(tmp_path, register, monkeypatch):
    name = register(
        write_run(
            tmp_path / "run.nc",
            ["2012-01-01", "2012-01-16", "2012-01-31"],
            salt=lambda i: 34.0 + i,
        )
    )
    read = []
    original = Run.read

    def spy(self, native, record, level=None):
        if native == "salt":
            read.append(record)
        return original(self, native, record, level)

    monkeypatch.setattr(Run, "read", spy)
    got = by_id(salinity(name, region(tmp_path)))
    assert sorted(read) == [0, 2]
    assert got["salinity.rise"][0].value == pytest.approx(2.0)


# -- salinity.drift_year ------------------------------------------------------------------


def drift_run(tmp_path, register, days, means):
    return register(write_run(tmp_path / "drift.nc", days, salt=lambda i: means[i]))


@pytest.mark.parametrize(
    ("second", "pair"),
    [("2012-12-26", True), ("2012-12-31", True), ("2013-01-05", True),
     ("2012-12-25", False), ("2013-01-06", False)],
)  # fmt: skip
def test_a_year_apart_means_360_to_370_days(tmp_path, register, second, pair):
    name = drift_run(tmp_path, register, ["2012-01-01", second], [34.0, 35.5])
    got = by_id(salinity(name, region(tmp_path)))["salinity.drift_year"][0]
    if pair:
        assert got.value == pytest.approx(1.5)
        assert got.level is None
    else:
        assert got.value is None
        assert got.level == "info"


def test_the_drift_is_the_largest_over_all_pairs(tmp_path, register):
    days = ["2012-01-01", "2012-01-11", "2012-12-31", "2013-01-10"]
    name = drift_run(tmp_path, register, days, [34.0, 34.2, 35.0, 33.0])
    got = by_id(salinity(name, region(tmp_path)))["salinity.drift_year"][0]
    # (0, 2) is 365 days apart: 1.0; (1, 3) is 365 days apart: 1.2
    assert got.value == pytest.approx(1.2)
    assert got.when == "2012-01-11T12:00:00/2013-01-10T12:00:00"


def test_a_decrease_counts_as_drift(tmp_path, register):
    name = drift_run(tmp_path, register, ["2012-01-01", "2012-12-31"], [35.0, 34.0])
    got = by_id(salinity(name, region(tmp_path)))["salinity.drift_year"][0]
    assert got.value == pytest.approx(1.0)


def test_a_monthly_source_has_no_yearly_pair_and_that_is_info(tmp_path, register):
    days = [f"2012-{m:02d}-01" for m in range(1, 13)]
    name = drift_run(tmp_path, register, days, [34.0] * 12)
    got = by_id(salinity(name, region(tmp_path)))["salinity.drift_year"][0]
    assert (got.level, got.value) == ("info", None)


# -- salinity_minimum ---------------------------------------------------------------------


def _fresh(*spots):
    """Return a salt of 34 with ``value`` at each ``(record, layer, row, col, value)``."""

    def salt(i):
        out = np.full((NS, NY, NX), 34.0)
        for record, layer, row, col, value in spots:
            if record == i:
                out[layer, row, col] = value
        return out

    return salt


THREE_DAYS = ["2012-01-01", "2012-01-02", "2012-01-03"]


def test_the_minimum_is_found_in_any_record_with_its_cell_and_time(tmp_path, register):
    salt = _fresh((0, 2, 1, 3, 20.0), (1, 2, 1, 2, 8.0), (2, 2, 1, 0, 12.0))
    name = register(write_run(tmp_path / "run.nc", THREE_DAYS, salt=salt))
    got = by_id(salinity_minimum(name, region(tmp_path)))
    assert set(got) == {"salinity.min_surface", "salinity.min"}
    for records in got.values():
        (record,) = records
        assert record.value == 8.0
        assert record.when == "2012-01-02T12:00:00"
        assert record.where == {"lon": 202.0, "lat": 11.0}
        assert record.level is None
        assert "row 1, column 2 (counted from 0)" in record.message
        assert "3 records and 4 wet cells" in record.message


def test_a_minimum_below_the_surface_is_only_in_the_all_layer_record(
    tmp_path, register
):
    salt = _fresh((0, 1, 1, 1, 5.0), (0, 2, 1, 2, 9.0))
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"], salt=salt))
    got = by_id(salinity_minimum(name, region(tmp_path)))
    surface, anywhere = got["salinity.min_surface"][0], got["salinity.min"][0]
    assert (surface.value, surface.where["lon"]) == (9.0, 202.0)
    assert (anywhere.value, anywhere.where["lon"]) == (5.0, 201.0)
    assert "layer 2 of 3" in anywhere.message
    assert "layer" not in surface.message


def test_the_first_record_and_lowest_layer_of_equal_minima_is_named(tmp_path, register):
    salt = _fresh((1, 2, 1, 2, 8.0), (1, 0, 1, 3, 8.0), (2, 0, 1, 1, 8.0))
    name = register(write_run(tmp_path / "run.nc", THREE_DAYS, salt=salt))
    got = by_id(salinity_minimum(name, region(tmp_path)))
    surface, anywhere = got["salinity.min_surface"][0], got["salinity.min"][0]
    assert (surface.when, surface.where["lon"]) == ("2012-01-02T12:00:00", 202.0)
    assert (anywhere.when, anywhere.where["lon"]) == ("2012-01-02T12:00:00", 203.0)
    assert "layer 1 of 3" in anywhere.message


def test_a_minimum_just_under_a_round_number_is_not_rounded_to_it(tmp_path, register):
    salt = _fresh((0, 2, 1, 1, 9.99996))
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"], salt=salt))
    assert "salinity is 9.99996," in salinity_minimum(name, region(tmp_path))[0].message


def test_lower_salinity_outside_the_region_or_on_its_land_does_not_count(
    tmp_path, register
):
    salt = _fresh((0, 2, 2, 2, 1.0), (0, 2, *LAND, 0.0), (0, 2, 1, 1, 10.0))
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"], salt=salt))
    mask = region(tmp_path, cells=[*ROW1, LAND])
    assert [r.value for r in salinity_minimum(name, mask)] == [10.0, 10.0]


@pytest.mark.parametrize("bad", [np.nan, 1e33])
def test_an_unusable_salt_in_any_record_raises_naming_the_record(
    tmp_path, register, bad
):
    # below the surface, and in a record that does not hold the minimum
    salt = _fresh((0, 2, 1, 1, 10.0), (1, 0, 1, 1, bad))
    name = register(write_run(tmp_path / "run.nc", THREE_DAYS, salt=salt))
    with pytest.raises(ValueError, match="not finite.*2012-01-02"):
        salinity_minimum(name, region(tmp_path))
    elsewhere = write_mask(tmp_path / "b.nc", [(2, 2)])
    assert salinity_minimum(name, elsewhere)[0].value == 34.0


def test_the_minimum_of_a_restart_needs_no_free_surface_or_vertical_grid(
    tmp_path, register
):
    # an instantaneous record, stamped at its own time
    salt = _fresh((0, 2, 1, 1, 7.5))
    path = write_run(
        tmp_path / "rst.nc",
        ["2012-01-31"],
        salt=salt,
        stamp=1.0,
        omit=("sigma_w", "Cs_w", "zeta"),
    )
    got = salinity_minimum(register(path), region(tmp_path))
    assert [(r.value, r.when) for r in got] == [(7.5, "2012-02-01T00:00:00")] * 2


# -- sst ----------------------------------------------------------------------------------

JAN = ["2012-01-01", "2012-01-02"]
# the model's top layer is the last; the other layers must not be read
TOP = np.stack(
    [np.full((NY, NX), 99.0)] * 2 + [np.tile([20.0, 22.0, 24.0, 28.0], (NY, 1))]
)


def sst_case(tmp_path, register, days=JAN, obs_field=None, obs_days=None, **kw):
    model = register(write_run(tmp_path / "run.nc", days, temp=TOP, **kw))
    obs = register(
        write_obs(
            tmp_path / "obs.nc",
            days if obs_days is None else obs_days,
            obs_field or (lambda i: np.array([[20.0, 29.0], [0.0, 0.0]])),
        )
    )
    return model, obs


def test_observations_with_no_records_raise(tmp_path, register):
    model, _ = sst_case(tmp_path, register)
    with xr.open_dataset(tmp_path / "obs.nc", decode_times=False) as ds:
        ds.isel(time=slice(0)).to_netcdf(tmp_path / "none.nc")
    obs = register(tmp_path / "none.nc")
    with pytest.raises(ValueError, match="observation source .* has no records"):
        sst(model, obs, region(tmp_path), min_days=2)


def test_bias_and_rmse_are_the_hand_computed_ones(tmp_path, register):
    # region: row 1; obs cell (0, 0) holds model cells 20 and 22, cell (0, 1) holds
    # 24 and 28. Day 2 has no datum in cell (0, 1).
    def field(i):
        return (
            np.array([[20.0, 29.0], [0.0, 0.0]])
            if i == 0
            else np.array([[22.0, np.nan], [0.0, 0.0]])
        )

    model, obs = sst_case(tmp_path, register, obs_field=field)
    got = by_id(sst(model, obs, region(tmp_path), min_days=2))
    # cell 0: model 21, obs (20 + 22) / 2 = 21; cell 1: model 26, obs 29 (one day)
    bias, rmse = got["sst.bias"][0], got["sst.rmse"][0]
    assert bias.value == pytest.approx(-1.5)
    assert rmse.value == pytest.approx(np.sqrt(4.5))
    assert bias.when == rmse.when == "2012-01"
    assert bias.level is None
    assert got["sst.error_two_months"][0].level == "info"


def test_cells_are_averaged_unweighted_within_an_obs_cell(tmp_path, register):
    model, obs = sst_case(tmp_path, register)
    # three cells in obs cell (0, 0) (columns 0, 1 and, with lon 201, ...), one in (0, 1)
    mask = write_mask(tmp_path / "m.nc", [(1, 0), (1, 1), (1, 3)])
    got = by_id(sst(model, obs, mask, min_days=2))
    # obs cell 0: (20 + 22) / 2 = 21 vs 20: +1; obs cell 1: 28 vs 29: -1
    assert got["sst.bias"][0].value == pytest.approx(0.0)
    assert got["sst.rmse"][0].value == pytest.approx(1.0)


def test_only_the_top_layer_counts(tmp_path, register):
    model, obs = sst_case(tmp_path, register)
    got = by_id(sst(model, obs, region(tmp_path), min_days=2))
    assert abs(got["sst.bias"][0].value) < 10  # 99 would be read from another layer


@pytest.mark.parametrize("stamp", [0.5, 1.0])
def test_a_record_stamped_at_its_center_or_end_is_its_own_day(
    tmp_path, register, stamp
):
    model, obs = sst_case(tmp_path, register, stamp=stamp)
    got = by_id(sst(model, obs, region(tmp_path), min_days=2))
    assert got["sst.bias"][0].value is not None
    assert got["sst.bias"][0].when == "2012-01"


def test_a_stamp_at_the_start_of_the_next_month_belongs_to_the_last_day(
    tmp_path, register
):
    days = ["2012-01-31", "2012-02-01"]
    model, obs = sst_case(tmp_path, register, days=days, stamp=1.0)
    got = by_id(sst(model, obs, region(tmp_path), min_days=1))
    assert [r.when for r in got["sst.bias"]] == ["2012-01", "2012-02"]


@pytest.mark.parametrize("lon_obs", [(200.5, 202.5), (-159.5, -157.5)])
def test_longitudes_wrap_between_the_conventions(tmp_path, register, lon_obs):
    model = register(write_run(tmp_path / "run.nc", JAN, temp=TOP))
    obs = register(
        write_obs(
            tmp_path / "obs.nc", JAN, lambda i: [[20.0, 29.0], [0.0, 0.0]], lon=lon_obs
        )
    )
    got = by_id(sst(model, obs, region(tmp_path), min_days=2))
    assert got["sst.bias"][0].value == pytest.approx(-1.0)


def test_a_model_in_minus_180_to_180_meets_an_obs_in_0_to_360(tmp_path, register):
    model = register(write_run(tmp_path / "run.nc", JAN, temp=TOP, lon0=-160.0))
    obs = register(
        write_obs(tmp_path / "obs.nc", JAN, lambda i: [[20.0, 29.0], [0.0, 0.0]])
    )
    got = by_id(sst(model, obs, region(tmp_path), min_days=2))
    assert got["sst.bias"][0].value == pytest.approx(-1.0)


def test_a_region_cell_outside_the_obs_grid_raises(tmp_path, register):
    model = register(write_run(tmp_path / "run.nc", JAN, temp=TOP))
    obs = register(
        write_obs(
            tmp_path / "obs.nc",
            JAN,
            lambda i: [[20.0, 29.0], [0.0, 0.0]],
            lon=(206.5, 208.5),
        )
    )
    with pytest.raises(ValueError, match="outside the longitude range"):
        sst(model, obs, region(tmp_path), min_days=2)


def test_a_region_cell_north_of_the_obs_grid_raises(tmp_path, register):
    model = register(write_run(tmp_path / "run.nc", JAN, temp=TOP))
    obs = register(
        write_obs(
            tmp_path / "obs.nc",
            JAN,
            lambda i: [[20.0, 29.0], [0.0, 0.0]],
            lat=(20.5, 22.5),
        )
    )
    with pytest.raises(ValueError, match="outside the latitude range"):
        sst(model, obs, region(tmp_path), min_days=2)


def test_a_month_with_too_few_matched_days_is_unevaluated_with_the_count(
    tmp_path, register
):
    model, obs = sst_case(tmp_path, register)
    got = by_id(sst(model, obs, region(tmp_path)))  # min_days is 28
    for check_id in ("sst.bias", "sst.rmse"):
        (r,) = got[check_id]
        assert (r.level, r.value, r.when) == (UNEVALUATED, None, "2012-01")
        assert "2 matched days" in r.message
        assert "28" in r.message


def test_min_days_is_the_fewest_matched_days(tmp_path, register):
    model, obs = sst_case(tmp_path, register)
    ok = by_id(sst(model, obs, region(tmp_path), min_days=2))
    assert ok["sst.bias"][0].value is not None
    few = by_id(sst(model, obs, region(tmp_path), min_days=3))
    assert few["sst.bias"][0].level == UNEVALUATED


def test_only_days_the_obs_have_are_matched(tmp_path, register):
    model, obs = sst_case(tmp_path, register, obs_days=["2012-01-01", "2012-02-10"])
    got = by_id(sst(model, obs, region(tmp_path), min_days=1))
    assert "1 days" in got["sst.bias"][0].message


def test_no_matched_day_leaves_both_unevaluated(tmp_path, register):
    model, obs = sst_case(tmp_path, register, obs_days=["2013-05-01", "2013-05-02"])
    got = by_id(sst(model, obs, region(tmp_path), min_days=1))
    for check_id in ("sst.bias", "sst.rmse"):
        (r,) = got[check_id]
        assert (r.level, r.value, r.when) == (UNEVALUATED, None, None)
        assert r.cause is None  # an observation gap or a wrong file
    assert got["sst.error_two_months"][0].level == "info"


def test_a_month_with_no_obs_data_in_the_region_is_unevaluated(tmp_path, register):
    model, obs = sst_case(
        tmp_path,
        register,
        obs_field=lambda i: np.full((2, 2), np.nan),
    )
    got = by_id(sst(model, obs, region(tmp_path), min_days=1))
    assert got["sst.bias"][0].level == UNEVALUATED
    assert "no model day" in got["sst.bias"][0].message


def test_the_error_of_two_months_is_the_smaller_of_the_two(tmp_path, register):
    days = ["2012-01-01", "2012-01-02", "2012-02-01", "2012-02-02", "2012-03-01"]

    # model cell 0 is 21 and cell 1 is 26: a constant obs of 20 and 29 is +1 and -3;
    # the obs is shifted by 2 K in February
    def field(i):
        shift = 2.0 if days[i].startswith("2012-02") else 0.0
        return [[20.0 + shift, 29.0 + shift], [0.0, 0.0]]

    model, obs = sst_case(tmp_path, register, days=days, obs_field=field)
    got = by_id(sst(model, obs, region(tmp_path), min_days=2))
    bias = {r.when: r.value for r in got["sst.bias"]}
    rmse = {r.when: r.value for r in got["sst.rmse"]}
    assert bias["2012-01"] == pytest.approx(-1.0)
    assert rmse["2012-01"] == pytest.approx(np.sqrt(5.0))
    assert bias["2012-02"] == pytest.approx(-3.0)
    assert rmse["2012-02"] == pytest.approx(np.sqrt(13.0))
    assert bias["2012-03"] is None  # one day only: unevaluated
    (pair,) = got["sst.error_two_months"]
    assert pair.when == "2012-01/2012-02"
    assert pair.value == pytest.approx(np.sqrt(5.0))
    assert pair.level is None


def test_non_consecutive_months_are_no_pair(tmp_path, register):
    days = ["2012-01-01", "2012-03-01"]
    model, obs = sst_case(tmp_path, register, days=days)
    got = by_id(sst(model, obs, region(tmp_path), min_days=1))
    assert [r.level for r in got["sst.bias"]] == [None, None]
    (pair,) = got["sst.error_two_months"]
    assert (pair.level, pair.value) == ("info", None)


def test_a_non_finite_model_sst_in_the_region_raises(tmp_path, register):
    temp = TOP.copy()
    temp[-1, 1, 2] = np.nan
    model = register(write_run(tmp_path / "run.nc", JAN, temp=temp))
    obs = register(write_obs(tmp_path / "obs.nc", JAN, lambda i: [[20, 29], [0, 0]]))
    with pytest.raises(ValueError, match="not finite"):
        sst(model, obs, region(tmp_path), min_days=2)
    # outside the region it is ignored
    mask = write_mask(tmp_path / "m2.nc", [(1, 0), (1, 1)])
    assert sst(model, obs, mask, min_days=2)[0].value == pytest.approx(1.0)


def test_two_model_records_on_one_day_raise(tmp_path, register):
    model, obs = sst_case(
        tmp_path,
        register,
        days=["2012-01-01T00:00", "2012-01-01T06:00"],
        obs_days=["2012-01-01"],
        stamp=0.5,
    )
    with pytest.raises(ValueError, match="source .*both fall on 2012-01-01"):
        sst(model, obs, region(tmp_path), min_days=1)


def test_min_days_below_one_raises(tmp_path, register):
    model, obs = sst_case(tmp_path, register)
    with pytest.raises(ValueError, match="min_days"):
        sst(model, obs, region(tmp_path), min_days=0)


def test_an_obs_source_without_sst_raises(tmp_path, register):
    model, _ = sst_case(tmp_path, register)
    other = register(write_run(tmp_path / "other.nc", JAN))
    with pytest.raises(ValueError, match="has no sea_surface_temperature"):
        sst(model, other, region(tmp_path), min_days=1)


def test_sst_checks_the_mask_too(tmp_path, register):
    model, obs = sst_case(tmp_path, register)
    with pytest.raises(ValueError, match="selects no wet cell"):
        sst(model, obs, write_mask(tmp_path / "m.nc", [LAND]))
    with pytest.raises(ValueError, match="shape"):
        sst(model, obs, write_mask(tmp_path / "m2.nc", [(0, 0)], shape=(2, 2)))


# -- the matched days count only days with data -------------------------------------------


def test_days_with_no_obs_data_in_the_region_are_not_matched(tmp_path, register):
    days = [f"2012-01-{d:02d}" for d in range(1, 32)]
    model, obs = sst_case(
        tmp_path,
        register,
        days=days,
        obs_field=lambda i: (
            np.array([[20.0, 29.0], [0.0, 0.0]]) if i == 0 else np.full((2, 2), np.nan)
        ),
    )
    got = by_id(sst(model, obs, region(tmp_path)))
    assert [r.level for r in got["sst.bias"]] == [UNEVALUATED]
    assert "1 matched days" in got["sst.bias"][0].message
    # with the default min_days, one day of data is what it takes to evaluate
    (bias,) = by_id(sst(model, obs, region(tmp_path), min_days=1))["sst.bias"]
    # model 21 and 26 against 20 and 29: +1 and -3
    assert bias.value == pytest.approx(-1.0)
    assert "1 days" in bias.message


def test_an_obs_value_at_the_fill_floor_is_not_data(tmp_path, register):
    # an undeclared fill (not the file's _FillValue) of 1e36 in one obs cell
    model, obs = sst_case(
        tmp_path,
        register,
        obs_field=lambda i: np.array([[20.0, 1e36], [0.0, 0.0]]),
    )
    got = by_id(sst(model, obs, region(tmp_path), min_days=2))
    assert got["sst.bias"][0].value == pytest.approx(1.0)  # model 21 against 20
    assert got["sst.rmse"][0].value == pytest.approx(1.0)


def test_a_descending_latitude_axis_gives_the_same_result(tmp_path, register):
    model = register(write_run(tmp_path / "run.nc", JAN, temp=TOP))
    obs = register(
        write_obs(
            tmp_path / "obs.nc",
            JAN,
            lambda i: np.array([[0.0, 0.0], [20.0, 29.0]]),  # north first
            lat=(12.5, 10.5),
        )
    )
    got = by_id(sst(model, obs, region(tmp_path), min_days=2))
    assert got["sst.bias"][0].value == pytest.approx(-1.0)
    assert got["sst.rmse"][0].value == pytest.approx(np.sqrt(5.0))


# -- raises -------------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["salinity", "sst"])
def test_record_times_that_do_not_increase_raise(tmp_path, register, which):
    days = ["2012-01-02", "2012-01-01"]
    model = register(write_run(tmp_path / "run.nc", days, temp=TOP))
    obs = register(
        write_obs(tmp_path / "obs.nc", sorted(days), lambda i: np.ones((2, 2)))
    )
    with pytest.raises(ValueError, match="record times do not increase"):
        if which == "salinity":
            salinity(model, region(tmp_path))
        else:
            sst(model, obs, region(tmp_path), min_days=1)


def test_a_layer_grid_without_sigma_w_raises(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"], omit=("sigma_w",)))
    with pytest.raises(ValueError, match="no sigma_w and Cs_w"):
        salinity(name, region(tmp_path))


def edit_axes(catalogs, name, **axes):
    """Change the ``axes`` metadata of the registered source ``name``."""
    import yaml

    path = catalogs / f"reg{name.split(':')[1]}.yaml"
    doc = yaml.safe_load(path.read_text())
    entry = doc["entries"][name.split(":")[1]]["metadata"]
    for key, value in axes.items():
        if value is None:
            entry["axes"].pop(key)
        else:
            entry["axes"][key] = value
    path.write_text(yaml.safe_dump(doc))
    sources.read.cache_clear()


@pytest.mark.parametrize("axis", ["T", "X", "Y"])
def test_an_obs_source_that_states_no_axis_raises(
    tmp_path, register, isolated_catalogs, axis
):
    model, obs = sst_case(tmp_path, register)
    edit_axes(isolated_catalogs, obs, **{axis: None})
    with pytest.raises(ValueError, match=rf"states no \['{axis}'\] axes"):
        sst(model, obs, region(tmp_path), min_days=1)


def test_an_obs_axis_that_is_not_a_dimension_of_the_sst_raises(
    tmp_path, register, isolated_catalogs
):
    model, obs = sst_case(tmp_path, register)
    edit_axes(isolated_catalogs, obs, Y="zlev_other")
    with pytest.raises(ValueError, match="with no 'zlev_other'"):
        sst(model, obs, region(tmp_path), min_days=1)


def test_an_obs_with_several_values_on_an_extra_axis_raises(tmp_path, register):
    model = register(write_run(tmp_path / "run.nc", JAN, temp=TOP))
    obs = register(write_obs(tmp_path / "obs.nc", JAN, lambda i: np.ones((2, 2)), nz=2))
    with pytest.raises(ValueError, match="2 values along 'zlev', not 1"):
        sst(model, obs, region(tmp_path), min_days=1)


def test_an_obs_time_axis_that_is_not_a_time_raises(tmp_path, register):
    model = register(write_run(tmp_path / "run.nc", JAN, temp=TOP))
    obs = register(
        write_obs(tmp_path / "obs.nc", JAN, lambda i: np.ones((2, 2)), time_units=None)
    )
    with pytest.raises(ValueError, match="'time' is not a time axis: it has no units"):
        sst(model, obs, region(tmp_path), min_days=1)


def test_an_obs_whose_time_changed_after_the_build_says_what_is_wrong(
    tmp_path, register
):
    model = register(write_run(tmp_path / "run.nc", JAN, temp=TOP))
    path = write_obs(tmp_path / "obs.nc", JAN, lambda i: np.ones((2, 2)))
    obs = register(path)
    with xr.open_dataset(path, decode_times=False) as ds:
        built = ds.load()

    def check(edited, why):
        path.unlink()  # the build may still hold it open
        edited.to_netcdf(path)
        sources.read.cache_clear()
        with pytest.raises(ValueError, match=f"'time' is not a time axis: {why}"):
            sst(model, obs, region(tmp_path), min_days=1)

    time = built["time"]
    noleap = time.assign_attrs(calendar="noleap")
    check(built.assign_coords(time=noleap), "its dates are in the 'noleap' calendar")
    check(built.drop_vars("time"), "the source has no variable of that name")
    # what a remote server that fails while sending the attributes leaves
    with pytest.warns(
        UserWarning, match="dates start at 2012-01-01, but its time axis"
    ):
        check(built.assign_coords(time=time.drop_attrs()), "it has no units")


# -- the mask's orientation ---------------------------------------------------------------


def test_a_mask_whose_coordinates_are_the_grids_is_accepted(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"]))
    mask = write_mask(tmp_path / "m.nc", ROW1, flip_coords="none")
    assert salinity(name, mask)[0].value == pytest.approx(34.0)


@pytest.mark.parametrize("flip", ["rows", "columns"])
def test_a_flipped_mask_raises_naming_the_largest_difference(tmp_path, register, flip):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"]))
    mask = write_mask(tmp_path / "m.nc", ROW1, flip_coords=flip)
    with pytest.raises(ValueError, match="flipped.*|largest difference"):
        salinity(name, mask)
    with pytest.raises(ValueError, match=r"largest difference (2|3) degrees"):
        salinity(name, mask)


# -- bounded reads ------------------------------------------------------------------------


@pytest.fixture
def fetched(monkeypatch):
    """Return ``{variable: values the netCDF backend fetched}``, counted."""
    from xarray.backends import netCDF4_

    counts: dict[str, int] = {}
    original = netCDF4_.NetCDF4ArrayWrapper._getitem

    def spy(self, key):
        out = original(self, key)
        counts[self.variable_name] = counts.get(self.variable_name, 0) + np.size(out)
        return out

    monkeypatch.setattr(netCDF4_.NetCDF4ArrayWrapper, "_getitem", spy)
    return counts


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF3_64BIT_DATA"])
def test_salinity_fetches_the_records_it_needs_and_no_more(
    tmp_path, register, fetched, fmt
):
    days = [f"2012-01-{d:02d}" for d in range(1, 32)]
    name = register(write_run(tmp_path / "run.nc", days, fmt=fmt))
    fetched.clear()
    salinity(name, region(tmp_path))
    # the first and last records, each of NS * NY * NX values, however the file is stored
    assert fetched["salt"] == 2 * NS * NY * NX


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF3_64BIT_DATA"])
def test_sst_fetches_the_top_layer_of_each_matched_day_and_the_regions_obs(
    tmp_path, register, fetched, fmt
):
    days = [f"2012-01-{d:02d}" for d in range(1, 32)]
    model = register(write_run(tmp_path / "run.nc", days, temp=TOP, fmt=fmt))
    # an obs grid far larger than the region's cells (lon 200 to 203, lat 11)
    lon = tuple(200.5 + 2 * k for k in range(8))
    lat = tuple(10.5 + 2 * k for k in range(6))
    obs = register(
        write_obs(
            tmp_path / "obs.nc",
            days,
            lambda i: np.full((len(lat), len(lon)), 20.0),
            lon=lon,
            lat=lat,
            fmt=fmt,
        )
    )
    fetched.clear()
    got = by_id(sst(model, obs, region(tmp_path)))
    assert got["sst.bias"][0].value is not None
    assert fetched["temp"] == 31 * NY * NX  # one layer of each day
    # the region's two obs cells (one row) over the month, not the 8 x 6 grid
    assert fetched["sst"] == 31 * 2


@pytest.mark.parametrize(
    ("days", "causes"),
    [
        # January ended on its last day, February is still filling
        (["2012-01-31", "2012-02-01"], {"2012-01": None, "2012-02": "not_due"}),
        (["2012-01-05", "2012-01-31"], {"2012-01": None}),
        (["2012-01-05"], {"2012-01": "not_due"}),
        # the days left could make up 20, but a day so far is lost
        (["2012-01-02", "2012-01-04"], {"2012-01": None}),
        (["2012-01-31", "2012-02-02"], {"2012-01": None, "2012-02": None}),
        # 1 matched day and the 16 left cannot make up 20
        (["2012-01-15"], {"2012-01": None}),
        # an earlier month that is short stays short
        (["2012-01-05", "2012-02-29"], {"2012-01": None, "2012-02": None}),
    ],
)
def test_a_short_month_is_not_due_only_while_the_source_fills_it(
    tmp_path, register, days, causes
):
    model, obs = sst_case(tmp_path, register, days=days)
    got = by_id(sst(model, obs, region(tmp_path), min_days=20))
    assert {r.when: r.cause for r in got["sst.bias"]} == causes


# -- a region table instead of a mask file ------------------------------------------------


def write_table(path, **regions):
    """Write a region table with the named shapes."""
    listed = [{"name": name, **shape} for name, shape in regions.items()]
    path.write_text(yaml.safe_dump({"source": "made up", "regions": listed}))
    return path


# the cells of write_run's grid (longitudes 200 to 203, latitudes 10 to 12)
ROW1_SHAPE = {"lat": [10.5, 11.5]}
LAND_SHAPE = {"lon": [199.5, 200.5], "lat": [9.5, 10.5]}
# rows 0 and 1, written in -180 to 180: as ROW1 where row 0 is left out
SOUTH_SHAPE = {"lat": [9.5, 11.5], "lon": [-160.5, -156.5]}


def table_and_mask(tmp_path):
    """Return the same region (row 1) as a mask file and as a table."""
    path = write_table(tmp_path / "table.yaml", row_1=ROW1_SHAPE, land=LAND_SHAPE)
    return region(tmp_path), path


def assert_same_but_named(from_mask, from_table, name):
    assert len(from_mask) == len(from_table) > 0
    for mask, named in zip(from_mask, from_table, strict=True):
        assert named.id == f"{mask.id}.{name}"
        assert named.message == f"region {name}: {mask.message}"
        assert named.model_dump(exclude={"id", "message"}) == mask.model_dump(
            exclude={"id", "message"}
        )


def varied(i):
    """Return a salt that differs from cell to cell, level to level and record."""
    return 30.0 + i + np.arange(NS * NY * NX).reshape(NS, NY, NX) / 100


@pytest.mark.parametrize("check", [salinity, salinity_minimum])
def test_a_table_gives_the_masks_salinity_under_the_regions_name(
    tmp_path, register, check
):
    days = ["2012-01-01", "2012-01-31"]
    name = register(write_run(tmp_path / "run.nc", days, salt=varied))
    mask, listed = table_and_mask(tmp_path)
    from_mask = check(name, mask)
    assert all(r.id.count(".") == 1 for r in from_mask)
    assert_same_but_named(from_mask, check(name, listed, "row_1"), "row_1")


def test_a_table_gives_the_masks_sst_under_the_regions_name(tmp_path, register):
    days = ["2012-01-01", "2012-01-02", "2012-02-01", "2012-02-02", "2012-03-01"]
    model, obs = sst_case(tmp_path, register, days=days)
    mask, listed = table_and_mask(tmp_path)
    from_mask = sst(model, obs, mask, min_days=2)
    assert {r.id for r in from_mask} == {
        "sst.bias",
        "sst.rmse",
        "sst.error_two_months",
    }
    assert_same_but_named(
        from_mask, sst(model, obs, listed, "row_1", min_days=2), "row_1"
    )


def test_the_records_of_a_source_with_no_observed_day_are_named_too(tmp_path, register):
    model, obs = sst_case(tmp_path, register, obs_days=["2013-05-01", "2013-05-02"])
    _, listed = table_and_mask(tmp_path)
    got = sst(model, obs, listed, "row_1")
    assert [r.id for r in got] == [
        "sst.bias.row_1",
        "sst.rmse.row_1",
        "sst.error_two_months.row_1",
    ]


def test_a_table_is_told_by_either_ending_and_its_longitudes_wrap(tmp_path, register):
    name = register(write_run(tmp_path / "run.nc", ["2012-01-01"], salt=varied))
    listed = write_table(tmp_path / "table.yml", south=SOUTH_SHAPE)
    cells = [(0, 1), (0, 2), (0, 3), *ROW1]
    assert (
        salinity_minimum(name, listed, "south")[1].value
        == salinity_minimum(name, region(tmp_path, cells))[1].value
    )


@pytest.mark.parametrize("check", ["salinity", "salinity_minimum", "sst"])
def test_a_table_region_that_is_unknown_or_dry_raises(tmp_path, register, check):
    model, obs = sst_case(tmp_path, register)
    _, listed = table_and_mask(tmp_path)

    def call(*args):
        if check == "sst":
            return sst(model, obs, *args)
        return {"salinity": salinity, "salinity_minimum": salinity_minimum}[check](
            model, *args
        )

    unknown = r"region table .*table\.yaml' has no region 'mask'.*'row_1', 'land'"
    with pytest.raises(ValueError, match=unknown):
        call(listed)  # the default mask_variable is not a name in the table
    with pytest.raises(ValueError, match="region 'land' has no wet cell"):
        call(listed, "land")


@pytest.mark.parametrize(
    ("case", "verdict"),
    [
        ("pass", "info"),  # the yearly drift does not apply to a month: info
        ("report", "report"),
        ("stop", "stop"),
        ("one_record", UNEVALUATED),
    ],
)
def test_a_suite_with_one_page_for_each_region(tmp_path, register, case, verdict):
    # the rise of each region: row 1 is "south", row 2 "north"
    south, north = {"pass": (0, 0), "report": (0, 2), "stop": (0.5, 0)}.get(
        case, (0, 0)
    )

    def salt(i):
        out = np.full((NS, NY, NX), 34.0)
        out[:, 1] += i * south
        out[:, 2] += i * north
        return out

    days = ["2012-01-01", "2012-01-31"][: 1 if case == "one_record" else 2]
    name = register(write_run(tmp_path / "run.nc", days, salt=salt))
    write_table(tmp_path / "table.yaml", south=ROW1_SHAPE, north={"lat": [11.5, 12.5]})
    limits = {
        "salinity.level.*": {"report": {"above": 40}},
        "salinity.rise.*": {"report": {"above": 1}},
        "salinity.rise.south": {"stop": {"above": 0.25}},
    }
    for entry in limits.values():
        entry["basis"] = "made up"
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": limits}))
    args = {
        "source": name,
        "region_mask": str(tmp_path / "table.yaml"),
        "mask_variable": "{region}",
    }
    page = {
        "title": "Salinity of {region}",
        "for_each": {"region": ["south", "north"]},
        "check": {"call": "ocean_metrics.region_checks:salinity", "args": args},
    }
    suite = tmp_path / "suite.yaml"
    doc = {"name": "regions", "output_dir": str(tmp_path / "out")}
    doc |= {"limits": "limits.yaml", "pages": [page]}
    suite.write_text(yaml.safe_dump(doc))
    result = run_suite(suite)
    records = {r["id"]: r for r in json.loads(result.checks_file.read_text())["checks"]}
    assert result.verdict == verdict
    assert len(records) == 6
    if case == "one_record":
        assert records["salinity.rise.south"]["cause"] == "not_due"
    else:
        assert records["salinity.rise.south"]["limit"]["name"] == "salinity.rise.south"
    if case == "pass":
        rises = [records[f"salinity.rise.{r}"]["level"] for r in ("south", "north")]
        assert rises == ["pass", "pass"]
    if case == "report":
        assert records["salinity.rise.north"]["level"] == "report"
        assert records["salinity.rise.north"]["limit"]["name"] == "salinity.rise.*"
    if case == "stop":
        assert records["salinity.rise.south"]["level"] == "stop"
        assert records["salinity.rise.north"]["level"] == "pass"


# -- salinity beside a reference product ----------------------------------------------------

#: The reference's depths: layers 0-15, 15-45 and 45-85 m.
DEPTHS = (5.0, 25.0, 65.0)
REF_LAT = (11.5, 10.5)  # north to south
REF_LON = (200.75, 202.25, 203.25)  # the last is east of the model's grid (to 203)
BESIDE_DAYS = ["2012-01-01", "2012-01-31", "2012-02-29", "2012-03-31"]
#: The model's zeta in column 2 and the reference's addition to its deepest layer.
ZETA = {
    "2012-01-01": 0.0,
    "2012-01-31": 100.0,
    "2012-02-29": 300.0,
    "2012-03-31": 200.0,
}
DEEP = {"2012-01-01": 0.0, "2012-01-31": 0.3, "2012-02-29": 0.1, "2012-03-31": 0.6}


def beside_model(tmp_path, register, days=BESIDE_DAYS, name="run.nc", lon0=-160.0):
    """A run in -180 to 180. Row 1 holds 34 in column 1 and 35 in columns 2 and 3."""
    salt = np.full((NS, NY, NX), 35.0)
    salt[:, 1, 1] = 34.0

    def zeta(i):
        out = np.zeros((NY, NX))
        out[1, 2] = ZETA.get(days[i], 0.0)
        return out

    path = write_run(tmp_path / name, days, salt=salt, zeta=zeta, lon0=lon0)
    return register(path) if register else path


def model_mean(day):
    """(34 * 100 + 35 * (100 + zeta) + 35 * 100) / (300 + zeta)."""
    return 35.0 - 100.0 / (300.0 + ZETA.get(day, 0.0))


def reference_field(day):
    """(3 depths, 2 latitudes, 3 longitudes) of a day."""
    out = np.empty((3, 2, 3))
    out[:] = np.array([34.0, 34.5, 36.0])[:, None, None]
    out[:, :, 1] += 1.0
    out[2] += DEEP.get(day, 0.0)
    out[:, :, 2] = 10.0 * (1 + DEEP.get(day, 0.0))  # outside the model's grid
    out[:, 1, 0] = np.nan  # land at 10.5 N, 200.75 E
    out[2, 0, 1] = np.nan  # shallower at 11.5 N, 202.25 E
    return out


def reference_mean(day):
    """Three columns: 11.5 N both (one without its deepest layer) and 10.5 N east."""
    c, d = np.cos(np.radians([11.5, 10.5]))
    deep = DEEP.get(day, 0.0)
    whole = 34.0 * 15 + 34.5 * 30 + (36.0 + deep) * 40  # 85 m
    top = 34.0 * 15 + 34.5 * 30  # 45 m
    total = c * whole + c * (top + 45) + d * (whole + 85)
    return total / (c * 85 + c * 45 + d * 85)


def write_reference(
    path,
    days=BESIDE_DAYS,
    field=reference_field,
    lon=REF_LON,
    lat=REF_LAT,
    depth=DEPTHS,
    positive="down",
    variable="sea_water_salinity",
):
    """Write a daily product with ``so`` on (time, depth, latitude, longitude)."""
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("depth", len(depth))
        nc.createDimension("latitude", len(lat))
        nc.createDimension("longitude", len(lon))
        t = nc.createVariable("time", "f8", ("time",))
        t.units, t.standard_name = "days since 2000-01-01 00:00:00", "time"
        t[:] = [_days_since_epoch(d) for d in days]
        z = nc.createVariable("depth", "f8", ("depth",))
        z.units, z.positive, z.axis, z.standard_name = "m", positive, "Z", "depth"
        z[:] = depth
        for name, values, units in (
            ("latitude", lat, "degrees_north"),
            ("longitude", lon, "degrees_east"),
        ):
            var = nc.createVariable(name, "f8", (name,))
            var.standard_name, var.units = name, units
            var[:] = values
        var = nc.createVariable(
            "so", "f8", ("time", "depth", "latitude", "longitude"), fill_value=-999.0
        )
        var.standard_name, var.units = variable, "1e-3"
        var[:] = np.ma.masked_invalid(np.stack([field(d) for d in days]))
    return path


def beside_table(tmp_path, **shapes):
    shapes = shapes or {"bay": {"lon": [200.5, 204], "lat": [10.25, 11.75]}}
    return write_table(tmp_path / "beside.yaml", **shapes)


def beside(tmp_path, register, days=BESIDE_DAYS, ref_days=BESIDE_DAYS, **ref):
    model = beside_model(tmp_path, register, days)
    product = register(write_reference(tmp_path / "ref.nc", ref_days, **ref))
    return salinity_beside(model, product, beside_table(tmp_path), "bay")


def by_month(records):
    """``{kind: {month: record}}`` of the records of region ``bay``."""
    out = {}
    for r in records:
        kind = r.id.removeprefix("salinity.").removesuffix(".bay")
        out.setdefault(kind, {})[r.when] = r
    return out


def states(records):
    """``{kind: [level or cause of each month]}``."""
    return {
        kind: [r.cause or r.level for _, r in sorted(months.items())]
        for kind, months in by_month(records).items()
    }


def change(start, end):
    return model_mean(end) - model_mean(start)


def ref_change(start, end):
    return reference_mean(end) - reference_mean(start)


def test_three_months_beside_the_reference_add_up_to_the_sum(tmp_path, register):
    got = beside(tmp_path, register)
    assert [r.id for r in got[:4]] == [
        "salinity.change.bay",
        "salinity.reference_change.bay",
        "salinity.change_beside.bay",
        "salinity.change_beside_sum.bay",
    ]
    months = by_month(got)
    assert len(got) == 12
    ends = BESIDE_DAYS
    for i, month in enumerate(["2012-01", "2012-02", "2012-03"]):
        ours = change(ends[i], ends[i + 1])
        theirs = ref_change(ends[i], ends[i + 1])
        assert months["change"][month].value == pytest.approx(ours)
        assert months["reference_change"][month].value == pytest.approx(theirs)
        assert months["change_beside"][month].value == pytest.approx(ours - theirs)
        total = months["change_beside_sum"][month]
        assert total.value == pytest.approx(
            change(ends[0], ends[i + 1]) - ref_change(ends[0], ends[i + 1])
        )
        assert total.value == pytest.approx(
            sum(
                months["change_beside"][m].value
                for m in sorted(months["change"])[: i + 1]
            )
        )
        assert total.level is None
        assert {months[k][month].level for k in ("change", "reference_change")} == {
            "info"
        }
    assert months["change"]["2012-01"].value == pytest.approx(1 / 3 - 1 / 4)
    message = months["change_beside_sum"]["2012-02"].message
    assert message.startswith("region bay: since 2012-01-01")
    for said in (
        f"{model_mean(ends[0]):.6g} to {model_mean(ends[2]):.6g} on 2012-02-29",
        "(3 wet cells)",
        f"{reference_mean(ends[0]):.6g} to {reference_mean(ends[2]):.6g}",
        "(3 columns of cells)",
    ):
        assert said in message


def test_depths_counted_upward_are_the_same_depths(tmp_path, register):
    up = beside(tmp_path, register, depth=[-z for z in DEPTHS], positive="up")
    assert by_month(up)["reference_change"]["2012-01"].value == pytest.approx(
        ref_change("2012-01-01", "2012-01-31")
    )


def test_depths_that_do_not_increase_raise(tmp_path, register):
    with pytest.raises(ValueError, match="depths must increase"):
        beside(tmp_path, register, depth=(5.0, 65.0, 25.0))


def test_a_reference_without_salinity_raises(tmp_path, register):
    with pytest.raises(ValueError, match="has no sea_water_salinity"):
        beside(tmp_path, register, variable="something_else")


def test_a_source_that_starts_within_a_month(tmp_path, register):
    days = ["2012-01-15", "2012-01-31", "2012-02-29"]
    got = by_month(beside(tmp_path, register, days, ref_days=days))
    assert list(got["change"]) == ["2012-01", "2012-02"]
    assert got["change"]["2012-01"].value == pytest.approx(change(days[0], days[1]))
    assert "2012-01-15 to 2012-01-31" in got["change"]["2012-01"].message
    assert got["change_beside_sum"]["2012-02"].message.startswith(
        "region bay: since 2012-01-15"
    )


def test_a_source_that_starts_on_a_months_end_begins_with_the_next(tmp_path, register):
    days = ["2012-01-31", "2012-02-29"]
    got = by_month(beside(tmp_path, register, days, ref_days=days))
    assert list(got["change"]) == ["2012-02"]
    assert got["change"]["2012-02"].value == pytest.approx(change(*days))
    model = beside_model(tmp_path, register, ["2012-01-31"], name="one.nc")
    product = register(write_reference(tmp_path / "one-ref.nc"))
    one = salinity_beside(model, product, beside_table(tmp_path), "bay")
    assert [(r.when, r.cause) for r in one] == [("2012-02", "not_due")] * 4


def test_a_source_that_ends_within_a_month_is_not_due(tmp_path, register):
    days = ["2012-01-01", "2012-01-31", "2012-02-10"]
    got = beside(tmp_path, register, days)
    assert states(got) == {
        kind: ["info", "not_due"]
        for kind in ("change", "reference_change", "change_beside")
    } | {"change_beside_sum": [None, "not_due"]}
    assert "ends within 2012-02" in by_month(got)["change"]["2012-02"].message


def test_a_missing_last_day_is_a_fault_and_the_sum_goes_on(tmp_path, register):
    days = ["2012-01-01", "2012-01-31", "2012-03-01", "2012-03-31"]
    got = beside(tmp_path, register, days)
    months = by_month(got)
    for kind in months:
        assert months[kind]["2012-02"].cause == "fault"
        assert "no 2012-02-29" in months[kind]["2012-02"].message
    for kind in ("change", "reference_change", "change_beside"):
        assert months[kind]["2012-03"].cause == "fault"
        assert "no 2012-02-29" in months[kind]["2012-03"].message
    assert months["change_beside_sum"]["2012-03"].value == pytest.approx(
        change("2012-01-01", "2012-03-31") - ref_change("2012-01-01", "2012-03-31")
    )


def test_a_day_the_reference_lacks_takes_the_records_that_need_it(tmp_path, register):
    got = beside(
        tmp_path, register, ref_days=["2012-01-01", "2012-02-29", "2012-03-31"]
    )
    s = states(got)
    assert s["change"] == ["info"] * 3
    assert s["reference_change"] == ["fault", "fault", "info"]
    assert s["change_beside"] == ["fault", "fault", "info"]
    assert [r.value is None for r in by_month(got)["change_beside_sum"].values()] == [
        True,
        False,
        False,
    ]
    assert "has no 2012-01-31" in by_month(got)["change_beside"]["2012-02"].message


def test_without_the_first_day_no_sum_can_be_had(tmp_path, register):
    got = beside(tmp_path, register, ref_days=BESIDE_DAYS[1:])
    s = states(got)
    assert s["change_beside_sum"] == ["fault"] * 3
    assert s["change_beside"] == ["fault", "info", "info"]


@pytest.mark.parametrize("change_of_cells", ["lost", "gained"])
def test_a_cell_with_a_value_on_one_day_only_is_a_fault(
    tmp_path, register, change_of_cells
):
    def field(day):
        out = reference_field(day)
        if day == "2012-01-31":
            if change_of_cells == "lost":
                out[0, 0, 0] = np.nan
            else:
                out[0, 1, 0] = 34.0
        return out

    got = beside(tmp_path, register, field=field)
    assert states(got)["reference_change"] == ["fault", "fault", "info"]
    message = by_month(got)["reference_change"]["2012-01"].message
    assert "1 cell(s)" in message and "2012-01-31" in message


def test_a_day_without_a_value_is_a_fault(tmp_path, register):
    def field(day):
        empty = day == "2012-01-31"
        return np.full((3, 2, 3), np.nan) if empty else reference_field(day)

    got = beside(tmp_path, register, field=field)
    assert states(got)["reference_change"] == ["fault", "fault", "info"]


@pytest.mark.parametrize(
    "shape",
    [
        {"lon": [200.9, 201.1], "lat": [10.9, 11.1]},  # no center of the product
        {"lon": [203.0, 204.0]},  # only outside the model's grid
        {"lon": [200.5, 201.5], "lat": [10.25, 10.75]},  # only the product's land
    ],
)
def test_a_region_without_a_reference_cell(tmp_path, register, shape):
    # the model has a cell of each of these regions: rows 0 to 2, columns 1 and 3
    model = beside_model(tmp_path, register, [*BESIDE_DAYS, "2012-04-10"])
    product = register(write_reference(tmp_path / "ref.nc"))
    lon = shape["lon"]
    wide = {"lon": lon, "lat": shape.get("lat", [9.5, 12.5])}
    if lon == [200.5, 201.5]:  # the model's cell at 11 N too
        wide = {"polygon": [[200.5, 10.25], [201.5, 10.25], [201.5, 11.25]]}
        wide["polygon"] += [[200.9, 11.25], [200.9, 10.75], [200.5, 10.75]]
    table = beside_table(tmp_path, bay=wide)
    got = salinity_beside(model, product, table, "bay")
    s = states(got)
    assert s["change"] == ["info"] * 3 + ["not_due"]
    for kind in ("reference_change", "change_beside", "change_beside_sum"):
        assert s[kind] == ["fault"] * 4
    message = by_month(got)["change_beside_sum"]["2012-01"].message
    assert "region bay has no cell in the reference" in message


def test_a_mask_file_is_refused(tmp_path, register):
    with pytest.raises(ValueError, match="must be a region table"):
        salinity_beside("no:such", "no:such", region(tmp_path))


def test_the_outline_keeps_every_point_of_a_long_side():
    lon, lat = np.meshgrid(np.linspace(0.0, 50.0, 501), [0.0, 1.0, 2.0])
    lat[0, 251] = 0.9  # a bend that a thinned side would cut off
    run = SimpleNamespace(ds={"lon": xr.DataArray(lon), "lat": xr.DataArray(lat)})
    assert 0.9 in _outline(run)[:, 1]


def test_two_segments_are_one_source(tmp_path, register, isolated_catalogs):
    paths = [
        beside_model(tmp_path, None, BESIDE_DAYS[:2], name="a.nc"),
        beside_model(tmp_path, None, BESIDE_DAYS[2:], name="b.nc"),
    ]
    cat = build.new_catalog(title="segments")
    build.add_source(
        cat,
        "seg",
        [str(p) for p in paths],
        reader_kwargs={
            "combine": "nested",
            "concat_dim": "time",
            "data_vars": "minimal",
            "coords": "minimal",
            "compat": "override",
        },
    )
    build.save(cat, isolated_catalogs / "segments.yaml")
    product = register(write_reference(tmp_path / "ref.nc"))
    got = salinity_beside("segments:seg", product, beside_table(tmp_path), "bay")
    assert by_month(got)["change"]["2012-02"].value == pytest.approx(
        change("2012-01-31", "2012-02-29")
    )
    assert states(got)["change_beside_sum"] == [None] * 3  # no limit here
    assert all(r.value is not None for r in got)


def test_only_the_days_and_the_box_that_are_needed_are_read(
    tmp_path, register, fetched
):
    days = ["2012-01-01", "2012-01-10", "2012-01-31", "2012-02-10"]
    model = beside_model(tmp_path, register, days)
    product = register(write_reference(tmp_path / "ref.nc", days))
    table = beside_table(tmp_path, bay={"lon": [200.5, 201.5], "lat": [10.9, 11.75]})
    fetched.clear()
    salinity_beside(model, product, table, "bay")
    assert fetched["so"] == 2 * len(DEPTHS)  # two days of one column
    assert fetched["salt"] == 2 * NS * NY * NX


@pytest.mark.parametrize(
    ("case", "verdict"),
    [("pass", "info"), ("report", "report"), ("missing", UNEVALUATED)],
)
def test_a_suite_judges_the_sum(tmp_path, register, case, verdict):
    model = beside_model(tmp_path, register, BESIDE_DAYS[:2])
    path = write_reference(tmp_path / "ref.nc", BESIDE_DAYS[:2])
    product = register(path)
    if case == "missing":
        path.unlink()
        sources.read.cache_clear()
    total = change(*BESIDE_DAYS[:2]) - ref_change(*BESIDE_DAYS[:2])
    bound = float(abs(total)) * (2.0 if case == "pass" else 0.5)
    limit = {"report": {"below": -bound, "above": bound}, "basis": "made up"}
    (tmp_path / "limits.yaml").write_text(
        yaml.safe_dump({"checks": {"salinity.change_beside_sum.*": limit}})
    )
    args = {
        "source": model,
        "reference": product,
        "region_mask": str(beside_table(tmp_path)),
        "mask_variable": "bay",
    }
    call = "ocean_metrics.region_checks:salinity_beside"
    page = {"title": "Beside", "check": {"call": call, "args": args}}
    suite = tmp_path / "suite.yaml"
    doc = {"name": "beside", "limits": "limits.yaml", "pages": [page]}
    doc["output_dir"] = str(tmp_path / "out")
    suite.write_text(yaml.safe_dump(doc))
    result = run_suite(suite)
    assert result.verdict == verdict
    records = json.loads(result.checks_file.read_text())["checks"]
    if case == "missing":
        assert {r["level"] for r in records} == {UNEVALUATED}
    else:
        judged = {r["id"]: r["level"] for r in records}
        assert judged["salinity.change_beside_sum.bay"] == (
            "pass" if case == "pass" else "report"
        )


def test_salinity_returns_these_records_whole(tmp_path, register):
    """The mean is shared with salinity_beside: the whole records, as before."""
    model = beside_model(tmp_path, register, BESIDE_DAYS[:2])
    got = [
        r.model_dump(exclude_defaults=True)
        for r in salinity(model, beside_table(tmp_path), "bay")
    ]
    rise = model_mean("2012-01-31") - model_mean("2012-01-01")
    base = {"source": model, "quantity": "salt"}
    assert got == [
        base
        | {
            "id": "salinity.level.bay",
            "message": "region bay: the region's volume-mean salinity is "
            f"{model_mean('2012-01-31'):.4g} at 2012-01-31T12:00:00",
            "value": pytest.approx(model_mean("2012-01-31")),
            "when": "2012-01-31T12:00:00",
        },
        base
        | {
            "id": "salinity.rise.bay",
            "message": f"region bay: the region's volume-mean salinity rose by {rise:.4g} "
            "over 30.0 days, 2012-01-01T12:00:00 to 2012-01-31T12:00:00",
            "value": pytest.approx(rise),
            "when": "2012-01-01T12:00:00/2012-01-31T12:00:00",
        },
        base
        | {
            "id": "salinity.drift_year.bay",
            "message": "region bay: no two records are 360 to 370 days apart: not "
            "applicable",
            "level": "info",
        },
    ]


def test_a_cell_in_the_box_of_the_outline_but_outside_the_ring_is_left_out(
    tmp_path, register
):
    """A slanted grid: its rows at 10, 11 and 12 N start at 200, 201 and 202 E."""
    days = BESIDE_DAYS[:2]
    path = beside_model(tmp_path, None, days, lon0=200.0)
    with netCDF4.Dataset(path, "r+") as nc:
        nc["lon_rho"][:] = nc["lon_rho"][:] + (nc["lat_rho"][:] - 10.0)

    def field(day):
        out = np.full((3, 2, 2), 34.0)
        out[:, :, 1] += DEEP[day]
        out[:, :, 0] = 10.0 * (1 + DEEP[day])  # west of the slanted side at 11.5 N
        return out

    product = register(
        write_reference(
            tmp_path / "ref.nc",
            days,
            field=field,
            lon=(200.75, 202.25),
            lat=(11.5, 14.0),
        )
    )
    table = beside_table(tmp_path, bay={"lon": [200.0, 206.0], "lat": [10.9, 11.75]})
    got = by_month(salinity_beside(register(path), product, table, "bay"))
    assert got["reference_change"]["2012-01"].value == pytest.approx(0.3)
    assert "(1 columns of cells)" in got["change_beside_sum"]["2012-01"].message


def test_a_product_stamped_at_noon_has_the_day_of_its_date(tmp_path, register):
    noon = [f"{d}T12" for d in BESIDE_DAYS]
    model = beside_model(tmp_path, register)
    path = write_reference(
        tmp_path / "ref.nc", noon, field=lambda d: reference_field(d[:10])
    )
    got = salinity_beside(model, register(path), beside_table(tmp_path), "bay")
    assert states(got)["reference_change"] == ["info"] * 3


def test_a_grid_of_one_row_has_no_outline():
    lon, lat = np.meshgrid([0.0, 1.0, 2.0], [0.0])
    run = SimpleNamespace(
        name="thin", ds={"lon": xr.DataArray(lon), "lat": xr.DataArray(lat)}
    )
    with pytest.raises(ValueError, match="'thin': its grid has no outline"):
        _outline(run)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_first_day_without_a_value_leaves_the_region_without_cells(
    tmp_path, register
):
    def field(day):
        empty = day == BESIDE_DAYS[0]
        return np.full((3, 2, 3), np.nan) if empty else reference_field(day)

    got = beside(tmp_path, register, field=field)
    assert states(got)["change_beside"] == ["fault"] * 3
    message = by_month(got)["change_beside"]["2012-02"].message
    assert "none has a value on 2012-01-01, the first day read" in message


# -- sst from means over several days ------------------------------------------------------

#: The model's top layer in the region's two observation cells: its cells averaged.
MODEL_CELLS = np.array([21.0, 26.0])


def tile(start, lengths):
    """Return ``(first day, days)`` windows of ``lengths`` that follow one another."""
    out, day = [], np.datetime64(start)
    for n in lengths:
        out.append((day, n))
        day += n
    return out


def month_tiles(month):
    """Return 5-day windows filling a month of early 2012, the last one the rest."""
    rest = {1: 6, 2: 4, 3: 6}[month]
    return tile(f"2012-{month:02d}-01", [5] * 5 + [rest])


def days_of(windows):
    return [str(start + k) for start, n in windows for k in range(n)]


def write_means(path, windows, temp, **kw):
    """Write a run with one record for each ``(first day, days)`` of ``windows``."""
    write_run(path, [str(start) for start, _ in windows], temp=temp, **kw)
    begins = np.array([_days_since_epoch(start) * DAY for start, _ in windows])
    ends = begins + DAY * np.array([n for _, n in windows])
    with netCDF4.Dataset(path, "a") as nc:
        nc["avg_begin_time"][:] = begins
        nc["avg_end_time"][:] = ends
        nc["ocean_time"][:] = (begins + ends) / 2
    return path


def warmer(k):
    """Return record ``k``'s temperature: ``TOP`` with its top layer ``k`` warmer."""
    return TOP + k * (np.arange(NS) == NS - 1)[:, None, None]


def daily_values(date):
    """Return the product's two cells of a date: both change from day to day."""
    d = _days_since_epoch(date) - _days_since_epoch("2012-01-01")
    return np.array([10.0 + 0.5 * d, 20.0 + 0.25 * d])


def means_case(tmp_path, register, windows, obs_days=None, values=daily_values):
    model = register(write_means(tmp_path / "run.nc", windows, warmer))
    obs_days = days_of(windows) if obs_days is None else obs_days
    obs = register(
        write_obs(
            tmp_path / "obs.nc",
            obs_days,
            lambda i: np.stack([values(obs_days[i]), np.zeros(2)]),
        )
    )
    return model, obs


def by_hand(windows, records, cells_valid=None):
    """Return ``(bias, rmse)`` of the windows ``records``, day by day."""
    diff, n = np.zeros(2), np.zeros(2)
    for k in records:
        start, days = windows[k]
        valid = np.ones(2, bool) if cells_valid is None else cells_valid(k)
        for j in range(days):
            diff += np.where(valid, MODEL_CELLS + k - daily_values(str(start + j)), 0)
            n += valid
    per_cell = diff / n
    return per_cell.mean(), np.sqrt((per_cell**2).mean())


def means(model, obs, mask, **kw):
    return by_id(sst(model, obs, mask, window_means=True, **kw))


def test_window_means_are_weighted_by_their_days(tmp_path, register):
    windows = tile("2012-01-01", [2, 3, 4, 5, 5, 5, 4, 3])
    model, obs = means_case(tmp_path, register, windows)
    got = means(model, obs, region(tmp_path), min_days=40)  # not used
    bias, rmse = by_hand(windows, range(len(windows)))
    (b,), (r,) = got["sst.bias"], got["sst.rmse"]
    assert b.value == pytest.approx(bias, abs=1e-12)
    assert r.value == pytest.approx(rmse, abs=1e-12)
    assert (b.when, b.level, r.level) == ("2012-01", None, "info")
    assert "2 observation cells, 8 windows and 31 days" in b.message
    assert r.message.startswith("rmse of window means of")
    assert "of window means" not in b.message


@pytest.mark.parametrize(
    ("first", "month"),
    [
        ("2012-01-29", 1),  # the middle is 31 January 00:00
        ("2012-01-31", 2),  # 2 February
        ("2012-01-30", 2),  # exactly 1 February 00:00
    ],
)
def test_a_window_over_a_months_end_belongs_to_its_middle(
    tmp_path, register, first, month
):
    before = int((np.datetime64(first) - np.datetime64("2012-01-01")).astype(int))
    after = 31 + 29 - before - 4
    lengths = [5] * (before // 5) + [before % 5] * bool(before % 5)
    k = len(lengths)  # the window over the month's end
    lengths += [4] + [5] * (after // 5) + [after % 5] * bool(after % 5)
    windows = tile("2012-01-01", lengths)
    model, obs = means_case(tmp_path, register, windows)
    got = means(model, obs, region(tmp_path))
    split = k + 1 if month == 1 else k
    for record, records in zip(
        got["sst.bias"], (range(split), range(split, len(windows))), strict=True
    ):
        assert record.value == pytest.approx(by_hand(windows, records)[0], abs=1e-12)
    assert [r.when for r in got["sst.bias"]] == ["2012-01", "2012-02"]
    (pair,) = got["sst.error_two_months"]
    assert (pair.when, pair.level) == ("2012-01/2012-02", "info")
    assert pair.value is not None
    assert "the error of window means of 2012-01" in pair.message


def test_windows_of_one_day_give_the_daily_values(tmp_path, register):
    days = days_of(tile("2012-01-01", [31, 29]))

    def values(date):
        out = daily_values(date)
        if date.endswith("7"):
            out[1] = np.nan  # a cell that some days lack
        return out

    windows = [(np.datetime64(d), 1) for d in days]
    model, obs = means_case(tmp_path, register, windows, values=values)
    mask = region(tmp_path)
    daily, got = by_id(sst(model, obs, mask)), means(model, obs, mask)
    assert list(got) == list(daily)
    for check_id, records in daily.items():
        assert [r.value for r in got[check_id]] == pytest.approx(
            [r.value for r in records], abs=1e-12
        )
        assert [r.when for r in got[check_id]] == [r.when for r in records]


def test_means_of_a_daily_run_give_its_bias(tmp_path, register):
    rng = np.random.default_rng(0)
    temp = rng.uniform(15, 25, (31, NS, NY, NX))
    product = rng.uniform(15, 25, (31, 2, 2)).astype("float32")
    days = days_of(tile("2012-01-01", [31]))
    obs = register(write_obs(tmp_path / "obs.nc", days, lambda i: product[i]))
    mask = region(tmp_path)
    daily = register(write_run(tmp_path / "daily.nc", days, temp=lambda i: temp[i]))
    lengths = [4, 5, 7, 2, 3, 5, 5]
    edges = np.cumsum([0, *lengths])
    windows = tile("2012-01-01", lengths)
    means_of = write_means(
        tmp_path / "means.nc",
        windows,
        lambda k: temp[edges[k] : edges[k + 1]].mean(axis=0),
    )
    want = by_id(sst(daily, obs, mask))
    got = means(register(means_of), obs, mask)
    for check_id in ("sst.bias", "sst.rmse"):
        assert got[check_id][0].value == pytest.approx(
            want[check_id][0].value, rel=0, abs=1e-10
        )


Q1 = [w for month in (1, 2, 3) for w in month_tiles(month)]  # six windows a month


@pytest.mark.parametrize(
    ("drop", "month", "count", "first", "cause"),
    [
        ([1], "2012-01", 5, "2012-01-06", None),
        ([0], "2012-01", 5, "2012-01-01", None),
        (range(6, 12), "2012-02", 29, "2012-02-01", None),
        ([16, 17], "2012-03", 11, "2012-03-21", "not_due"),
        ([13, 17], "2012-03", 11, "2012-03-06", None),
        # the source starts and ends within its month: its first days will not come
        ([0, *range(2, 18)], "2012-01", 26, "2012-01-01", None),
    ],
)
def test_a_month_with_a_window_missing_is_unevaluated(
    tmp_path, register, drop, month, count, first, cause
):
    windows = [w for k, w in enumerate(Q1) if k not in drop]
    model, obs = means_case(tmp_path, register, windows)
    got = means(model, obs, region(tmp_path), min_days=1)
    for check_id in ("sst.bias", "sst.rmse"):
        records = {r.when: r for r in got[check_id]}
        short = records.pop(month)
        assert (short.level, short.cause, short.value) == (UNEVALUATED, cause, None)
        assert f"{count} days of it are in no window" in short.message
        assert f"the first {first}" in short.message
        assert "not matched" not in short.message
        assert all(r.value is not None for r in records.values())
    if drop == range(6, 12):
        assert [r.when for r in got["sst.bias"]] == ["2012-01", "2012-02", "2012-03"]


@pytest.mark.parametrize("end", [6, 4])  # the whole month, or the source ends in it
def test_a_product_day_missing_in_a_window_leaves_the_month_unevaluated(
    tmp_path, register, end
):
    windows = month_tiles(1)[:end]
    obs_days = [d for d in days_of(windows) if d != "2012-01-08"]
    model, obs = means_case(tmp_path, register, windows, obs_days=obs_days)
    (bias,) = means(model, obs, region(tmp_path))["sst.bias"]
    assert (bias.level, bias.cause, bias.value) == (UNEVALUATED, None, None)
    lost = "1 of its windows are not matched with observations in"
    assert lost in bias.message
    assert "the first that of 2012-01-06 to 2012-01-10" in bias.message
    open_days = "11 days of it are in no window of the source, the first 2012-01-21"
    assert (open_days in bias.message) == (end == 4)
    assert ("in no window" in bias.message) == (end == 4)


def test_a_cell_counts_in_a_window_only_with_a_value_on_every_day(tmp_path, register):
    windows = month_tiles(1)

    def values(date):
        out = daily_values(date)
        if date == "2012-01-08":
            out[1] = np.nan
        return out

    model, obs = means_case(tmp_path, register, windows, values=values)
    got = means(model, obs, region(tmp_path))
    bias, rmse = by_hand(windows, range(6), lambda k: np.array([True, k != 1]))
    assert got["sst.bias"][0].value == pytest.approx(bias, abs=1e-12)
    assert got["sst.rmse"][0].value == pytest.approx(rmse, abs=1e-12)


def test_a_window_without_a_cell_of_the_region_is_not_matched(tmp_path, register):
    def values(date):
        return daily_values(date) * (np.nan if date == "2012-01-08" else 1)

    model, obs = means_case(tmp_path, register, month_tiles(1), values=values)
    (bias,) = means(model, obs, region(tmp_path))["sst.bias"]
    assert (bias.level, bias.value) == (UNEVALUATED, None)
    assert "1 of its windows are not matched" in bias.message
    assert "2012-01-06 to 2012-01-10" in bias.message


def test_no_matched_window_leaves_the_source_unevaluated(tmp_path, register):
    model, obs = means_case(
        tmp_path, register, month_tiles(1), obs_days=["2013-05-01", "2013-05-02"]
    )
    got = means(model, obs, region(tmp_path))
    for check_id in ("sst.bias", "sst.rmse"):
        (r,) = got[check_id]
        assert (r.level, r.cause, r.when) == (UNEVALUATED, None, None)
        assert "no window of the source has observations" in r.message


def test_a_month_that_no_window_has_its_middle_in_is_unevaluated(tmp_path, register):
    # 45 days from 1 January, then 60: all of February is covered, by neither's middle
    model, obs = means_case(tmp_path, register, tile("2012-01-01", [45, 60]))
    got = means(model, obs, region(tmp_path))
    records = {r.when: r for r in got["sst.bias"]}
    assert list(records) == ["2012-01", "2012-02", "2012-03"]
    feb = records["2012-02"]
    assert (feb.level, feb.cause, feb.value) == (UNEVALUATED, None, None)
    assert "no window of the source has its middle in 2012-02" in feb.message


def test_window_means_need_windows(tmp_path, register):
    model, obs = sst_case(tmp_path, register, stamp=0.5)
    with pytest.raises(ValueError, match="no averaging windows.*window_means"):
        sst(model, obs, region(tmp_path), window_means=True)


@pytest.mark.parametrize(
    ("begin_end", "match"),
    [
        ([(0.5, 1.5)], "2012-01-01T12:00:00 to 2012-01-02T12:00:00 does not start"),
        ([(0, 1.5)], "2012-01-01T00:00:00 to 2012-01-02T12:00:00 does not start"),
        ([(0, 1), (2, 2)], "2012-01-03T00:00:00 to 2012-01-03T00:00:00 has no length"),
        ([(0, 3), (2, 5)], "2012-01-03T00:00:00 to 2012-01-06T00:00:00 overlaps"),
        ([(0, 3), (0, 2)], "2012-01-01T00:00:00 to 2012-01-03T00:00:00 overlaps"),
        (
            [(3, 4), (0, 1)],
            "2012-01-01T00:00:00 to 2012-01-02T00:00:00 is out of order",
        ),
    ],
)
def test_a_window_that_cannot_be_used_raises_naming_it(
    tmp_path, register, begin_end, match
):
    path = write_means(
        tmp_path / "run.nc", tile("2012-01-01", [1] * len(begin_end)), TOP
    )
    with netCDF4.Dataset(path, "a") as nc:
        first = _days_since_epoch("2012-01-01")
        begins, ends = ((first + np.array(x)) * DAY for x in zip(*begin_end))
        nc["avg_begin_time"][:] = begins
        nc["avg_end_time"][:] = ends
    obs = register(write_obs(tmp_path / "obs.nc", JAN, lambda i: np.full((2, 2), 20.0)))
    with pytest.raises(ValueError, match=match):
        sst(register(path), obs, region(tmp_path), window_means=True)


def test_a_table_names_the_records_of_window_means(tmp_path, register):
    model, obs = means_case(tmp_path, register, month_tiles(1))
    listed = write_table(tmp_path / "table.yaml", row_1=ROW1_SHAPE)
    got = sst(model, obs, listed, "row_1", window_means=True)
    assert [r.id for r in got] == [
        "sst.bias.row_1",
        "sst.rmse.row_1",
        "sst.error_two_months.row_1",
    ]


def test_segments_with_windows_of_other_lengths_are_one_source(
    tmp_path, register, isolated_catalogs
):
    # several records to a file: 5-day windows, then 4-day ones
    windows = tile("2012-01-01", [5, 5, 5, 4, 4, 4, 4])
    paths = [
        write_means(tmp_path / "a.nc", windows[:3], warmer),
        write_means(tmp_path / "b.nc", windows[3:], lambda k: warmer(3 + k)),
    ]
    cat = build.new_catalog(title="segments")
    build.add_source(
        cat,
        "seg",
        [str(p) for p in paths],
        reader_kwargs={
            "combine": "nested",
            "concat_dim": "time",
            "data_vars": "minimal",
            "coords": "minimal",
            "compat": "override",
        },
    )
    build.save(cat, isolated_catalogs / "segments.yaml")
    days = days_of(windows)
    cells = [np.stack([daily_values(d), np.zeros(2)]) for d in days]
    obs = register(write_obs(tmp_path / "obs.nc", days, lambda i: cells[i]))
    got = means("segments:seg", obs, region(tmp_path))
    (bias,) = got["sst.bias"]
    assert bias.value == pytest.approx(by_hand(windows, range(7))[0], abs=1e-12)
    assert "7 windows and 31 days" in bias.message


def test_an_unmatched_window_over_a_months_end_is_named_with_its_month(
    tmp_path, register
):
    # 30 January to 3 February is February's: its days in January are not January's
    windows = tile("2012-01-01", [29, 5, 26])
    obs_days = [d for d in days_of(windows) if d != "2012-02-02"]
    model, obs = means_case(tmp_path, register, windows, obs_days=obs_days)
    got = means(model, obs, region(tmp_path))
    january, february = got["sst.bias"]
    assert january.value is not None
    assert "2012-02 is not complete: 1 of its windows are not" in february.message
    assert "that of 2012-01-30 to 2012-02-03" in february.message
    assert "in no window" not in february.message


def test_the_first_of_the_unmatched_windows_is_named(tmp_path, register):
    # the second window has no cell of the region, the fourth lacks a product day
    def values(date):
        return daily_values(date) * (np.nan if date == "2012-01-08" else 1)

    obs_days = [d for d in days_of(month_tiles(1)) if d != "2012-01-17"]
    model, obs = means_case(
        tmp_path, register, month_tiles(1), obs_days=obs_days, values=values
    )
    (bias,) = means(model, obs, region(tmp_path))["sst.bias"]
    assert "2 of its windows are not matched" in bias.message
    assert "the first that of 2012-01-06 to 2012-01-10" in bias.message


def test_five_day_means_of_a_daily_run_give_its_bias_month_by_month(tmp_path, register):
    rng = np.random.default_rng(1)
    temp = rng.uniform(15, 25, (60, NS, NY, NX))  # 1 January to 29 February
    product = rng.uniform(15, 25, (60, 2, 2)).astype("float32")
    days = days_of(tile("2012-01-01", [60]))
    obs = register(write_obs(tmp_path / "obs.nc", days, lambda i: product[i]))
    mask = region(tmp_path)

    def daily(first, stop):
        """Return the daily reading's bias of each month of days ``first`` to ``stop``."""
        path = write_run(
            tmp_path / f"d{first}.nc", days[first:stop], temp=lambda i: temp[first + i]
        )
        got = by_id(sst(register(path), obs, mask, min_days=1))
        return [r.value for r in got["sst.bias"]]

    path = write_means(
        tmp_path / "means.nc",
        tile("2012-01-01", [5] * 12),
        lambda k: temp[5 * k : 5 * k + 5].mean(axis=0),
    )
    got = [r.value for r in means(register(path), obs, mask)["sst.bias"]]
    # January's six windows end on the 30th; February's begin with 31 January
    (january,) = daily(0, 30)
    last_of_january, february = daily(30, 60)
    want = [january, (last_of_january + 29 * february) / 30]
    assert got == pytest.approx(want, rel=0, abs=1e-10)


def test_a_suite_judges_the_bias_of_window_means_and_not_the_rmse(tmp_path, register):
    windows = month_tiles(1)
    model = register(write_means(tmp_path / "run.nc", windows, TOP))
    days = days_of(windows)
    cells = np.stack([MODEL_CELLS - 1.0, np.zeros(2)])
    obs = register(write_obs(tmp_path / "obs.nc", days, lambda i: cells))
    limits = {"sst.bias": {"stop": {"above": 0.5}, "basis": "made up"}}
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": limits}))
    args = {"source": model, "obs": obs, "region_mask": str(region(tmp_path))}
    args["window_means"] = True
    page = {
        "title": "SST",
        "check": {"call": "ocean_metrics.region_checks:sst", "args": args},
    }
    suite = tmp_path / "suite.yaml"
    doc = {"name": "sst", "output_dir": str(tmp_path / "out")}
    doc |= {"limits": "limits.yaml", "pages": [page]}
    suite.write_text(yaml.safe_dump(doc))
    result = run_suite(suite)
    records = {r["id"]: r for r in json.loads(result.checks_file.read_text())["checks"]}
    assert result.verdict == "stop"
    assert records["sst.bias"]["level"] == "stop"
    assert records["sst.rmse"]["level"] == "info"
    assert records["sst.rmse"]["value"] == pytest.approx(records["sst.bias"]["value"])


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF3_64BIT_DATA"])
def test_window_means_fetch_the_top_layer_of_each_matched_window(
    tmp_path, register, fetched, fmt
):
    windows = month_tiles(1)
    model = register(write_means(tmp_path / "run.nc", windows, TOP, fmt=fmt))
    lon = tuple(200.5 + 2 * k for k in range(8))
    lat = tuple(10.5 + 2 * k for k in range(6))
    # the product has a day before the windows and one after, which are not read
    days = [d for d in days_of(windows) if d != "2012-01-08"]
    days = ["2011-12-31", *days, "2012-02-01"]
    obs = register(
        write_obs(
            tmp_path / "obs.nc",
            days,
            lambda i: np.full((len(lat), len(lon)), 20.0),
            lon=lon,
            lat=lat,
            fmt=fmt,
        )
    )
    fetched.clear()
    means(model, obs, region(tmp_path))
    assert fetched["temp"] == 5 * NY * NX  # not the window that lacks a day
    assert fetched["sst"] == 30 * 2


def test_each_day_of_the_reference_is_read_at_the_cost_of_its_chunks(
    tmp_path, register, monkeypatch
):
    read = []
    real = region_checks.values_of
    monkeypatch.setattr(
        region_checks, "values_of", lambda x: read.append(x.shape) or real(x)
    )
    beside(tmp_path, register)
    assert len(read) == len(BESIDE_DAYS)
