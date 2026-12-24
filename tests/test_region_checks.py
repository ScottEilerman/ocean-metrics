"""Region checks: ``salinity``, ``salinity_minimum`` and ``sst`` over a mask file's or a table's cells.

The runs here are small synthetic ROMS files (3 levels, a 3 x 4 grid with one land cell)
read through a catalog, with a local daily SST product registered in the same way a site
registers its own.
"""

from __future__ import annotations

import json

import netCDF4
import numpy as np
import pytest
import xarray as xr
import yaml

from ocean_metrics import build, sources
from ocean_metrics.checks import UNEVALUATED
from ocean_metrics.region_checks import salinity, salinity_minimum, sst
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
