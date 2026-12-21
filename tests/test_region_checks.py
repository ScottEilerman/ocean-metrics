"""Region checks: ``salinity`` and ``sst`` over the cells of a mask file.

The runs here are small synthetic ROMS files (3 levels, a 3 x 4 grid with one land cell)
read through a catalog, with a local daily SST product registered in the same way a site
registers its own.
"""

from __future__ import annotations

import netCDF4
import numpy as np
import pytest

from ocean_metrics import build, sources
from ocean_metrics.checks import UNEVALUATED
from ocean_metrics.region_checks import salinity, sst
from ocean_metrics.run_reading import Run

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
):
    """Write one record per entry of ``days`` (the date a daily window starts).

    ``salt``, ``temp`` and ``zeta`` are a scalar, an array of the field's shape, or a
    function of the record number returning one. ``stamp="window"`` writes the
    averaging windows (so a record is stamped at its center); a number writes no windows
    and stamps ``ocean_time`` that many days after a window's start (1.0 is its end).
    """
    rho = ("eta_rho", "xi_rho")
    begins = np.array([_days_since_epoch(d) * DAY for d in days])
    n = len(days)
    with netCDF4.Dataset(path, "w") as nc:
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
        nc.createVariable("sigma_w", "f8", ("s_w",))[:] = SIGMA_W
        nc.createVariable("Cs_w", "f8", ("s_w",))[:] = CS_W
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
            var = nc.createVariable(
                name, "f8", ("time", *(("s_rho",) if len(shape) == 3 else ()), *rho)
            )
            var[:] = np.stack(
                [np.broadcast_to(_per_record(value, i), shape) for i in range(n)]
            )
    return path


def write_obs(path, days, field, lon=(200.5, 202.5), lat=(10.5, 12.5)):
    """Write a daily SST product: ``field(i)`` is day ``i``'s ``(len(lat), len(lon))``."""
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("zlev", 1)
        nc.createDimension("latitude", len(lat))
        nc.createDimension("longitude", len(lon))
        t = nc.createVariable("time", "f8", ("time",))
        t.units = "days since 2000-01-01 00:00:00"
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
            np.stack([np.asarray(field(i), float)[None] for i in range(len(days))])
        )
        var[:] = arr
    return path


def write_mask(path, selected, name="mask", shape=(NY, NX)):
    """Write a 0/1 mask of ``shape`` with ``1`` at the ``(row, col)`` of ``selected``."""
    mask = np.zeros(shape)
    for r, c in selected:
        mask[r, c] = 1.0
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("y", shape[0])
        nc.createDimension("x", shape[1])
        nc.createVariable(name, "f8", ("y", "x"))[:] = mask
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


@pytest.mark.parametrize("gap", [1, 26, 33, 100])
def test_a_span_outside_27_to_32_days_leaves_the_rise_unevaluated(
    tmp_path, register, gap
):
    name = two_records(tmp_path, register, gap)
    rise = by_id(salinity(name, region(tmp_path)))["salinity.rise"][0]
    assert rise.level == UNEVALUATED
    assert rise.value is None
    assert f"{gap:.1f} days" in rise.message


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
    assert got["sst.error_two_months"][0].level == "info"


def test_a_month_with_no_obs_data_in_the_region_is_unevaluated(tmp_path, register):
    model, obs = sst_case(
        tmp_path,
        register,
        obs_field=lambda i: np.full((2, 2), np.nan),
    )
    got = by_id(sst(model, obs, region(tmp_path), min_days=1))
    assert got["sst.bias"][0].level == UNEVALUATED
    assert "no data" in got["sst.bias"][0].message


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
    with pytest.raises((ValueError, KeyError)):
        sst(model, other, region(tmp_path), min_days=1)


def test_sst_checks_the_mask_too(tmp_path, register):
    model, obs = sst_case(tmp_path, register)
    with pytest.raises(ValueError, match="selects no wet cell"):
        sst(model, obs, write_mask(tmp_path / "m.nc", [LAND]))
    with pytest.raises(ValueError, match="shape"):
        sst(model, obs, write_mask(tmp_path / "m2.nc", [(0, 0)], shape=(2, 2)))
