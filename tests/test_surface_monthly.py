"""``region_checks.surface_monthly``: a surface field of a run against a monthly product.

The runs are small synthetic ROMS files on a 3 x 4 grid (one land cell) with rows at 0,
30 and 60 degrees north, so that the area weights of the product's cells differ. The
product has two cells along longitude for each row of the grid.
"""

from __future__ import annotations

import json
import math

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from ocean_metrics import build, region_checks, sources
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED
from ocean_metrics.region_checks import surface_monthly
from ocean_metrics.suites.run import run_suite
from tests.test_region_checks import (
    ALL_WET,
    LAND,
    NS,
    NX,
    NY,
    by_id,
    tile,
    write_mask,
    write_means,
    write_run,
)
from tests.test_region_checks import fetched as fetched  # a fixture
from tests.test_region_checks import register as register  # a fixture

PCO2 = "surface_partial_pressure_of_carbon_dioxide_in_sea_water"
LATS = np.array([0.0, 30.0, 60.0])
W = np.cos(np.radians(LATS))
# the product's values: (row, column of the product)
FIELD = np.array([[300.0, 320.0], [400.0, 440.0], [500.0, 560.0]])
WET = np.ones((NY, NX))
WET[LAND] = 0.0


def days_of(first, last):
    return [str(d.date()) for d in pd.date_range(first, last)]


def spread(field):
    """Return the model grid's values, the product's value of the cell holding each."""
    return np.repeat(field, 2, axis=1)


def set_latitudes(path):
    with netCDF4.Dataset(path, "a") as nc:
        nc["lat_rho"][:] = np.repeat(LATS[:, None], NX, axis=1)


def write_model(path, days, values, units="uatm", name="pCO2SURF", **kw):
    """Write daily means of a 2-D field; ``values`` is an array or a function of the day."""
    write_run(path, days, omit=("salt", "temp", "zeta"), **kw)
    set_latitudes(path)
    with netCDF4.Dataset(path, "a") as nc:
        var = nc.createVariable(name, "f8", ("time", "eta_rho", "xi_rho"))
        if units:
            var.units = units
        for i, day in enumerate(days):
            value = values(day) if callable(values) else values
            var[i] = np.broadcast_to(value, (NY, NX))
    return path


def write_product(
    path, months, field=FIELD, lon=(200.5, 202.5), units="uatm", name="spco2"
):
    """Write a monthly product stamped the 15th; ``field`` may be a function of the month."""
    with netCDF4.Dataset(path, "w") as nc:
        nc.version = "made up 1"
        for dim, size in (("time", None), ("lat", len(LATS)), ("lon", len(lon))):
            nc.createDimension(dim, size)
        t = nc.createVariable("time", "f8", ("time",))
        t.units, t.standard_name = "days since 2000-01-01", "time"
        t[:] = [
            (np.datetime64(f"{m}-15") - np.datetime64("2000-01-01"))
            / np.timedelta64(1, "D")
            for m in months
        ]
        for dim, values, std, unit in (
            ("lat", LATS, "latitude", "degrees_north"),
            ("lon", lon, "longitude", "degrees_east"),
        ):
            var = nc.createVariable(dim, "f8", (dim,))
            var.standard_name, var.units = std, unit
            var[:] = values
        var = nc.createVariable(name, "f8", ("time", "lat", "lon"), fill_value=np.nan)
        var.standard_name = PCO2 if name == "spco2" else name
        var.units = units
        for i, month in enumerate(months):
            var[i] = field(month) if callable(field) else field
    return path


@pytest.fixture
def register_model(isolated_catalogs):
    """Return ``register(path) -> name``, the entry naming ``pCO2SURF``."""
    count = iter(range(1000))

    def add(path):
        name = f"model{next(count)}"
        cat = build.new_catalog(title="surface")
        build.add_source(cat, name, str(path), standard_names={"pCO2SURF": PCO2})
        build.save(cat, isolated_catalogs / f"m{name}.yaml")
        sources.read.cache_clear()
        return f"m{name}:{name}"

    return add


@pytest.fixture
def case(tmp_path, register, register_model):
    """Return ``make(days, values, months, ...) -> (model, product)``."""
    count = iter(range(1000))

    def make(days, values, months=("2012-01",), model=None, **product):
        n = next(count)
        kw = model or {}
        return (
            register_model(write_model(tmp_path / f"run{n}.nc", days, values, **kw)),
            register(write_product(tmp_path / f"obs{n}.nc", months, **product)),
        )

    return make


def mask(tmp_path, cells=ALL_WET):
    return write_mask(tmp_path / "region.nc", cells)


def expected_mean(field, have=None):
    """Return the area-weighted mean of the product cells ``have`` of ``field``."""
    have = np.ones(field.shape, bool) if have is None else have
    w = np.repeat(W[:, None], field.shape[1], axis=1)
    return float((field[have] * w[have]).sum() / w[have].sum())


def check(tmp_path, model, product, region=None, **kw):
    return by_id(surface_monthly(model, product, PCO2, region or mask(tmp_path), **kw))


JAN = days_of("2012-01-01", "2012-01-31")
OFFSET = np.array([[10.0], [-20.0], [30.0]])


def test_a_known_offset_is_given_by_region(tmp_path, case):
    model, product = case(JAN, spread(FIELD) + OFFSET)
    table = tmp_path / "table.yaml"
    rows = {"low": [-10, 10], "mid": [20, 40], "high": [50, 70]}
    table.write_text(
        yaml.safe_dump(
            {
                "source": "made up",
                "regions": [{"name": k, "lat": v} for k, v in rows.items()],
            }
        )
    )
    for name, offset in zip(rows, OFFSET[:, 0]):
        got = check(tmp_path, model, product, table, mask_variable=name)
        (bias,) = got[f"surface_monthly.bias.{name}"]
        (change,) = got[f"surface_monthly.change.{name}"]
        assert bias.value == pytest.approx(offset)
        assert (bias.when, bias.level, bias.quantity) == ("2012-01", None, PCO2)
        assert "31 days" in bias.message and "2 product cells" in bias.message
        assert "converted" not in bias.message
        assert (change.value, change.level) == (pytest.approx(0.0), "info")
        (named,) = got[f"surface_monthly.product.{name}"]
        assert named.level == "info"
        assert "version made up 1" in named.message and ".nc" in named.message
        assert str(tmp_path) not in named.message


def test_the_regional_mean_is_weighted_by_the_area_of_the_product_cells(tmp_path, case):
    offset = np.array([[0.0], [0.0], [90.0]])
    model, product = case(JAN, spread(FIELD) + offset)
    (bias,) = check(tmp_path, model, product)["surface_monthly.bias"]
    assert bias.value == pytest.approx(90.0 * W[2] / W.sum())


def test_model_cells_are_averaged_within_a_product_cell(tmp_path, case):
    values = spread(FIELD) + np.array([-4.0, 4.0, -2.0, 2.0])
    values[0, 1] = 307.0  # the only wet cell of its product cell
    model, product = case(JAN, values)
    (bias,) = check(tmp_path, model, product)["surface_monthly.bias"]
    assert bias.value == pytest.approx((307.0 - 300.0) * W[0] / (2 * W.sum()))


def test_the_month_is_the_mean_of_its_days_and_the_change_is_from_the_first_day(
    tmp_path, case
):
    days = days_of("2012-01-01", "2012-02-29")  # a leap February
    model, product = case(
        days,
        lambda d: spread(FIELD) + days.index(d),
        months=("2012-01", "2012-02"),
        field=lambda m: FIELD + (0.0 if m == "2012-01" else 100.0),
    )
    got = check(tmp_path, model, product)
    bias = got["surface_monthly.bias"]
    assert [r.value for r in bias] == [
        pytest.approx(15.0),
        pytest.approx(31 + 14 - 100.0),
    ]
    assert "29 days" in bias[1].message
    change = got["surface_monthly.change"]
    assert [r.value for r in change] == [pytest.approx(15.0), pytest.approx(45.0)]


@pytest.mark.parametrize(
    "days, cause",
    [
        (JAN[:10] + JAN[11:], FAULT),  # a day missing within
        ([*JAN, JAN[5]], FAULT),  # a day twice
        (JAN[:20], NOT_DUE),  # the run ends in the month
        (JAN[1:], FAULT),  # it starts after the first: waiting will not help
        (JAN[1:20], FAULT),
        ([*JAN[:20], JAN[19]], FAULT),
    ],
)
def test_a_month_without_each_day_once_is_unevaluated(tmp_path, case, days, cause):
    model, product = case(days, spread(FIELD))
    got = check(tmp_path, model, product)
    for check_id in ("surface_monthly.bias", "surface_monthly.change"):
        (record,) = got[check_id]
        assert (record.level, record.cause, record.value) == (UNEVALUATED, cause, None)
        assert "day(s)" in record.message


def test_a_bad_month_does_not_take_the_others_with_it(tmp_path, case):
    days = days_of("2012-01-01", "2012-03-31")
    days.remove("2012-02-10")
    model, product = case(days, spread(FIELD), months=("2012-01", "2012-02", "2012-03"))
    bias = check(tmp_path, model, product)["surface_monthly.bias"]
    assert [(r.when, r.value is None) for r in bias] == [
        ("2012-01", False),
        ("2012-02", True),
        ("2012-03", False),
    ]


def test_without_the_first_day_alone_there_is_no_change(tmp_path, case):
    days = [*days_of("2012-01-01", "2012-02-29"), "2012-01-01"]
    model, product = case(days, spread(FIELD), months=("2012-01", "2012-02"))
    got = check(tmp_path, model, product)
    assert got["surface_monthly.bias"][1].value == pytest.approx(0.0)
    change = got["surface_monthly.change"][1]
    assert (change.level, change.cause) == (UNEVALUATED, FAULT)
    assert "no first day" in change.message


BOTH_LONGITUDES = [(200.5, 202.5), (-159.5, -157.5)]


@pytest.mark.parametrize("lon", BOTH_LONGITUDES)
def test_a_month_the_product_lacks_is_a_fault(tmp_path, case, lon):
    days = days_of("2012-01-01", "2012-02-29")
    model, product = case(days, spread(FIELD) + 5.0, lon=lon)  # January alone
    got = check(tmp_path, model, product)
    first, second = got["surface_monthly.bias"]
    assert first.value == pytest.approx(5.0)
    assert (second.level, second.cause) == (UNEVALUATED, FAULT)
    assert "has no 2012-02" in second.message
    assert got["surface_monthly.change"][1].value == pytest.approx(0.0)


@pytest.mark.parametrize("lon", BOTH_LONGITUDES)
def test_an_unfinished_month_the_product_lacks_is_a_fault_already(tmp_path, case, lon):
    model, product = case(JAN[:20], spread(FIELD), months=("2011-02",), lon=lon)
    got = check(tmp_path, model, product)
    (bias,) = got["surface_monthly.bias"]
    assert (bias.level, bias.cause) == (UNEVALUATED, FAULT)
    assert "has no 2012-01" in bias.message
    assert got["surface_monthly.change"][0].cause == NOT_DUE


def test_the_same_month_of_another_year_is_not_the_month(tmp_path, case):
    model, product = case(JAN, spread(FIELD), months=("2011-01",))
    (bias,) = check(tmp_path, model, product)["surface_monthly.bias"]
    assert (bias.level, bias.cause, bias.value) == (UNEVALUATED, FAULT, None)
    assert "has no 2012-01" in bias.message


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e37])
def test_a_value_that_is_not_finite_in_the_region_raises(tmp_path, case, bad):
    values = spread(FIELD).copy()
    values[1, 1] = bad
    model, product = case(JAN, values)
    with pytest.raises(ValueError, match="the surface .* is not finite, or is a fill"):
        check(tmp_path, model, product)


def test_a_name_ends_the_ids_before_the_region(tmp_path, case):
    model, product = case(JAN, spread(FIELD))
    table = tmp_path / "table.yaml"
    regions = [{"name": "all", "lat": [-10, 70]}]
    table.write_text(yaml.safe_dump({"source": "made up", "regions": regions}))
    got = check(tmp_path, model, product, table, mask_variable="all", name="first")
    assert sorted(got) == [
        f"surface_monthly.{k}.first.all" for k in ("bias", "change", "product")
    ]
    assert sorted(check(tmp_path, model, product, name="first")) == [
        f"surface_monthly.{k}.first" for k in ("bias", "change", "product")
    ]


@pytest.mark.parametrize("name", ["", "  ", 3])
def test_a_name_that_is_none_raises(tmp_path, case, name):
    model, product = case(JAN, spread(FIELD))
    with pytest.raises(ValueError, match="name: give a name"):
        check(tmp_path, model, product, name=name)


def test_product_cells_without_a_value_are_left_out_of_both_sides(tmp_path, case):
    field = FIELD.copy()
    field[2, 0] = field[1, 1] = np.nan
    model, product = case(JAN, spread(FIELD) + OFFSET, field=field)
    (bias,) = check(tmp_path, model, product, min_cells=4)["surface_monthly.bias"]
    have = np.isfinite(field)
    assert bias.value == pytest.approx(
        expected_mean(FIELD + OFFSET, have) - expected_mean(FIELD, have)
    )
    assert "4 product cells" in bias.message
    got = check(tmp_path, model, product, min_cells=5)
    (few,) = got["surface_monthly.bias"]
    assert (few.level, few.cause) == (UNEVALUATED, FAULT)
    assert "4 of the region's 6" in few.message


def test_a_region_without_a_value_of_the_product_is_unevaluated(tmp_path, case):
    model, product = case(JAN, spread(FIELD), field=np.full_like(FIELD, np.nan))
    got = check(tmp_path, model, product)
    (bias,) = got["surface_monthly.bias"]
    assert (bias.level, bias.cause, bias.value) == (UNEVALUATED, FAULT, None)
    assert got["surface_monthly.change"][0].value == pytest.approx(0.0)


def ph2o(temp, salt):
    kelvin = temp + 273.15
    return math.exp(
        24.4543
        - 67.4509 * 100 / kelvin
        - 4.8489 * math.log(kelvin / 100)
        - 0.000544 * salt
    )


def temp_of(day):
    return 20.0 + (int(day[-2:]) % 2) * 9.0 if day >= "2012-01-01" else 2.0


def write_vapor(path, days, salt=35.0, **kw):
    """Write ``temp`` and ``salt``, the top layer alone holding what is meant."""

    def temp(i):
        out = np.zeros((NS, NY, NX))
        out[-1] = temp_of(days[i])
        return out

    write_run(path, days, temp=temp, salt=salt, **kw)
    set_latitudes(path)
    return path


@pytest.mark.parametrize("units", ["ppmv", "ppm"])
def test_a_mole_fraction_is_converted_day_by_day(tmp_path, case, register, units):
    assert ph2o(20.0, 35.0) == pytest.approx(0.023, abs=5e-4)
    model, product = case(JAN, 400.0, model={"units": units}, field=FIELD * 0 + 380.0)
    # from before the run, so that its records are not the run's: matched by day
    vapor = register(
        write_vapor(tmp_path / "v.nc", days_of("2011-12-30", "2012-01-31"))
    )
    got = check(tmp_path, model, product, vapor_source=vapor)
    daily = [400.0 * (1 - ph2o(temp_of(d), 35.0)) for d in JAN]
    (bias,) = got["surface_monthly.bias"]
    assert bias.value == pytest.approx(np.mean(daily) - 380.0, rel=1e-9)
    assert "converted" in bias.message and "Weiss and Price" in bias.message
    (change,) = got["surface_monthly.change"]
    assert change.value == pytest.approx(np.mean(daily) - daily[0], rel=1e-9)


def test_a_pressure_against_a_mole_fraction_is_converted_back(tmp_path, case, register):
    model, product = case(JAN, 380.0, units="ppm", field=FIELD * 0 + 400.0)
    vapor = register(write_vapor(tmp_path / "v.nc", JAN))
    (bias,) = check(tmp_path, model, product, vapor_source=vapor)[
        "surface_monthly.bias"
    ]
    daily = [380.0 / (1 - ph2o(temp_of(d), 35.0)) for d in JAN]
    assert bias.value == pytest.approx(np.mean(daily) - 400.0, rel=1e-9)


def test_a_mole_fraction_against_a_pressure_needs_a_vapor_source(tmp_path, case):
    model, product = case(JAN, 400.0, model={"units": "ppmv"})
    with pytest.raises(ValueError, match="not a partial pressure.*vapor_source"):
        check(tmp_path, model, product)


@pytest.mark.parametrize("units", ["K", "furlongs", None])
def test_units_that_cannot_be_converted_raise(tmp_path, case, units):
    model, product = case(JAN, 400.0, model={"units": units})
    with pytest.raises(ValueError, match="cannot be converted"):
        check(tmp_path, model, product)


def test_other_units_are_converted_by_the_registry(tmp_path, case):
    model, product = case(JAN, spread(FIELD) * 101325e-6, model={"units": "Pa"})
    (bias,) = check(tmp_path, model, product)["surface_monthly.bias"]
    assert bias.value == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("days", [JAN[:5] + JAN[6:], [*JAN, JAN[5]]])
def test_a_day_the_vapor_source_lacks_or_has_twice_is_a_fault(
    tmp_path, case, register, days
):
    model, product = case(JAN, 400.0, model={"units": "ppmv"})
    vapor = register(write_vapor(tmp_path / "v.nc", days))
    got = check(tmp_path, model, product, vapor_source=vapor)
    for check_id in ("surface_monthly.bias", "surface_monthly.change"):
        (record,) = got[check_id]
        assert (record.level, record.cause) == (UNEVALUATED, FAULT)
        assert repr(vapor) in record.message


def test_a_vapor_source_without_the_first_day_leaves_no_change(
    tmp_path, case, register
):
    days = days_of("2012-01-01", "2012-02-29")
    model, product = case(
        days, 400.0, months=("2012-01", "2012-02"), model={"units": "ppmv"}
    )
    vapor = register(write_vapor(tmp_path / "v.nc", days[1:]))
    got = check(tmp_path, model, product, vapor_source=vapor)
    assert got["surface_monthly.bias"][1].value is not None
    change = got["surface_monthly.change"][1]
    assert (change.level, change.cause) == (UNEVALUATED, FAULT)
    assert "no first day" in change.message and repr(vapor) in change.message


DIC = "mole_concentration_of_dissolved_inorganic_carbon_in_sea_water"


def dic_case(tmp_path, register, have, want, value, field):
    path = write_model(tmp_path / "run.nc", JAN, value, units=have, name=DIC)
    product = write_product(
        tmp_path / "obs.nc", ["2012-01"], FIELD * 0 + field, units=want, name=DIC
    )
    return register(path), register(product)


def density(temp, salt, lon, lat):
    import gsw

    sa = gsw.SA_from_SP(salt, 0.0, lon, lat)
    return 1000.0 + gsw.sigma0(sa, gsw.CT_from_pt(sa, temp))


@pytest.mark.parametrize(
    "have, want", [("mmol/m^3", "umol/kg"), ("umol/kg", "mmol/m3")]
)
def test_without_a_vapor_source_the_density_is_the_nominal_one(
    tmp_path, register, have, want
):
    out = 2000.0 / 1.025 if have.startswith("mmol") else 2000.0 * 1.025
    model, product = dic_case(tmp_path, register, have, want, 2000.0, 0.0)
    got = by_id(surface_monthly(model, product, DIC, mask(tmp_path)))
    (bias,) = got["surface_monthly.bias"]
    assert bias.value == pytest.approx(out)
    assert "a density of 1025 kg/m3" in bias.message


@pytest.mark.parametrize(
    "have, want", [("mmol/m^3", "umol/kg"), ("umol/kg", "mmol/m3")]
)
def test_with_a_vapor_source_the_density_is_the_models_own(
    tmp_path, register, have, want
):
    pytest.importorskip("gsw")
    model, product = dic_case(tmp_path, register, have, want, 2000.0, 0.0)
    vapor = register(write_vapor(tmp_path / "v.nc", days_of("2011-12-30", JAN[-1])))
    got = by_id(
        surface_monthly(model, product, DIC, mask(tmp_path), vapor_source=vapor)
    )
    (bias,) = got["surface_monthly.bias"]
    lon = 200.0 + np.arange(NX)
    by_day = []
    for day in JAN:
        rho = np.stack(
            [density(temp_of(day), 35.0, lon, np.full(NX, lat)) for lat in LATS]
        )
        cells = 2000.0 * (1000.0 / rho if have.startswith("mmol") else rho / 1000.0)
        cells[LAND] = np.nan
        by_day.append(np.nanmean(cells.reshape(len(LATS), 2, 2), axis=2))
    assert bias.value == pytest.approx(expected_mean(np.mean(by_day, axis=0)), rel=1e-9)
    assert "own surface density" in bias.message and "1025" not in bias.message


def test_a_salinity_below_0_has_the_density_of_fresh_water(tmp_path, register):
    pytest.importorskip("gsw")
    model, product = dic_case(tmp_path, register, "mmol/m^3", "umol/kg", 2000.0, 0.0)

    def bias(salt):
        field = np.full((NS, NY, NX), 35.0)
        field[-1, 1, 1] = salt
        path = write_vapor(tmp_path / f"v{salt}.nc", JAN, salt=lambda i: field)
        got = by_id(
            surface_monthly(
                model, product, DIC, mask(tmp_path), vapor_source=register(path)
            )
        )
        return got["surface_monthly.bias"][0].value

    fresh = bias(0.0)
    assert bias(-1.0) == fresh
    assert fresh > bias(35.0)


def test_a_density_that_does_not_exist_names_the_cell(monkeypatch):
    monkeypatch.setattr(
        "ocean_metrics.mld.potential_density",
        lambda temp, *_: temp.where(temp < 30.0),
    )
    fields = np.array(
        [[20.0, 31.0, 32.0], [35.0] * 3, [200.0, 201.0, 202.0], [5.0] * 3]
    )
    with pytest.raises(ValueError, match="temp of 31 .* 5 N, 201 E, and in 1 more"):
        region_checks._surface_density(*fields)


def test_a_vapor_source_on_another_grid_raises(tmp_path, case, register):
    model, product = case(JAN, 400.0, model={"units": "ppmv"})
    vapor = register(write_run(tmp_path / "v.nc", JAN))  # other latitudes
    with pytest.raises(ValueError, match="not on the grid"):
        check(tmp_path, model, product, vapor_source=vapor)


@pytest.mark.parametrize("units", ["ppm", "ppmv"])
def test_two_mole_fractions_are_compared_as_they_are(tmp_path, case, units):
    model, product = case(
        JAN, spread(FIELD) + 3.0, model={"units": "ppmv"}, units=units
    )
    (bias,) = check(tmp_path, model, product)["surface_monthly.bias"]
    assert bias.value == pytest.approx(3.0)
    assert "converted" not in bias.message


def test_a_two_dimensional_stream_without_a_grid_of_its_own(
    tmp_path, case, register, isolated_catalogs
):
    """As a surface diagnostics stream is written: the field and its windows alone."""
    _, product = case(JAN, 400.0, field=FIELD * 0 + 380.0)
    daily = write_vapor(tmp_path / "v.nc", JAN)
    full = write_model(tmp_path / "full.nc", JAN, 400.0, units="ppmv")
    with xr.open_dataset(full, decode_times=False) as ds:
        keep = ["ocean_time", "avg_begin_time", "avg_end_time", "pCO2SURF"]
        ds[keep].to_netcdf(tmp_path / "bare.nc")
        static = ["mask_rho", "lon_rho", "lat_rho", "h", "sigma_r", "Cs_r"]
        ds[static].drop_encoding().to_netcdf(tmp_path / "grid.nc")
    refs = tmp_path / "refs.parquet"
    build.make_kerchunk([tmp_path / "bare.nc"], refs, grid=tmp_path / "grid.nc")
    cat = build.new_catalog(title="bare")
    build.add_source(cat, "dia", str(refs), standard_names={"pCO2SURF": PCO2})
    build.save(cat, isolated_catalogs / "bare.yaml")
    sources.read.cache_clear()
    got = check(tmp_path, "bare:dia", product, vapor_source=register(daily))
    dry = [400.0 * (1 - ph2o(temp_of(d), 35.0)) for d in JAN]
    assert got["surface_monthly.bias"][0].value == pytest.approx(np.mean(dry) - 380.0)


def test_of_a_field_with_levels_the_top_is_read(tmp_path, register):
    name = "sea_water_potential_temperature"
    temp = np.stack([np.full((NY, NX), v) for v in (1.0, 2.0, 21.0)])
    path = write_run(tmp_path / "run.nc", JAN, temp=temp)
    set_latitudes(path)
    with netCDF4.Dataset(path, "a") as nc:
        nc["temp"].units = "Celsius"
    product = write_product(
        tmp_path / "obs.nc", ["2012-01"], FIELD * 0 + 20.0, units="degC", name=name
    )
    got = by_id(
        surface_monthly(register(path), register(product), "temp", mask(tmp_path))
    )
    assert got["surface_monthly.bias"][0].value == pytest.approx(1.0)
    # asked by its key, recorded by its standard name
    assert got["surface_monthly.bias"][0].quantity == name


def test_a_product_that_is_not_monthly_raises(tmp_path, case):
    model, product = case(JAN, 400.0, months=("2012-01", "2012-01"))
    with pytest.raises(ValueError, match="two records in 2012-01"):
        check(tmp_path, model, product)


def test_min_cells_below_one_raises(tmp_path, case):
    model, product = case(JAN, 400.0)
    with pytest.raises(ValueError, match="min_cells"):
        check(tmp_path, model, product, min_cells=0)


def test_a_source_without_the_quantity_raises(tmp_path, case, register):
    _, product = case(JAN, 400.0)
    model = register(write_run(tmp_path / "plain.nc", JAN))
    with pytest.raises(ValueError, match="has no surface_partial_pressure"):
        check(tmp_path, model, product)


@pytest.mark.parametrize(
    "case_name, verdict",
    [("pass", "info"), ("report", "report"), ("empty", UNEVALUATED)],
)
def test_a_suite_judges_the_bias_by_its_limits(tmp_path, case, case_name, verdict):
    offset = 40.0 if case_name == "report" else 10.0
    field = FIELD * np.nan if case_name == "empty" else FIELD
    model, product = case(JAN, spread(FIELD) + offset, field=field)
    limit = {"report": {"below": -30, "above": 30}, "basis": "made up"}
    (tmp_path / "limits.yaml").write_text(
        yaml.safe_dump({"checks": {"surface_monthly.bias": limit}})
    )
    args = {
        "source": model,
        "obs": product,
        "quantity": PCO2,
        "region_mask": str(mask(tmp_path)),
    }
    call = "ocean_metrics.region_checks:surface_monthly"
    page = {"title": "pCO2", "check": {"call": call, "args": args}}
    suite = tmp_path / "suite.yaml"
    doc = {"name": "surface", "limits": "limits.yaml", "pages": [page]}
    doc["output_dir"] = str(tmp_path / "out")
    suite.write_text(yaml.safe_dump(doc))
    result = run_suite(suite)
    assert result.verdict == verdict
    records = json.loads(result.checks_file.read_text())["checks"]
    assert sorted(r["id"] for r in records) == [
        "surface_monthly.bias",
        "surface_monthly.change",
        "surface_monthly.product",
    ]


def bare_stream(tmp_path, stem, path, keep, parts):
    """Split ``keep`` and the record times of ``path`` into files without a grid."""
    times = ["ocean_time", "avg_begin_time", "avg_end_time"]
    with xr.open_dataset(path, decode_times=False) as ds:
        for i, part in enumerate(parts):
            ds[[*times, *keep]].isel(time=part).to_netcdf(tmp_path / f"{stem}.{i}.nc")
    return str(tmp_path / f"{stem}.*.nc")


def suite_of_streams(tmp_path, refresh_dia):
    daily = write_vapor(tmp_path / "daily.nc", JAN)
    full = write_model(tmp_path / "full.nc", JAN, 400.0, units="ppmv")
    with xr.open_dataset(daily, decode_times=False) as ds:
        static = ["mask_rho", "lon_rho", "lat_rho", "h", "sigma_r", "Cs_r"]
        ds[static].drop_encoding().to_netcdf(tmp_path / "grid.nc")
    parts = [slice(0, 10), slice(10, 20), slice(20, 31)]
    grid = str(tmp_path / "grid.nc")
    sources_of = [
        {
            "name": "dia",
            "files": bare_stream(tmp_path, "r_bgc_dia_avg", full, ["pCO2SURF"], parts),
            "grid": grid,
            "ref": str(tmp_path / "dia.parquet"),
            **refresh_dia,
        },
        {
            "name": "daily",
            "files": bare_stream(tmp_path, "r_avg", daily, ["temp", "salt"], parts),
            "grid": grid,
            "ref": str(tmp_path / "daily.parquet"),
        },
    ]
    product = write_product(tmp_path / "obs.nc", ["2012-01"], FIELD * 0 + 380.0)
    cat = build.new_catalog(title="obs")
    build.add_source(cat, "made_up_product", str(product))
    build.save(cat, tmp_path / "obs.yaml")
    limit = {"report": {"below": -100, "above": 100}, "basis": "made up"}
    (tmp_path / "limits.yaml").write_text(
        yaml.safe_dump({"checks": {"surface_monthly.bias": limit}})
    )
    args = {
        "source": "run:dia",
        "obs": "obs:made_up_product",
        "quantity": PCO2,
        "region_mask": str(mask(tmp_path)),
        "vapor_source": "run:daily",
    }
    call = "ocean_metrics.region_checks:surface_monthly"
    doc = {
        "name": "streams",
        "limits": "limits.yaml",
        "output_dir": str(tmp_path / "out"),
        "catalog_search_paths": [str(tmp_path)],
        "refresh": {"catalog": str(tmp_path / "run.yaml"), "sources": sources_of},
        "pages": [{"title": "pCO2", "check": {"call": call, "args": args}}],
    }
    suite = tmp_path / "suite.yaml"
    suite.write_text(yaml.safe_dump(doc))
    return suite


def test_a_suite_says_what_a_refreshed_stream_holds(tmp_path, isolated_catalogs):
    """As a workflow's step runs it: nothing is cataloged before the suite."""
    suite = suite_of_streams(tmp_path, {"standard_names": {"pCO2SURF": PCO2}})
    result = run_suite(suite)
    records = {r["id"]: r for r in json.loads(result.checks_file.read_text())["checks"]}
    dry = [400.0 * (1 - ph2o(temp_of(d), 35.0)) for d in JAN]
    bias = records["surface_monthly.bias"]
    assert bias["value"] == pytest.approx(np.mean(dry) - 380.0, rel=1e-9)
    assert bias["level"] == "pass"


@pytest.mark.parametrize(
    "names",
    [
        "pCO2SURF",
        ["pCO2SURF"],
        {"pCO2SURF": 3},
        {"pCO2SURF": ""},
        {" ": PCO2},
        {"pCO2SURF": PCO2, "pCO2SURF_ALT_CO2": PCO2},
    ],
)
def test_standard_names_that_are_no_mapping_of_names_are_refused(tmp_path, names):
    suite = suite_of_streams(tmp_path, {"standard_names": names})
    with pytest.raises(ValueError, match="standard_names"):
        run_suite(suite)
    assert not (tmp_path / "run.yaml").exists()


# -- temp and salt as means over several days -----------------------------------------------

FIVES = [5, 5, 5, 5, 5, 6]  # January
MEANS = ", means over several days"


def window_temp(k):
    return 8.0 + 3.0 * k


def window_salt(k):
    return 30.0 + k


def write_vapor_means(path, windows):
    """Write ``temp`` and ``salt``, one record a window, each record its own."""

    def temp(k):
        out = np.zeros((NS, NY, NX))
        out[-1] = window_temp(k)
        return out

    write_means(
        path, windows, temp, salt=lambda k: np.full((NS, NY, NX), window_salt(k))
    )
    set_latitudes(path)
    return path


def rising(day):
    """Return a model value that differs each day, so each day must have its window."""
    return 300.0 + (pd.Timestamp(day) - pd.Timestamp("2012-01-01")).days


def windows_of(windows):
    """Return ``{day: record}`` of ``windows``."""
    return {str(start + j): k for k, (start, n) in enumerate(windows) for j in range(n)}


def by_hand_vapor(windows, days, have):
    """Return each day's regional mean of ``rising``, converted by hand."""
    record = windows_of(windows)
    out = []
    for day in days:
        t, salt = window_temp(record[day]), window_salt(record[day])
        if have == "ppmv":
            cells = np.full((len(LATS), 2), rising(day) * (1 - ph2o(t, salt)))
        else:
            lon = 200.0 + np.arange(NX)
            rho = np.stack([density(t, salt, lon, np.full(NX, lat)) for lat in LATS])
            values = rising(day) * 1000.0 / rho
            values[LAND] = np.nan
            cells = np.nanmean(values.reshape(len(LATS), 2, 2), axis=2)
        out.append(expected_mean(cells))
    return out


def means_case(tmp_path, register, register_model, have, days, windows):
    """Return the arguments of a run of ``days`` with its ``vapor_source`` of ``windows``."""
    if have == "ppmv":
        model = register_model(
            write_model(tmp_path / "run.nc", days, rising, units="ppmv")
        )
        product, quantity = write_product(tmp_path / "obs.nc", months(days)), PCO2
    else:
        pytest.importorskip("gsw")
        path = write_model(tmp_path / "run.nc", days, rising, units=have, name=DIC)
        model, quantity = register(path), DIC
        product = write_product(
            tmp_path / "obs.nc", months(days), units="umol/kg", name=DIC
        )
    vapor = register(write_vapor_means(tmp_path / "v.nc", windows))
    return (model, register(product), quantity, mask(tmp_path)), vapor


def months(days):
    return sorted({d[:7] for d in days})


@pytest.mark.parametrize("have", ["ppmv", "mmol/m^3"])
def test_a_day_takes_the_window_that_holds_it(tmp_path, register, register_model, have):
    # one window lies over the month's end, 30 January to 3 February
    windows = tile("2012-01-01", [5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 4, 2])
    days = days_of("2012-01-01", "2012-02-29")
    args, vapor = means_case(tmp_path, register, register_model, have, days, windows)
    got = by_id(surface_monthly(*args, vapor_source=vapor, vapor_window_means=True))
    by_day = by_hand_vapor(windows, days, have)
    for i, part in enumerate((by_day[:31], by_day[31:])):
        bias, change = got["surface_monthly.bias"][i], got["surface_monthly.change"][i]
        assert bias.value == pytest.approx(
            np.mean(part) - expected_mean(FIELD), rel=1e-9
        )
        assert change.value == pytest.approx(np.mean(part) - by_day[0], rel=1e-9)
        for record in (bias, change):
            assert record.message.endswith(f"from the temp and salt of {vapor}{MEANS}")
            assert "same day" not in record.message


@pytest.mark.parametrize("have", ["ppmv", "mmol/m^3"])
def test_windows_of_one_day_give_the_daily_records(
    tmp_path, register, register_model, have
):
    days = days_of("2012-01-01", "2012-02-29")
    windows = tile("2012-01-01", [1] * len(days))
    args, vapor = means_case(tmp_path, register, register_model, have, days, windows)
    daily = surface_monthly(*args, vapor_source=vapor)
    got = surface_monthly(*args, vapor_source=vapor, vapor_window_means=True)
    assert [r.model_dump(exclude={"message"}) for r in got] == [
        r.model_dump(exclude={"message"}) for r in daily
    ]
    assert [r.message.replace(MEANS, "") for r in got] == [
        r.message.replace(" of the same day", "") for r in daily
    ]
    assert got[0].message != daily[0].message
    assert MEANS not in daily[0].message


@pytest.mark.parametrize(
    ("drop", "first", "count"), [(1, "2012-01-06", 5), (0, "2012-01-01", 5)]
)
def test_a_day_that_no_window_holds_is_a_fault(
    tmp_path, register, register_model, drop, first, count
):
    windows = tile("2012-01-01", [*FIVES, 29])
    days = days_of("2012-01-01", "2012-02-29")
    kept = [w for k, w in enumerate(windows) if k != drop]
    args, vapor = means_case(tmp_path, register, register_model, "ppmv", days, kept)
    got = by_id(surface_monthly(*args, vapor_source=vapor, vapor_window_means=True))
    for check_id in ("surface_monthly.bias", "surface_monthly.change"):
        january = got[check_id][0]
        assert (january.level, january.cause) == (UNEVALUATED, FAULT)
        assert f"{count} day(s) missing, the first {first}" in january.message
        assert repr(vapor) in january.message
    assert got["surface_monthly.bias"][1].value is not None
    change = got["surface_monthly.change"][1]
    if drop == 0:  # without the first day there is no change at all
        assert (change.level, change.cause) == (UNEVALUATED, FAULT)
        assert "no first day" in change.message
    else:
        assert change.value is not None


def test_without_the_option_windows_of_several_days_are_missing_days(
    tmp_path, register, register_model
):
    windows = tile("2012-01-01", FIVES)
    args, vapor = means_case(tmp_path, register, register_model, "ppmv", JAN, windows)
    (bias,) = by_id(surface_monthly(*args, vapor_source=vapor))["surface_monthly.bias"]
    assert (bias.level, bias.cause) == (UNEVALUATED, FAULT)
    assert "25 day(s) missing" in bias.message


def test_the_option_does_nothing_where_vapor_source_is_not_read(
    tmp_path, case, register
):
    model, product = case(JAN, spread(FIELD))
    # no windows, which would raise if it were read for them
    unread = register(write_vapor(tmp_path / "v.nc", JAN, stamp=0.5))
    want = check(tmp_path, model, product)
    for vapor in (None, unread):
        got = check(
            tmp_path, model, product, vapor_source=vapor, vapor_window_means=True
        )
        assert got == want


@pytest.mark.parametrize(
    ("case_name", "match"),
    [
        ("no_windows", "no averaging windows.*vapor_window_means"),
        ("overlap", "overlaps the one before it"),
    ],
)
def test_a_vapor_source_whose_windows_cannot_be_used_raises(
    tmp_path, case, register, case_name, match
):
    model, product = case(JAN, 400.0, model={"units": "ppmv"})
    if case_name == "no_windows":
        path = write_vapor(tmp_path / "v.nc", JAN, stamp=0.5)
    else:
        path = write_vapor_means(tmp_path / "v.nc", tile("2012-01-01", [5, 26]))
        with netCDF4.Dataset(path, "a") as nc:
            nc["avg_begin_time"][1] -= 86400.0
    with pytest.raises(ValueError, match=match):
        check(
            tmp_path,
            model,
            product,
            vapor_source=register(path),
            vapor_window_means=True,
        )


def test_a_record_of_vapor_source_is_read_once(
    tmp_path, register, register_model, fetched
):
    # a window over the month's end, whose record serves both months
    windows = tile("2012-01-01", [*FIVES[:5], 4, 5, 26])
    days = days_of("2012-01-01", "2012-02-29")
    args, vapor = means_case(tmp_path, register, register_model, "ppmv", days, windows)
    fetched.clear()
    got = by_id(surface_monthly(*args, vapor_source=vapor, vapor_window_means=True))
    assert all(r.value is not None for r in got["surface_monthly.bias"])
    assert fetched["temp"] == fetched["salt"] == len(windows) * NY * NX


@pytest.mark.parametrize("stop_above, verdict", [(1e3, "info"), (-1e3, "stop")])
def test_a_suite_judges_a_bias_converted_with_window_means(
    tmp_path, register, register_model, stop_above, verdict
):
    windows = tile("2012-01-01", FIVES)
    (model, product, quantity, region), vapor = means_case(
        tmp_path, register, register_model, "ppmv", JAN, windows
    )
    limits = {
        "surface_monthly.bias": {"stop": {"above": stop_above}, "basis": "made up"}
    }
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": limits}))
    args = {"source": model, "obs": product, "quantity": quantity}
    args |= {"region_mask": str(region), "vapor_source": vapor}
    args["vapor_window_means"] = True
    page = {
        "title": "pCO2",
        "check": {"call": "ocean_metrics.region_checks:surface_monthly", "args": args},
    }
    suite = tmp_path / "suite.yaml"
    doc = {"name": "surface", "output_dir": str(tmp_path / "out")}
    doc |= {"limits": "limits.yaml", "pages": [page]}
    suite.write_text(yaml.safe_dump(doc))
    assert run_suite(suite).verdict == verdict
