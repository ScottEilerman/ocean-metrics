"""``mixed_layer``: a run's daily mixed layer against a monthly climatology.

The runs are small synthetic ROMS files whose 10 levels sit at 5, 15, ..., 95 m in a
100 m column (a linear stretching). A column is warm in its top ``k`` levels and cold
below, so its mixed layer is at ``10k - 5`` m plus the 0.03 kg/m3 share of the 10 m step
to the first cold level. The climatology is netCDF-3 with its times in year 1, as the
product the check is for.
"""

from __future__ import annotations

import json

import cftime
import gsw
import netCDF4
import numpy as np
import pandas as pd
import pytest
import yaml

from ocean_metrics import build, mixed_layer_checks, sources
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED
from ocean_metrics.mixed_layer_checks import mixed_layer
from ocean_metrics.suites.run import run_suite

NS, NY, NX = 10, 2, 4
H, HC = 100.0, 20.0
LAND = (0, 0)
DAY = 86400.0
EPOCH = np.datetime64("2000-01-01")
WARM, COLD, SALT = 20.0, 10.0, 35.0
SIGMA_W = np.linspace(-1.0, 0.0, NS + 1)
SIGMA_R = (SIGMA_W[1:] + SIGMA_W[:-1]) / 2  # -0.95 ... -0.05, bottom first

# the model's columns: two in the product's cell of 10 E, one each in 12 E and 14 E,
# in two rows far apart in latitude
LON = np.array([10.0, 10.4, 12.0, 14.0])
LAT = np.array([10.0, 30.0])

# the product's grid: the last latitude is off the step of 2
PLON = np.arange(0.0, 360.0, 2.0)
PLAT = np.append(np.arange(-88.0, 89.0, 2.0), 89.5)


def sigma(temp):
    """Return sigma0 of water of salinity 35 and potential temperature ``temp``."""
    absolute = gsw.SA_from_SP(SALT, 0.0, 11.0, 20.0)
    return float(gsw.sigma0(absolute, gsw.CT_from_pt(absolute, temp)))


def layer(k):
    """Return the mixed layer (m) of a column warm in its top ``k`` levels."""
    return 10 * k - 5 + 10 * 0.03 / (sigma(COLD) - sigma(WARM))


def profile(k):
    """Return ``temp`` ``(NS, NY, NX)`` of columns warm in their top ``k`` levels."""
    k = np.asarray(k)
    k = k if k.ndim == 2 else np.broadcast_to(k, (NY, NX))
    level = np.arange(NS)[:, None, None]  # 0 at the bottom
    return np.where(level >= NS - k, WARM, COLD)


def days(start, stop):
    """Return the dates from ``start`` up to and with ``stop``."""
    day = np.timedelta64(1, "D")
    return list(np.arange(np.datetime64(start), np.datetime64(stop) + day))


def write_run(
    path,
    dates,
    temp=None,
    salt=SALT,
    h=H,
    lon=LON,
    lat=LAT,
    stamp=None,
    omit=(),
    zeta=0.0,
):
    """Write a daily-average record per date: its window is that day.

    ``temp`` is ``(NS, NY, NX)`` or a function of the record number. ``stamp`` writes no
    windows and stamps each record that many days after its date's start.
    """
    temp = profile(3) if temp is None else temp
    rho = ("eta_rho", "xi_rho")
    begins = np.array(
        [(np.datetime64(d) - EPOCH) / np.timedelta64(1, "D") for d in dates]
    )
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("s_rho", NS)
        nc.createDimension("eta_rho", len(lat))
        nc.createDimension("xi_rho", len(lon))
        nc.hc, nc.theta_s, nc.theta_b, nc.Vtransform = HC, 0.0, 0.0, 2
        lons, lats = np.meshgrid(lon, lat)
        mask = np.ones(lons.shape)
        mask[LAND] = 0.0
        for name, value in (
            ("lon_rho", lons),
            ("lat_rho", lats),
            ("h", np.broadcast_to(h, lons.shape)),
            ("mask_rho", mask),
            ("angle", np.zeros(lons.shape)),
            ("pm", np.full(lons.shape, 1 / 5000.0)),
            ("pn", np.full(lons.shape, 1 / 5000.0)),
        ):
            nc.createVariable(name, "f8", rho)[:] = value
        for name in ("sigma_r", "Cs_r"):
            nc.createVariable(name, "f8", ("s_rho",))[:] = SIGMA_R
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        if stamp is None:
            t[:] = (begins + 1) * DAY
            for name, values in (
                ("avg_begin_time", begins),
                ("avg_end_time", begins + 1),
            ):
                var = nc.createVariable(name, "f8", ("time",))
                var.units = "second"
                var[:] = values * DAY
        else:
            t[:] = (begins + stamp) * DAY
        for name, value, dims in (
            ("temp", temp, ("s_rho", *rho)),
            ("salt", salt, ("s_rho", *rho)),
            ("zeta", zeta, rho),
        ):
            if name in omit:
                continue
            var = nc.createVariable(name, "f8", ("time", *dims))
            shape = tuple(len(nc.dimensions[d]) for d in dims)
            for i in range(len(dates)):
                var[i] = np.broadcast_to(value(i) if callable(value) else value, shape)
    return path


def product_field(value):
    """Return a ``(12, lat, lon)`` field: ``value``, or ``value(month)``."""
    return np.stack(
        [
            np.broadcast_to(
                value(m) if callable(value) else value, (len(PLAT), len(PLON))
            )
            for m in range(1, 13)
        ]
    ).astype("f4")


def cell(lat, lon):
    """Return the index of the product's cell at ``(lat, lon)``."""
    return int(np.flatnonzero(PLAT == lat)[0]), int(np.flatnonzero(PLON == lon)[0])


def write_product(
    path,
    mld_raw=50.0,
    mld=80.0,
    months=range(1, 13),
    units="days since 0001-01-01 12:00:00",
    mask_value=1e9,
    labels=("m", "m"),
):
    """Write a monthly climatology; a field is a number, an array or ``f(month)``.

    ``-9999`` in a field is a missing value, and ``1e9`` land.
    """
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.title = "made-up climatology"
        nc.createDimension("time", None)
        nc.createDimension("lat", len(PLAT))
        nc.createDimension("lon", len(PLON))
        t = nc.createVariable("time", "i4", ("time",))
        t.units, t.calendar = units, "gregorian"
        t[:] = [
            cftime.date2num(
                cftime.DatetimeGregorian(1, m, 15, 12),
                "days since 0001-01-01 12:00:00",
                "gregorian",
            )
            for m in months
        ]
        for name, values, unit in (
            ("lat", PLAT, "degrees_N"),
            ("lon", PLON, "degrees_E"),
        ):
            var = nc.createVariable(name, "f4", (name,))
            var.units = unit
            var[:] = values
        fields = (("mld_raw", mld_raw), ("mld", mld))
        for (name, value), label in zip(fields, labels, strict=True):
            var = nc.createVariable(name, "f4", ("time", "lat", "lon"))
            if label is not None:
                var.units = label
            var.missing_value = np.float32(-9999)
            if mask_value is not None:
                var.mask_value = np.float32(mask_value)
            var.set_auto_mask(False)
            for i, month in enumerate(months):
                var[i] = product_field(value)[month - 1]
    return path


@pytest.fixture
def register(isolated_catalogs):
    """Return ``register(path) -> source name`` for a file in its own catalog."""
    counter = iter(range(1000))

    def add(path, **kwargs):
        name = f"src{next(counter)}"
        cat = build.new_catalog(title="mixed")
        build.add_source(cat, name, str(path), **kwargs)
        build.save(cat, isolated_catalogs / f"mix{name}.yaml")
        sources.read.cache_clear()
        return f"mix{name}:{name}"

    yield add
    sources.read.cache_clear()


def write_table(path, **regions):
    listed = [{"name": name, **shape} for name, shape in regions.items()]
    path.write_text(yaml.safe_dump({"source": "made up", "regions": listed}))
    return path


ALL = {"lat": [9.0, 31.0]}
SOUTH = {"lat": [9.0, 11.0]}
NORTH = {"lat": [29.0, 31.0]}


@pytest.fixture
def table(tmp_path):
    return write_table(tmp_path / "regions.yaml", all=ALL, south=SOUTH, north=NORTH)


@pytest.fixture
def case(tmp_path, register):
    """Return ``case(dates, run={...}, product={...}) -> (source, obs)``."""

    def build_case(dates=None, run=None, product=None):
        dates = days("2001-01-01", "2001-01-31") if dates is None else dates
        source = register(write_run(tmp_path / "run.nc", dates, **(run or {})))
        with pytest.warns(UserWarning, match="could not derive metadata"):
            obs = register(write_product(tmp_path / "obs.nc", **(product or {})))
        return source, obs

    return build_case


def check(source, obs, table, region="all", **kwargs):
    kwargs.setdefault("obs_variable", "mld_raw")
    return mixed_layer(source, obs, table, region, **kwargs).records


def by_id(records):
    out = {}
    for r in records:
        out.setdefault(r.id, []).append(r)
    return out


def one(records, check_id):
    (record,) = by_id(records)[check_id]
    return record


def cosine(*lats):
    return np.cos(np.radians(lats))


# -- the ratio ------------------------------------------------------------------------------


def test_the_ratio_is_the_hand_computed_one_by_region(case, table):
    k = np.array([[3, 3, 3, 3], [6, 6, 6, 6]])
    source, obs = case(run={"temp": profile(k)})
    got = check(source, obs, table, ["south", "north"])
    south = one(got, "mixed_layer.ratio.south")
    north = one(got, "mixed_layer.ratio.north")
    assert south.value == pytest.approx(layer(3) / 50, rel=1e-3)
    assert north.value == pytest.approx(layer(6) / 50, rel=1e-3)
    assert (south.when, south.level, south.quantity) == (
        "2001-01",
        None,
        "ocean_mixed_layer_thickness_defined_by_sigma_theta",
    )
    assert "region south: " in south.message
    assert f"is {layer(3):.4g} m" in south.message
    assert "50 m" in south.message
    assert "3 product cells and 31 days" in south.message
    assert "3 of the 3 boxes with a profile are judged" in south.message
    assert "mixed to the bottom" not in south.message
    assert "do not reach" not in south.message
    product = one(got, "mixed_layer.product.south")
    assert product.level == "info"
    assert "made-up climatology" in product.message
    assert "obs.nc" in product.message and obs in product.message
    assert "10 m by 0.03 kg/m3" in product.message


def test_cells_are_weighted_by_the_cosine_of_their_latitude(case, table):
    k = np.array([[3, 3, 3, 3], [6, 6, 6, 6]])
    source, obs = case(run={"temp": profile(k)})
    got = one(check(source, obs, table), "mixed_layer.ratio.all")
    south, north = cosine(10, 30)
    mean = (3 * south * layer(3) + 3 * north * layer(6)) / (3 * south + 3 * north)
    assert got.value == pytest.approx(mean / 50, rel=1e-3)


def test_columns_are_averaged_within_a_cell_before_the_cells(case, table):
    k = np.array([[3, 3, 3, 3], [2, 6, 3, 3]])  # the north's 10 E holds 2 and 6
    source, obs = case(run={"temp": profile(k)})
    got = one(check(source, obs, table, "north"), "mixed_layer.ratio.north")
    cell_10 = (layer(2) + layer(6)) / 2
    assert got.value == pytest.approx((cell_10 + 2 * layer(3)) / 3 / 50, rel=1e-3)


def test_the_layer_is_of_each_day_and_not_of_the_months_mean_profile(case, table):
    source, obs = case(
        days("2001-01-01", "2001-01-31"),
        run={"temp": lambda i: profile(2 if i % 2 else 8)},
    )
    got = one(check(source, obs, table), "mixed_layer.ratio.all")
    daily = (16 * layer(8) + 15 * layer(2)) / 31
    assert got.value == pytest.approx(daily / 50, rel=1e-3)
    assert got.value * 50 > 2.5 * layer(2)  # the mean profile is mixed to about 15 m


def test_the_criterion_is_the_callers(case, table):
    source, obs = case()
    step = sigma(COLD) - sigma(WARM)
    got = one(
        check(source, obs, table, threshold=step / 2, ref_depth=15.0),
        "mixed_layer.ratio.all",
    )
    assert got.value == pytest.approx(30 / 50, rel=1e-3)  # halfway from 25 to 35 m


def test_each_month_meets_its_own_record_across_a_year_end(case, table):
    source, obs = case(
        days("2001-12-01", "2002-02-28"), product={"mld_raw": lambda m: 10.0 * m}
    )
    got = by_id(check(source, obs, table))["mixed_layer.ratio.all"]
    assert [r.when for r in got] == ["2001-12", "2002-01", "2002-02"]
    assert [r.value for r in got] == pytest.approx(
        [layer(3) / 120, layer(3) / 10, layer(3) / 20], rel=1e-3
    )


def test_the_records_are_taken_by_their_month_not_their_place(case, table):
    source, obs = case(
        product={
            "months": [*range(7, 13), *range(1, 7)],
            "mld_raw": lambda m: 10.0 * m,
        }
    )
    got = one(check(source, obs, table), "mixed_layer.ratio.all")
    assert got.value == pytest.approx(layer(3) / 10, rel=1e-3)


@pytest.mark.parametrize("lon", [(358.6, 359.4, 0.4, 1.4), (-1.4, -0.6, 0.4, 1.4)])
def test_a_region_across_the_meridian(case, tmp_path, lon):
    raw = np.full((len(PLAT), len(PLON)), 90.0)
    for lat in LAT:
        for center, value in ((358.0, 20.0), (0.0, 40.0), (2.0, 50.0)):
            raw[cell(lat, center)] = value
    source, obs = case(run={"lon": np.array(lon)}, product={"mld_raw": raw})
    table = write_table(tmp_path / "t.yaml", all={**ALL, "lon": [-2.0, 2.0]})
    got = one(check(source, obs, table), "mixed_layer.ratio.all")
    # the south has a land cell in the west, and so no column in the cell of 358
    south, north = cosine(10, 30)
    observed = ((40 + 50) * south + (20 + 40 + 50) * north) / (2 * south + 3 * north)
    assert got.value == pytest.approx(layer(3) / observed, rel=1e-3)
    assert "over 5 product cells" in got.message


# -- what is left out -----------------------------------------------------------------------


def test_a_cell_without_profiles_and_land_are_left_out_of_both(case, table):
    raw = np.full((len(PLAT), len(PLON)), 50.0)
    raw[cell(10.0, 12.0)] = -9999.0  # no profile
    raw[cell(10.0, 14.0)] = 1e9  # land
    k = np.array([[3, 3, 9, 9], [6, 6, 6, 6]])
    source, obs = case(run={"temp": profile(k)}, product={"mld_raw": raw})
    got = one(check(source, obs, table, "south"), "mixed_layer.ratio.south")
    assert got.value == pytest.approx(layer(3) / 50, rel=1e-3)
    assert "over 1 product cells" in got.message


def test_the_field_beside_has_its_own_cells_and_is_not_judged(case, table):
    raw = np.full((len(PLAT), len(PLON)), 50.0)
    raw[cell(10.0, 14.0)] = -9999.0
    k = np.array([[3, 3, 3, 9], [6, 6, 6, 6]])
    source, obs = case(run={"temp": profile(k)}, product={"mld_raw": raw})
    got = check(source, obs, table, "south", obs_beside="mld")
    judged = one(got, "mixed_layer.ratio.south")
    beside = one(got, "mixed_layer.ratio_beside.south")
    assert judged.value == pytest.approx(layer(3) / 50, rel=1e-3)
    assert beside.value == pytest.approx((2 * layer(3) + layer(9)) / 3 / 80, rel=1e-3)
    assert (judged.level, beside.level) == (None, "info")
    assert "that of mld 80 m, over 3 product cells" in beside.message


def test_fewer_cells_than_needed_is_could_not_evaluate(case, table):
    source, obs = case()
    got = one(check(source, obs, table, min_cells=7), "mixed_layer.ratio.all")
    assert (got.level, got.cause, got.value) == (UNEVALUATED, FAULT, None)
    assert "6 product cell(s)" in got.message
    assert one(check(source, obs, table, min_cells=6), "mixed_layer.ratio.all").value


def test_a_product_with_no_value_in_the_region_is_could_not_evaluate(case, table):
    source, obs = case(product={"mld_raw": -9999.0})
    got = one(check(source, obs, table), "mixed_layer.ratio.all")
    assert (got.level, got.cause, got.value) == (UNEVALUATED, FAULT, None)


def test_columns_without_a_mixed_layer_are_counted_apart_and_left_out(case, table):
    # of the south's three wet columns: one all warm, one 8 m deep, one with a layer
    h = np.array([[H, H, 8.0, H], [H, H, H, H]])
    k = np.array([[3, NS, 3, 3], [3, 3, 3, 3]])
    source, obs = case(run={"temp": profile(k), "h": h})
    got = check(source, obs, table, "south", max_mixed_to_bottom=1.0)
    got = one(got, "mixed_layer.ratio.south")
    assert got.value == pytest.approx(layer(3) / 50, rel=1e-3)
    assert "33.3% of the region's column-days do not reach 10 m" in got.message
    # of the two columns that do reach it
    assert "0.0% of the column-days in the boxes judged, 50.0% in all" in got.message
    assert "as shallow" not in got.message


def test_a_column_with_no_level_near_the_surface_is_said(case, table):
    h = np.array([[H, H, H, 500.0], [H, H, H, H]])  # its top level is at 25 m
    source, obs = case(run={"h": h})
    got = one(check(source, obs, table, "south"), "mixed_layer.ratio.south")
    assert "33.3% have no level as shallow as 10 m" in got.message
    assert "mixed to the bottom" not in got.message


# -- cells too often mixed to the bottom ------------------------------------------------

FEBRUARY = days("2001-02-01", "2001-02-28")
# 25 columns in the cell of 10 E, 700 column-days in February, and one in 12 E
CROWD = np.append(np.linspace(9.1, 10.9, 25), 12.0)


def mixed_column_days(total):
    """Return ``temp(record)``: ``total`` column-days of the north's 10 E all warm."""

    def temp(i):
        k = np.full((NY, len(CROWD)), 3)
        k[1, : total // 28 + (i < total % 28)] = NS
        return profile(k)

    return temp


def row_of(result):
    (row,) = result.table.to_dict("records")
    return row


@pytest.mark.parametrize(
    ("mixed", "judged"),
    [(63, True), (70, True), (77, False)],  # of 700 column-days: 9, 10 and 11 %
)
def test_a_cell_over_a_tenth_mixed_is_left_out_of_both_sides(
    case, table, mixed, judged
):
    raw = np.full((len(PLAT), len(PLON)), 50.0)
    raw[cell(30.0, 10.0)] = 20.0
    source, obs = case(
        FEBRUARY,
        run={"lon": CROWD, "temp": mixed_column_days(mixed)},
        product={"mld_raw": raw},
    )
    result = mixed_layer(
        source, obs, table, "north", obs_variable="mld_raw", obs_beside="mld"
    )
    ratio = one(result.records, "mixed_layer.ratio.north")
    observed = 35.0 if judged else 50.0
    assert ratio.value == pytest.approx(layer(3) / observed, rel=1e-3)
    beside = one(result.records, "mixed_layer.ratio_beside.north")
    assert beside.value == pytest.approx(layer(3) / 80, rel=1e-3)
    assert f"over {1 + judged} product cells" in beside.message
    assert f"{1 + judged} of the 2 boxes with a profile are judged" in ratio.message
    assert ("(1 left out as mixed to the bottom)" in ratio.message) is not judged
    assert "deeper part" not in ratio.message
    row = row_of(result)
    assert (row["region"], row["month"]) == ("north", "2001-02")
    assert row["boxes_with_profile"] == 2
    assert row["boxes_judged"] == 1 + judged
    assert row["boxes_mixed_to_bottom"] == 1 - judged
    assert row["share_to_bottom_all"] == pytest.approx(mixed / 728)
    assert row["share_to_bottom_judged"] == pytest.approx(mixed / 728 * judged)
    assert row["share_shallower_than_ref"] == 0
    assert row["model_mean"] == pytest.approx(layer(3), rel=1e-3)
    assert row["product_mean"] == pytest.approx(observed)
    assert row["ratio"] == ratio.value
    assert row["ratio_beside"] == beside.value
    assert np.isnan(row["ratio_reanalysis"])
    assert row["ratio_lower_bound"] > row["ratio"] or not mixed


def test_the_share_that_is_left_out_is_the_callers(case, table):
    source, obs = case(FEBRUARY, run={"lon": CROWD, "temp": mixed_column_days(77)})
    got = check(source, obs, table, "north", max_mixed_to_bottom=0.2)
    assert "2 of the 2 boxes" in one(got, "mixed_layer.ratio.north").message
    with pytest.raises(ValueError, match="share, 0 to 1"):
        check(source, obs, table, "north", max_mixed_to_bottom=10)


def test_a_region_left_with_too_few_cells_by_the_rule(case, table):
    source, obs = case(FEBRUARY, run={"lon": CROWD, "temp": mixed_column_days(77)})
    got = one(
        check(source, obs, table, "north", min_cells=2), "mixed_layer.ratio.north"
    )
    assert (got.level, got.cause, got.value) == (UNEVALUATED, FAULT, None)
    assert "1 product cell(s)" in got.message
    assert "(1 left out as mixed to the bottom)" in got.message


def test_fewer_than_half_judged_is_said_to_speak_for_the_deeper_part(case, table):
    k = np.array([[3, 3, NS, NS], [3, 3, 3, 3]])
    source, obs = case(run={"temp": profile(k)})
    got = check(source, obs, table, "south")
    record = one(got, "mixed_layer.ratio.south")
    assert record.value == pytest.approx(layer(3) / 50, rel=1e-3)
    assert "1 of the 3 boxes with a profile are judged" in record.message
    assert "none of the column-days" not in record.message
    assert "0.0% of the column-days in the boxes judged, 66.7% in all" in record.message
    assert "speaks for the region's deeper part" in record.message


@pytest.mark.parametrize("zeta", [0.0, 2.0])
def test_the_lower_bound_counts_a_mixed_column_day_at_its_water_depth(
    case, tmp_path, zeta
):
    # the cell of 12 E: a 60 m column, mixed to the bottom on 16 of the 31 days
    h = np.array([[H, H, 60.0, H], [H, H, H, H]])

    def temp(i):
        k = np.full((NY, NX), 3)
        k[0, 2] = NS if i < 16 else 3
        return profile(k)

    source, obs = case(run={"h": h, "temp": temp, "zeta": zeta})
    table = write_table(tmp_path / "t.yaml", one={**SOUTH, "lon": [11.0, 13.0]})
    got = check(source, obs, table, "one")
    bound = one(got, "mixed_layer.ratio_lower_bound.one")
    assert bound.level == "info"
    assert "water depth" in bound.message
    # a day with a layer: levels a tenth of the column apart, warm in the top 3
    dz = (60.0 + zeta) / NS
    layered = 2.5 * dz + dz * 0.03 / (sigma(COLD) - sigma(WARM))
    mean = (16 * (60.0 + zeta) + 15 * layered) / 31
    assert bound.value == pytest.approx(mean / 50, rel=1e-3)
    judged = one(got, "mixed_layer.ratio.one")
    assert (judged.level, judged.value) == (UNEVALUATED, None)


def test_the_reanalysis_has_the_rule_and_the_models_cells(
    case, register, tmp_path, table
):
    k = np.array([[3, 3, 3, NS], [3, 3, 3, 3]])  # the model mixes 14 E
    temp = warm_to(30.0)
    temp[:, :, 1:3] = warm_to(100.0)[:, :, 1:3]  # the reanalysis mixes 12 E
    source, obs = case(run={"temp": profile(k)})
    reanalysis = register(write_reanalysis(tmp_path / "re.nc", JAN, temp))
    got = check(source, obs, table, "south", reanalysis=reanalysis)
    record = one(got, "mixed_layer.ratio_reanalysis.south")
    assert "over 1 product cells" in record.message
    assert record.value == pytest.approx(layer(3) / reanalysis_layer(30, 40), rel=1e-3)
    assert "2 of the 3 boxes" in one(got, "mixed_layer.ratio.south").message


def test_the_reanalysis_land_is_no_part_of_a_cells_share(
    case, register, tmp_path, table
):
    # the cell of 12 E: land, a column with a layer and one mixed to the bottom
    lon = np.array([10.0, 11.5, 12.0, 12.5, 13.5])
    temp = np.broadcast_to(warm_to(30.0)[:, :, :1], (len(DEPTHS), len(RLAT), 5)).copy()
    temp[:, :, 1] = np.nan
    temp[:, :, 3] = WARM
    source, obs = case()
    path = write_reanalysis(tmp_path / "re.nc", JAN, temp, lon=lon)
    got = check(
        source,
        obs,
        table,
        "south",
        reanalysis=register(path),
        max_mixed_to_bottom=0.4,
    )
    record = one(got, "mixed_layer.ratio_reanalysis.south")
    assert "over 2 product cells" in record.message  # 10 E and 14 E


def test_a_month_that_is_not_evaluated_has_an_empty_row(case, table):
    source, obs = case(JAN[:10])
    result = mixed_layer(source, obs, table, "south", obs_variable="mld_raw")
    row = row_of(result)
    assert (row["region"], row["month"]) == ("south", "2001-01")
    assert pd.isna(row["boxes_judged"]) and np.isnan(row["ratio"])


# -- the days -------------------------------------------------------------------------------


JAN = days("2001-01-01", "2001-01-31")


@pytest.mark.parametrize(
    ("dates", "causes"),
    [
        (JAN[:4] + JAN[5:], [FAULT]),  # a day missing
        (JAN[:10], [NOT_DUE]),  # the run ends in the month
        (JAN[:4] + JAN[5:10], [FAULT]),  # ... with a day lost
        (JAN[9:], [FAULT]),  # it started mid-month
    ],
)
def test_a_month_without_every_day_is_not_evaluated(case, table, dates, causes):
    source, obs = case(dates)
    got = by_id(check(source, obs, table, obs_beside="mld"))
    for check_id in (
        "mixed_layer.ratio.all",
        "mixed_layer.ratio_beside.all",
        "mixed_layer.ratio_lower_bound.all",
    ):
        assert [(r.level, r.cause) for r in got[check_id]] == [
            (UNEVALUATED, c) for c in causes
        ]


def test_a_missing_month_and_an_unfinished_one(case, table):
    source, obs = case(JAN + days("2001-03-01", "2001-03-02"))
    got = by_id(check(source, obs, table))["mixed_layer.ratio.all"]
    assert [(r.when, r.cause) for r in got] == [
        ("2001-01", None),
        ("2001-02", FAULT),
        ("2001-03", NOT_DUE),
    ]
    assert got[0].value == pytest.approx(layer(3) / 50, rel=1e-3)


def test_two_records_on_one_day_spoil_only_their_month(tmp_path, register, case, table):
    _, obs = case()
    dates = days("2001-01-01", "2001-02-28")
    begins = [(np.datetime64(d) - EPOCH) / np.timedelta64(1, "D") for d in dates]

    def stamped(name, second):
        stamps = np.array(begins) + 0.5
        path = write_run(tmp_path / name, dates, stamp=0.5)
        stamps[4] = stamps[3] + second  # a second record of January 4, none of the 5th
        with netCDF4.Dataset(path, "a") as nc:
            nc["ocean_time"][:] = stamps * DAY
        return register(path)

    got = by_id(check(stamped("doubled.nc", 0.25), obs, table))
    got = got["mixed_layer.ratio.all"]
    assert [(r.when, r.level, r.cause) for r in got] == [
        ("2001-01", UNEVALUATED, FAULT),
        ("2001-02", None, None),
    ]
    assert "30 of the 31 days" in got[0].message
    assert "1 record(s) on a day it has already" in got[0].message
    # the same stamp twice is a broken source
    with pytest.raises(ValueError, match="times do not increase"):
        check(stamped("same.nc", 0.0), obs, table)


# -- what cannot be read ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("product", "match"),
    [
        ({"months": range(1, 12)}, "12 records"),
        ({"months": [1, *range(1, 12)]}, "12 records"),
        ({"months": []}, "12 records"),
        ({"units": "months since 0001-01-01"}, "calendar month"),
        ({"mask_value": None}, r"holds 1e\+09"),
        ({"mld_raw": -5.0}, "holds -5"),
        ({"mld_raw": 0.0}, "holds 0"),
        ({"mld_raw": 2e4}, "holds 20000"),
    ],
)
def test_a_product_that_cannot_be_used_raises(
    tmp_path, register, table, product, match
):
    source = register(write_run(tmp_path / "run.nc", JAN))
    if product.get("mask_value", 1) is None:
        product = {**product, "mld_raw": 1e9}
    path = write_product(tmp_path / "obs.nc", **product)
    obs = register(path, probe=False)
    with pytest.raises(ValueError, match=match):
        check(source, obs, table)


def test_a_field_the_product_lacks_raises_naming_what_it_has(case, table):
    source, obs = case()
    with pytest.raises(
        ValueError, match=r"has no mld_dt \(it has \['mld', 'mld_raw'\]"
    ):
        check(source, obs, table, obs_variable="mld_dt")


def test_a_field_the_entry_renames_goes_by_its_name_in_the_file(
    tmp_path, register, table
):
    source = register(write_run(tmp_path / "run.nc", JAN))
    path = write_product(tmp_path / "obs.nc")
    obs = register(path, probe=False, standard_names={"mld_raw": "made_up_name"})
    got = one(check(source, obs, table), "mixed_layer.ratio.all")
    assert got.value == pytest.approx(layer(3) / 50, rel=1e-3)


@pytest.mark.parametrize("lat", [88.5, 89.2])  # the row of 88, and that of 89.5
def test_a_region_that_needs_the_irregular_row_raises(case, tmp_path, lat):
    source, obs = case(run={"lat": np.array([10.0, lat])})
    table = write_table(tmp_path / "t.yaml", south=SOUTH, polar={"lat": [88.0, 89.4]})
    assert one(check(source, obs, table, "south"), "mixed_layer.ratio.south").value
    with pytest.raises(ValueError, match="not on its regular latitude step"):
        check(source, obs, table, "polar")


def test_an_entry_with_axes_uses_them(tmp_path, register, table):
    source = register(write_run(tmp_path / "run.nc", JAN))
    path = write_product(tmp_path / "obs.nc", units="days since 2000-01-01")
    with netCDF4.Dataset(path, "a") as nc:
        nc["time"][:] = [15 + 30 * i for i in range(12)]
        nc.renameVariable("lat", "y")
        nc["y"].units = "1"  # found by the entry's axes alone
    obs = register(path, probe=False, axes={"T": "time", "X": "lon", "Y": "y"})
    got = one(check(source, obs, table), "mixed_layer.ratio.all")
    assert got.value == pytest.approx(layer(3) / 50, rel=1e-3)


def test_a_temperature_that_is_missing_in_a_region_raises(case, table):
    temp = profile(3).astype(float)
    temp[2, 0, 1] = np.nan  # a wet cell of the south
    source, obs = case(run={"temp": temp})
    assert one(check(source, obs, table, "north"), "mixed_layer.ratio.north").value
    with pytest.raises(ValueError, match="temp, salt or zeta is not finite"):
        check(source, obs, table, "south")


def test_a_source_without_records_raises(tmp_path, register, case, table):
    _, obs = case()
    with pytest.raises(ValueError, match="no records"):
        check(
            register(write_run(tmp_path / "none.nc", [], temp=profile(3))), obs, table
        )


def test_arguments_that_cannot_be_raise(case, table, tmp_path):
    source, obs = case()
    with pytest.raises(ValueError, match="min_cells"):
        check(source, obs, table, min_cells=0)
    with pytest.raises(ValueError, match="each region once"):
        check(source, obs, table, ["south", "south"])
    with pytest.raises(ValueError, match="several regions need a region table"):
        check(source, obs, tmp_path / "mask.nc", ["a", "b"])
    with pytest.raises(ValueError, match="reanalysis needs a region table"):
        check(source, obs, tmp_path / "mask.nc", "a", reanalysis=obs)


def test_a_mask_file_gives_ids_without_a_region(case, tmp_path):
    source, obs = case()
    mask = tmp_path / "mask.nc"
    with netCDF4.Dataset(mask, "w") as nc:
        nc.createDimension("y", NY)
        nc.createDimension("x", NX)
        nc.createVariable("mask", "f8", ("y", "x"))[:] = 1.0
    got = mixed_layer(source, obs, mask, obs_variable="mld_raw").records
    assert [r.id for r in got] == [
        "mixed_layer.product",
        "mixed_layer.ratio",
        "mixed_layer.ratio_lower_bound",
    ]
    assert got[1].value == pytest.approx(layer(3) / 50, rel=1e-3)


def test_the_run_is_read_a_day_at_a_time_once_for_all_regions(case, table, monkeypatch):
    from ocean_metrics import mld

    source, obs = case()
    real, shapes = mld.potential_density, []

    def spy(temp, *args):
        shapes.append(temp.shape)
        return real(temp, *args)

    monkeypatch.setattr(mld, "potential_density", spy)
    check(source, obs, table, ["all", "south"])
    assert shapes == [(NS, 7)] * 31  # the union of the regions, one day each


def test_the_columns_are_cut_into_blocks_without_changing_a_value(
    case, table, monkeypatch
):
    from ocean_metrics import mixed_layer_checks

    k = np.array([[2, 3, 4, 5], [6, 7, 8, 9]])
    source, obs = case(run={"temp": profile(k)})
    whole = check(source, obs, table)
    monkeypatch.setattr(mixed_layer_checks, "_BLOCK", 3)
    assert check(source, obs, table) == whole
    assert any(r.value for r in whole)


# -- units, the sea surface, and what is not finite -------------------------------------


@pytest.mark.parametrize(
    ("label", "value"),
    [("m", 50.0), ("meters", 50.0), (None, 50.0), ("cm", 5000.0), ("km", 0.05)],
)
def test_a_length_in_any_unit_is_taken_in_m(case, table, label, value):
    source, obs = case(
        product={"mld_raw": value, "mld": value, "labels": (label, label)}
    )
    got = check(source, obs, table, obs_beside="mld")
    for check_id in ("mixed_layer.ratio.all", "mixed_layer.ratio_beside.all"):
        assert one(got, check_id).value == pytest.approx(layer(3) / 50, rel=1e-3)
    assert "of mld_raw 50 m" in one(got, "mixed_layer.ratio.all").message


@pytest.mark.parametrize("label", ["n/a", "kg", "no such unit", ""])
@pytest.mark.parametrize("field", [0, 1])
def test_a_field_that_is_not_a_length_is_refused(case, table, label, field):
    labels = ["m", "m"]
    labels[field] = label
    source, obs = case(product={"labels": tuple(labels)})
    name = ("mld_raw", "mld")[field]
    match = f"{name} has the units {label!r}, which are not a length"
    with pytest.raises(ValueError, match=match):
        check(source, obs, table, obs_beside="mld")


def test_the_products_file_is_named_without_its_folders(case, table, tmp_path):
    source, obs = case()
    message = one(check(source, obs, table), "mixed_layer.product.all").message
    assert "(file obs.nc;" in message
    assert str(tmp_path) not in message


def test_depths_are_below_the_sea_surface(case, table):
    # 99 m of water under 1 m of sea level: the same levels below the surface
    source, obs = case(run={"h": 99.0, "zeta": 1.0})
    got = one(check(source, obs, table), "mixed_layer.ratio.all")
    assert got.value == pytest.approx(layer(3) / 50, rel=1e-3)


@pytest.mark.parametrize("name", ["salt", "zeta"])
def test_a_fill_in_a_region_raises(case, table, name):
    value = np.full((NS, NY, NX) if name == "salt" else (NY, NX), 0.0)
    value[...] = SALT if name == "salt" else 0.0
    value[..., 0, 1] = 1e37
    source, obs = case(run={name: value})
    with pytest.raises(ValueError, match="temp, salt or zeta is not finite"):
        check(source, obs, table, "south")


def _no_density(monkeypatch, levels):
    """Leave out one density, in the second column, of the source with ``levels``."""
    from ocean_metrics import mld

    real = mld.potential_density

    def lacking(temp, *args):
        sigma0 = real(temp, *args)
        if temp.sizes["s_rho"] == levels:
            sigma0[2, 1] = np.nan
        return sigma0

    monkeypatch.setattr(mld, "potential_density", lacking)


def test_a_density_that_is_not_finite_raises(case, table, monkeypatch):
    source, obs = case()
    _no_density(monkeypatch, NS)
    match = (
        r"src0': the density is not finite on 2001-01-01 in the cell at row 0, column 2"
    )
    with pytest.raises(ValueError, match=match):
        check(source, obs, table)


def test_a_salinity_far_below_0_is_not_fresh_water(case, table):
    salt = np.full((NS, NY, NX), SALT)
    salt[2, 0, 1] = -999.0  # a fill that nothing declares
    with pytest.raises(ValueError, match="the density is not finite on 2001-01-01"):
        check(*case(run={"salt": salt}), table)


@pytest.mark.parametrize("low", [-0.001, -0.6])
def test_a_salinity_below_0_counts_as_fresh_water(case, register, tmp_path, table, low):
    fresh, below = (np.full((NS, NY, NX), SALT) for _ in range(2))
    fresh[-2:, 0, 1], below[-2:, 0, 1] = 0.0, low  # a river's plume on top
    source, obs = case(run={"salt": below})
    path = write_run(
        tmp_path / "fresh.nc", days("2001-01-01", "2001-01-31"), salt=fresh
    )
    got, want = check(source, obs, table), check(register(path), obs, table)
    assert [r.value for r in got] == [r.value for r in want]
    assert one(got, "mixed_layer.ratio.all").value


def test_a_reanalysis_density_that_is_not_finite_leaves_its_month_unevaluated(
    case, register, tmp_path, table, monkeypatch
):
    source, obs = case()
    _no_density(monkeypatch, len(DEPTHS))
    path = write_reanalysis(tmp_path / "re.nc", JAN, warm_to(30.0))
    got = check(source, obs, table, reanalysis=register(path))
    record = one(got, "mixed_layer.ratio_reanalysis.all")
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert "the density is not finite on 2001-01-01" in record.message
    assert "latitude 10, longitude 11.5" in record.message
    assert one(got, "mixed_layer.ratio.all").value


def test_an_undeclared_fill_of_the_reanalysis_is_a_missing_value(
    case, register, tmp_path, table
):
    source, obs = case()
    temp = warm_to(30.0)
    temp[6, :, :] = 1e37  # below the bottom
    salt = np.where(temp == 1e37, 1e37, SALT)
    path = write_reanalysis(tmp_path / "re.nc", JAN, temp, salt=salt)
    got = check(source, obs, table, reanalysis=register(path))
    record = one(got, "mixed_layer.ratio_reanalysis.all")
    assert record.value == pytest.approx(layer(3) / reanalysis_layer(30, 40), rel=1e-3)


def test_a_reanalysis_that_loses_a_point_after_the_first_day_is_not_used(
    case, register, tmp_path, table
):
    source, obs = case()

    def temp(i):
        out = warm_to(30.0)
        if i == 3:
            out[6, 0, 0] = np.nan
        return out

    path = write_reanalysis(tmp_path / "re.nc", JAN, temp)
    got = check(source, obs, table, reanalysis=register(path))
    record = one(got, "mixed_layer.ratio_reanalysis.all")
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert "on 2001-01-04" in record.message


def test_a_run_whose_times_go_back_raises(case, table):
    # January to March, then January again: no month may pass in silence
    source, obs = case(days("2001-01-01", "2001-03-31") + JAN)
    with pytest.raises(ValueError, match="times do not increase"):
        check(source, obs, table)


# -- the reanalysis ---------------------------------------------------------------------------

DEPTHS = np.array([1.0, 8.0, 12.0, 20.0, 30.0, 40.0, 60.0])
RLON = np.array([10.0, 11.5, 12.0, 13.5])  # the last in the cell of 14 E
RLAT = np.array([10.0, 20.0, 29.5])  # inside the outline of the model's grid


def _salinity_of(temp):
    """Return the salinity of ``temp``, or of ``temp(day)``: missing where it is."""
    if callable(temp):
        return lambda i: _salinity_of(temp(i))
    return np.where(np.isnan(temp), np.nan, SALT)


def write_reanalysis(
    path, dates, temp, salt=None, lon=RLON, lat=RLAT, salinity="sea_water_salinity"
):
    """Write daily ``temp`` ``(depth, lat, lon)``, NaN below the bottom, and salinity."""
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        for name, values, std, unit in (
            ("depth", DEPTHS, "depth", "m"),
            ("latitude", lat, "latitude", "degrees_north"),
            ("longitude", lon, "longitude", "degrees_east"),
        ):
            nc.createDimension(name, len(values))
            var = nc.createVariable(name, "f8", (name,))
            var.standard_name, var.units = std, unit
            var[:] = values
        nc["depth"].positive = "down"
        t = nc.createVariable("time", "f8", ("time",))
        t.units, t.standard_name = "days since 2000-01-01", "time"
        t[:] = [(np.datetime64(d) - EPOCH) / np.timedelta64(1, "D") for d in dates]
        dims = ("time", "depth", "latitude", "longitude")
        for name, std, unit, value in (
            ("thetao", "sea_water_potential_temperature", "degree_C", temp),
            (
                "so",
                salinity,
                "1e-3",
                _salinity_of(temp) if salt is None else salt,
            ),
        ):
            var = nc.createVariable(name, "f4", dims, fill_value=-999.0)
            var.standard_name, var.units = std, unit
            each = [value(i) if callable(value) else value for i in range(len(dates))]
            var[:] = np.ma.masked_invalid(np.stack(each))
    return path


def warm_to(depth):
    """Return ``(depth, lat, lon)`` of water warm down to ``depth`` m."""
    cold = DEPTHS > depth
    return np.broadcast_to(
        np.where(cold, COLD, WARM)[:, None, None], (len(DEPTHS), len(RLAT), len(RLON))
    ).copy()


def reanalysis_layer(d0, d1):
    """Return the layer of a column whose last warm and first cold depths these are."""
    return d0 + (d1 - d0) * 0.03 / (sigma(COLD) - sigma(WARM))


def test_the_reanalysis_is_set_beside_on_the_judged_cells(
    case, register, tmp_path, table
):
    raw = np.full((len(PLAT), len(PLON)), 50.0)
    raw[cell(10.0, 14.0)] = -9999.0
    temp = warm_to(30.0)
    temp[:, :, 3] = warm_to(20.0)[:, :, 3]  # 14 E: not a judged cell
    temp[4:, :, 0] = np.nan  # at 10 E the bottom is above the first cold water
    temp[:, :, 1] = np.nan  # land
    source, obs = case(product={"mld_raw": raw})
    reanalysis = register(write_reanalysis(tmp_path / "re.nc", JAN, temp))
    got = check(source, obs, table, "south", reanalysis=reanalysis)
    record = one(got, "mixed_layer.ratio_reanalysis.south")
    assert record.level == "info"
    # only 12 E of the judged cells has a layer in the reanalysis
    assert record.value == pytest.approx(layer(3) / reanalysis_layer(30, 40), rel=1e-3)
    assert "over 1 product cells" in record.message
    assert one(got, "mixed_layer.ratio.south").value == pytest.approx(
        layer(3) / 50, rel=1e-3
    )


def test_a_reanalysis_may_call_its_salinity_practical(case, register, tmp_path, table):
    source, obs = case()
    path = write_reanalysis(
        tmp_path / "re.nc",
        JAN,
        warm_to(30.0),
        salinity="sea_water_practical_salinity",
    )
    got = check(source, obs, table, reanalysis=register(path))
    record = one(got, "mixed_layer.ratio_reanalysis.all")
    assert record.value == pytest.approx(layer(3) / reanalysis_layer(30, 40), rel=1e-3)


def test_a_reanalysis_without_a_day_leaves_its_record_unevaluated(
    case, register, tmp_path, table
):
    source, obs = case()
    reanalysis = register(
        write_reanalysis(tmp_path / "re.nc", JAN[:4] + JAN[5:], warm_to(30.0))
    )
    got = check(source, obs, table, reanalysis=reanalysis)
    record = one(got, "mixed_layer.ratio_reanalysis.all")
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert "has no 2001-01-05" in record.message
    assert one(got, "mixed_layer.ratio.all").value


def test_a_reanalysis_whose_salinity_is_missing_elsewhere_is_not_used(
    case, register, tmp_path, table
):
    source, obs = case()
    salt = np.full((len(DEPTHS), len(RLAT), len(RLON)), SALT)
    salt[3, 0, 0] = np.nan
    reanalysis = register(
        write_reanalysis(tmp_path / "re.nc", JAN, warm_to(30.0), salt=salt)
    )
    got = check(source, obs, table, reanalysis=reanalysis)
    record = one(got, "mixed_layer.ratio_reanalysis.all")
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert "at other points" in record.message


def test_a_region_with_no_reanalysis_column_is_could_not_evaluate(
    case, register, tmp_path, table
):
    source, obs = case()
    reanalysis = register(
        write_reanalysis(tmp_path / "re.nc", JAN, warm_to(30.0)[:, :2], lat=RLAT[:2])
    )
    got = check(source, obs, table, "north", reanalysis=reanalysis)
    record = one(got, "mixed_layer.ratio_reanalysis.north")
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert "no column in the reanalysis" in record.message


# -- in a suite -------------------------------------------------------------------------------


def test_a_suite_judges_the_ratio_by_the_limits_file(
    case, register, tmp_path, table, monkeypatch
):
    k = np.array([[5, 5, 5, 5], [9, 9, 9, 9]])
    source, obs = case(run={"temp": profile(k)})
    empty = register(write_run(tmp_path / "none.nc", [], temp=profile(3)))
    reanalysis = register(write_reanalysis(tmp_path / "re.nc", JAN, warm_to(30.0)))
    monkeypatch.chdir(tmp_path)
    args = {
        "source": source,
        "obs": obs,
        "region_mask": str(table),
        "mask_variable": ["south", "north"],
        "obs_variable": "mld_raw",
        "obs_beside": "mld",
        "reanalysis": reanalysis,
    }
    call = "ocean_metrics.mixed_layer_checks:mixed_layer"
    suite = {
        "name": "mixed",
        "output_dir": str(tmp_path / "out"),
        "limits": "limits.yaml",
        "pages": [
            {"title": "mixed layer", "check": {"call": call, "args": args}},
            {
                "title": "no run",
                "check": {"call": call, "args": {**args, "source": empty}},
            },
        ],
    }
    limit = {"report": {"above": 1.6, "below": 0.5}, "basis": "made up"}
    (tmp_path / "limits.yaml").write_text(
        yaml.safe_dump({"checks": {"mixed_layer.ratio.*": limit}})
    )
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite))
    result = run_suite(tmp_path / "suite.yaml")
    written = json.loads(result.checks_file.read_text())["checks"]
    got = {r["id"]: r["level"] for r in written if r["source"] == source}
    assert result.verdict == "unevaluated"  # the page of the empty run
    assert got == {
        "mixed_layer.product.south": "info",
        "mixed_layer.ratio.south": "pass",  # 45 m against 50 m
        "mixed_layer.ratio_beside.south": "info",
        "mixed_layer.ratio_reanalysis.south": "info",
        "mixed_layer.ratio_lower_bound.south": "info",
        "mixed_layer.product.north": "info",
        "mixed_layer.ratio.north": "report",  # 85 m against 50 m
        "mixed_layer.ratio_beside.north": "info",
        "mixed_layer.ratio_reanalysis.north": "info",
        "mixed_layer.ratio_lower_bound.north": "info",
    }
    (broken,) = [r for r in written if r["source"] != source]
    (table_file,) = (tmp_path / "out").rglob("*.csv")
    frame = pd.read_csv(table_file)
    assert list(frame["region"]) == ["south", "north"]
    assert list(frame["boxes_judged"]) == [3, 3]
    assert (broken["level"], broken["cause"]) == ("unevaluated", "fault")


def test_a_ratio_inside_the_limits_passes(case, tmp_path, table):
    source, obs = case()  # 25 m against 50 m
    from ocean_metrics.checks import judge
    from ocean_metrics.limits import Limits

    limits = Limits.model_validate(
        {
            "checks": {
                "mixed_layer.ratio.*": {
                    "report": {"above": 2.0, "below": 0.4},
                    "basis": "made up",
                }
            }
        }
    )
    record = one(check(source, obs, table), "mixed_layer.ratio.all")
    assert judge(record, limits).level == "pass"


def test_each_day_of_the_reanalysis_is_read_at_the_cost_of_its_chunks(
    case, register, tmp_path, table, monkeypatch
):
    source, obs = case()
    reanalysis = register(write_reanalysis(tmp_path / "re.nc", JAN, warm_to(30.0)))
    read = []
    real = mixed_layer_checks.values_of
    monkeypatch.setattr(
        mixed_layer_checks, "values_of", lambda x: read.append(x.shape) or real(x)
    )
    check(source, obs, table, reanalysis=reanalysis)
    assert len(read) == 2 * len(JAN)  # temperature and salinity of each day
