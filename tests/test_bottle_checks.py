"""``beside_bottles``: a ROMS file's field beside bottle samples, by region and depth.

The grid is a made-up 5 x 6 patch of open ocean with 4 equally spaced levels over 100 m
(``hc = 0`` and ``Cs_r = sigma_r``), so with a flat surface the level centers lie at
87.5, 62.5, 37.5 and 12.5 m. The field is linear in depth, ``1000 + 2 * depth`` mmol/m3,
and the in-situ density that converts it is computed here with gsw.
"""

from __future__ import annotations

import json

import gsw
import netCDF4
import numpy as np
import pytest
import yaml

from ocean_metrics import limits
from ocean_metrics.bottle_checks import beside_bottles
from ocean_metrics.checks import UNEVALUATED
from ocean_metrics.suites.run import run_suite

NY, NX, NS = 5, 6, 4
H = 100.0
SIGMA = (np.arange(NS) + 0.5) / NS - 1.0  # bottom level first
LON = 200.0 + 0.5 * np.arange(NX)  # 0 to 360
LAT = -20.0 + 0.5 * np.arange(NY)
TEMP, SALT = 20.0, 35.0
EPOCH = np.datetime64("2000-01-01")
DATE = "2010-06-15"
BANDS = {"top": [0, 50], "deep": [50, 100]}


def profile(depth):
    return 1000.0 + 2.0 * np.asarray(depth, dtype=float)


def density(depth, lon=201.0, lat=-19.0):
    """In-situ density (kg/m3) of the made-up water at a depth below the surface."""
    p = gsw.p_from_z(-depth, lat)
    sa = gsw.SA_from_SP(SALT, p, lon, lat)
    return float(gsw.rho(sa, gsw.CT_from_pt(sa, TEMP), p))


def centers(zeta=0.0):
    """Depth of each level center below the surface, bottom level first."""
    return -SIGMA * (H + zeta)


def model_at(depth, i=2, j=2, zeta=0.0):
    """The file's value in umol/kg at a sample, converted at the levels."""
    z = centers(zeta)
    # the field holds the flat surface's profile, whatever zeta is
    conc = [
        profile(d0) / density(d, LON[i], LAT[j]) * 1000
        for d0, d in zip(centers(), z, strict=True)
    ]
    return float(np.interp(depth, z[::-1], conc[::-1]))


def write_grid(path, mask=None, vertical=True, lon_shift=0.0, h=H, hc=0.0, cs=SIGMA):
    mask = np.ones((NY, NX)) if mask is None else mask
    lon, lat = np.meshgrid(LON + lon_shift, LAT)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("eta_rho", NY)
        nc.createDimension("xi_rho", NX)
        nc.createDimension("s_rho", NS)
        for name, values in (
            ("lon_rho", lon),
            ("lat_rho", lat),
            ("mask_rho", mask),
            ("h", np.broadcast_to(h, lon.shape)),
        ):
            nc.createVariable(name, "f8", ("eta_rho", "xi_rho"))[:] = values
        if vertical:
            nc.hc, nc.theta_s, nc.theta_b = hc, 5.0, 2.0
            nc.createVariable("sigma_r", "f8", ("s_rho",))[:] = SIGMA
            if cs is not None:
                nc.createVariable("Cs_r", "f8", ("s_rho",))[:] = cs
    return path


def write_file(
    path,
    fields=None,
    *,
    zeta=None,
    dates=(DATE,),
    units="mMol m-3",
    own_vertical=None,
    tdim="ocean_time",
    level_numbers=False,
    chunks=None,
    omit=(),
    temp=TEMP,
    salt=SALT,
    attrs=None,
    scalars=None,
    time_units=("second", "Time since 2000/01/01"),
    per=1.0,
):
    """Write a ROMS file; ``fields[record]`` is ALK ``(NS, NY, NX)``."""
    if fields is None:
        column = profile(centers())[:, None, None]
        fields = [np.broadcast_to(column, (NS, NY, NX))] * len(dates)
    dims = (tdim, "s_rho", "eta_rho", "xi_rho")
    with netCDF4.Dataset(path, "w") as nc:
        for name, size in zip(dims, (None, NS, NY, NX), strict=True):
            nc.createDimension(name, size)
        time = nc.createVariable("ocean_time", "f8", (tdim,))
        time.units, time.long_name = time_units
        seconds = (np.array(dates, "datetime64[s]") - EPOCH).astype(float)
        time[:] = seconds / per
        for key, value in (attrs or {}).items():
            nc.setncattr(key, value)
        for key, value in (scalars or {}).items():
            nc.createVariable(key, "f8", ())[:] = value
        if own_vertical:  # (hc, Cs_r), as an initial-conditions file states them
            nc.hc, nc.theta_s, nc.theta_b = own_vertical[0], 5.0, 2.0
            nc.createVariable("Cs_r", "f8", ("s_rho",))[:] = own_vertical[1]
        if level_numbers:
            nc.createVariable("s_rho", "f8", ("s_rho",))[:] = np.arange(NS)
        for name, values in (
            ("ALK", fields),
            ("temp", [np.broadcast_to(temp, (NS, NY, NX))] * len(dates)),
            ("salt", [np.broadcast_to(salt, (NS, NY, NX))] * len(dates)),
        ):
            if name in omit:
                continue
            var = nc.createVariable(name, "f8", dims, chunksizes=chunks)
            var[:] = np.stack(values)
        if units and "ALK" not in omit:
            nc["ALK"].units = units
        if zeta is not None:
            var = nc.createVariable("zeta", "f8", (tdim, "eta_rho", "xi_rho"))
            var[:] = np.full((len(dates), NY, NX), zeta)
    return path


def sample(
    depth=10.0, value=None, *, i=2, j=2, date="2010-06-01", flag=2, cruise=1, **over
):
    """One bottle sample in cell (j, i); ``value`` defaults to the file's there."""
    year, month, day = (int(x) for x in date.split("-"))
    out = {
        "latitude": LAT[j],
        "longitude": LON[i],
        "depth": depth,
        "year": year,
        "month": month,
        "day": day,
        "talk": model_at(depth, i, j) if value is None else value,
        "talkf": flag,
        "cruise": cruise,
    }
    return out | over


def write_bottles(path, samples, omit=()):
    names = "latitude longitude depth year month day talk talkf cruise".split()
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("obs", len(samples))
        nc.createDimension("cruise", 3)  # as in GLODAP: a dimension of the same name
        for name in names:
            if name in omit:
                continue
            var = nc.createVariable(name, "f8", ("obs",), fill_value=np.nan)
            if samples:
                var[:] = np.array([s[name] for s in samples], dtype=float)
    return path


def write_table(path, **regions):
    regions = regions or {"everywhere": {}}
    doc = {
        "source": "made up",
        "regions": [{"name": n} | shape for n, shape in regions.items()],
    }
    path.write_text(yaml.safe_dump(doc))
    return path


@pytest.fixture
def case(tmp_path):
    """Write the four files and call the check; keywords replace the defaults."""

    def run(samples=None, *, grid=None, file=None, table=None, bottles=None, **args):
        samples = [sample()] if samples is None else samples
        return beside_bottles(
            write_file(tmp_path / "file.nc", **(file or {})),
            write_grid(tmp_path / "grid.nc", **(grid or {})),
            write_bottles(tmp_path / "bottles.nc", samples, **(bottles or {})),
            **{
                "variable": "ALK",
                "value": "talk",
                "flag": "talkf",
                "name": "alk",
                "bands": BANDS,
                "regions": write_table(tmp_path / "table.yaml", **(table or {})),
                "within_km": 30,
                "min_samples": 1,
            }
            | args,
        )

    return run


def records(result):
    return {r.id: r for r in result.records}


def mean(result, band="top", region="everywhere"):
    return records(result)[f"bottles.mean.alk.{band}.{region}"]


def read(result):
    return records(result)["bottles.read.alk"]


def row(result, band="top", region="everywhere"):
    return result.table.loc[(band, region)]


def test_mean_rms_table_and_messages(case):
    # file minus bottle is +3 and -4 in the top band; the other band has no sample
    result = case(
        [
            sample(10.0, model_at(10.0) - 3, cruise=1, date="2008-02-01"),
            sample(20.0, model_at(20.0) + 4, cruise=2, date="2009-03-01", i=3),
        ]
    )
    assert [r.id for r in result.records] == [
        "bottles.mean.alk.top.everywhere",
        "bottles.rms.alk.top.everywhere",
        "bottles.mean.alk.deep.everywhere",
        "bottles.rms.alk.deep.everywhere",
        "bottles.read.alk",
    ]
    # the sample in the next cell has that cell's density, nearly the same
    expected = np.array([3.0, -4.0 - model_at(20.0) + model_at(20.0, i=3)])
    top = mean(result)
    assert top.value == pytest.approx(expected.mean(), abs=1e-9)
    rms = records(result)["bottles.rms.alk.top.everywhere"]
    assert rms.value == pytest.approx(np.sqrt((expected**2).mean()), abs=1e-9)
    assert (top.level, top.cause, top.where) == (None, None, {})
    assert top.when == "2010-06-15T00:00:00"
    assert top.quantity == "ALK" and top.source.endswith("file.nc")
    assert top.message == rms.message
    assert "mean -0.5" in top.message and "rms 3.5" in top.message
    assert top.message.count("umol/kg") == 2
    assert "from 2 sample(s) of 2 cruise(s), 2008 to 2009" in top.message
    assert "0 too far" in top.message and "0 deeper" in top.message
    assert "no zeta: 0 is used" in top.message

    line = row(result)
    assert (line.samples, line.cruises, line.first_year, line.last_year) == (
        2,
        2,
        2008,
        2009,
    )
    assert line["mean"] == top.value and line.rms == rms.value
    assert line.largest == pytest.approx(expected[1])
    assert (line.largest_lon, line.largest_lat, line.largest_depth) == (
        LON[3],
        LAT[2],
        20.0,
    )
    assert len(result.table) == 2 and row(result, "deep").samples == 0
    assert mean(result, "deep").level == UNEVALUATED
    info = read(result)
    assert (info.level, info.value, info.when) == ("info", 2, top.when)
    assert "2 sample(s) read, 2 used" in info.message
    assert "file's date is 2010-06-15" in info.message


def test_units_are_converted_with_the_in_situ_density(case):
    # at a level center the value is the field over the density, computed by hand
    by_hand = profile(37.5) / density(37.5) * 1000
    result = case([sample(37.5, 0.0)])
    assert mean(result).value == pytest.approx(by_hand, rel=1e-12)
    assert by_hand == pytest.approx(1049, abs=2)


def test_linear_in_depth_and_held_beyond_the_end_levels(case):
    top, low = (profile(d) / density(d) * 1000 for d in (12.5, 87.5))
    below = profile(62.5) / density(62.5) * 1000
    between = 0.75 * profile(37.5) / density(37.5) * 1000 + 0.25 * below
    bands = {"a": [0, 5], "b": [43.75, 43.75 + 1e-6], "c": [90, 100]}
    result = case(
        [sample(2.0, 0.0), sample(43.75, 0.0), sample(95.0, 0.0)], bands=bands
    )
    assert mean(result, "a").value == pytest.approx(top, rel=1e-12)
    assert mean(result, "b").value == pytest.approx(between, rel=1e-12)
    assert mean(result, "c").value == pytest.approx(low, rel=1e-12)


def test_band_ends_are_included(case):
    result = case([sample(50.0)])
    assert row(result, "top").samples == 1 and row(result, "deep").samples == 1


def test_depth_is_below_the_surface_of_zeta(case):
    zeta = 4.0
    result = case(
        [sample(20.0, model_at(20.0, zeta=zeta)), sample(103.0, 0.0, i=3)],
        file={"zeta": zeta},
    )
    assert mean(result).value == pytest.approx(0.0, abs=1e-9)
    assert row(result, "deep").too_deep == 0  # 103 m is above a bottom at 104 m
    assert "no zeta" not in mean(result).message


@pytest.mark.parametrize("shift", [-360.0, 0.0])
def test_both_longitude_conventions(case, shift):
    result = case(
        [sample(longitude=LON[2] - 360), sample(longitude=LON[2])],
        grid={"lon_shift": shift},
    )
    assert row(result).samples == 2
    assert mean(result).value == pytest.approx(0.0, abs=1e-9)


def test_too_deep_and_too_far_are_left_out_and_counted(case):
    result = case(
        [sample(), sample(100.5, 0.0), sample(longitude=LON[2] + 40)],
        bands={"top": [0, 50], "deep": [50, 200]},
    )
    assert row(result, "deep").too_deep == 1 and row(result, "top").too_deep == 0
    assert row(result, "top").too_far == 1 and row(result, "deep").too_far == 0
    assert "1 deeper than the cell's bottom" in mean(result, "deep").message
    assert "1 too far from an ocean cell" in mean(result).message
    assert read(result).value == 1
    assert "1 too far from an ocean cell" in read(result).message
    assert "1 deeper than the cell's bottom" in read(result).message


def test_within_km_is_exact(case):
    # 0.1 degrees of longitude at 19 S is 10.514 km
    apart = 6371.0088 * np.radians(0.1) * np.cos(np.radians(LAT[2]))
    samples = [sample(), sample(longitude=LON[2] + 0.1)]
    assert read(case(samples, within_km=apart * 1.0002)).value == 2
    assert read(case(samples, within_km=apart * 0.9998)).value == 1


def test_a_grid_without_cs_r_beside_a_file_with_its_own(case):
    result = case(grid={"cs": None}, file={"own_vertical": (0.0, SIGMA)})
    assert mean(result).value == pytest.approx(0.0, abs=1e-9)


def test_nearest_ocean_cell_is_inside_the_outer_ring(case):
    mask = np.ones((NY, NX))
    mask[2, 2] = 0  # land under the sample
    # an ocean cell of the ring under the second sample
    result = case(
        [
            sample(longitude=LON[2] + 0.1, value=0.0),
            sample(i=0, j=0, value=0.0),
        ],
        grid={"mask": mask},
        within_km=60,
    )
    # the first goes to the next ocean cell east; the second is 74 km from (1, 1)
    assert mean(result).value == pytest.approx(model_at(10.0, i=3), abs=1e-9)
    assert read(result).value == 1 and "1 too far" in read(result).message


def test_flags(case):
    two = [sample(), sample(value=0.0, flag=9)]
    result = case(two)
    assert row(result).samples == 1 and "1 by flag" in read(result).message
    assert row(case(two, flags=(2, 9))).samples == 2


def test_missing_values_are_passed_over_and_counted(case):
    bad = [
        sample(value=np.nan),
        sample(latitude=np.nan),
        sample(longitude=np.nan),
        sample(depth=np.nan, value=0.0),
    ]
    result = case([sample(), *bad])
    assert read(result).value == 1
    assert "4 without a place, depth or value" in read(result).message


def test_within_years_by_the_day(case):
    samples = [
        sample(date="2000-06-15"),  # ten calendar years, to the day
        sample(date="2000-06-14"),
        sample(date="2020-06-15"),
        sample(date="2020-06-16"),
        sample(year=np.nan),
    ]
    result = case(samples, within_years=10)
    assert row(result).samples == 2
    assert "2 outside within_years" in read(result).message
    assert "1 without a year and month" in read(result).message
    # without within_years an undated sample is used
    assert row(case(samples)).samples == 5


@pytest.mark.parametrize("day", [np.nan, 31])
def test_a_missing_or_impossible_day_is_the_15th(case, day):
    result = case([sample(date="2009-06-01", day=day)], within_years=1, file={})
    assert row(result).samples == 1  # 2009-06-15 is one year before, to the day
    later = case(
        [sample(date="2011-06-01", day=day)],
        within_years=1,
        file={"dates": ("2010-06-14",)},
    )
    assert "1 outside within_years" in read(later).message
    # 2011-06-15 is one year after, to the day; June 31 taken as July 1 would not be in
    edge = case([sample(date="2011-06-01", day=day)], within_years=1)
    assert row(edge).samples == 1


def test_regions_and_one_without_samples(case):
    table = {"west": {"lon": [199, 201.25]}, "east": {"lon": [201.25, 203]}}
    result = case([sample(i=2, value=model_at(10.0) - 1)], table=table)
    assert mean(result, region="west").value == pytest.approx(1.0)
    empty = mean(result, region="east")
    assert (empty.level, empty.cause, empty.value) == (UNEVALUATED, None, None)
    assert "0 sample(s)" in empty.message


def test_a_sample_in_no_region_or_band_is_counted(case):
    result = case(
        [sample(), sample(i=4), sample(70.0)],
        table={"west": {"lon": [199, 201.25]}},
        bands={"top": [0, 50]},
    )
    assert "1 in no region" in read(result).message
    assert "1 in no band" in read(result).message
    assert read(result).value == 1


def test_too_few_samples(case):
    result = case(min_samples=2)
    for kind in ("mean", "rms"):
        record = records(result)[f"bottles.{kind}.alk.top.everywhere"]
        assert (record.level, record.cause, record.value) == (UNEVALUATED, None, None)
        assert "1 sample(s)" in record.message
        assert "fewer than min_samples=2" in record.message
    assert row(result).samples == 1 and result.table["mean"].isna().all()


def test_record_picks_the_time_and_its_date(case):
    column = profile(centers())[:, None, None] * np.ones((NS, NY, NX))
    file = {"fields": [column, column + 10], "dates": ("2009-01-01", DATE)}
    first = case(file=file)
    assert first.records[0].when == "2009-01-01T00:00:00"
    assert mean(first).value == pytest.approx(0.0, abs=1e-9)
    last = case(file=file, record=-1)
    assert last.records[0].when == "2010-06-15T00:00:00"
    assert mean(last).value == pytest.approx(10 / density(12.5) * 1000)


@pytest.mark.parametrize("chunks", [(1, NS, NY, NX), (1, 3, 2, 2)])
def test_a_file_stored_in_blocks_of_levels(case, chunks):
    result = case([sample(43.75)], file={"chunks": chunks})
    assert mean(result).value == pytest.approx(0.0, abs=1e-9)


# hc = 50 m and Cs_r = -sigma**2: the level depths 100 (50 s + 100 Cs) / 150
CURVED = -(SIGMA**2)
CURVED_DEPTHS = -100.0 * (50.0 * SIGMA + 100.0 * CURVED) / 150.0


@pytest.mark.parametrize(
    "grid, file",
    [
        # a restart: the grid file alone has the vertical grid
        ({"hc": 50.0, "cs": CURVED}, {"tdim": "time"}),
        # an initial file: its own hc and Cs_r, not the grid file's
        ({"hc": 10.0}, {"own_vertical": (50.0, CURVED)}),
        # an s_rho of level numbers does not replace the grid's sigma_r
        ({"hc": 50.0, "cs": CURVED}, {"level_numbers": True}),
    ],
)
def test_the_vertical_grid(case, grid, file):
    values = [
        profile(d0) / density(d) * 1000
        for d0, d in zip(centers(), CURVED_DEPTHS, strict=True)
    ]
    depth = 30.0
    at = np.interp(depth, CURVED_DEPTHS[::-1], values[::-1])
    result = case([sample(depth, 0.0)], grid=grid, file=file)
    assert mean(result).value == pytest.approx(at, rel=1e-12)


@pytest.mark.parametrize("states", ["variable", "attribute", "classic"])
def test_against_a_loop_over_samples_on_a_sloping_stretched_grid(case, states):
    """Everything varies in every direction; the grid file has another stretching."""
    j, i = np.mgrid[0:NY, 0:NX]
    h = 60.0 + 40.0 * i + 15.0 * j
    zeta = 0.7 * np.sin(i) - 0.4 * np.cos(2.0 * j)
    hc, cs = 40.0, np.array([-0.85, -0.5, -0.2, -0.03])
    s3, cs3 = SIGMA[:, None, None], cs[:, None, None]
    if states == "classic":  # Vtransform 1, hc and it as 0-d variables
        flat = hc * s3 + (h - hc) * cs3
        below = zeta - (flat + zeta * (1 + flat / h))
    else:
        below = -(zeta + h) * (hc * s3 + h * cs3) / (hc + h)
    alk = 2250.0 + 0.3 * below + 4.0 * i - 3.0 * j
    temp = 25.0 - 0.05 * below + 0.1 * i
    salt = 34.0 + 0.004 * below + 0.05 * j

    samples, expected = [], []
    for jj in range(1, NY - 1):
        for ii in range(1, NX - 1):
            column = []
            for k in range(NS):
                p = gsw.p_from_z(-below[k, jj, ii], LAT[jj])
                sa = gsw.SA_from_SP(salt[k, jj, ii], p, LON[ii], LAT[jj])
                rho = gsw.rho(sa, gsw.CT_from_pt(sa, temp[k, jj, ii]), p)
                column.append(alk[k, jj, ii] / rho * 1000.0)
            for depth in (0.0, 0.3 * h[jj, ii], 0.9 * h[jj, ii]):
                value = 2300.0 + depth / 7 - 3.0 * ii
                samples.append(sample(depth, value, i=ii, j=jj))
                at = np.interp(depth, below[::-1, jj, ii], column[::-1])
                expected.append(at - value)
    expected = np.array(expected)

    file = {"fields": [alk], "temp": temp, "salt": salt, "zeta": zeta}
    if states == "variable":
        file["own_vertical"] = (hc, cs)
    elif states == "attribute":  # as ucla-roms writes its output
        file["attrs"] = {"hc": hc, "Cs_r": cs}
    else:
        file |= {"attrs": {"Cs_r": cs}, "scalars": {"hc": hc, "Vtransform": 1.0}}
    result = case(
        samples, grid={"h": h, "hc": 10.0}, file=file, bands={"top": [0, 999]}
    )
    assert row(result).samples == expected.size
    assert mean(result).value == pytest.approx(expected.mean(), rel=1e-12)
    rms = np.sqrt((expected**2).mean())
    assert row(result).rms == pytest.approx(rms, rel=1e-12)


def test_a_file_that_states_cs_r_needs_none_in_the_grid(case):
    file = {"attrs": {"hc": 0.0, "Cs_r": SIGMA}}
    result = case(grid={"cs": None}, file=file)
    assert mean(result).value == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    "file",
    [
        {"time_units": ("days since 2000-01-01", ""), "per": 86400.0},
        {
            "time_units": ("second", ""),
            "attrs": {"model_reference_date": "2000-01-01 00:00:00"},
        },
        {"attrs": {"ini_time": "2010-06-15 00:00:00"}},
        # ini_time is the date of a file's only record, not of one of several
        {
            "dates": (DATE, "2011-01-01"),
            "attrs": {"ini_time": "2009-01-01 00:00:00"},
        },
    ],
)
def test_the_date_of_the_file(case, file):
    assert read(case(file=file)).when == "2010-06-15T00:00:00"


def test_a_sample_with_a_year_alone_and_a_file_without_cruises(case):
    old = sample(year=1975, month=np.nan, day=np.nan)
    line = row(case([sample(), old]))
    assert (line.first_year, line.last_year, line.cruises) == (1975, 2010, 1)
    result = case(bottles={"omit": ("cruise",)})
    assert result.table["cruises"].isna().all()
    assert "from 1 sample(s), 2010 to 2010" in mean(result).message


@pytest.mark.parametrize(
    "units",
    ["mmol/m^3", "mmol m-3", "meq/m^3", "meq/m³", "mMol C m-3", "mmol/m3", None],
)
def test_units_spellings(case, units):
    assert mean(case(file={"units": units})).value is not None


def faulted(result, *, regions=("everywhere",), says):
    ids = [
        f"bottles.{kind}.alk.{band}.{region}"
        for band in BANDS
        for region in regions
        for kind in ("mean", "rms")
    ]
    assert [r.id for r in result.records] == [*ids, "bottles.read.alk"]
    assert {(r.level, r.cause, r.value) for r in result.records} == {
        (UNEVALUATED, "fault", None)
    }
    assert says in result.records[0].message
    assert result.table is None


@pytest.mark.parametrize("units", ["mol/m3", "umol/kg", "mmol/m2"])
def test_other_units_are_a_fault(case, units):
    faulted(case(file={"units": units}), says="not mmol/m3 or meq/m3")


@pytest.mark.parametrize("name", ["ALK", "temp", "salt"])
def test_a_missing_variable_is_a_fault(case, name):
    faulted(case([sample(value=0.0)], file={"omit": (name,)}), says=f"'{name}'")


@pytest.mark.parametrize("which", ["file", "grid", "bottles"])
def test_a_file_that_cannot_be_opened_is_a_fault(case, tmp_path, which):
    case()
    files = {w: tmp_path / f"{w}.nc" for w in ("file", "grid", "bottles")}
    files[which] = tmp_path / "absent.nc"
    result = beside_bottles(
        **files,
        variable="ALK",
        value="talk",
        flag="talkf",
        name="alk",
        bands=BANDS,
        regions=tmp_path / "table.yaml",
        within_km=30,
        min_samples=1,
    )
    faulted(result, says="absent.nc")


def test_a_bottle_file_without_a_column_is_a_fault(case):
    faulted(case(value="tco2"), says="'tco2'")


def test_an_empty_bottle_file_is_a_fault(case):
    faulted(case([]), says="no sample")


def test_no_sample_in_reach_is_a_fault(case):
    faulted(case([sample(longitude=20.0)]), says="no sample")


def test_samples_in_reach_but_all_filtered_out_are_too_few(case):
    result = case([sample(flag=9)])
    assert (mean(result).level, mean(result).cause) == (UNEVALUATED, None)


@pytest.mark.parametrize("bad", [np.nan, 1e37])
def test_a_field_not_finite_in_a_needed_cell_is_a_fault(case, bad):
    column = profile(centers())[:, None, None] * np.ones((NS, NY, NX))
    column[1, 2, 2] = bad
    faulted(case(file={"fields": [column]}), says="not finite, or is a fill")
    # the same value in a cell that no sample needs does no harm
    other = column.copy()
    other[1, 2, 2], other[1, 3, 4] = profile(62.5), bad
    assert mean(case(file={"fields": [other]})).value == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    "args, says",
    [
        ({"record": 1}, "no time record 1"),
        ({"file": {"zeta": np.nan}}, "h or zeta"),
        ({"grid": {"vertical": False}}, "Cs_r"),
        ({"grid": {"mask": np.zeros((NY, NX))}}, "no ocean cell"),
        ({"file": {"own_vertical": (0.0, SIGMA + 1.0)}}, "not within -1 to 0"),
        ({"file": {"own_vertical": (0.0, SIGMA * np.nan)}}, "not within -1 to 0"),
        ({"file": {"attrs": {"ini_time": "2010-06-16 00:00:00"}}}, "ini_time"),
    ],
)
def test_other_faults(case, args, says):
    faulted(case(**args), says=says)


def test_a_region_table_that_cannot_be_read(case, tmp_path):
    result = case(regions=tmp_path / "absent.yaml")
    assert [r.id for r in result.records] == ["bottles.read.alk"]
    assert (result.records[0].level, result.records[0].cause) == (UNEVALUATED, "fault")


@pytest.mark.parametrize(
    "args, says",
    [
        ({"bands": {}}, "at least one"),
        ({"bands": {50: [0, 50]}}, "quote it"),
        ({"bands": {"a": [50, 0]}}, "rising"),
        ({"bands": {"a": [0, 0]}}, "rising"),
        ({"bands": {"a": [0, np.inf]}}, "finite"),
        ({"bands": {"a": [0]}}, "two"),
        ({"min_samples": 0}, "min_samples"),
        ({"within_km": 0}, "within_km"),
        ({"flags": ()}, "flags"),
        ({"flags": 2}, "flags"),
        ({"name": "a.b *"}, "name"),
        ({"within_years": -1}, "within_years"),
        ({"within_years": 1.5}, "within_years"),
    ],
)
def test_refused_arguments(case, args, says):
    with pytest.raises(ValueError, match=says):
        case(**args)


@pytest.mark.parametrize(
    "offset, verdict", [(1.0, "pass"), (30.0, "report"), (None, UNEVALUATED)]
)
def test_a_suite_with_a_limits_file(tmp_path, offset, verdict):
    samples = [] if offset is None else [sample(value=model_at(10.0) - offset)]
    write_file(tmp_path / "file.nc")
    write_grid(tmp_path / "grid.nc")
    write_bottles(tmp_path / "bottles.nc", samples)
    write_table(tmp_path / "table.yaml")
    (tmp_path / "limits.yaml").write_text(
        "checks:\n"
        "  bottles.mean.alk.top.everywhere:\n"
        "    report: {below: -7, above: 7}\n"
        "    basis: made up\n"
        "  bottles.rms.alk.top.everywhere:\n"
        "    report: {above: 12}\n"
        "    basis: made up\n"
    )
    assert limits.load(tmp_path / "limits.yaml")
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"""name: bottles
output_dir: {tmp_path / "out"}
limits: limits.yaml
pages:
  - title: Alkalinity beside bottles
    check:
      call: "ocean_metrics.bottle_checks:beside_bottles"
      args:
        file: {tmp_path / "file.nc"}
        grid: {tmp_path / "grid.nc"}
        bottles: {tmp_path / "bottles.nc"}
        variable: ALK
        value: talk
        flag: talkf
        name: alk
        bands: {{"top": [0, 50]}}
        regions: {tmp_path / "table.yaml"}
        within_km: 30
        min_samples: 1
"""
    )
    result = run_suite(suite)
    found = {r["id"]: r for r in json.loads(result.checks_file.read_text())["checks"]}
    # the "read" record is info, which a passing verdict therefore is
    assert result.verdict == ("info" if verdict == "pass" else verdict)
    assert len(found) == 3
    judged = found["bottles.mean.alk.top.everywhere"]
    if offset is None:
        assert judged["cause"] == "fault"
    else:
        assert judged["value"] == pytest.approx(offset)
        assert judged["level"] == verdict
