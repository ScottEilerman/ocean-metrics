"""The CDR efficiency, and the health of the output files, of a CDR-Lite run.

The files are made here, as roms-marbl-gpu's writers (``cdr_lite_out.F90`` and
``cdr_gas_out.F90``) and roms-tools' ``CDRForcing`` make them: the same names, dimensions,
units and time attributes, with single-precision fields.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import netCDF4

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from ocean_metrics import cdr_forcing, cdr_lite, limits
from ocean_metrics.cdr_lite import (
    efficiency,
    main,
    output_files,
    release_efficiency,
    sensitivities,
)
from ocean_metrics.checks import UNEVALUATED, judge
from ocean_metrics.suites.run import run_suite

EXAMPLE_LIMITS = Path(__file__).parents[1] / "examples" / "limits-cdr-lite.yaml"

START = np.datetime64("2012-01-01")
EPOCH = np.datetime64("2000-01-01")
DAY = 86400.0
DAY_0 = float((START - EPOCH) / np.timedelta64(1, "D"))

#: The toy grid: 4 x 5 cells, ocean everywhere but in one cell inside the outer ring. The
#: ocean cells inside the ring are 1, 2 and 3 km2 in one row and 1 and 2 km2 in the
#: other: 9 km2.
AREA_KM2 = np.tile([7.0, 1.0, 2.0, 3.0, 7.0], (4, 1))
MASK = np.ones((4, 5))
MASK[2, 3] = 0
INSIDE = np.zeros((4, 5), bool)
INSIDE[1:3, 1:4] = True
INSIDE[2, 3] = False

WINDOWS = [(0, 1), (1, 3), (3, 4)]  # days: the second is two days long
MIDDLE = np.zeros((4, 5))
MIDDLE[:, 2] = 1  # only the two 2 km2 cells

FG_OAE, FG_DOR = "FG_CDR_OAE_DIC1", "FG_CDR_DOR_DIC1"
#: Each field's value per window inside the ring (a scalar: the same in every cell).
TOY = {
    FG_OAE: [1e-6, 2e-6 * MIDDLE, 1e-5],
    FG_DOR: [0.0, 4e-6, 1e-5],
    "int_z_CDR_OAE_ALK1": [1.2, 10.8, 10.8],
    "int_z_CDR_OAE_DIC1": [0.0432, 0.1632, 0.6],
    "int_z_CDR_DOR_DIC1": [0.0, -0.8544, -5.0],
}


def _time_vars(ends, begins=None, fill=False):
    begins = ends if begins is None else begins
    second = {"long_name": "Time since 2000/01/01", "units": "second"}
    window = {"units": "seconds"}
    if fill:
        begins = ends_w = np.full(len(ends), 9.96920996838687e36)
    else:
        begins, ends_w = ((DAY_0 + np.array(x, float)) * DAY for x in (begins, ends))
    return {
        "ocean_time": ("time", (DAY_0 + np.array(ends, float)) * DAY, second),
        "avg_begin_time": ("time", begins, window),
        "avg_end_time": ("time", ends_w, window),
    }


def _field(value):
    """Fill land and the outer ring, neither of which counts, with junk."""
    full = np.where(INSIDE, value, 1e3)
    return np.where(MASK == 1, full, 9.96921e36).astype("float32")


class Run:
    """The toy run's files in a folder, and the arguments that name them."""

    def __init__(self, folder):
        self.folder = folder
        self.output = folder / "output"
        self.output.mkdir()
        self.grid = folder / "grid.nc"
        self.forcing = folder / "cdr.nc"
        self.table = folder / "tables" / "toy"
        xr.Dataset(
            {
                "pm": (("eta_rho", "xi_rho"), 1e-3 / AREA_KM2),
                "pn": (("eta_rho", "xi_rho"), np.full((4, 5), 1e-3)),
                "mask_rho": (("eta_rho", "xi_rho"), MASK),
            }
        ).to_netcdf(self.grid)
        self.write_forcing()

    def write_forcing(
        self,
        days=(0, 0.5, 2, 4, 10),
        rates=(
            ("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, 0, -500, 0, 0)),
        ),
        tracers=("temp", "salt", "CDR_OAE_ALK1", "CDR_OAE_DIC1", "CDR_DOR_DIC1"),
    ):
        """Write ``(release, tracer, rate at each record)`` in mmol/s, a point each."""
        points = list(dict.fromkeys(r[0] for r in rates))
        flux = np.zeros((len(days), len(tracers), len(points)))
        for release, tracer, rate in rates:
            flux[:, tracers.index(tracer), points.index(release)] = rate
        n = np.arange(len(points), dtype=float)
        xr.Dataset(
            {
                "cdr_time": (
                    "time",
                    DAY_0 + np.array(days, float),
                    {
                        "long_name": "relative time: days since 2000-01-01 00:00:00",
                        "units": "days",
                    },
                ),
                "cdr_trcflx": (("time", "ntracers", "ncdr"), flux),
                "cdr_lon": ("ncdr", 10 + n),
                "cdr_lat": ("ncdr", 20 + n),
                "cdr_dep": ("ncdr", 5 * n),
                "cdr_hsc": ("ncdr", 0 * n),
                "cdr_vsc": ("ncdr", 0 * n),
            },
            coords={
                "tracer_name": ("ntracers", list(tracers)),
                "release_name": ("ncdr", points),
            },
        ).to_netcdf(self.forcing, mode="w")

    def write(self, records=(0, 1, 2), fields=None, windows=WINDOWS, fill=False):
        """Write one ``_cdrtrc`` file with these windows of the toy."""
        fields = TOY if fields is None else fields
        spans = [windows[k] for k in records]
        data = _time_vars([e for _, e in spans], [b for b, _ in spans], fill=fill)
        for name, values in fields.items():
            data[name] = (
                ("time", "eta_rho", "xi_rho"),
                np.stack([_field(values[k]) for k in records]),
            )
        stamp = pd.Timestamp(START) + pd.Timedelta(days=spans[0][1])
        path = self.output / f"toy_cdrtrc.{stamp:%Y%m%d%H%M%S}.nc"
        xr.Dataset(data).to_netcdf(path, unlimited_dims=["time"])
        return path

    def edit(self, path, change):
        """Rewrite a file after ``change(dataset)``."""
        with xr.open_dataset(path, decode_times=False, mask_and_scale=False) as ds:
            ds = ds.load()
        change(ds)
        path.unlink()
        ds.to_netcdf(path, unlimited_dims=["time"])

    def edit_forcing(self, change):
        """Rewrite the forcing as ``change(dataset)``."""
        with xr.open_dataset(self.forcing, decode_times=False) as ds:
            ds = change(ds.load())
        self.forcing.unlink()
        ds.to_netcdf(self.forcing)

    def table_of(self, **kwargs):
        return release_efficiency(self.output, self.grid, self.forcing, **kwargs)

    def check(self, **kwargs):
        found = efficiency(self.output, self.grid, self.forcing, self.table, **kwargs)
        return [judge(r, limits.load()) for r in found]

    def files(self, stream="cdrtrc", *, start="2012-01-01", end="2012-01-05"):
        if not EXAMPLE_LIMITS.exists():
            pytest.skip("the sdist has no examples")
        found = output_files(self.output, self.grid, stream, start=start, end=end)
        return {r.id: judge(r, limits.load(EXAMPLE_LIMITS)) for r in found}


@pytest.fixture
def run(tmp_path):
    return Run(tmp_path)


@pytest.fixture
def toy(run):
    """The toy run, in two files, as two segments of a chain would leave it."""
    run.write((0, 1))
    run.write((2,))
    return run


# -- the hand calculation ----------------------------------------------------------------

#: The toy, worked out by hand; docs/guide/cdr-lite.md shows the same numbers. In mol, with
#: 1 mol/s from day 0.5 to day 2 (OAE) and 0.5 mol/s from day 2 to day 4 (DOR), over an
#: ocean of 9 km2, in windows that end on days 1, 3 and 4.
HAND = {
    "alkaline": {
        "days_since_start": [0.5, 2.5, 3.5],
        # flux x area x time: 1e-9 x 9e6 x 86400; + 2e-9 x 4e6 x 172800; + 1e-8 x 9e6 x 86400
        "co2_uptake": [777.6, 777.6 + 1382.4, 777.6 + 1382.4 + 7776.0],
        "alkalinity_added": [43200.0, 129600.0, 129600.0],
        "dic_removed": [0.0, 0.0, 0.0],
        "amount_added": [43200.0, 129600.0, 129600.0],
        "efficiency": [0.018, 0.0166666667, 0.0766666667],
        # integral x area: 1.2e-3 x 9e6, 10.8e-3 x 9e6
        "alkalinity_in_domain": [10800.0, 97200.0, 97200.0],
        # the window means of what was added are 10800, 108000 and 129600
        "alkalinity_left": [0.0, 10800.0, 32400.0],
        "share_left": [0.0, 0.1, 0.25],
        "dic_in_domain": [388.8, 1468.8, 5400.0],
        # the window means of the uptake are 388.8, 1468.8 and 6048
        "dic_left": [0.0, 0.0, 648.0],
    },
    "removal": {
        "days_since_start": [-1.0, 1.0, 2.0],
        # 4e-9 x 9e6 x 172800; + 1e-8 x 9e6 x 86400
        "co2_uptake": [0.0, 6220.8, 6220.8 + 7776.0],
        "alkalinity_added": [0.0, 0.0, 0.0],
        "dic_removed": [0.0, 43200.0, 86400.0],
        "amount_added": [0.0, 43200.0, 86400.0],
        "efficiency": [np.nan, 0.144, 0.162],
        "alkalinity_in_domain": [np.nan] * 3,
        "alkalinity_left": [np.nan] * 3,
        "dic_in_domain": [0.0, -7689.6, -45000.0],
        # window means: uptake 3110.4 and 10108.8, removed 10800 and 64800
        "dic_left": [0.0, 0.0, 10108.8 - 64800.0 + 45000.0],
        "share_left": [np.nan, 0.0, 9691.2 / 64800.0],
    },
}


@pytest.mark.parametrize("release", list(HAND))
def test_the_table_is_the_hand_calculation(toy, release):
    table = toy.table_of()
    assert list(table["release"].values) == ["alkaline", "removal"]
    assert list(table["kind"].values) == ["oae", "dor"]
    assert not any(table["problem"].values)
    row = table.sel(release=release)
    for name, by_hand in HAND[release].items():
        # an amount left is a small difference of large ones, in single precision
        atol = 0.02 if name in ("alkalinity_left", "dic_left") else 1e-6
        np.testing.assert_allclose(
            row[name].values, by_hand, rtol=1e-6, atol=atol, err_msg=name
        )


def test_the_table_says_what_each_release_is(toy):
    row = toy.table_of().sel(release="removal")
    assert str(row["tracers"].values) == "CDR_DOR_DIC1"
    assert row["release_start"].values == START + np.timedelta64(2, "D")
    assert row["release_end"].values == START + np.timedelta64(4, "D")
    assert [float(row[n]) for n in ("lon", "lat", "depth")] == [11, 21, 5]
    ends = [START + np.timedelta64(d, "D") for d in (1, 3, 4)]
    assert list(row["time"].values) == ends


def test_an_interpolated_forcing_adds_what_its_ramps_hold(run):
    run.write_forcing(
        days=(0, 1, 2, 10), rates=(("ramp", "CDR_OAE_ALK1", (0, 1000, 0, 0)),)
    )
    run.write((0, 1, 2), {k: v for k, v in TOY.items() if "OAE" in k})
    row = run.table_of(time_interpolation=True).sel(release="ramp")
    # up to 1 mol/s over the first day and down over the second: half a day's worth each
    np.testing.assert_allclose(row["alkalinity_added"], [43200, 86400, 86400])
    # t^2/2 days of it over the first day has a mean of 1/6; then 5/6 of a day's worth,
    # and the whole of it for the window's second day
    left = row["alkalinity_left"] + row["alkalinity_in_domain"]
    np.testing.assert_allclose(left, [86400 / 6, 86400 * (5 / 6 + 1) / 2, 86400])
    assert row["release_start"].values == START
    held = run.table_of()
    assert held["release_start"].values[0] == START + np.timedelta64(1, "D")


def test_dic_added_counts_against_the_amount(run):
    run.write()
    run.write_forcing(
        rates=(
            ("both", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("both", "CDR_OAE_DIC1", (0, 250, 0, 0, 0)),
            ("outgas", "CDR_DOR_DIC1", (0, 0, 500, 0, 0)),
        )
    )
    table = run.table_of()
    assert list(table["kind"].values) == ["mixed", "dor"]
    both, outgas = (table.isel(release=j, time=-1) for j in (0, 1))
    assert float(both["dic_removed"]) == pytest.approx(-32400)
    assert float(both["amount_added"]) == pytest.approx(129600 - 32400)
    assert float(outgas["amount_added"]) == pytest.approx(-86400)
    assert float(outgas["efficiency"]) == pytest.approx(-0.162)


def test_without_depth_integrals_the_efficiency_stands_alone(run):
    run.write(fields={k: v for k, v in TOY.items() if k.startswith("FG_")})
    row = run.table_of().sel(release="alkaline")
    np.testing.assert_allclose(row["efficiency"], HAND["alkaline"]["efficiency"], 1e-6)
    for name in ("alkalinity_in_domain", "dic_in_domain", "dic_left", "share_left"):
        assert np.isnan(row[name]).all()
    assert [r.level for r in run.check()] == ["info", "info"]


# -- what cannot be evaluated --------------------------------------------------------------


def _nothing_at_all(run):
    for path in run.output.iterdir():
        path.unlink()


def _no_records(run):
    for path in run.output.iterdir():
        run.edit(path, lambda ds: None)
        with xr.open_dataset(path, decode_times=False) as ds:
            empty = ds.isel(time=slice(0, 0)).load()
        path.unlink()
        empty.to_netcdf(path, unlimited_dims=["time"])


def _truncated(run):
    path = sorted(run.output.iterdir())[-1]
    path.write_bytes(path.read_bytes()[:200])


def _damaged(run):
    """Change some bytes of a field that has a checksum: only reading it finds that."""
    path = sorted(run.output.iterdir())[-1]
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = ds.load()
    path.unlink()
    checked = {"fletcher32": True, "chunksizes": (1, 4, 5)}
    ds.to_netcdf(path, encoding={FG_OAE: checked}, engine="netcdf4")
    raw, stored = path.read_bytes(), ds[FG_OAE].values[:1].tobytes()
    assert stored in raw
    path.write_bytes(raw.replace(stored, stored[:-8] + b"\0" * 8))


def _snapshots(run):
    _nothing_at_all(run)
    run.write(fill=True)


def _another_grid(run):
    path = sorted(run.output.iterdir())[0]
    with xr.open_dataset(path, decode_times=False) as ds:
        piece = ds.isel(xi_rho=slice(0, 3)).load()
    path.unlink()
    piece.to_netcdf(path)


def _overlap(run):
    path = sorted(run.output.iterdir())[0]
    (run.output / "toy_cdrtrc.20120102120000.nc").write_bytes(path.read_bytes())


BROKEN = {
    "no files": (_nothing_at_all, "no *_cdrtrc.*.nc file"),
    "no records": (_no_records, "has no records"),
    "a truncated file": (_truncated, "cannot be read"),
    "a damaged field": (_damaged, "cannot be read"),
    "no grid": (lambda run: run.grid.unlink(), "cannot be read"),
    "no forcing": (lambda run: run.forcing.unlink(), "cannot be used"),
    "snapshots": (_snapshots, "instantaneous"),
    "another grid": (_another_grid, "another domain"),
    "overlapping records": (_overlap, "overlap"),
    "a short forcing": (
        lambda run: run.write_forcing(days=(0, 0.5, 2, 3, 3.5)),
        "not all of the output",
    ),
    "a forcing that starts late": (
        lambda run: run.write_forcing(days=(0.25, 0.5, 2, 4, 10)),
        "not all of the output",
    ),
    "a cyclic forcing": (
        lambda run: run.edit_forcing(
            lambda ds: ds.assign_coords(
                cdr_time=ds["cdr_time"].assign_attrs(cycle_length=365.25)
            )
        ),
        "repeats in a cycle",
    ),
    "a tracer named twice": (
        lambda run: run.write_forcing(
            tracers=(
                "temp",
                "salt",
                "CDR_OAE_ALK1",
                "CDR_OAE_DIC1",
                "CDR_DOR_DIC1",
                "CDR_DOR_DIC1",
            )
        ),
        "not in the model's order",
    ),
    "a forcing of volumes": (
        lambda run: run.edit_forcing(lambda ds: ds.drop_vars("cdr_trcflx")),
        "it has no ['cdr_trcflx']",
    ),
    "a forcing with no CDR-Lite": (
        lambda run: run.write_forcing(rates=(), tracers=("temp", "salt")),
        "has no CDR_OAE_ALK<n>",
    ),
    "another reference date": (
        lambda run: run.edit_forcing(
            lambda ds: ds.assign_coords(
                cdr_time=ds["cdr_time"].assign_attrs(
                    long_name="relative time: days since 1999-12-31"
                )
            )
        ),
        "cdr_time counts from 1999-12-31, and reference_date is 2000-01-01",
    ),
    "a forcing in hours": (
        lambda run: run.edit_forcing(
            lambda ds: ds.assign_coords(
                cdr_time=ds["cdr_time"].assign_attrs(units="hours")
            )
        ),
        "the model reads it as days",
    ),
    "two records in one second": (
        lambda run: run.write_forcing(days=(0, 0.5, 2, 4, 4 + 1e-6)),
        "two records within a second",
    ),
    "output that counts from two dates": (
        lambda run: run.edit(
            sorted(run.output.iterdir())[0],
            lambda ds: ds["ocean_time"].attrs.update(long_name="Time since 1999/12/31"),
        ),
        "count their time from different dates",
    ),
    "the forcing of another run": (
        lambda run: run.write_forcing(
            rates=(("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),),
            tracers=("temp", "salt", "CDR_OAE_ALK1", "CDR_OAE_DIC1"),
        ),
        "not the forcing the run used",
    ),
}


@pytest.mark.parametrize("fault", list(BROKEN))
def test_what_cannot_be_read_is_unevaluated_and_leaves_no_old_table(toy, fault):
    assert [r.level for r in toy.check()] == ["info", "info"]
    tables = [toy.table.with_name(f"toy{suffix}") for suffix in (".nc", ".csv")]
    assert all(p.exists() for p in tables)
    breaks, says = BROKEN[fault]
    breaks(toy)
    (record,) = toy.check()
    assert (record.level, record.value) == (UNEVALUATED, None)
    assert record.cause == "fault"
    assert says in record.message
    assert not any(p.exists() for p in tables)


def test_no_flux_field_leaves_that_release_unevaluated(run):
    run.write(fields={k: v for k, v in TOY.items() if k != FG_OAE})
    alkaline, removal = run.check()
    assert alkaline.level == UNEVALUATED and "wrt_gas_exchange" in alkaline.message
    assert alkaline.cause == "fault"
    assert removal.value == pytest.approx(0.162)


def test_a_gap_ends_what_is_known_of_the_releases_under_way(run):
    run.write((0,))
    run.write((2,))
    # day 1 to day 3 is missing: the OAE release was under way, the DOR one began in it
    alkaline, removal = run.check()
    assert alkaline.level == removal.level == UNEVALUATED
    assert "gap from 2012-01-02T00:00:00 to 2012-01-04T00:00:00" in alkaline.message
    assert "resumes after a gap" in removal.message
    assert alkaline.cause == removal.cause == "fault"
    row = run.table_of().sel(release="alkaline")
    np.testing.assert_allclose(row["efficiency"], [0.018, np.nan], 1e-6)
    # what is left of the alkalinity does not need the flux
    np.testing.assert_allclose(row["share_left"], [0, 0.25], atol=1e-6)


def test_a_release_after_the_gap_is_evaluated(run):
    run.write((0,))
    run.write((2,))
    run.write_forcing(
        days=(0, 0.5, 3, 4, 10),
        rates=(
            ("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, 0, -500, 0, 0)),
        ),
    )
    alkaline, removal = run.check()
    assert alkaline.level == UNEVALUATED
    assert removal.value == pytest.approx(7776 / 43200)


def test_a_release_that_began_before_the_output_is_unevaluated(run):
    run.write((1, 2))
    alkaline, removal = run.check()
    assert (
        alkaline.level == UNEVALUATED and "before the output starts" in alkaline.message
    )
    assert removal.value == pytest.approx(0.162)
    assert {r.cause for r in run.check() if r.level == UNEVALUATED} == {"fault"}


def test_a_release_over_before_the_output_is_unevaluated_too(run):
    run.write((2,))
    alkaline, removal = run.check()
    assert alkaline.level == removal.level == UNEVALUATED


def test_a_release_yet_to_begin_is_not_applicable(run):
    run.write((0,))
    alkaline, removal = run.check()
    assert alkaline.value == pytest.approx(0.018)
    assert (removal.level, removal.value) == ("info", None)
    assert "not applicable: the release begins at 2012-01-03" in removal.message


def test_a_flux_before_the_release_begins_means_another_forcing(run):
    run.write()
    run.write_forcing(
        days=(0, 0.5, 3, 4, 10),
        rates=(
            ("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, 0, -500, 0, 0)),
        ),
    )
    removal = run.check()[1]
    assert removal.level == UNEVALUATED
    assert "not what this run used" in removal.message
    assert {r.cause for r in run.check() if r.level == UNEVALUATED} == {"fault"}


@pytest.mark.parametrize("value", [np.nan, np.inf, 9.96921e36])
def test_a_flux_that_is_not_finite_is_unevaluated_from_there(toy, value):
    def spoil(ds):
        ds[FG_OAE][{"time": 1, "eta_rho": 1, "xi_rho": 1}] = value

    toy.edit(sorted(toy.output.iterdir())[0], spoil)
    alkaline, removal = toy.check()
    assert alkaline.level == UNEVALUATED and "not finite" in alkaline.message
    assert removal.level == "info"
    row = toy.table_of().sel(release="alkaline")
    np.testing.assert_allclose(row["efficiency"], [0.018, np.nan, np.nan], 1e-6)
    assert {r.cause for r in toy.check() if r.level == UNEVALUATED} == {"fault"}


def test_a_record_with_a_time_but_no_fields_is_not_a_zero_flux(run):
    # a job killed between a record's time and its fields leaves zeros behind
    run.write(fields={name: [*values[:2], 0.0] for name, values in TOY.items()})
    for path in run.output.iterdir():
        run.edit(path, lambda ds: [ds[n][{"time": 2}].values.fill(0) for n in TOY])
    alkaline, removal = run.check()
    assert alkaline.level == removal.level == UNEVALUATED
    assert "not written whole" in alkaline.message
    row = run.table_of().sel(release="alkaline")
    np.testing.assert_allclose(row["efficiency"][:2], [0.018, 0.0166666667], 1e-6)
    assert np.isnan(row["efficiency"][2])
    assert np.isnan(row["alkalinity_in_domain"][2]) and np.isnan(row["share_left"][2])
    found = run.files()["cdr_files.unwritten"]
    assert (found.level, found.value) == ("stop", len(TOY))


def test_a_release_that_begins_in_an_unwritten_record_is_unevaluated(run):
    run.write()
    for path in run.output.iterdir():
        run.edit(path, lambda ds: [ds[n][{"time": 1}].values.fill(0) for n in TOY])
    alkaline, removal = run.check()
    assert alkaline.level == removal.level == UNEVALUATED
    assert "not written whole" in removal.message
    assert {r.cause for r in run.check() if r.level == UNEVALUATED} == {"fault"}


def test_one_release_does_not_void_another_that_was_written(run):
    # not finite and then 0 is not a drop to 0
    run.write(fields={**TOY, FG_DOR: [np.nan, 0.0, 1e-5]})
    for path in run.output.iterdir():
        run.edit(path, lambda ds: ds[FG_DOR][{"time": 1}].values.fill(0))
    assert run.check()[0].level == "info"
    # and a drop to 0 is that release's own
    run.write()
    for path in run.output.iterdir():
        run.edit(path, lambda ds: ds[FG_OAE][{"time": 2}].values.fill(0))
    alkaline, removal = run.check()
    assert (alkaline.level, removal.level) == (UNEVALUATED, "info")


def test_only_a_total_that_was_not_zero_gives_an_unwritten_record_away():
    # the second begins in the middle record, below the surface: its 0 is real
    healthy = np.array([[np.nan, 0.0, 1.0], [0.0, 0.0, 2.0]])
    assert not cdr_lite._unwritten(healthy).any()
    cut = np.array([[3.0, 0.0], [0.0, 0.0], [1.0, 2.0]])
    np.testing.assert_array_equal(
        cdr_lite._unwritten(cut), [[False, True], [False, True], [False, False]]
    )


def test_a_record_that_ends_between_its_fields_keeps_what_was_written(run):
    run.write()
    for path in run.output.iterdir():
        run.edit(path, lambda ds: ds["int_z_CDR_OAE_ALK1"][2].values.fill(0))
    alkaline = run.check()[0]
    assert alkaline.level == UNEVALUATED and "was not written" in alkaline.message
    row = run.table_of().sel(release="alkaline")
    np.testing.assert_allclose(row["efficiency"], HAND["alkaline"]["efficiency"], 1e-6)
    assert np.isnan(row["share_left"][2])


def _starts_in_the_last_window(run, day, *, fields=("FG_", "int_z_")):
    """Both releases begin on ``day``, and the named fields of day 3 to 4 are 0."""
    run.write_forcing(
        days=(0, day, 4, 10),
        rates=(
            ("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, -500, 0, 0)),
        ),
    )
    quiet = {name: [0.0, 0.0, float(not name.startswith(fields))] for name in TOY}
    run.write(fields=quiet)
    silent = [name for name, values in quiet.items() if values[2] == 0]
    for path in run.output.iterdir():
        run.edit(path, lambda ds: [ds[n][{"time": 2}].values.fill(0) for n in silent])


def test_releases_that_all_begin_in_a_record_never_written_are_unevaluated(run):
    _starts_in_the_last_window(run, 3.5)
    found = run.check()
    assert [(r.level, r.cause, r.value) for r in found] == 2 * [
        (UNEVALUATED, "fault", None)
    ]
    assert all("every total of its tracers is exactly 0" in r.message for r in found)
    row = run.table_of().sel(release="alkaline")
    assert np.isnan(row["efficiency"][2]) and np.isnan(row["share_left"][2])


def test_a_release_that_begins_within_the_last_time_step_is_not_caught(run):
    _starts_in_the_last_window(run, 4 - 1800 / DAY)
    assert [(r.level, r.value) for r in run.check()] == 2 * [("info", 0.0)]
    # with a shorter step the model has taken it, so the record was not written
    assert [r.level for r in run.check(time_step=600)] == 2 * [UNEVALUATED]


def test_a_release_only_just_begun_below_the_surface_is_not_caught(run):
    _starts_in_the_last_window(run, 3.5, fields=("FG_", "int_z_CDR_OAE_DIC"))
    assert [(r.level, r.value) for r in run.check()] == 2 * [("info", 0.0)]


def test_a_total_that_is_there_clears_a_release():
    zero, one, yes = np.zeros(1), np.ones(1), np.ones(1, bool)
    assert cdr_lite._blank(zero, zero, zero, yes, ~yes)
    # the alkalinity's integral is 0, but the DIC's shows the record was written
    assert not cdr_lite._blank(zero, zero, one, yes, ~yes)


def test_without_depth_integrals_a_first_record_of_zero_flux_stands(run):
    run.write_forcing(days=(0, 0.5, 2, 4, 10))
    run.write((0,), {FG_OAE: [0.0], FG_DOR: [0.0]})
    assert run.check()[0].level == "info"


@pytest.mark.parametrize("step", [-1.0, float("nan"), "soon", None])
def test_a_time_step_that_is_not_one_is_refused(toy, step):
    (record,) = toy.check(time_step=step)
    assert record.level == UNEVALUATED and "time_step" in record.message


def test_a_time_step_given_as_text_is_a_number(run):
    _starts_in_the_last_window(run, 4 - 1800 / DAY)
    assert [r.level for r in run.check(time_step="600")] == 2 * [UNEVALUATED]
    with pytest.raises(ValueError, match="time_step"):
        run.table_of(time_step="ten minutes")


def test_amounts_that_cancel_leave_nothing_to_divide_by(run):
    run.write()
    run.write_forcing(
        rates=(
            ("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("alkaline", "CDR_OAE_DIC1", (0, 1000, 0, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, 0, -500, 0, 0)),
        )
    )
    cancelled = run.check()[0]
    assert "adds up to 0" in cancelled.message
    assert (cancelled.level, cancelled.cause) == (UNEVALUATED, None)


def test_a_damaged_forcing_is_named(toy, monkeypatch):
    def damaged(*args, **kwargs):
        raise RuntimeError("NetCDF: HDF error")

    monkeypatch.setattr(cdr_forcing, "read", damaged)
    (record,) = toy.check()
    assert record.cause == "fault"
    assert f"forcing {str(toy.forcing)!r} cannot be used" in record.message


def test_sensitivity_that_is_not_there_is_not_a_solve_that_worked(run):
    _gas(run, _snapshots_on(0, 1, 2, 3, 4), fill=True)
    for path in run.output.iterdir():
        with xr.open_dataset(path, decode_times=False) as ds:
            ds = ds.load().drop_vars("ddic_dco2")
        path.unlink()
        ds.to_netcdf(path)
    found = run.files("cdrgas")
    assert found["cdr_files.missing"].level == "stop"
    assert "cdr_files.failed_solve" not in found


def test_a_source_may_return_to_zero(run):
    run.write(fields={**TOY, "CDR_OAE_ALK1_source": [1.0, 1.0, 0.0]})
    for path in run.output.iterdir():
        run.edit(path, lambda ds: ds["CDR_OAE_ALK1_source"][2].values.fill(0))
    assert run.files()["cdr_files.unwritten"].level == "pass"


def test_a_flux_that_is_not_finite_before_the_start_is_named_as_that(run):
    run.write(fields={**TOY, FG_DOR: [np.nan, 4e-6, 1e-5]})
    removal = run.check()[1]
    assert removal.level == UNEVALUATED and "not finite" in removal.message
    assert removal.cause == "fault"


def test_a_depth_integral_that_is_not_finite_is_said(run):
    run.write(fields={**TOY, "int_z_CDR_OAE_ALK1": [1.2, np.nan, 10.8]})
    alkaline = run.check()[0]
    assert alkaline.level == UNEVALUATED
    assert "int_z_CDR_OAE_ALK1 is not finite" in alkaline.message
    row = run.table_of().sel(release="alkaline")
    np.testing.assert_allclose(row["efficiency"], HAND["alkaline"]["efficiency"], 1e-6)
    assert {r.cause for r in run.check() if r.level == UNEVALUATED} == {"fault"}


def test_times_a_second_apart_still_join(run):
    second = 1 / DAY
    run.write(windows=[(second, 1), (1 + second, 3), (3, 4 + second)])
    run.write_forcing(
        days=(0, 1, 2, 4),
        rates=(
            ("alkaline", "CDR_OAE_ALK1", (1000, 1000, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, 0, -500, 0)),
        ),
    )
    assert [r.level for r in run.check()] == ["info", "info"]


def test_a_flux_of_exactly_zero_is_not_an_efficiency_of_zero(run):
    zeros = [0.0, 0.0, 0.0]
    run.write(fields={**TOY, FG_OAE: zeros, "int_z_CDR_OAE_DIC1": zeros})
    for path in run.output.iterdir():
        run.edit(path, lambda ds: ds["int_z_CDR_OAE_DIC1"].values.fill(0))
    alkaline = run.check()[0]
    assert alkaline.level == UNEVALUATED and "exchanged no gas" in alkaline.message
    assert {r.cause for r in run.check() if r.level == UNEVALUATED} == {None}


@pytest.mark.parametrize("fields", [(FG_OAE,), (FG_OAE, "int_z_CDR_OAE_ALK1")])
def test_no_gas_with_no_integral_to_show_it_is_a_fault(run, fields):
    fields = {name: [0.0, 0.0, 0.0] for name in fields}
    run.write(fields=fields)
    for path in run.output.iterdir():
        run.edit(path, lambda ds: [ds[n].values.fill(0) for n in fields])
    run.write_forcing(
        days=(0, 0.5, 2, 4, 10),
        rates=(("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),),
        tracers=("temp", "salt", "CDR_OAE_ALK1", "CDR_OAE_DIC1"),
    )
    if len(fields) > 1:  # an integral that is all 0 is no better, once nothing is owed
        run.write_forcing(
            days=(0, 0.25, 0.5, 0.75, 10),
            rates=(("alkaline", "CDR_OAE_ALK1", (0, 1000, -1000, 0, 0)),),
            tracers=("temp", "salt", "CDR_OAE_ALK1", "CDR_OAE_DIC1"),
        )
    (record,) = run.check()
    assert (record.level, record.cause) == (UNEVALUATED, "fault")
    assert "exchanged no gas" in record.message


def test_rates_that_add_up_to_zero_again_are_not_judged_by_zeros(run):
    run.write_forcing(
        days=(0, 0.25, 0.5, 0.75, 10),
        rates=(("alkaline", "CDR_OAE_ALK1", (0, 1000, -1000, 0, 0)),),
        tracers=("temp", "salt", "CDR_OAE_ALK1", "CDR_OAE_DIC1"),
    )
    run.write((0,), {FG_OAE: [0.0], "int_z_CDR_OAE_ALK1": [0.0]})
    for path in run.output.iterdir():
        run.edit(path, lambda ds: ds["int_z_CDR_OAE_ALK1"].values.fill(0))
    (record,) = run.check()
    assert "every total" not in record.message and "adds up to 0" in record.message


@pytest.mark.parametrize(
    "windows, days",
    [
        # a pulse in the last half hour of the first window, never written after
        ([(0, 1), (1, 3), (3, 4)], (0, 1 - 1800 / DAY, 1, 10)),
        # windows of an hour, the default time_step
        ([(0, 1 / 24), (1 / 24, 2 / 24), (2 / 24, 3 / 24)], (0, 0.5 / 24, 10, 20)),
    ],
)
def test_what_was_added_in_an_earlier_window_convicts_an_empty_one(run, windows, days):
    run.write_forcing(
        days=days,
        rates=(("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0)),),
        tracers=("temp", "salt", "CDR_OAE_ALK1", "CDR_OAE_DIC1"),
    )
    names = (FG_OAE, "int_z_CDR_OAE_ALK1")
    run.write(fields={name: [0.0, 0.0, 0.0] for name in names}, windows=windows)
    for path in run.output.iterdir():
        run.edit(path, lambda ds: [ds[n].values.fill(0) for n in names])
    (record,) = run.check()
    assert (record.level, record.cause) == (UNEVALUATED, "fault")
    assert "every total of its tracers is exactly 0" in record.message


def test_dic_in_the_domain_with_no_flux_so_far_is_a_flux_not_written(run):
    run.write(fields={**TOY, FG_OAE: [0.0, 2e-6, 1e-5]})
    for path in run.output.iterdir():
        run.edit(path, lambda ds: ds[FG_OAE][{"time": 0}].values.fill(0))
    alkaline, removal = run.check()
    assert (alkaline.level, alkaline.cause) == (UNEVALUATED, "fault")
    assert "the flux was not written" in alkaline.message
    assert np.isnan(run.table_of().sel(release="alkaline")["efficiency"]).all()
    # DIC that a release adds itself needs no flux, and neither does a removal's
    run.write_forcing(
        rates=(
            ("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("alkaline", "CDR_OAE_DIC1", (0, 10, 0, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, 0, -500, 0, 0)),
        )
    )
    assert run.check()[0].level == "info"


def test_the_first_of_several_faults_decides(run):
    fields = {**TOY, FG_OAE: [1e-6, 2e-6, np.nan]}
    run.write(fields=fields, windows=[(0, 1), (2, 3), (3, 4)])
    alkaline = run.check()[0]
    assert alkaline.level == UNEVALUATED and "gap from" in alkaline.message


def test_two_releases_in_one_tracer_have_no_efficiency_of_their_own(run):
    run.write()
    run.write_forcing(
        rates=(
            ("north", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("south", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, 0, -500, 0, 0)),
        )
    )
    shared, removal = run.check()
    assert shared.level == UNEVALUATED and "2 releases share" in shared.message
    assert removal.level == "info"
    assert {r.cause for r in run.check() if r.level == UNEVALUATED} == {None}


def test_release_points_with_no_name_cannot_be_told_apart(run):
    run.write()
    run.write_forcing(
        rates=(
            ("north", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("south", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, 0, -500, 0, 0)),
        )
    )
    run.edit_forcing(lambda ds: ds.drop_vars("release_name"))
    shared, removal = run.check()
    assert shared.level == UNEVALUATED and "no release_name" in shared.message
    assert (removal.quantity, removal.level) == ("CDR_DOR_DIC1", "info")
    assert {r.cause for r in run.check() if r.level == UNEVALUATED} == {None}


def test_a_release_rate_that_is_not_finite_is_unevaluated(run):
    run.write()
    run.write_forcing(
        rates=(
            ("alkaline", "CDR_OAE_ALK1", (0, np.nan, 0, 0, 0)),
            ("removal", "CDR_DOR_DIC1", (0, 0, -500, 0, 0)),
        )
    )
    alkaline = run.check()[0]
    assert alkaline.level == UNEVALUATED and "rate is not finite" in alkaline.message
    assert {r.cause for r in run.check() if r.level == UNEVALUATED} == {"fault"}


def test_a_tracer_nothing_is_released_into_is_unevaluated(run):
    run.write()
    run.write_forcing(rates=(("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),))
    unfed = run.check()[1]
    assert unfed.quantity == "CDR_DOR_DIC1" and unfed.level == UNEVALUATED
    assert "not the forcing the run used" in unfed.message and unfed.cause == "fault"


@pytest.mark.parametrize("left", [None, FG_DOR, "int_z_CDR_DOR_DIC1"])
def test_nothing_released_is_a_fault_only_with_a_trace_in_the_output(run, left):
    silent = [name for name in (FG_DOR, "int_z_CDR_DOR_DIC1") if name != left]
    run.write(fields={**TOY, **{name: [0.0, 0.0, 0.0] for name in silent}})
    for path in run.output.iterdir():
        run.edit(path, lambda ds: [ds[name].values.fill(0) for name in silent])
    run.write_forcing(rates=(("alkaline", "CDR_OAE_ALK1", (0, 1000, 0, 0, 0)),))
    unfed = run.check()[1]
    assert (unfed.level, unfed.cause) == (UNEVALUATED, "fault" if left else None)
    assert "releases nothing" in unfed.message


# -- the table on disk --------------------------------------------------------------------


def test_the_table_is_written_twice_with_the_same_numbers(toy):
    toy.check()
    with xr.open_dataset(toy.table.with_name("toy.nc")) as ds:
        table = ds.load()
    xr.testing.assert_allclose(table, toy.table_of())
    rows = pd.read_csv(toy.table.with_name("toy.csv"), parse_dates=["time"])
    assert len(rows) == 2 * 3
    for name in ("co2_uptake", "amount_added", "efficiency", "share_left"):
        np.testing.assert_allclose(rows[name], table[name].values.ravel())
    assert list(rows["release"]) == ["alkaline"] * 3 + ["removal"] * 3
    assert list(rows["time"][:3]) == list(pd.DatetimeIndex(table["time"].values))
    assert [p.name for p in sorted(toy.table.parent.iterdir())] == ["toy.csv", "toy.nc"]


def test_a_table_that_cannot_be_written_whole_is_not_written(toy, monkeypatch):
    def full(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(pd.DataFrame, "to_csv", full)
    (record,) = toy.check()
    assert record.level == UNEVALUATED and "No space left" in record.message
    assert not list(toy.table.parent.iterdir())

    def broken(*args, **kwargs):
        raise RuntimeError("NetCDF: HDF error")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", broken)
    (record,) = toy.check()
    assert record.level == UNEVALUATED and "cannot be written" in record.message


def test_half_a_table_is_removed_and_another_file_is_not(toy, monkeypatch):
    replace, csv = os.replace, toy.table.with_name(f"{toy.table.name}.csv")

    def interrupted(part, path):
        if Path(path) == csv:
            csv.write_text("someone else's\n")
            raise OSError("cannot replace")
        replace(part, path)

    monkeypatch.setattr(os, "replace", interrupted)
    (record,) = toy.check()
    assert record.level == UNEVALUATED and "cannot replace" in record.message
    assert list(toy.table.parent.iterdir()) == [csv]
    assert csv.read_text() == "someone else's\n"


@pytest.mark.parametrize("name", ["cdr.nc", "notes.csv"])
def test_a_file_that_is_not_a_table_is_never_replaced(toy, name):
    path = toy.folder / name
    if name == "notes.csv":
        path.write_text("site,depth\na,1\n")
    before = path.read_bytes()
    (record,) = efficiency(toy.output, toy.grid, toy.forcing, path)
    assert record.level == UNEVALUATED
    assert "is not an efficiency table" in record.message
    assert path.read_bytes() == before
    assert not path.with_suffix(".csv" if name == "cdr.nc" else ".nc").exists()


def test_a_relative_output_is_refused(toy):
    (record,) = efficiency(toy.output, toy.grid, toy.forcing, "toy")
    assert record.level == UNEVALUATED and "absolute path" in record.message


# -- the output files ---------------------------------------------------------------------


def _gas(run, records, beta=12.0, name="toy_cdrgas.20120101000000.nc", fill=False):
    """Write a ``_cdrgas`` file of ``(begin, end)`` records, equal for a snapshot."""
    begins, ends = zip(*records, strict=True)
    middle = DAY_0 + (np.array(begins, float) + np.array(ends, float)) / 2
    fields = np.full((len(records), 4, 5), beta)
    fields[:, ~INSIDE] = 0  # not solved on land or on the outer ring
    ds = xr.Dataset(
        {
            **_time_vars(ends, begins, fill=fill),
            "ddic_dco2": (("time", "eta_rho", "xi_rho"), fields),
            "ddic_dalk": (("time", "eta_rho", "xi_rho"), fields / 15),
            "ddic_dco2_time": ("time", middle, {"units": "days"}),
            "ddic_dalk_time": ("time", middle, {"units": "days"}),
        }
    )
    ds.to_netcdf(run.output / name, unlimited_dims=["time"])


def test_healthy_cdrtrc_files_pass(toy):
    found = toy.files()
    assert list(found) == [
        "cdr_files.missing",
        "cdr_files.nonfinite",
        "cdr_files.unwritten",
        "cdr_files.gaps",
        "cdr_files.coverage",
    ]
    assert {r.level for r in found.values()} == {"pass"}


def test_healthy_cdrgas_files_of_two_segments_pass(run):
    # each segment starts and ends with a snapshot, so three records share day 2
    _gas(run, [(0, 0), (0, 1), (1, 2), (2, 2)])
    _gas(run, [(2, 2), (2, 3), (3, 4), (4, 4)], name="toy_cdrgas.20120103000000.nc")
    found = run.files("cdrgas")
    assert len(found) == 6
    assert {r.level for r in found.values()} == {"pass"}


@pytest.mark.parametrize("stream", ["cdrtrc", "cdrgas"])
def test_no_files_is_unevaluated(run, stream):
    found = run.files(stream)
    assert list(found) == ["cdr_files.missing"]
    assert found["cdr_files.missing"].level == UNEVALUATED
    assert {r.cause for r in run.files(stream).values()} == {"fault"}


def test_damaged_and_mixed_files_are_unevaluated(run):
    run.write((0, 1))
    run.write((2,))
    _damaged(run)
    assert run.files()["cdr_files.missing"].level == UNEVALUATED
    run.write((2,), fill=True)  # a snapshot after two averages
    found = run.files()
    assert list(found) == ["cdr_files.missing"]
    assert "others instantaneous" in found["cdr_files.missing"].message


def test_files_are_opened_with_no_chunk_cache(toy, monkeypatch):
    before, during, opened = netCDF4.get_chunk_cache(), [], xr.open_dataset

    def watched(*args, **kwargs):
        during.append(netCDF4.get_chunk_cache()[0])
        return opened(*args, **kwargs)

    monkeypatch.setattr(xr, "open_dataset", watched)
    toy.files()
    assert set(during) == {0}
    assert netCDF4.get_chunk_cache() == before


def test_a_field_one_file_lacks_is_a_stop(toy):
    toy.edit(sorted(toy.output.iterdir())[1], lambda ds: ds.__delitem__(FG_DOR))
    found = toy.files()["cdr_files.missing"]
    assert (found.level, found.value) == ("stop", 1)
    assert FG_DOR in found.message


def test_a_cell_that_is_not_finite_is_a_stop(toy):
    def spoil(ds):
        ds[FG_DOR][{"time": 0, "eta_rho": 1, "xi_rho": [1, 2]}] = np.nan

    toy.edit(sorted(toy.output.iterdir())[1], spoil)
    found = toy.files()["cdr_files.nonfinite"]
    assert (found.level, found.value, found.quantity) == ("stop", 2, FG_DOR)
    assert found.when == "2012-01-05T00:00:00"


def test_a_gap_and_an_overlap_are_stops(run):
    run.write((0,))
    run.write((2,))
    found = run.files()["cdr_files.gaps"]
    assert (found.level, found.value) == ("stop", 1) and "a gap" in found.message
    _nothing_at_all(run)
    run.write((0, 1, 2), windows=[(0, 1), (0.5, 3), (3, 4)])
    found = run.files()["cdr_files.gaps"]
    assert found.value == 1 and "an overlap" in found.message


def test_output_that_ends_early_is_a_stop_and_with_no_dates_unevaluated(toy):
    found = toy.files(end="2012-01-06 12:00")["cdr_files.coverage"]
    assert (found.level, found.value) == ("stop", 1.5)
    found = toy.files(start="2011-12-31")["cdr_files.coverage"]
    assert (found.level, found.value) == ("stop", 1)
    found = toy.files(end=None)["cdr_files.coverage"]
    assert (found.level, found.value) == (UNEVALUATED, None)


def _snapshots_on(*days):
    return [(d, d) for d in days]


def test_snapshots_must_keep_their_usual_step(run):
    # the last one is a run's end that its output period does not divide
    _gas(run, _snapshots_on(0, 1, 2, 3, 3.5, 4), fill=True)
    assert {r.level for r in run.files("cdrgas").values()} == {"pass"}
    _gas(run, _snapshots_on(0, 1, 2, 4), fill=True)
    found = run.files("cdrgas")["cdr_files.gaps"]
    assert (found.level, found.value) == ("stop", 1) and "a gap" in found.message
    _gas(run, _snapshots_on(0, 1, 1, 2, 3, 4), fill=True)
    found = run.files("cdrgas")["cdr_files.gaps"]
    assert (found.level, found.value) == ("stop", 1) and "an overlap" in found.message
    _gas(run, _snapshots_on(0, 4), fill=True)
    assert run.files("cdrgas")["cdr_files.gaps"].level == UNEVALUATED


def test_snapshots_of_two_segments_may_share_the_time_they_meet_at(run):
    _gas(run, _snapshots_on(0, 1, 2), fill=True)
    later = "toy_cdrgas.20120103000000.nc"
    _gas(run, _snapshots_on(2, 3, 4), fill=True, name=later)
    assert {r.level for r in run.files("cdrgas").values()} == {"pass"}


def test_a_file_of_one_snapshot_comes_before_the_segment_it_ends_at(run):
    _gas(run, _snapshots_on(0, 1), fill=True)
    _gas(run, _snapshots_on(2), fill=True, name="z_cdrgas.20120103000000.nc")
    _gas(run, _snapshots_on(2, 3, 4), fill=True, name="a_cdrgas.20120103000000.nc")
    assert {r.level for r in run.files("cdrgas").values()} == {"pass"}


def test_sensitivity_snapshots_must_reach_both_ends_of_the_run(run):
    _gas(run, _snapshots_on(0, 1, 2, 3), fill=True)
    found = run.files("cdrgas")["cdr_files.coverage"]
    assert (found.level, found.value) == ("stop", 1)
    _gas(run, _snapshots_on(1, 2, 3, 4), fill=True)
    assert run.files("cdrgas")["cdr_files.coverage"].value == 1


def test_tracer_snapshots_start_one_step_into_the_run(run):
    windows = [(d - 1, d) for d in (1, 2, 3, 4)]
    fields = {FG_OAE: [1e-6] * 4}
    run.write((0, 1, 2, 3), fields, windows, fill=True)
    assert run.files()["cdr_files.coverage"].level == "pass"
    _nothing_at_all(run)
    run.write((0, 1, 2), fields, windows, fill=True)
    assert run.files()["cdr_files.coverage"].value == 1
    _nothing_at_all(run)
    run.write((3,), fields, windows, fill=True)
    one = run.files()["cdr_files.coverage"]
    assert (one.level, one.cause) == (UNEVALUATED, None)
    assert run.files()["cdr_files.gaps"].cause is None
    assert run.files(start=None)["cdr_files.coverage"].cause is None


def test_failed_carbonate_solves_are_reported(run):
    beta = np.full((4, 5), 12.0)
    beta[1, 1] = 0
    _gas(run, [(0, 0), (0, 4), (4, 4)], beta=beta)
    found = run.files("cdrgas")["cdr_files.failed_solve"]
    assert found.level == "report"
    assert found.value == pytest.approx(100 / 5)


def test_an_unknown_stream_is_an_error(toy):
    with pytest.raises(ValueError, match="stream must be one of"):
        toy.files("avg")


def test_dates_the_wrong_way_round_are_an_error(toy):
    with pytest.raises(ValueError, match="is not after start"):
        toy.files(start="2012-01-05", end="2012-01-01")


# -- limits, suites and the command line --------------------------------------------------


@pytest.mark.skipif(not EXAMPLE_LIMITS.exists(), reason="the sdist has no examples")
def test_no_limits_ship_and_the_example_has_them(toy):
    found = output_files(
        toy.output, toy.grid, "cdrtrc", start="2012-01-01", end="2012-01-05"
    )
    assert {judge(r, limits.load()).level for r in found} == {UNEVALUATED}
    assert {judge(r, limits.load(EXAMPLE_LIMITS)).level for r in found} == {"pass"}


@pytest.mark.parametrize("name", ["CDR_OAE_ALK", "int_z_CDR_DOR_DIC"])
def test_an_entry_without_a_number_does_not_judge_a_numbered_tracer(tmp_path, name):
    # a limits file may hold such an entry already: it must not start to judge
    site = tmp_path / "limits.yaml"
    entry = {"report": {"above": 1.0}, "basis": "made up"}
    site.write_text(yaml.safe_dump({"ranges": {name: entry}}))
    assert limits.load(site).range_for(f"{name}73")[0] == "*"


@pytest.mark.skipif(not EXAMPLE_LIMITS.exists(), reason="the sdist has no examples")
def test_a_suite_runs_the_check_pages_and_keeps_the_records(toy, tmp_path, monkeypatch):
    args = {"files": "{run}", "grid": "{grid}"}
    module = "ocean_metrics.cdr_lite"
    suite = {
        "name": "lite",
        "output_dir": str(tmp_path / "report"),
        "limits": str(EXAMPLE_LIMITS),
        "cover": False,
        "pdf": False,
        "defaults": {
            "run": str(toy.output),
            "grid": str(toy.grid),
            "forcing": str(toy.forcing),
            "tables": str(toy.table.parent),
        },
        "pages": [
            {
                "title": "Output files",
                "check": {
                    "call": f"{module}:output_files",
                    "args": {
                        **args,
                        "stream": "cdrtrc",
                        "start": "2012-01-01",
                        "end": "2012-01-05",
                    },
                },
            },
            {
                "title": "Efficiency",
                "check": {
                    "call": f"{module}:efficiency",
                    "args": {
                        **args,
                        "files": ["{run}"],
                        "forcing": "{forcing}",
                        "output": "{tables}/toy",
                    },
                },
            },
        ],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = run_suite(path)
    assert result.verdict == "pass"
    assert toy.table.with_name("toy.csv").exists()
    assert not list(elsewhere.iterdir())


def test_the_command_line_says_what_could_not_be_evaluated(toy, capsys, monkeypatch):
    monkeypatch.chdir(toy.folder)
    argv = [str(toy.output), "--grid", str(toy.grid), "--forcing", str(toy.forcing)]
    assert main([*argv, "--output", "toy"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert (
        len(lines) == 2 and "removal" in lines[1] and ": 0.162 after 2 days" in lines[1]
    )
    assert (toy.folder / "toy.nc").exists()
    _nothing_at_all(toy)
    assert main([*argv, "--output", "toy"]) == 3
    assert "UNEVALUATED (fault) cdr.efficiency" in capsys.readouterr().out


def test_the_command_line_takes_the_time_step(run, capsys):
    _starts_in_the_last_window(run, 4 - 1800 / DAY)
    argv = [str(run.output), "--grid", str(run.grid), "--forcing", str(run.forcing)]
    argv += ["--output", str(run.table)]
    assert main(argv) == 0
    assert main([*argv, "--time-step", "600"]) == 3


def test_the_module_runs_as_a_command(toy):
    done = subprocess.run(
        [sys.executable, "-m", "ocean_metrics.cdr_lite", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "COLUMNS": "200"},
    )
    assert done.returncode == 0 and "Exit status" in done.stdout


def test_a_flux_too_small_for_the_file_is_not_a_flux_not_written(run):
    # a release far below the surface: the DIC its flux brought is there, the flux is not
    run.write(fields={**TOY, FG_OAE: [0.0, 2e-6, 1e-5]})
    for path in run.output.iterdir():
        run.edit(
            path,
            lambda ds: (
                ds[FG_OAE][{"time": 0}].values.fill(0),
                ds["int_z_CDR_OAE_DIC1"][{"time": 0}].values.fill(1e-12),
            ),
        )
    assert run.check()[0].level == "info"


# -- the sensitivities a run will read ---------------------------------------------------

RANGES = {"dco2_range": (5.0, 20.0), "dalk_range": (0.5, 1.0)}
DCO2, DALK = 12.0, 0.85
WATER, LAND, RING = (1, 2), (2, 3), (0, 1)


def _sensitivity_file(
    run,
    spoil=(),
    name="toy_cdrgas.20120101000000.nc",
    drop=(),
    ends=(1, 2),
    begins=None,
    fill=False,
):
    """Write a record per end; ``spoil`` sets ``(field, record, cell, value)``.

    Records are instantaneous unless ``begins`` gives the start of their windows.
    """
    shape = (len(ends), 4, 5)
    fields = {
        "ddic_dco2": np.full(shape, DCO2, "float32"),
        "ddic_dalk": np.full(shape, DALK, "float32"),
    }
    for field, record, cell, value in spoil:
        fields[field][(record, *cell)] = value
    data = _time_vars(list(ends), None if begins is None else list(begins), fill=fill)
    for field, values in fields.items():
        data[field] = (("time", "eta_rho", "xi_rho"), values)
    path = run.output / name
    xr.Dataset(data).drop_vars(list(drop)).to_netcdf(path, unlimited_dims=["time"])
    return path


def _sensitivities(run, files=None):
    result = sensitivities(files or run.output, run.grid, **RANGES)
    return {(r.id.split(".")[1], r.quantity): r for r in result.records}


BOTH = "ddic_dco2, ddic_dalk"


def test_sound_sensitivities_count_no_cell(run):
    _sensitivity_file(run)
    found = _sensitivities(run)
    assert found["unusable", BOTH].value == 0
    assert found["unusable", BOTH].where == {}
    assert found["outside", BOTH].value == 0
    assert found["min", "ddic_dco2"].value == DCO2
    assert found["max", "ddic_dalk"].value == pytest.approx(DALK)
    assert {r.level for k, r in found.items() if k[0] in ("min", "max")} == {"info"}


@pytest.mark.parametrize("value", [0.0, np.nan, -1.0, 9.96921e36])
@pytest.mark.parametrize("field", ["ddic_dco2", "ddic_dalk"])
def test_an_unusable_sensitivity_counts_in_the_water_inside_the_ring(run, field, value):
    _sensitivity_file(run, [(field, 1, cell, value) for cell in (WATER, LAND, RING)])
    found = _sensitivities(run)
    unusable = found["unusable", BOTH]
    assert unusable.value == 1
    assert unusable.where == {"eta_rho": 1, "xi_rho": 2}
    assert unusable.when == "2012-01-03T00:00:00"
    assert "eta_rho 1, xi_rho 2" in unusable.message
    assert found["outside", BOTH].value == 0
    assert found["min", field].value == pytest.approx(DCO2 if "co2" in field else DALK)


def test_the_worst_record_counts_and_both_fields_of_a_cell_count_once(run):
    _sensitivity_file(
        run,
        [
            ("ddic_dco2", 0, (1, 1), 0),
            ("ddic_dalk", 0, (1, 1), 0),
            ("ddic_dco2", 1, (1, 1), 0),
            ("ddic_dalk", 1, (1, 2), 0),
            ("ddic_dco2", 0, (1, 2), 25),
            ("ddic_dalk", 0, (1, 2), 0.1),
            ("ddic_dalk", 0, (1, 3), 2),
        ],
    )
    found = _sensitivities(run)
    assert found["unusable", BOTH].value == 2
    assert found["outside", BOTH].value == 2
    assert found["max", "ddic_dco2"].value == 25
    assert found["min", "ddic_dalk"].value == pytest.approx(0.1)


def test_the_date_and_place_are_of_the_worst_record(run):
    _sensitivity_file(
        run,
        [("ddic_dco2", 0, cell, 0) for cell in ((1, 2), (1, 3))]
        + [("ddic_dco2", 1, (1, 1), 0)],
    )
    found = _sensitivities(run)["unusable", BOTH]
    assert found.value == 2
    assert found.where == {"eta_rho": 1, "xi_rho": 2}
    assert found.when == "2012-01-02T00:00:00"


def test_the_place_of_an_unusable_sensitivity_is_in_degrees_where_the_grid_has_them(
    run,
):
    with xr.open_dataset(run.grid) as ds:
        grid = ds.load()
    grid["lon_rho"] = (("eta_rho", "xi_rho"), np.tile(np.arange(5.0), (4, 1)))
    grid["lat_rho"] = grid["lon_rho"] - 10
    run.grid.unlink()
    grid.to_netcdf(run.grid)
    _sensitivity_file(run, [("ddic_dco2", 0, WATER, 0)])
    found = _sensitivities(run)["unusable", BOTH]
    assert found.where == {"lon": 2.0, "lat": -8.0}


UNREADABLE = ["no file", "damaged", "no field", "no record"]


def _make_unreadable(run, case):
    if case == "damaged":
        (run.output / "toy_cdrgas.20120101000000.nc").write_bytes(b"not netCDF")
    elif case == "no field":
        _sensitivity_file(run, drop=["ddic_dalk"])
    elif case == "no record":
        path = _sensitivity_file(run)
        run.edit(path, lambda ds: None)
        with xr.open_dataset(path, decode_times=False) as ds:
            empty = ds.isel(time=slice(0)).load()
        path.unlink()
        empty.to_netcdf(path, unlimited_dims=["time"])


@pytest.mark.parametrize("case", UNREADABLE)
def test_sensitivities_that_cannot_be_read_are_not_judged(run, case):
    _make_unreadable(run, case)
    found = _sensitivities(run)
    assert {(r.level, r.cause) for r in found.values()} == {(UNEVALUATED, "fault")}
    assert {k[0] for k in found} == {"unusable", "outside"}


def test_the_ranges_of_the_sensitivities_must_be_given(run):
    with pytest.raises(TypeError):
        sensitivities(run.output, run.grid, dco2_range=(5, 20))
    for wrong in ((20, 5), (1,), None, (0, np.inf)):
        with pytest.raises(ValueError, match="dalk_range"):
            sensitivities(run.output, run.grid, dco2_range=(5, 20), dalk_range=wrong)


def _gas_suite(run, tmp_path, entries, **args):
    """Write a suite of the sensitivities and its limits; return the two paths."""
    checks = tmp_path / "limits.yaml"
    checks.write_text(yaml.safe_dump({"checks": entries}))
    args = {
        "files": str(run.output),
        "grid": str(run.grid),
        "dco2_range": [5, 20],
        "dalk_range": [0.5, 1.0],
        **args,
    }
    call = {"call": "ocean_metrics.cdr_lite:sensitivities", "args": args}
    suite = {
        "name": "gas",
        "output_dir": str(tmp_path / "out"),
        "limits": str(checks),
        "cover": False,
        "pdf": False,
        "pages": [{"title": "Sensitivities", "check": call}],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    return path, checks


@pytest.mark.parametrize("value, level", [(DCO2, "pass"), (0.0, "stop")])
def test_a_suite_judges_the_sensitivities(run, tmp_path, value, level):
    _sensitivity_file(run, [("ddic_dco2", 0, WATER, value)])
    entry = {"stop": {"above": 0}, "basis": "a test"}
    names = ("cdr_sensitivity.unusable", "cdr_sensitivity.outside")
    path, _ = _gas_suite(run, tmp_path, dict.fromkeys(names, entry))
    result = run_suite(path)
    # "min" and "max" are info, which a verdict ranks above a pass
    assert result.verdict == ("stop" if level == "stop" else "info")
    text = result.checks_file.read_text()
    assert "cdr_sensitivity.unusable" in text and f'"{level}"' in text


# -- the sensitivities told apart and counted by site --------------------------------------

#: A degree of longitude at 1 N, in km, near enough for the margins used here.
KM_PER_DEGREE = 111.18


def _placed(run, lon_of=lambda col: col):
    """Give the grid positions: a row is a degree north, a column a degree east."""
    with xr.open_dataset(run.grid) as ds:
        grid = ds.load()
    rows, cols = np.indices((4, 5)).astype(float)
    grid["lon_rho"] = (("eta_rho", "xi_rho"), lon_of(cols))
    grid["lat_rho"] = (("eta_rho", "xi_rho"), rows)
    run.grid.unlink()
    grid.to_netcdf(run.grid)


def _places(run, *at, within_km=100.0):
    """Write a list of places with sites at ``(lat, lon)``, named site_1, site_2, ..."""
    sites = [
        {"name": f"site_{n}", "lat": float(lat), "lon": float(lon)}
        for n, (lat, lon) in enumerate(at or [(1, 2)], start=1)
    ]
    path = run.folder / "places.yaml"
    sites = {"within_km": within_km, "below": [1.0], "at": sites}
    path.write_text(yaml.safe_dump({"source": "a test", "sites": sites}))
    return path


def _silent(record, cell):
    return [("ddic_dco2", record, cell, 0), ("ddic_dalk", record, cell, 0)]


def _copies(run, *spoils):
    """Write a file for each, all with a record of the same window, spoiled as given."""
    for n, spoil in enumerate(spoils, start=1):
        _sensitivity_file(run, spoil, name=f"toy_cdrgas.2012010{n}000000.nc", ends=[1])


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize(
    "bad, silent, faulty",
    [
        ([("ddic_dco2", 0, WATER, -1)], 0, 1),
        (_silent(0, WATER), 1, 0),
    ],
)
def test_a_fault_in_one_copy_of_a_record_is_counted(run, swap, bad, silent, faulty):
    _placed(run)
    _copies(run, *((bad, []) if swap else ([], bad)))
    result, found = _kinds(run, _places(run))
    assert (found["silent"].value, found["faulty"].value) == (silent, faulty)
    assert found["silent_near.site_1"].value == silent
    assert len(_rows(result, "cell")) == silent
    record = found["silent" if silent else "faulty"]
    assert (record.when, record.where) == (
        "2012-01-02T00:00:00",
        {"lon": 2.0, "lat": 1.0},
    )


@pytest.mark.parametrize("swap", [False, True])
def test_copies_of_a_record_count_each_cell_once(run, swap):
    _placed(run)
    shared = [*_silent(0, (1, 2)), ("ddic_dco2", 0, (2, 2), -1)]
    one = [*shared, *_silent(0, (1, 1)), ("ddic_dalk", 0, (1, 3), -1)]
    two = [*shared, *_silent(0, (2, 1))]
    first, second = (two, one) if swap else (one, two)
    _copies(run, first, second, second)  # a third copy adds nothing
    result, found = _kinds(run, _places(run, within_km=170.0))
    silent = found["silent"]
    assert (silent.value, silent.where) == (3, {"lon": 1.0, "lat": 1.0})
    assert "3 different cell(s), 3 cell-record(s)" in silent.message
    assert list(_rows(result, "cell")["records"]) == [1, 1, 1]
    assert found["faulty"].value == 2
    assert found["faulty"].where == {"lon": 3.0, "lat": 1.0}
    assert found["silent_near.site_1"].value == 3


@pytest.mark.parametrize("swap", [False, True])
def test_of_records_with_as_many_cells_the_earlier_and_lower_is_named(run, swap):
    """Two windows with the same middle: the order of reading does not choose."""
    _placed(run)
    low = [*_silent(0, (1, 1)), ("ddic_dco2", 0, (1, 3), -1)]
    high = [*_silent(0, (2, 1)), ("ddic_dco2", 0, (2, 2), -1)]
    spoils = (high, low) if swap else (low, high)
    for n, (spoil, half) in enumerate(zip(spoils, (0.5, 0.25), strict=True), start=1):
        name = f"toy_cdrgas.2012010{n}000000.nc"
        _sensitivity_file(run, spoil, name=name, begins=[1 - half], ends=[1 + half])
    _, found = _kinds(run, _places(run))
    assert found["silent"].where == {"lon": 1.0, "lat": 1.0}
    assert found["faulty"].where == {"lon": 3.0, "lat": 1.0}


def test_of_silent_cells_with_as_many_records_the_earlier_comes_first(run):
    _placed(run)
    _sensitivity_file(run, _silent(0, (2, 1)) + _silent(1, (1, 1)))
    result, found = _kinds(run, _places(run))
    assert list(_rows(result, "cell").index) == ["cell_2_1", "cell_1_1"]
    message = found["silent"].message
    assert message.index("row 2, column 1") < message.index("row 1, column 1")


def _kinds(run, places, files=None):
    """Return the result, and its records by the last part of their id."""
    result = sensitivities(files or run.output, run.grid, **RANGES, places=places)
    return result, {r.id.removeprefix("cdr_sensitivity."): r for r in result.records}


def _rows(result, kind):
    return result.table[result.table["kind"] == kind]


def test_without_places_the_sensitivities_are_checked_as_before(run):
    _placed(run)
    _sensitivity_file(run, _silent(0, WATER))
    before = sensitivities(run.output, run.grid, **RANGES)
    names = ["unusable", "outside", "min", "max", "min", "max"]
    assert [r.id for r in before.records] == [f"cdr_sensitivity.{n}" for n in names]
    assert before.table is None
    result, _ = _kinds(run, _places(run))
    assert result.records[: len(names)] == before.records
    assert [r.id for r in result.records[len(names) :]] == [
        "cdr_sensitivity.silent",
        "cdr_sensitivity.faulty",
        "cdr_sensitivity.silent_near.site_1",
    ]


@pytest.mark.parametrize("value", [np.nan, 9.96921e36, -1.0])
def test_silent_cells_are_told_apart_from_faulty_ones(run, value):
    _placed(run)
    spoil = _silent(0, (1, 1))
    spoil += [("ddic_dco2", 0, (1, 2), 0), ("ddic_dalk", 0, (1, 3), 0)]
    spoil += [("ddic_dco2", 0, (2, 1), value), ("ddic_dalk", 0, (2, 1), 0)]
    spoil += [("ddic_dco2", 0, (2, 2), 0), ("ddic_dalk", 0, (2, 2), value)]
    spoil += _silent(0, LAND) + _silent(0, RING)
    _sensitivity_file(run, spoil, ends=[1])
    _, found = _kinds(run, _places(run))
    assert found["silent"].value == 1
    assert found["faulty"].value == 4
    assert found["unusable"].value == 5
    assert found["silent"].level is None and found["faulty"].level is None
    assert found["silent"].where == {"lon": 1.0, "lat": 1.0}
    assert found["faulty"].where == {"lon": 2.0, "lat": 1.0}
    assert "row 1, column 2 (counted from 0)" in found["faulty"].message


def test_sound_sensitivities_have_no_silent_or_faulty_cell(run):
    _placed(run)
    _sensitivity_file(run, ends=[1, 40])
    result, found = _kinds(run, _places(run))
    for name in ("silent", "faulty", "silent_near.site_1"):
        record = found[name]
        assert (record.value, record.when) == (0, None)
    assert found["silent"].where == {} == found["faulty"].where
    assert "from 2012-01 to 2012-02" in found["silent_near.site_1"].message
    assert not len(_rows(result, "cell"))
    assert list(_rows(result, "site")["silent_records"]) == [0, 0]


def test_silent_and_faulty_cells_over_records(run):
    _placed(run)
    spoil = _silent(0, (1, 1)) + _silent(1, (1, 1)) + _silent(1, (1, 2))
    spoil += [("ddic_dco2", 0, (2, 1), -1), ("ddic_dco2", 1, (2, 2), -1)]
    _sensitivity_file(run, spoil)
    result, found = _kinds(run, _places(run))
    assert found["faulty"].value == 2
    assert found["faulty"].when == "2012-01-02T00:00:00"
    silent = found["silent"]
    assert (silent.value, silent.when) == (2, "2012-01-03T00:00:00")
    assert "2 different cell(s), 3 cell-record(s)" in silent.message
    assert (
        "row 1, column 1 (counted from 0), lon 1, lat 1, first 2012-01-02T00:00:00, "
        "last 2012-01-03T00:00:00; row 1, column 2" in silent.message
    )
    cells = _rows(result, "cell")
    assert list(cells["row"]) == [1, 1] and list(cells["column"]) == [1, 2]
    assert list(cells["records"]) == [2, 1]
    assert list(cells["lon"]) == [1.0, 2.0] and list(cells["lat"]) == [1.0, 1.0]
    assert list(cells["first"]) == ["2012-01-02T00:00:00", "2012-01-03T00:00:00"]
    assert list(cells["last"]) == ["2012-01-03T00:00:00"] * 2


def test_the_silent_value_is_that_of_the_record_with_the_most(run):
    _placed(run)
    spoil = [*_silent(0, (1, 1)), *_silent(0, (1, 2)), *_silent(1, (2, 1))]
    _sensitivity_file(run, spoil)
    _, found = _kinds(run, _places(run))
    silent = found["silent"]
    assert (silent.value, silent.when) == (2, "2012-01-02T00:00:00")
    assert silent.where == {"lon": 1.0, "lat": 1.0}


def test_first_and_last_are_by_date_not_by_the_order_of_reading(run):
    """The second file read holds a record between those of the first."""
    _placed(run)
    faulty = [("ddic_dco2", 1, (2, 2), -1)]
    _sensitivity_file(run, _silent(1, WATER) + faulty, ends=[1, 5])
    _sensitivity_file(
        run,
        [*_silent(0, WATER), ("ddic_dco2", 0, (1, 3), -1)],
        name="toy_cdrgas.20120104000000.nc",
        ends=[3],
    )
    result, found = _kinds(run, _places(run))
    row = _rows(result, "cell").iloc[0]
    assert (row["first"], row["last"]) == (
        "2012-01-04T00:00:00",
        "2012-01-06T00:00:00",
    )
    assert found["faulty"].when == "2012-01-04T00:00:00"
    assert found["faulty"].where == {"lon": 3.0, "lat": 1.0}


@pytest.mark.parametrize(
    "begin, end, fill, date, month",
    [
        (30, 31, False, "2012-01-31T12:00:00", "2012-01"),  # a daily mean
        (31, 31, False, "2012-02-01T00:00:00", "2012-02"),  # an instant
        (31, 31, True, "2012-02-01T00:00:00", "2012-02"),  # no window at all
    ],
)
def test_the_month_of_a_record_is_that_of_the_middle_of_its_window(
    run, begin, end, fill, date, month
):
    _placed(run)
    _sensitivity_file(run, _silent(0, WATER), ends=[end], begins=[begin], fill=fill)
    result, found = _kinds(run, _places(run))
    assert found["silent"].when == date
    assert found["unusable"].when == "2012-02-01T00:00:00"  # the end, as before
    assert f"by month: {month}: 1" in found["silent_near.site_1"].message
    assert list(_rows(result, "site")["month"]) == [month]


def test_two_segments_that_share_an_instant(run):
    """Instants at a segment's start and end, daily means between, across a month."""
    _placed(run)
    for name, begins, ends in (
        ("toy_cdrgas.20120130000000.nc", [29, 29, 30, 31, 32], [29, 30, 31, 32, 32]),
        ("toy_cdrgas.20120202000000.nc", [32, 32], [32, 33]),
    ):
        spoil = [s for i in range(len(ends)) for s in _silent(i, WATER)]
        _sensitivity_file(run, spoil, name=name, begins=begins, ends=ends)
    result, found = _kinds(run, _places(run))
    silent = found["silent"]
    assert "6 cell-record(s)" in silent.message
    assert "1 record(s) share their window" in silent.message
    row = _rows(result, "cell").iloc[0]
    assert (row["records"], row["first"], row["last"]) == (
        6,
        "2012-01-30T00:00:00",
        "2012-02-02T12:00:00",
    )
    sites = _rows(result, "site")
    assert list(sites["month"]) == ["2012-01", "2012-02"]
    assert list(sites["silent_records"]) == [3, 3]


def test_silent_cells_are_counted_within_the_distance_of_each_site(run):
    _placed(run)
    _sensitivity_file(run, _silent(0, (1, 2)), ends=[1])
    inside = 2 - 99.5 / KM_PER_DEGREE  # west of the silent cell, at (1, 2)
    outside = 2 + 100.5 / KM_PER_DEGREE  # east of it
    places = _places(run, (1, inside), (1, outside), (1, 2), (40, 2))
    result, found = _kinds(run, places)
    values = [found[f"silent_near.site_{n}"] for n in (1, 2, 3)]
    assert [r.value for r in values] == [1, 0, 1]
    assert {r.level for r in values} == {"info"}
    assert values[0].where == {"lon": inside, "lat": 1.0}
    far = found["silent_near.site_4"]
    assert (far.level, far.cause, far.value) == (UNEVALUATED, "fault", None)
    assert "the nearest is" in far.message and "km away" in far.message
    rows = _rows(result, "site").loc[["site_1", "site_2", "site_3", "site_4"]]
    assert list(rows["silent_records"].fillna(-1)) == [1, 0, 1, -1]
    assert set(rows["within_km"]) == {100.0}


def test_the_same_record_in_two_files_is_counted_once(run):
    _placed(run)
    spoil = [*_silent(0, WATER), ("ddic_dco2", 1, (2, 1), -1)]
    path = _sensitivity_file(run, spoil)
    once, _ = _kinds(run, _places(run))
    (run.output / "toy_cdrgas.20120102000000.nc").write_bytes(path.read_bytes())
    twice, found = _kinds(run, _places(run))
    pd.testing.assert_frame_equal(twice.table, once.table)
    said = (
        ". 2 record(s) share their window with one already counted: a cell of such a "
        "window counts once"
    )
    assert found["silent"].message.endswith(said)
    for a, b in zip(once.records, twice.records, strict=True):
        if a.id == "cdr_sensitivity.silent":
            b = b.model_copy(update={"message": b.message.removesuffix(said)})
        assert a.model_dump(exclude={"source"}) == b.model_dump(exclude={"source"})


def test_the_table_takes_the_silent_cells_with_the_most_records(run, monkeypatch):
    _placed(run)
    spoil = _silent(0, (1, 1)) + _silent(0, (1, 2)) + _silent(1, (1, 2))
    spoil += _silent(1, (2, 1))
    _sensitivity_file(run, spoil)
    result, found = _kinds(run, _places(run))
    assert len(_rows(result, "cell")) == 3
    assert "The table lists" not in found["silent"].message
    monkeypatch.setattr(cdr_lite, "_MOST_CELLS", 2)
    result, found = _kinds(run, _places(run))
    assert list(_rows(result, "cell").index) == ["cell_1_2", "cell_1_1"]
    assert "The table lists 2 of the 3 cells" in found["silent"].message
    assert "3 different cell(s), 4 cell-record(s)" in found["silent"].message
    monkeypatch.setattr(cdr_lite, "_NAMED_CELLS", 1)
    _, found = _kinds(run, _places(run))
    assert "row 1, column 2" in found["silent"].message
    assert "row 1, column 1" not in found["silent"].message


# -- the salinity of silent cells, and the river places ----------------------------------

#: The grid of :func:`_placed`: a row is a degree north, a column a degree east. The toy
#: river place reaches cell (1, 1) and (1, 2), and not (1, 3).
RIVER = {"name": "river_a", "lat": 1.0, "lon": 1.5, "within_km": 70.0}
ASKED = {"salty_from": 20.0, "points_left_out": []}
TWO_MORE = ["silent_outside_places", "silent_salty"]


def _river_places(run, *points, sites=True):
    path = _places(run)
    listed = yaml.safe_load(path.read_text())
    listed["points"] = list(points or [RIVER])
    if not sites:
        del listed["sites"]
    path.write_text(yaml.safe_dump(listed))
    return path


def _salt_file(run, records, name="toy_avg.20120101000000.nc", deep=5.0, drop=()):
    """Write ``salt``: records are ``(begin, end, surface)``, a number or 4 x 5.

    A file of instants (begin equal to end) has no window variables, as a restart has
    none. The levels under the surface hold ``deep``.
    """
    folder = run.folder / "salinity"
    folder.mkdir(exist_ok=True)
    begins, ends, surfaces = zip(*records, strict=True)
    salt = np.full((len(records), 3, 4, 5), deep, "float32")
    for i, surface in enumerate(surfaces):
        salt[i, -1] = surface
    data = _time_vars(list(ends), list(begins))
    if begins == ends:
        data = {"ocean_time": data["ocean_time"]}
    data["salt"] = (("time", "s_rho", "eta_rho", "xi_rho"), salt)
    path = folder / name
    xr.Dataset(data).drop_vars(list(drop)).to_netcdf(path, unlimited_dims=["time"])
    return path


def _salty(run, places=None, **given):
    """Return the result with the salinity arguments, and its records by name."""
    given = {"salinity_files": run.folder / "salinity", **ASKED, **given}
    result = sensitivities(
        run.output, run.grid, **RANGES, places=places or _river_places(run), **given
    )
    return result, {r.id.removeprefix("cdr_sensitivity."): r for r in result.records}


def _rename_salt(ds):
    ds["other"] = ds["salt"]
    del ds["salt"]


def _one_mean(run, cell=(1, 1), surface=5.0):
    """A silent cell in the daily mean of day 0, and that day's salinity."""
    _placed(run)
    _sensitivity_file(run, _silent(0, cell), begins=[0], ends=[1])
    _salt_file(run, [(0, 1, surface)])


@pytest.mark.parametrize("slow", [{}, {"slow_above": 15.0}])
def test_the_salinity_arguments_add_to_the_result_and_change_nothing(run, slow):
    _one_mean(run)
    places = _river_places(run)
    before = sensitivities(run.output, run.grid, **RANGES, places=places, **slow)
    names = [r.id.removeprefix("cdr_sensitivity.") for r in before.records]
    assert not set(TWO_MORE) & set(names)
    old = (
        "kind row column lat lon records first last month within_km silent_records"
    ).split()
    if slow:
        old += "cells cell_records slow_records slow_pct largest".split()
    assert list(before.table.columns) == old
    after, found = _salty(run, places, **slow)
    assert [r for r in after.records if r.id.split(".")[1] not in TWO_MORE] == (
        before.records
    )
    at = names.index("silent_near.site_1") + 1
    assert list(found) == list(dict.fromkeys([*names[:at], *TWO_MORE, *names[at:]]))
    pd.testing.assert_frame_equal(after.table[old], before.table)


@pytest.mark.parametrize(
    "surface, value", [(5.0, 0), (30.0, 1), (20.0, 1), (19.999, 0)]
)
def test_a_silent_cell_counts_as_salty_from_the_limit(run, surface, value):
    _one_mean(run, surface=surface)
    _, found = _salty(run)
    assert found["silent_salty"].value == value
    assert found["silent_outside_places"].value == 0
    assert (
        "river_a: 1 cell(s), 1 cell-record(s)" in found["silent_outside_places"].message
    )
    assert found["silent_salty"].level is None
    assert bool(found["silent_salty"].where) == bool(value)


def test_the_limit_is_compared_as_the_salinity_is_stored(run):
    _one_mean(run, surface=33.3)  # as float32 it is below the float64 33.3
    assert _salty(run, salty_from=33.3)[1]["silent_salty"].value == 1


def test_the_surface_is_the_last_level(run):
    _one_mean(run, surface=5.0)
    _salt_file(run, [(0, 1, 5.0)], deep=35.0)
    assert _salty(run)[1]["silent_salty"].value == 0


def test_a_silent_cell_outside_every_place(run):
    _one_mean(run, cell=(1, 3))
    result, found = _salty(run)
    record = found["silent_outside_places"]
    assert (record.value, record.level) == (1, None)
    assert record.where == {"lon": 3.0, "lat": 1.0}
    assert record.when == "2012-01-01T12:00:00"
    assert "row 1, column 3" in record.message
    assert "nearest river place river_a at 166.8 km" in record.message
    row = _rows(result, "cell").iloc[0]
    assert (row["place"], row["in_place"]) == ("river_a", False)
    assert row["place_km"] == pytest.approx(166.8, abs=0.1)


def test_a_cell_in_two_places_is_of_the_nearest_then_of_the_larger(run):
    _one_mean(run, cell=(1, 2))
    near = {"name": "near", "lat": 1.0, "lon": 2.1, "within_km": 100.0}
    far = {"name": "far", "lat": 1.0, "lon": 1.0, "within_km": 200.0}
    result, _ = _salty(run, _river_places(run, far, near))
    assert list(_rows(result, "cell")["place"]) == ["near"]
    wide, narrow = ({**near, "name": n, "within_km": r} for n, r in
                    (("wide", 100.0), ("narrow", 50.0)))  # fmt: skip
    result, _ = _salty(run, _river_places(run, narrow, wide))
    assert list(_rows(result, "cell")["place"]) == ["wide"]
    # the nearest point does not hold the cell and a farther one does
    small = {**near, "name": "small", "within_km": 1.0}
    result, found = _salty(run, _river_places(run, small, far))
    assert list(_rows(result, "cell")["place"]) == ["far"]
    assert found["silent_outside_places"].value == 0


def test_points_left_out_are_no_river_places(run):
    _one_mean(run)
    other = {**RIVER, "name": "open_sea", "lat": 40.0}
    places = _river_places(run, RIVER, other)
    _, found = _salty(run, places, points_left_out=["river_*"])
    assert found["silent_outside_places"].value == 1
    _, found = _salty(run, places, points_left_out=["open_*"])
    assert found["silent_outside_places"].value == 0


@pytest.mark.parametrize("limit, level", [(0, "stop"), (1, "pass")])
def test_a_limits_file_judges_the_two_in_a_suite(run, tmp_path, limit, level):
    _one_mean(run, cell=(1, 3), surface=30.0)
    entry = {"stop": {"above": limit}, "basis": "a test"}
    names = [f"cdr_sensitivity.{n}" for n in TWO_MORE]
    path, _ = _gas_suite(
        run,
        tmp_path,
        dict.fromkeys(names, entry),
        places=str(_river_places(run)),
        salinity_files=str(run.folder / "salinity"),
        **ASKED,
    )
    text = run_suite(path).checks_file.read_text()
    judged = {r["id"]: r["level"] for r in json.loads(text)["checks"]}
    assert [judged[n] for n in names] == [level, level]


def test_an_instant_takes_the_restart_record_of_that_instant(run):
    """Not the earlier record of the restart, not the day's mean, whatever the names."""
    _placed(run)
    _sensitivity_file(run, _silent(0, (1, 1)), ends=[1])
    _salt_file(run, [(0, 1, 35.0)], name="toy_avg.20120102000000.nc")
    early = 1 - 300 / DAY
    _salt_file(
        run,
        [(early, early, 36.0), (1, 1, 25.0)],
        name="toy_rst.20120101000000.nc",
    )
    result, found = _salty(run)
    assert found["silent_salty"].value == 1
    assert "Highest in an instant: 25 at" in found["silent_salty"].message
    assert "averaged window:" not in found["silent_salty"].message
    row = _rows(result, "cell").iloc[0]
    assert (row["highest_salinity"], row["instant_records"]) == (25.0, 1)


def test_an_averaged_record_takes_the_mean_of_its_window(run):
    _one_mean(run, surface=25.0)
    _salt_file(run, [(1, 1, 36.0)], name="toy_rst.20120102000000.nc")
    _salt_file(run, [(1, 2, 37.0)], name="toy_avg.20120103000000.nc")
    _, found = _salty(run)
    assert found["silent_salty"].value == 1
    assert "Highest in an averaged window: 25 at" in found["silent_salty"].message


def test_of_files_that_overlap_the_highest_usable_value_counts(run):
    _one_mean(run, surface=9.96921e36)
    _salt_file(run, [(0, 1, 25.0)], name="toy_avg.20120102000000.nc")
    _salt_file(run, [(0, 1, np.nan)], name="toy_avg.20120103000000.nc")
    result, found = _salty(run)
    assert found["silent_salty"].value == 1
    assert list(_rows(result, "cell")["highest_salinity"]) == [25.0]


def test_a_shared_instant_counts_once_and_takes_the_cells_of_both_copies(run):
    _placed(run)
    for name, cells in (("1", [(1, 1), (1, 2)]), ("2", [(1, 1), (2, 1)])):
        spoil = [s for cell in cells for s in _silent(0, cell)]
        _sensitivity_file(
            run, spoil, name=f"toy_cdrgas.2012010{name}000000.nc", ends=[1]
        )
    _salt_file(run, [(1, 1, 30.0)], name="toy_rst.20120102000000.nc")
    _, found = _salty(run)
    assert found["silent_salty"].value == 3
    assert found["silent_outside_places"].value == 1  # (2, 1), 124 km away
    assert "share their window" in found["silent_salty"].message


@pytest.mark.parametrize(
    "records, salty, highest",
    [
        ([(0, 1, np.nan), (1, 2, 5.0)], 0, 5.0),
        ([(0, 1, 9.96921e36), (1, 2, 5.0)], 0, 5.0),
        ([(1, 2, 5.0)], 0, 5.0),  # no record of the first window
        ([(1, 2, 30.0)], 1, 30.0),  # and a salty one beside it
    ],
)
def test_a_missing_salinity_is_never_a_value(run, records, salty, highest):
    _placed(run)
    _sensitivity_file(
        run, _silent(0, (1, 1)) + _silent(1, (1, 1)), begins=[0, 1], ends=[1, 2]
    )
    _salt_file(run, records)
    result, found = _salty(run)
    record = found["silent_salty"]
    assert (record.level, record.cause, record.value) == (UNEVALUATED, "fault", None)
    assert f"{salty} silent cell-record(s) have a surface salinity" in record.message
    assert f"Highest in an averaged window: {highest:g} at" in record.message
    assert ("saltiest of the salty" in record.message) == bool(salty)
    assert "1 silent cell-record(s) have no salinity" in record.message
    assert "2012-01-01T00:00:00 to 2012-01-02T00:00:00" in record.message
    outside = found["silent_outside_places"]
    assert outside.value == 0
    assert "river_a: 1 cell(s), 2 cell-record(s)" in outside.message
    row = _rows(result, "cell").iloc[0]
    counts = ("mean_records", "no_salinity_records", "records")
    assert [row[c] for c in counts] == [2, 1, 2]
    assert row["highest_salinity"] == highest


def test_a_salty_record_beside_a_missing_one_does_not_pass_a_limit(run, tmp_path):
    _placed(run)
    _sensitivity_file(
        run, _silent(0, (1, 1)) + _silent(1, (1, 1)), begins=[0, 1], ends=[1, 2]
    )
    _salt_file(run, [(1, 2, 30.0)])
    name = "cdr_sensitivity.silent_salty"
    path, _ = _gas_suite(
        run,
        tmp_path,
        {name: {"stop": {"above": 5}, "basis": "a test"}},
        places=str(_river_places(run)),
        salinity_files=str(run.folder / "salinity"),
        **ASKED,
    )
    text = run_suite(path).checks_file.read_text()
    judged = {r["id"]: r["level"] for r in json.loads(text)["checks"]}
    assert judged[name] == UNEVALUATED


def test_every_window_without_salinity_is_named(run):
    _placed(run)
    _sensitivity_file(
        run, _silent(0, (1, 1)) + _silent(1, (1, 1)), begins=[0, 1], ends=[1, 2]
    )
    _salt_file(run, [(5, 6, 30.0)])
    message = _salty(run)[1]["silent_salty"].message
    assert "2 silent cell-record(s) have no salinity" in message
    assert "in 2 window(s)" in message
    assert (
        "2012-01-01T00:00:00 to 2012-01-02T00:00:00; "
        "2012-01-02T00:00:00 to 2012-01-03T00:00:00" in message
    )


def test_the_highest_salinity_is_over_all_windows_of_a_kind(run):
    """The later average is the higher, the earlier instant: neither order decides."""
    _placed(run)
    spoil = [s for i in range(4) for s in _silent(i, (1, 1))]
    _sensitivity_file(run, spoil, begins=[0, 1, 2, 3], ends=[1, 2, 2, 3])
    _salt_file(run, [(0, 1, 28.0), (1, 2, 32.0)])
    _salt_file(run, [(2, 2, 26.0), (3, 3, 24.0)], name="toy_rst.20120104000000.nc")
    result, found = _salty(run)
    record = found["silent_salty"]
    assert record.value == 4
    assert "2 of 2 averaged and 2 of 2 instantaneous" in record.message
    for said, value, window in (
        ("averaged window", 32, "2012-01-02T00:00:00 to 2012-01-03T00:00:00"),
        ("instant", 26, "the instant 2012-01-03T00:00:00"),
    ):
        part = record.message.split(f"{said}: ")[1].split(". ")[0]
        assert part.startswith(f"{value} at ") and part.endswith(window)
    assert list(_rows(result, "cell")["highest_salinity"]) == [32.0]


@pytest.mark.parametrize(
    "surface",
    [0.0, np.where(INSIDE, 0.0, 9.96921e36)],
    ids=["zeros", "zeros and fills"],
)
def test_a_record_that_was_never_written_has_no_salinity(run, surface):
    """A job killed between a record's time and its fields leaves zeros."""
    _one_mean(run, surface=surface)
    _salt_file(run, [(0, 1, surface)], deep=0.0)
    record = _salty(run)[1]["silent_salty"]
    assert (record.level, record.cause, record.value) == (UNEVALUATED, "fault", None)
    assert "1 silent cell-record(s) have no salinity" in record.message


def test_a_record_after_one_that_was_never_written_is_read(run):
    _placed(run)
    silent = _silent(0, (1, 1)) + _silent(1, (1, 1))
    _sensitivity_file(run, silent, begins=[0, 1], ends=[1, 2])
    _salt_file(run, [(0, 1, 0.0), (1, 2, 7.0)], deep=0.0)
    result, found = _salty(run)
    assert "1 silent cell-record(s) have no salinity" in found["silent_salty"].message
    row = _rows(result, "cell").iloc[0]
    assert (row["highest_salinity"], row["no_salinity_records"]) == (7.0, 1)


def test_a_single_cell_of_0_is_a_salinity_of_0(run):
    surface = np.full((4, 5), 30.0)
    surface[1, 1] = 0.0
    _one_mean(run, surface=surface)
    result, found = _salty(run)
    record = found["silent_salty"]
    assert (record.level, record.value) == (None, 0)
    assert list(_rows(result, "cell")["highest_salinity"]) == [0.0]


def test_a_point_reach_counts_over_that_of_the_list(run):
    _one_mean(run, cell=(1, 3))
    own = {**RIVER, "name": "own"}  # 70 km: not to (1, 3)
    path = _river_places(run, own)
    listed = yaml.safe_load(path.read_text()) | {"within_km": 500.0}
    path.write_text(yaml.safe_dump(listed))
    assert _salty(run, path)[1]["silent_outside_places"].value == 1
    del listed["points"][0]["within_km"]  # and now it has the list's
    path.write_text(yaml.safe_dump(listed))
    assert _salty(run, path)[1]["silent_outside_places"].value == 0


def test_where_and_when_of_the_first_outside_and_of_the_saltiest(run):
    """Outside: (2, 1) first, (1, 3) in more records. Saltiest: the day 1 value."""
    _placed(run)
    _sensitivity_file(
        run,
        _silent(0, (1, 3)) + _silent(1, (1, 3)),
        name="toy_cdrgas.20120101000000.nc",
        begins=[1, 2],
        ends=[2, 3],
    )
    _sensitivity_file(
        run,
        _silent(0, (2, 1)),
        name="toy_cdrgas.20120102000000.nc",
        begins=[0],
        ends=[1],
    )
    _salt_file(run, [(0, 1, 30.0), (1, 2, 32.0), (2, 3, 32.0)])
    _, found = _salty(run)
    outside = found["silent_outside_places"]
    assert (outside.where, outside.when) == (
        {"lon": 1.0, "lat": 2.0},
        "2012-01-01T12:00:00",
    )
    salty = found["silent_salty"]
    assert (salty.where, salty.when) == (
        {"lon": 3.0, "lat": 1.0},
        "2012-01-02T12:00:00",
    )


@pytest.mark.parametrize("form", ["file", "glob", "list"])
def test_salinity_files_as_a_file_a_pattern_or_a_list(run, form):
    _one_mean(run, surface=30.0)
    path = run.folder / "salinity" / "toy_avg.20120101000000.nc"
    files = {"file": path, "glob": str(path.with_name("*.nc")), "list": [str(path)]}
    assert _salty(run, salinity_files=files[form])[1]["silent_salty"].value == 1


@pytest.mark.parametrize(
    "case, why",
    [
        ("no folder", "no file is, or matches"),
        ("empty folder", "no *_avg.*.nc or *_rst.*.nc file in the folder"),
        ("empty list", "no salinity files were given"),
        ("damaged", "cannot be read"),
        ("no salt", "no salinity file has salt"),
        ("another grid", "another domain"),
        ("other dims", "salt has the dimensions"),
    ],
)
@pytest.mark.parametrize("silent", [True, False])
def test_salinity_files_that_cannot_be_read(run, case, why, silent):
    _placed(run)
    spoil = _silent(0, (1, 3)) if silent else []
    _sensitivity_file(run, spoil, begins=[0], ends=[1])
    path = _salt_file(run, [(0, 1, 30.0)])
    files = run.folder / "salinity"
    if case == "no folder":
        files = run.folder / "nothing"
    elif case == "empty folder":
        path.unlink()
    elif case == "empty list":
        files = []
    elif case == "damaged":
        path.write_bytes(b"not netCDF")
    elif case == "no salt":
        run.edit(path, _rename_salt)
    elif case == "another grid":
        with xr.open_dataset(path, decode_times=False) as ds:
            small = ds.isel(xi_rho=slice(4)).load()
        path.unlink()
        small.to_netcdf(path)
    else:
        with xr.open_dataset(path, decode_times=False) as ds:
            other = ds.load().rename(s_rho="depth")
        path.unlink()
        other.to_netcdf(path)
    result, found = _salty(run, salinity_files=files)
    record = found["silent_salty"]
    # with no silent cell no file is opened: only finding them can fail
    if silent or case in ("no folder", "empty folder", "empty list"):
        assert (record.level, record.cause, record.value) == (
            UNEVALUATED,
            "fault",
            None,
        )
        assert why in record.message
    else:
        assert (record.level, record.value) == (None, 0)
    assert found["silent_outside_places"].value == int(silent)
    places = run.folder / "places.yaml"
    before = sensitivities(run.output, run.grid, **RANGES, places=places)
    assert [r for r in result.records if r.id.split(".")[1] not in TWO_MORE] == (
        before.records
    )
    if silent:
        (cell,) = _rows(result, "cell").to_dict("records")
        assert cell["no_salinity_records"] == cell["records"] == 1
        assert np.isnan(cell["highest_salinity"])


def test_a_folder_may_hold_other_averages_and_only_one_kind(run):
    _one_mean(run, surface=30.0)
    bgc = _salt_file(run, [(0, 1, 0.0)], name="toy_bgc_avg.20120101000000.nc")
    run.edit(bgc, _rename_salt)
    assert _salty(run)[1]["silent_salty"].value == 1


@pytest.mark.parametrize("case", UNREADABLE)
def test_the_two_are_not_judged_when_the_sensitivities_cannot_be_read(run, case):
    _placed(run)
    _make_unreadable(run, case)
    _salt_file(run, [(0, 1, 30.0)])
    _, found = _salty(run)
    for name in TWO_MORE:
        assert (found[name].level, found[name].cause) == (UNEVALUATED, "fault")


def test_the_two_are_not_judged_when_the_cells_cannot_be_placed(run):
    _sensitivity_file(run)  # the grid has no lon_rho
    _salt_file(run, [(0, 1, 30.0)])
    _, found = _salty(run)
    for name in TWO_MORE:
        assert (found[name].level, found[name].cause) == (UNEVALUATED, "fault")
        assert "lon_rho" in found[name].message


@pytest.mark.parametrize(
    "given, match",
    [
        ({"salinity_files": "x"}, "give salty_from, points_left_out too"),
        ({"salty_from": 20.0}, "give salinity_files, points_left_out too"),
        ({"points_left_out": []}, "give salinity_files, salty_from too"),
        ({"salinity_files": "x", **ASKED, "places": None}, "give places too"),
        ({"salinity_files": "x", **ASKED, "salty_from": np.nan}, "a finite number"),
        ({"salinity_files": "x", **ASKED, "salty_from": True}, "a finite number"),
        (
            {"salinity_files": "x", **ASKED, "points_left_out": "river_a"},
            "give a list of name patterns",
        ),
        (
            {"salinity_files": "x", **ASKED, "points_left_out": ["River_a"]},
            "no point matches 'River_a'",
        ),
        (
            {"salinity_files": "x", **ASKED, "points_left_out": ["river_?"]},
            "it leaves no point",
        ),
    ],
)
def test_salinity_arguments_that_are_wrong(run, given, match):
    with pytest.raises(ValueError, match=match):
        sensitivities(
            run.output, run.grid, **RANGES, **{"places": _river_places(run), **given}
        )


def test_a_list_without_points_is_refused(run):
    with pytest.raises(ValueError, match="has no points"):
        _salty(run, _places(run))


def test_the_columns_of_the_cells_and_their_types(run):
    _one_mean(run, surface=30.0)
    result, _ = _salty(run)
    new = (
        "place place_km in_place mean_records instant_records highest_salinity "
        "no_salinity_records"
    ).split()
    assert list(result.table.columns[-len(new) :]) == new
    assert [str(result.table[c].dtype) for c in new[1:]] == [
        "float64",
        "boolean",
        "Int64",
        "Int64",
        "float64",
        "Int64",
    ]
    (cell,) = _rows(result, "cell")[new].to_dict("records")
    assert cell["place"] == "river_a" and cell["in_place"] is True
    assert (cell["mean_records"], cell["instant_records"]) == (1, 0)
    assert _rows(result, "site")[new].isna().all(axis=None)


def test_only_the_surface_of_the_needed_windows_and_cells_is_read(run, monkeypatch):
    _placed(run)
    spoil = _silent(1, (1, 1)) + _silent(1, (2, 2))
    _sensitivity_file(run, spoil, begins=[0, 1], ends=[1, 2])
    _salt_file(run, [(0, 1, 30.0), (1, 2, 30.0)])
    _salt_file(run, [(5, 6, 30.0)], name="toy_avg.20120106000000.nc")
    read, opened = [], []
    isel, open_ = xr.DataArray.isel, cdr_lite._open

    def watched_isel(da, *args, **kwargs):
        if da.name == "salt":
            read.append(kwargs)
        return isel(da, *args, **kwargs)

    def watched_open(path, what):
        opened.append(what)
        return open_(path, what)

    monkeypatch.setattr(xr.DataArray, "isel", watched_isel)
    monkeypatch.setattr(cdr_lite, "_open", watched_open)
    assert _salty(run)[1]["silent_salty"].value == 2
    assert read == [
        {"time": 1, "s_rho": -1, "eta_rho": slice(1, 3), "xi_rho": slice(1, 3)}
    ]
    assert opened.count("salinity file") == 1
    read.clear()
    opened.clear()
    _sensitivity_file(run, begins=[0, 1], ends=[1, 2])
    assert _salty(run)[1]["silent_salty"].value == 0
    assert not read and "salinity file" not in opened
    assert opened.count("output file") == 2  # the sensitivities' scan and reading


NEW = ["silent", "faulty", "silent_near.site_1"]


@pytest.mark.parametrize("case", UNREADABLE)
def test_told_apart_sensitivities_that_cannot_be_read_are_not_judged(run, case):
    _placed(run)
    _make_unreadable(run, case)
    result, found = _kinds(run, _places(run))
    assert set(found) == {"unusable", "outside", *NEW}
    assert {(r.level, r.cause) for r in result.records} == {(UNEVALUATED, "fault")}
    assert result.table is None


@pytest.mark.parametrize("case", ["none", "not finite", "another shape"])
def test_cells_that_cannot_be_placed_are_not_judged_by_site(run, case):
    if case == "not finite":
        _placed(run, lambda col: np.where(col == 1, np.nan, col))
    elif case == "another shape":
        _placed(run)
        with xr.open_dataset(run.grid) as ds:
            grid = ds.load()
        for name in ("lon_rho", "lat_rho"):
            grid[name] = (("eta_v", "xi_v"), np.zeros((3, 5)))
        run.grid.unlink()
        grid.to_netcdf(run.grid)
    _sensitivity_file(run)
    result, found = _kinds(run, _places(run))
    assert found["unusable"].value == 0 == found["outside"].value
    assert [r.id for r in result.records[-3:]] == [f"cdr_sensitivity.{n}" for n in NEW]
    for name in NEW:
        assert (found[name].level, found[name].cause) == (UNEVALUATED, "fault")
        assert "lon_rho" in found[name].message
    assert result.table is None


@pytest.mark.parametrize(
    "text, match",
    [("", "it is empty"), ("source: a test\n", "has no sites")],
)
def test_a_list_of_places_without_sites_is_refused(run, text, match):
    _sensitivity_file(run)
    path = run.folder / "places.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        _kinds(run, path)


def test_a_suite_judges_silent_and_faulty_cells_apart(run, tmp_path):
    _placed(run)
    spoil = [*_silent(0, (1, 1)), ("ddic_dco2", 0, (2, 2), -1)]
    _sensitivity_file(run, spoil)
    loose = {"stop": {"above": 10}, "report": {"above": 0}, "basis": "a test"}
    entries = {
        f"cdr_sensitivity.{name}": loose for name in ("unusable", "outside", "silent")
    }
    entries["cdr_sensitivity.faulty"] = {"stop": {"above": 0}, "basis": "a test"}
    places = _places(run, (1, 1), (1, 3), within_km=50.0)
    path, checks = _gas_suite(run, tmp_path, entries, places=str(places))

    def levels():
        result = run_suite(path)
        written = json.loads(result.checks_file.read_text())["checks"]
        ids = {r["id"].removeprefix("cdr_sensitivity."): r["level"] for r in written}
        return result.verdict, ids

    verdict, found = levels()
    assert verdict == "stop"
    assert (found["silent"], found["faulty"]) == ("report", "stop")
    assert (found["silent_near.site_1"], found["silent_near.site_2"]) == (
        "info",
        "info",
    )
    assert UNEVALUATED not in found.values()

    text = yaml.safe_load(checks.read_text())
    near = {"report": {"above": 0}, "basis": "a test"}
    text["checks"]["cdr_sensitivity.silent_near.*"] = near
    checks.write_text(yaml.safe_dump(text))
    _, found = levels()
    assert (found["silent_near.site_1"], found["silent_near.site_2"]) == (
        "report",
        "pass",
    )


# -- the salinity of a silent cell from a mean that covers its record ---------------------

COVERING = "silent_salty_covering"
COVERING_LINE = {"covering_salty_from": 20.0}
SECOND = 1 / DAY


def _covered(run, *means, surface=5.0, cells=((1, 1),), window=(0, 1)):
    """Silent cells in one daily mean; ``means`` are the salinity records."""
    _placed(run)
    spoil = [s for cell in cells for s in _silent(0, cell)]
    _sensitivity_file(run, spoil, begins=[window[0]], ends=[window[1]])
    _salt_file(run, list(means) or [(0, 4, surface)], deep=0.0)


def _judged(run, **given):
    return _salty(run, **{**COVERING_LINE, **given})


def _cell_values(result, column="highest_covering_salinity"):
    return list(_rows(result, "cell")[column])


def test_a_window_without_its_own_record_takes_the_mean_that_covers_it(run):
    _covered(run, surface=25.0)
    result, found = _judged(run)
    names = list(found)
    assert names.index(COVERING) == names.index("silent_salty") + 1
    record = found[COVERING]
    assert (record.value, record.level) == (1, None)
    assert (record.where, record.when) == (
        {"lon": 1.0, "lat": 1.0},
        "2012-01-01T12:00:00",
    )
    assert (
        "1 cell-record(s), in 1 window(s), were judged so, from means of 4 day(s). "
        "The highest: 25 at row 1, column 1" in record.message
    )
    assert (
        "2012-01-01T00:00:00 to 2012-01-02T00:00:00, in the mean of "
        "2012-01-01T00:00:00 to 2012-01-05T00:00:00" in record.message
    )
    own = found["silent_salty"]
    assert (own.value, own.level, own.where) == (0, None, {})
    assert "0 of 0 averaged" in own.message
    assert "1 more, with no record of their own window, are left to" in own.message
    assert "Highest in" not in own.message
    assert list(result.table.columns)[-3:] == [
        "no_salinity_records",
        "covering_records",
        "highest_covering_salinity",
    ]
    row = _rows(result, "cell").iloc[0]
    assert (row["covering_records"], row["highest_covering_salinity"]) == (1, 25.0)
    assert row["no_salinity_records"] == 0
    assert np.isnan(row["highest_salinity"])


def test_without_the_argument_a_covering_mean_gives_nothing(run):
    _covered(run, surface=25.0)
    result, found = _salty(run)
    assert COVERING not in found
    record = found["silent_salty"]
    assert (record.level, record.value) == (UNEVALUATED, None)
    assert "left to" not in record.message and "covers" not in record.message
    assert "0 of 1 averaged" in record.message
    assert "covering_records" not in result.table.columns


def test_with_every_window_its_own_the_argument_adds_and_changes_nothing(run):
    _covered(run, (0, 1, 25.0), (0, 4, 30.0))
    before, _ = _salty(run)
    after, found = _judged(run)
    assert (found[COVERING].value, found[COVERING].where) == (0, {})
    assert "0 cell-record(s), in 0 window(s)" in found[COVERING].message
    assert found["silent_salty"].value == 1
    others = [r for r in after.records if r.id.split(".")[1] != COVERING]
    assert [r.value for r in others] == [r.value for r in before.records]
    assert [r.level for r in others] == [r.level for r in before.records]
    pd.testing.assert_frame_equal(after.table[before.table.columns], before.table)
    assert _cell_values(after, "covering_records") == [0]
    assert np.isnan(_cell_values(after)).all()


@pytest.mark.parametrize(
    "surface, line, value",
    [(20.0, 20.0, 1), (19.999, 20.0, 0), (33.3, 33.3, 1), (25.0, 30.0, 0)],
)
def test_a_covered_cell_counts_from_its_own_line(run, surface, line, value):
    _covered(run, surface=surface)
    record = _judged(run, covering_salty_from=line)[1][COVERING]
    assert record.value == value
    assert bool(record.where) == bool(value)


@pytest.mark.parametrize("order", [1, -1])
def test_the_shortest_covering_mean_counts(run, order):
    _covered(run, *[(0, 4, 30.0), (0, 2, 5.0)][::order])
    result, found = _judged(run)
    assert found[COVERING].value == 0
    assert _cell_values(result) == [5.0]
    assert "from means of 2 day(s)" in found[COVERING].message


def test_of_means_as_short_the_highest_value_in_each_cell(run):
    first, second = np.full((4, 5), 5.0), np.full((4, 5), 6.0)
    first[1, 1], second[1, 2] = 25.0, 31.0
    cells = ((1, 1), (1, 2))
    _covered(run, (-1, 1, first), (0, 2, second), cells=cells)
    _salt_file(run, [(-3, 4, 40.0)], name="toy_avg.20120105000000.nc")
    result, found = _judged(run)
    assert found[COVERING].value == 2
    assert sorted(_cell_values(result)) == [25.0, 31.0]
    assert "31 at row 1, column 2" in found[COVERING].message
    assert "in the mean of 2012-01-01T00:00:00 to 2012-01-03" in found[COVERING].message


@pytest.mark.parametrize(
    "bad, good, begins",
    [((0, 2), (-1, 1), "2011-12-31"), ((-1, 1), (0, 2), "2012-01-01")],
    ids=["read after", "read before"],
)
def test_an_unusable_value_takes_that_of_another_mean_as_short(run, bad, good, begins):
    unusable_here = np.full((4, 5), 5.0)
    unusable_here[1, 1] = 9.96921e36  # written, but not usable in the cell
    _covered(run, (*bad, unusable_here))
    _salt_file(run, [(*good, 25.0)], name="toy_avg.20120102000000.nc")
    result, found = _judged(run)
    assert found[COVERING].value == 1
    assert f"in the mean of {begins}T00:00:00" in found[COVERING].message


@pytest.mark.parametrize("first, later", [(25.0, 30.0), (30.0, 25.0)])
def test_two_windows_of_different_lengths_of_mean_are_both_said(run, first, later):
    _placed(run)
    spoil = _silent(0, (1, 1)) + _silent(1, (1, 1))
    _sensitivity_file(run, spoil, begins=[0, 5], ends=[1, 6])
    _salt_file(run, [(0, 4, first), (4, 9, later)])
    record = _judged(run)[1][COVERING]
    assert record.value == 2
    assert "2 cell-record(s), in 2 window(s)" in record.message
    assert "from means of 4 to 5 day(s). The highest: 30 at" in record.message


NEVER = [0.0, 9.96921e36, np.where(INSIDE, 0.0, 9.96921e36)]


@pytest.mark.parametrize("never", NEVER, ids=["zeros", "fills", "both"])
def test_a_covering_mean_never_written_is_passed_over(run, never):
    _covered(run, (0, 2, never), (0, 4, 25.0))
    result, found = _judged(run)
    assert found[COVERING].value == 1
    assert "from means of 4 day(s)" in found[COVERING].message


def test_a_covering_mean_of_zeros_and_fills_is_passed_over(run):
    never = np.full((4, 5), 9.96921e36)
    never[1, 1] = 0.0
    beside = np.full((4, 5), 9.96921e36)
    beside[1, 2] = 5.0  # as short, and gives the other cell a value
    _covered(run, (0, 2, never), (0, 4, 25.0), cells=((1, 1), (1, 2)))
    _salt_file(run, [(-1, 1, beside)], name="toy_avg.20120102000000.nc")
    result, found = _judged(run)
    # the mean beside it is written, so it counts for both cells: one has none
    assert found[COVERING].level == UNEVALUATED
    rows = _rows(result, "cell")
    assert dict(rows["no_salinity_records"]) == {"cell_1_1": 1, "cell_1_2": 0}
    (run.folder / "salinity" / "toy_avg.20120102000000.nc").unlink()
    assert _judged(run)[1][COVERING].value == 2


@pytest.mark.parametrize("never", NEVER, ids=["zeros", "fills", "both"])
def test_an_own_record_never_written_leaves_the_window_to_a_mean(run, never):
    _covered(run, (0, 1, never), (0, 4, 25.0))
    result, found = _judged(run)
    assert found[COVERING].value == 1
    assert _cell_values(result, "no_salinity_records") == [0]


@pytest.mark.parametrize(
    "records",
    [
        [(0, 1, "bad"), (0, 4, 25.0)],  # its own record is written
        [(0, 2, "bad"), (0, 4, 25.0)],  # and so is the shortest mean
        [(SECOND, 4, 25.0)],  # begins a second too late
        [(-4, 1 - SECOND, 25.0)],  # ends a second too early
        [(1, 1, 25.0)],  # an instant covers nothing
    ],
    ids=["own", "shortest", "late", "early", "instant"],
)
def test_a_cell_record_with_neither_is_not_judged(run, records):
    bad = np.full((4, 5), 30.0)
    bad[1, 1] = 9.96921e36
    _covered(run, *[(b, e, bad if v == "bad" else v) for b, e, v in records])
    result, found = _judged(run)
    for name in ("silent_salty", COVERING):
        record = found[name]
        assert (record.level, record.cause, record.value) == (
            UNEVALUATED,
            "fault",
            None,
        )
        assert "1 silent cell-record(s) have no salinity" in record.message
    assert "of a mean that covers it" in found["silent_salty"].message
    assert _cell_values(result, "no_salinity_records") == [1]
    assert _cell_values(result, "covering_records") == [0]


def test_an_instant_is_never_judged_from_a_mean(run):
    _placed(run)
    _sensitivity_file(run, _silent(0, (1, 1)), ends=[1])
    _salt_file(run, [(0, 4, 25.0)])
    result, found = _judged(run)
    assert found[COVERING].level == UNEVALUATED
    assert _cell_values(result, "covering_records") == [0]
    assert "an instant is never judged from a mean" in found["silent_salty"].message


def test_a_window_goes_on_to_a_longer_mean_after_another_is_covered(run):
    _placed(run)
    spoil = _silent(0, (1, 1)) + _silent(1, (1, 1))
    _sensitivity_file(run, spoil, begins=[0, 5], ends=[1, 6])
    _salt_file(run, [(0, 2, 25.0), (5, 7, 0.0), (4, 9, 30.0)])
    record = _judged(run)[1][COVERING]
    assert record.value == 2
    assert "from means of 2 to 5 day(s)" in record.message


def test_windows_with_other_cells_take_their_own_from_one_mean(run):
    _placed(run)
    spoil = _silent(0, (1, 2)) + _silent(0, (2, 1))
    spoil += _silent(1, (1, 1)) + _silent(1, (1, 2))
    _sensitivity_file(run, spoil, begins=[0, 1], ends=[1, 2])
    surface = np.full((4, 5), 9.0)
    surface[1, 1], surface[1, 2], surface[2, 1] = 21.0, 5.0, 26.0
    _salt_file(run, [(0, 4, surface)])
    result, found = _judged(run)
    assert found[COVERING].value == 2
    cells = _rows(result, "cell")["highest_covering_salinity"]
    assert dict(cells) == {"cell_1_2": 5.0, "cell_1_1": 21.0, "cell_2_1": 26.0}


def test_of_a_window_only_the_cells_with_a_usable_value_are_judged(run):
    surface = np.full((4, 5), 25.0)
    surface[1, 1] = 9.96921e36
    _covered(run, (0, 4, surface), cells=((1, 1), (1, 2)))
    result, found = _judged(run)
    assert found[COVERING].level == UNEVALUATED
    assert "1 cell-record(s), in 1 window(s), were judged so" in found[COVERING].message
    rows = _rows(result, "cell")
    assert dict(rows["covering_records"]) == {"cell_1_1": 0, "cell_1_2": 1}
    assert dict(rows["no_salinity_records"]) == {"cell_1_1": 1, "cell_1_2": 0}


def test_a_covered_window_that_two_files_share_counts_once(run):
    _covered(run, surface=25.0)
    _sensitivity_file(
        run, _silent(0, (1, 1)), begins=[0], ends=[1], name="toy_cdrgas.2.nc"
    )
    record = _judged(run)[1][COVERING]
    assert record.value == 1
    assert "1 record(s) share their window" in record.message


@pytest.mark.parametrize("given", [{}, COVERING_LINE], ids=["without", "with"])
def test_an_own_record_of_zeros_and_fills_is_taken_as_written(run, given):
    surface = np.full((4, 5), 9.96921e36)
    surface[1, 1] = 0.0
    _covered(run, (0, 1, surface), cells=((1, 1), (1, 2)))
    result, _ = _salty(run, **given)
    rows = _rows(result, "cell")
    assert dict(rows["no_salinity_records"]) == {"cell_1_1": 0, "cell_1_2": 1}


def test_both_kinds_of_cell_in_one_run(run):
    _placed(run)
    spoil = _silent(0, (1, 1)) + _silent(1, (1, 1))
    _sensitivity_file(run, spoil, begins=[0, 1], ends=[1, 2])
    _salt_file(run, [(0, 1, 22.0), (0, 4, 30.0)])
    result, found = _judged(run)
    assert (found["silent_salty"].value, found[COVERING].value) == (1, 1)
    message = found["silent_salty"].message
    assert (
        "1 of 1 averaged" in message and "Highest in an averaged window: 22" in message
    )
    assert "The highest: 30 at" in found[COVERING].message
    row = _rows(result, "cell").iloc[0]
    values = ("highest_salinity", "highest_covering_salinity", "covering_records")
    assert [row[c] for c in values] == [22.0, 30.0, 1]


def test_a_neither_beside_a_covered_cell_still_gives_what_was_found(run):
    _placed(run)
    spoil = _silent(0, (1, 1)) + _silent(1, (1, 1))
    _sensitivity_file(run, spoil, begins=[0, 9], ends=[1, 10])
    _salt_file(run, [(0, 4, 30.0)])
    record = _judged(run)[1][COVERING]
    assert (record.level, record.value) == (UNEVALUATED, None)
    assert "could not evaluate: 1 silent cell-record(s) have a surf" in record.message
    assert "The highest: 30 at" in record.message


def test_a_file_is_opened_once_for_many_windows(run, monkeypatch):
    _placed(run)
    spoil = [s for i in range(4) for s in _silent(i, (1, 1))]
    _sensitivity_file(run, spoil, begins=[0, 1, 2, 3], ends=[1, 2, 3, 4])
    _salt_file(run, [(0, 4, 25.0)])
    opened = []
    real = cdr_lite._open
    monkeypatch.setattr(
        cdr_lite, "_open", lambda path, what: opened.append(what) or real(path, what)
    )
    assert _judged(run)[1][COVERING].value == 4
    assert opened.count("salinity file") == 1


def test_with_no_silent_cell_both_are_0_and_no_file_is_opened(run):
    _placed(run)
    _sensitivity_file(run, begins=[0, 1], ends=[1, 2])
    path = _salt_file(run, [(0, 4, 30.0)])
    path.write_bytes(b"not netCDF")
    _, found = _judged(run)
    for name in ("silent_salty", COVERING):
        assert (found[name].level, found[name].value) == (None, 0)


@pytest.mark.parametrize("case", ["no folder", "damaged"])
def test_salinity_files_that_cannot_be_read_leave_both_unjudged(run, case):
    _covered(run)
    given, why = {}, "cannot be read"
    if case == "damaged":
        (run.folder / "salinity" / "toy_avg.20120101000000.nc").write_bytes(b"x")
    else:
        given["salinity_files"] = run.folder / "nothing"
        why = "no file is, or matches"
    _, found = _judged(run, **given)
    for name in ("silent_salty", COVERING):
        assert (found[name].level, found[name].cause) == (UNEVALUATED, "fault")
        assert why in found[name].message


def test_the_new_record_is_not_judged_when_the_cells_cannot_be_placed(run):
    _sensitivity_file(run)  # the grid has no lon_rho
    _salt_file(run, [(0, 1, 30.0)])
    _, found = _judged(run)
    assert (found[COVERING].level, found[COVERING].cause) == (UNEVALUATED, "fault")


@pytest.mark.parametrize(
    "given, match",
    [
        (
            COVERING_LINE,
            "covering_salty_from: give salinity_files, salty_from, points_left_out",
        ),
        ({**COVERING_LINE, "places": None}, "points_left_out, places too"),
        (
            {"salinity_files": "x", **COVERING_LINE},
            "give salty_from, points_left_out too",
        ),
        (
            {"salinity_files": "x", **ASKED, "covering_salty_from": np.nan},
            "covering_salty_from: give a finite number",
        ),
        (
            {"salinity_files": "x", **ASKED, "covering_salty_from": True},
            "covering_salty_from: give a finite number",
        ),
    ],
)
def test_a_covering_argument_that_is_wrong(run, given, match):
    with pytest.raises(ValueError, match=match):
        sensitivities(
            run.output, run.grid, **RANGES, **{"places": _river_places(run), **given}
        )


@pytest.mark.parametrize("rule", ["stop", "report"])
def test_a_limits_file_judges_the_covered_cells_in_a_suite(run, tmp_path, rule):
    _covered(run, surface=30.0)
    name = f"cdr_sensitivity.{COVERING}"
    path, _ = _gas_suite(
        run,
        tmp_path,
        {name: {rule: {"above": 0}, "basis": "a test"}},
        places=str(_river_places(run)),
        salinity_files=str(run.folder / "salinity"),
        **ASKED,
        **COVERING_LINE,
    )
    text = run_suite(path).checks_file.read_text()
    judged = {r["id"]: r["level"] for r in json.loads(text)["checks"]}
    assert judged[name] == rule


# -- the cells that exchange slowly -------------------------------------------------------


def _spoiled_case(run):
    """Silent, faulty and outside cells, two months and a window given twice."""
    _placed(run)
    spoil = _silent(0, (1, 1)) + _silent(1, (1, 1))
    spoil += [("ddic_dco2", 0, (2, 2), -1), ("ddic_dco2", 1, (1, 3), 30)]
    spoil += [("ddic_dalk", 0, (2, 1), 0.25)]
    _sensitivity_file(run, spoil, ends=[1, 40])
    name = "toy_cdrgas.20120102000000.nc"
    _sensitivity_file(run, _silent(0, (1, 2)), name=name, ends=[1])
    return _places(run, (1, 2), (30, 30))


def _dumped(result):
    return [
        r.model_dump(exclude={"source"}, exclude_defaults=True, mode="json")
        for r in result.records
    ]


def test_without_slow_above_every_record_and_row_is_as_it_was(run):
    """The expected values are what the code gave before ``slow_above`` existed."""
    places = _spoiled_case(run)
    at = "2012-01-02T00:00:00"

    def of(name, value, message, quantity=BOTH, **fields):
        found = {"id": f"cdr_sensitivity.{name}", "quantity": quantity}
        if value is not None:
            found["value"] = value
        return found | fields | {"message": message}

    info = {"level": "info"}
    present = [
        of(
            "unusable",
            2.0,
            "at most 2 ocean cell(s) of a record have no usable sensitivity (not "
            "finite, a fill, or not above 0), for one at lon 1, lat 1 in the record of "
            f"{at}",
            where={"lon": 1.0, "lat": 1.0},
            when=at,
        ),
        of(
            "outside",
            1.0,
            "at most 1 ocean cell(s) of a record are outside 5 to 20 (ddic_dco2) or "
            "0.5 to 1 (ddic_dalk)",
        ),
    ]
    for quantity, low, high, said in (
        ("ddic_dco2", 12.0, 30.0, ("12", "30")),
        ("ddic_dalk", 0.25, float(np.float32(DALK)), ("0.25", "0.85")),
    ):
        for name, value, text in zip(("min", "max"), (low, high), said, strict=True):
            message = f"the {name} of its usable values is {text}"
            present.append(of(name, value, message, quantity, **info))
    assert _dumped(sensitivities(run.output, run.grid, **RANGES)) == present

    result = sensitivities(run.output, run.grid, **RANGES, places=places)
    assert _dumped(result) == [
        *present,
        of(
            "silent",
            2.0,
            "at most 2 ocean cell(s) of a record hold 0 in both fields (no sensitivity "
            "was computed there): 2 different cell(s), 3 cell-record(s). Those with "
            "the most records: row 1, column 1 (counted from 0), lon 1, lat 1, first "
            f"{at}, last 2012-02-10T00:00:00; row 1, column 2 (counted from 0), lon 2, "
            f"lat 1, first {at}, last {at}. 1 record(s) share their window with one "
            "already counted: a cell of such a window counts once",
            where={"lon": 1.0, "lat": 1.0},
            when=at,
        ),
        of(
            "faulty",
            1.0,
            "1 cell-record(s) are unusable in another way (not finite, a fill, below 0, "
            "or 0 in one field only); the first is at row 2, column 2 (counted from 0), "
            f"lon 2, lat 2 in the record of {at}",
            where={"lon": 2.0, "lat": 2.0},
            when=at,
        ),
        of(
            "silent_near.site_1",
            1.0,
            "1 silent cell-record(s) within 100 km of site_1, by month: 2012-01: 1",
            where={"lon": 2.0, "lat": 1.0},
            **info,
        ),
        of(
            "silent_near.site_2",
            None,
            "no ocean cell inside the outer ring is within 100 km of site_2; the "
            "nearest is 4290.9 km away",
            where={"lon": 30.0, "lat": 30.0},
            level="unevaluated",
            cause="fault",
        ),
    ]
    assert result.table.to_csv() == (
        "name,kind,row,column,lat,lon,records,first,last,month,within_km,"
        "silent_records\n"
        f"cell_1_1,cell,1,1,1.0,1.0,2,{at},2012-02-10T00:00:00,,,\n"
        f"cell_1_2,cell,1,2,1.0,2.0,1,{at},{at},,,\n"
        "site_1,site,,,1.0,2.0,,,,2012-01,100.0,1\n"
        "site_1,site,,,1.0,2.0,,,,2012-02,100.0,0\n"
        "site_2,site,,,30.0,30.0,,,,2012-01,100.0,\n"
        "site_2,site,,,30.0,30.0,,,,2012-02,100.0,\n"
    )


LINE = 25.0


def _slow(run, places, **kwargs):
    """Return the result with ``slow_above``, and its records by the end of their id."""
    result = sensitivities(
        run.output, run.grid, **RANGES, places=places, slow_above=LINE, **kwargs
    )
    found = {}
    for r in result.records:
        name = r.id.removeprefix("cdr_sensitivity.")
        found[f"{name} {r.quantity}" if name in ("min", "max") else name] = r
    return result, found


def _dco2(record, cell, value):
    return ("ddic_dco2", record, cell, value)


def _daily(run, spoil=(), days=4, **kwargs):
    """Write daily means of the first ``days`` days."""
    ends = range(1, days + 1)
    begins = range(days)
    return _sensitivity_file(run, spoil, ends=ends, begins=begins, **kwargs)


def _ids(result):
    return [r.id.removeprefix("cdr_sensitivity.") for r in result.records]


PRESENT = ["unusable", "outside", "min", "max", "min", "max"]
SLOW_NEW = [*NEW, "outside_cells", "slow_near.site_1"]


def test_the_extremes_have_their_place_date_and_window(run):
    _placed(run)
    spoil = [_dco2(1, (2, 1), 40), _dco2(2, (1, 3), 5.5)]
    spoil += [("ddic_dalk", 1, (1, 2), 0.55), ("ddic_dalk", 2, (2, 2), 0.95)]
    _daily(run, spoil)
    places = _places(run)
    result, found = _slow(run, places)
    for name, value, cell, day in (
        ("max ddic_dco2", 40.0, (2, 1), 2),
        ("min ddic_dco2", 5.5, (1, 3), 3),
        ("min ddic_dalk", 0.55, (1, 2), 2),
        ("max ddic_dalk", 0.95, (2, 2), 3),
    ):
        record = found[name]
        assert record.value == pytest.approx(value)
        assert record.level == "info"
        assert record.where == {"lon": float(cell[1]), "lat": float(cell[0])}
        assert record.when == f"2012-01-0{day}T12:00:00"
    assert found["max ddic_dco2"].message == (
        "the max of its usable values is 40, at row 2, column 1 (counted from 0), "
        "lon 1, lat 2 in the record of 2012-01-02T12:00:00 (its window: "
        "2012-01-02T00:00:00 to 2012-01-03T00:00:00)"
    )
    without, _ = _kinds(run, places)
    assert _ids(result) == [*PRESENT, *SLOW_NEW]
    for old, new in zip(without.records, result.records[: len(without.records)]):
        if old.id.endswith((".min", ".max")):
            assert (new.value, new.level) == (old.value, old.level)
            assert new.message.startswith(old.message + ", at row ")
        else:
            assert new == old


@pytest.mark.parametrize("name, value", [("max", 40.0), ("min", 6.0)])
def test_of_equal_extremes_the_earliest_record_then_the_first_cell(run, name, value):
    """The record of the earliest date is in the file that is read second."""
    _placed(run)
    _sensitivity_file(run, [_dco2(1, (1, 1), value)], ends=[1, 5])
    spoil = [_dco2(0, (2, 2), value), _dco2(0, (1, 3), value)]
    _sensitivity_file(run, spoil, name="toy_cdrgas.20120104000000.nc", ends=[3])
    _, found = _slow(run, _places(run))
    record = found[f"{name} ddic_dco2"]
    assert (record.value, record.when) == (value, "2012-01-04T00:00:00")
    assert record.where == {"lon": 3.0, "lat": 1.0}


def test_a_daily_mean_stamped_the_first_of_a_month_is_in_the_month_before(run):
    _placed(run)
    _sensitivity_file(run, [_dco2(0, WATER, 40)], ends=[31], begins=[30])
    result, found = _slow(run, _places(run, within_km=50.0))
    record = found["max ddic_dco2"]
    assert record.when == "2012-01-31T12:00:00"
    assert "2012-01-31T00:00:00 to 2012-02-01T00:00:00" in record.message
    assert "2012-01: 1 of 1 (100 %), largest 40" in found["slow_near.site_1"].message
    assert list(_rows(result, "site")["month"]) == ["2012-01"]


def test_the_cells_outside_their_range_over_the_records(run, monkeypatch):
    _placed(run)
    spoil = [_dco2(r, (2, 2), 30) for r in (1, 2, 3)]
    spoil += [("ddic_dalk", r, (1, 1), 0.25) for r in (2, 3)]
    spoil += [_dco2(0, (1, 3), 2)]
    # unusable, so not outside
    spoil += [_dco2(0, (2, 1), -1), _dco2(1, (1, 2), np.nan), *_silent(3, (1, 2))]
    _daily(run, spoil)
    places = _places(run)
    result, found = _slow(run, places)
    record = found["outside_cells"]
    assert (record.value, record.level, record.when) == (3, "info", None)
    assert record.message == (
        "ocean cell(s) outside 5 to 20 (ddic_dco2) or 0.5 to 1 (ddic_dalk) in any "
        "record, all of them at lon 1 to 3, lat 1 to 2: 3 different cell(s), 6 "
        "cell-record(s). Those with the most records: "
        "row 2, column 2 (counted from 0), lon 2, lat 2, first 2012-01-02T12:00:00, "
        "last 2012-01-04T12:00:00; row 1, column 1 (counted from 0), lon 1, lat 1, "
        "first 2012-01-03T12:00:00, last 2012-01-04T12:00:00; row 1, column 3 "
        "(counted from 0), lon 3, lat 1, first 2012-01-01T12:00:00, last "
        "2012-01-01T12:00:00"
    )
    assert record.where == {"lon_min": 1, "lon_max": 3, "lat_min": 1, "lat_max": 2}
    assert found["outside"].value == 2  # as before: the most of one record
    rows = _rows(result, "outside")
    assert list(rows.index) == ["outside_2_2", "outside_1_1", "outside_1_3"]
    assert list(rows["records"]) == [3, 2, 1]
    assert list(rows["row"]) == [2, 1, 1] and list(rows["column"]) == [2, 1, 3]
    assert list(rows["lon"]) == [2.0, 1.0, 3.0] and list(rows["lat"]) == [2.0, 1.0, 1.0]
    assert rows["first"].iloc[0] == "2012-01-02T12:00:00"
    assert rows["last"].iloc[0] == "2012-01-04T12:00:00"
    assert list(result.table["kind"].unique()) == ["cell", "outside", "site"]

    monkeypatch.setattr(cdr_lite, "_MOST_CELLS", 2)
    monkeypatch.setattr(cdr_lite, "_NAMED_CELLS", 1)
    result, found = _slow(run, places)
    assert list(_rows(result, "outside").index) == ["outside_2_2", "outside_1_1"]
    message = found["outside_cells"].message
    assert "row 2, column 2" in message and "row 1, column 1" not in message
    assert message.endswith(
        ". The table lists 2 of the 3 cells, those with the most records"
    )
    assert found["outside_cells"].value == 3


def test_the_box_of_the_outside_cells_is_theirs_and_not_the_grids(run):
    _placed(run)
    _daily(run, [_dco2(1, (1, 2), 30)])
    _, found = _slow(run, _places(run))
    record = found["outside_cells"]
    assert record.where == {"lon_min": 2, "lon_max": 2, "lat_min": 1, "lat_max": 1}
    assert "all of them at lon 2 to 2, lat 1 to 1:" in record.message


def test_sound_sensitivities_have_no_outside_or_slow_cell(run):
    _placed(run)
    _sensitivity_file(run, ends=[1, 40])
    result, found = _slow(run, _places(run, within_km=50.0))
    assert found["outside_cells"].value == 0
    assert found["outside_cells"].where == {}
    assert found["outside_cells"].message == (
        "no ocean cell of any record is outside 5 to 20 (ddic_dco2) or 0.5 to 1 "
        "(ddic_dalk)"
    )
    near = found["slow_near.site_1"]
    assert (near.value, near.level) == (0, "info")
    assert near.message == (
        "no cell-record within 50 km of site_1 has ddic_dco2 above 25 from 2012-01 to "
        "2012-02"
    )
    assert not len(_rows(result, "outside"))
    rows = _rows(result, "site")
    assert list(rows["cells"]) == [1, 1] and list(rows["cell_records"]) == [1, 1]
    assert list(rows["slow_records"]) == [0, 0]
    assert list(rows["slow_pct"]) == [0.0, 0.0]
    assert list(rows["largest"]) == [DCO2, DCO2]


def test_slow_cell_records_near_each_site(run):
    """site_1 has slow cells, site_2 none, and site_3 no ocean cell near it."""
    _placed(run)
    # four cells are within 120 km of site_1: (1, 1), (1, 2), (1, 3) and (2, 2)
    spoil = [_dco2(0, (1, 1), 40), _dco2(0, (1, 2), LINE), _dco2(1, (1, 3), 30)]
    spoil += _silent(0, (2, 2))
    spoil += [_dco2(1, (1, 1), np.nan), _dco2(1, (1, 2), 9.96921e36)]
    # slow, though ddic_dalk is not usable
    spoil += [_dco2(1, (2, 2), 50), ("ddic_dalk", 1, (2, 2), -1)]
    # a month without a slow cell
    spoil += [_dco2(2, (1, 3), 22)]
    # far from site_1 and site_2
    spoil += [_dco2(0, (2, 1), 99)]
    _sensitivity_file(run, spoil, ends=[1, 2, 40])
    places = _places(run, (1, 2), (1, 3), (30, 30), within_km=120.0)
    result, found = _slow(run, places)
    assert _ids(result)[len(PRESENT) :] == [
        "silent",
        "faulty",
        *(f"silent_near.site_{n}" for n in (1, 2, 3)),
        "outside_cells",
        *(f"slow_near.site_{n}" for n in (1, 2, 3)),
    ]
    near = found["slow_near.site_1"]
    assert (near.value, near.level, near.when) == (3, "info", None)
    assert near.quantity == "ddic_dco2"
    assert near.where == {"lon": 2.0, "lat": 1.0}
    assert near.message == (
        "3 cell-record(s) within 120 km of site_1 have ddic_dco2 above 25. By month, "
        "of all the cell-records read there: 2012-01: 3 of 8 (37.5 %), largest 50"
    )
    # (1, 2), (1, 3) are within 120 km of site_2; (2, 2) is 157 km away
    assert found["slow_near.site_2"].value == 1
    assert "1 of 4 (25 %), largest 30" in found["slow_near.site_2"].message
    far = found["slow_near.site_3"]
    assert (far.level, far.cause, far.value) == (UNEVALUATED, "fault", None)
    assert "no ocean cell" in far.message
    rows = _rows(result, "site")
    columns = ["cells", "cell_records", "slow_records", "slow_pct", "largest"]
    assert list(result.table.columns[-5:]) == columns
    assert rows.loc["site_1", columns].values.tolist() == [
        [4, 8, 3, 37.5, 50.0],
        [4, 4, 0, 0.0, 22.0],
    ]
    assert rows.loc["site_3", columns].isna().all(axis=None)
    assert (
        result.table.loc[result.table["kind"] != "site", columns].isna().all(axis=None)
    )


def test_a_month_without_a_usable_value_has_no_largest(run):
    _placed(run)
    _sensitivity_file(run, _silent(0, WATER), ends=[1])
    result, found = _slow(run, _places(run, within_km=50.0))
    assert found["slow_near.site_1"].value == 0
    row = _rows(result, "site").iloc[0]
    assert (row["cells"], row["cell_records"], row["slow_records"]) == (1, 1, 0)
    assert np.isnan(row["largest"])


@pytest.mark.parametrize("swap", [False, True])
def test_copies_of_a_window_count_once_for_slow_and_outside_cells(run, swap):
    _placed(run)
    one = [_dco2(0, (1, 1), 40), _dco2(0, (1, 2), 30)]
    two = [_dco2(0, (1, 2), 30), _dco2(0, (1, 3), 50)]
    first, second = (two, one) if swap else (one, two)
    _copies(run, first, second, second)
    result, found = _slow(run, _places(run, within_km=120.0))
    assert found["outside_cells"].value == 3
    assert "3 different cell(s), 3 cell-record(s)" in found["outside_cells"].message
    assert "2 record(s) share their window" in found["outside_cells"].message
    assert list(_rows(result, "outside")["records"]) == [1, 1, 1]
    assert found["slow_near.site_1"].value == 3
    assert "3 of 4 (75 %), largest 50" in found["slow_near.site_1"].message
    assert found["max ddic_dco2"].value == 50
    assert found["max ddic_dco2"].where == {"lon": 3.0, "lat": 1.0}


def test_segments_that_share_an_instant_count_it_once(run):
    _placed(run)
    _sensitivity_file(run, [_dco2(1, WATER, 40)], ends=[1, 2])
    name = "toy_cdrgas.20120102000000.nc"
    _sensitivity_file(run, [_dco2(0, WATER, 40)], name=name, ends=[2, 3])
    result, found = _slow(run, _places(run, within_km=50.0))
    assert found["slow_near.site_1"].value == 1
    assert "1 of 3 (33.3 %)" in found["slow_near.site_1"].message
    assert list(_rows(result, "outside")["records"]) == [1]


@pytest.mark.parametrize("case", UNREADABLE)
def test_slow_cells_of_files_that_cannot_be_read_are_not_judged(run, case):
    _placed(run)
    _make_unreadable(run, case)
    result, _ = _slow(run, _places(run))
    assert _ids(result) == ["unusable", "outside", *SLOW_NEW]
    assert {(r.level, r.cause) for r in result.records} == {(UNEVALUATED, "fault")}
    assert result.records[-1].quantity == "ddic_dco2"
    assert result.table is None


def test_slow_cells_that_cannot_be_placed_are_not_judged(run):
    _sensitivity_file(run)
    result, found = _slow(run, _places(run))
    assert _ids(result) == [*PRESENT, *SLOW_NEW]
    for name in ("outside_cells", "slow_near.site_1"):
        assert (found[name].level, found[name].cause) == (UNEVALUATED, "fault")
        assert "lon_rho" in found[name].message
    before = sensitivities(run.output, run.grid, **RANGES)
    assert result.records[: len(PRESENT)] == before.records
    assert result.table is None


@pytest.mark.parametrize(
    "wrong", [True, "30", np.nan, np.inf, 0, -5.0, [30.0]], ids=repr
)
def test_a_line_that_is_not_a_number_above_0_is_refused(run, wrong):
    _sensitivity_file(run)
    with pytest.raises(ValueError, match="slow_above"):
        sensitivities(
            run.output, run.grid, **RANGES, places=_places(run), slow_above=wrong
        )


def test_the_line_needs_places(run):
    _sensitivity_file(run)
    with pytest.raises(ValueError, match="slow_above.*places"):
        sensitivities(run.output, run.grid, **RANGES, slow_above=LINE)


def test_a_limits_file_without_the_new_records_stops_nothing(run, tmp_path):
    _placed(run)
    _sensitivity_file(run, [_dco2(0, (1, 2), 30)])
    loose = {"report": {"above": 100}, "basis": "a test"}
    names = ("unusable", "outside", "silent", "faulty")
    entries = {f"cdr_sensitivity.{name}": loose for name in names}
    places = str(_places(run))
    path, _ = _gas_suite(run, tmp_path, entries, places=places, slow_above=LINE)
    result = run_suite(path)
    assert result.verdict == "info"
    written = json.loads(result.checks_file.read_text())["checks"]
    levels = {r["id"].removeprefix("cdr_sensitivity."): r["level"] for r in written}
    assert levels["outside_cells"] == levels["slow_near.site_1"] == "info"
    values = {r["id"].removeprefix("cdr_sensitivity."): r["value"] for r in written}
    assert values["slow_near.site_1"] == 1
    assert UNEVALUATED not in levels.values() and "stop" not in levels.values()
