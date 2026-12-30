"""The efficiency of an explicit release, and the difference between two curves.

The made-up run has the grid of ``test_cdr_lite_budget`` (uneven cell areas, land,
uneven layers) and three months of daily windows. One release forcing holds a CDR-Lite
pair ("alkaline") and an explicit release ("explicit"). The files have the layout of
roms-marbl-gpu's ``_bgc_dia_avg`` (``src/host/bgc_out.F90``), ``_cdr``
(``src/host/cdr_out.F90``), ``_cdrtrc``, restart (``src/host/his_io.F90``: the step
before the restart time and the restart time) and ``_uscl`` writers
(``src/host/upscale_out.F90``: ``DIC_add_<side>`` is DIC less ``DIC_ALT_CO2``, positive
out of the domain, in mmol/s): both CO2 fluxes in mmol/m^2/s, positive into the ocean.
"""

import os
import shutil
from pathlib import Path

import netCDF4  # noqa: F401  (imported before xarray opens a file)
import numpy as np
import pytest
import xarray as xr
import yaml

from ocean_metrics import cdr_lite, limits
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, judge
from ocean_metrics.efficiency_checks import (
    calcite_closure,
    difference,
    explicit_efficiency,
)
from ocean_metrics.suites.run import run_suite
from tests.test_cdr_lite_budget import (
    AREA,
    CS_W,
    DAY,
    DEPTH,
    DT,
    EPOCH,
    HC,
    INSIDE,
    MASK,
    SHAPE,
    SIDE_SHARE,
    SIDES,
    SIGMA_W,
    START,
    _clock,
    _line,
    _stamp,
    _volumes,
    _windows,
    _zeta,
)

DAYS = 91  # January, February and March 2012
MONTHS = ((0, 31), (31, 60), (60, 91))
#: The day on which each month ends, by the month's number.
ENDS = {1: 31, 2: 60, 3: 91}

TRACERS = (
    "temp",
    "salt",
    "CDR_OAE_ALK1",
    "CDR_OAE_DIC1",
    "DIC",
    "DIC_ALT_CO2",
    "ALK",
    "ALK_ALT_CO2",
)
POINTS = ("alkaline", "explicit")

#: Forcing records (days), and each release's rate from each on, mmol/s or meq/s.
TIMES = (0.0, 0.5, 20.0, 100.0)
ON = (0, 1000, 0, 0)


def _rates(start=0.5, **explicit):
    """Return the forcing: the pair and an explicit alkalinity release from ``start``."""
    explicit = explicit or {"ALK": ON}
    times = (0.0, start, start + 19.5, 100.0)
    rates = {("CDR_OAE_ALK1", "alkaline"): ON}
    rates |= {(tracer, "explicit"): rate for tracer, rate in explicit.items()}
    return times, rates


def _delta(day):
    """Return the flux that the release causes in the window that begins on ``day``."""
    cells = 1.0 + 0.1 * np.arange(20).reshape(SHAPE)
    return 1e-4 * (1 + 0.02 * day) * cells


def _uptake(day, start=0.5):
    """Return the mol taken up in the windows up to the end of ``day - 1``."""
    return sum(
        (_delta(d) * AREA)[INSIDE].sum() * DAY * 1e-3
        for d in range(day)
        if d + 1 > start
    )


def _added(day, start=0.5, rate=1000):
    """Return the mol added by the end of ``day - 1``."""
    return rate * 1e-3 * DAY * max(min(day, start + 19.5) - start, 0)


def _leaves(day):
    """Return the rate at which DIC - DIC_ALT_CO2 leaves in a window, mmol/s."""
    return 40.0 * (1 + 0.1 * day)


def _exported(day):
    """Return the mol that left in the windows up to the end of ``day - 1``."""
    return sum(_leaves(d) * sum(SIDE_SHARE.values()) * DAY * 1e-3 for d in range(day))


class Run:
    """The made-up run: one file of each stream for every month.

    What the domain holds of ``DIC - DIC_ALT_CO2`` at a restart is what was taken up,
    less what left, plus the DIC added, so that both ways must give one uptake.
    """

    def __init__(self, folder, start=0.5, **explicit):
        self.folder = Path(folder)
        self.start = start
        self.out = self.folder / "output"
        self.out.mkdir()
        self.grid = self.folder / "grid.nc"
        self.forcing = self.folder / "cdr.nc"
        self.table = self.folder / "tables" / "explicit"
        cells = ("eta_rho", "xi_rho")
        xr.Dataset(
            {"pm": (cells, 1 / AREA), "pn": (cells, np.ones(SHAPE))}
            | {"mask_rho": (cells, MASK), "h": (cells, DEPTH)}
            | {"sigma_w": ("s_w", SIGMA_W), "Cs_w": ("s_w", CS_W)},
            attrs={"hc": HC},
        ).to_netcdf(self.grid)
        times, rates = _rates(start, **explicit)
        self.write_forcing(times, rates)
        self.dosed = (times, rates.get(("DIC", "explicit"), (0, 0, 0, 0)))
        for month in range(3):
            for stream in ("bgc_dia_avg", "cdr", "cdrtrc"):
                self.write(stream, month)
            self.write_uscl(month)
            self.write_rst(MONTHS[month][1])

    def write_forcing(
        self, times=TIMES, rates=None, *, points=POINTS, names=True, tracers=TRACERS
    ):
        rates = _rates()[1] if rates is None else rates
        flux = np.zeros((len(times), len(tracers), len(points)))
        for (tracer, point), rate in rates.items():
            flux[:, tracers.index(tracer), points.index(point)] = rate
        n = np.ones(len(points))  # both releases are at one place
        coords = {"tracer_name": ("ntracers", list(tracers))}
        if names:
            coords["release_name"] = ("ncdr", list(points))
        xr.Dataset(
            {
                "cdr_time": (
                    "time",
                    (START - EPOCH) / np.timedelta64(1, "D") + np.array(times),
                    {
                        "long_name": "relative time: days since 2000-01-01 00:00:00",
                        "units": "days",
                    },
                ),
                "cdr_trcflx": (("time", "ntracers", "ncdr"), flux),
                **{
                    f"cdr_{k}": ("ncdr", n) for k in ("lon", "lat", "dep", "hsc", "vsc")
                },
            },
            coords=coords,
        ).to_netcdf(self.forcing, mode="w")

    def fields(self, stream, day):
        """Return the fields of one window."""
        after = day + 1 > self.start
        delta = _delta(day) if after else np.zeros(SHAPE)
        if stream == "cdrtrc":
            return {"FG_CDR_OAE_DIC1": delta * _share(day)}
        alt = 3e-3 * np.cos(np.arange(20).reshape(SHAPE) + 0.1 * day) + 1e-4
        return {"FG_CO2": alt + delta, "FG_ALT_CO2": alt}

    def write(self, stream, month):
        first, last = MONTHS[month]
        data = _windows([(d, d + 1) for d in range(first, last)])
        fields = [self.fields(stream, d) for d in range(first, last)]
        for name in fields[0]:
            values = np.stack([np.where(INSIDE, f[name], 1e3 + month) for f in fields])
            values[:, MASK == 0] = 9.96921e36
            data[name] = (
                ("time", "eta_rho", "xi_rho"),
                values,
                {"units": "mmol/m^2/s"},
            )
        path = self.out / f"output_{stream}.{_stamp(first * DAY)}.nc"
        xr.Dataset(data).to_netcdf(path, unlimited_dims=["time"])

    def write_uscl(self, month):
        first, last = MONTHS[month]
        data = _windows([(d, d + 1) for d in range(first, last)])
        for side in SIDES:
            along = "xi_rho" if side in ("north", "south") else "eta_rho"
            dims = ("time", "s_rho", along)
            shape = np.outer(
                [1.0, 2.0, 3.0], np.arange(1, len(_line(side)) + 1) * _line(side)
            )
            values = np.stack(
                [
                    _leaves(d) * SIDE_SHARE[side] * shape / shape.sum()
                    for d in range(first, last)
                ]
            )
            data[f"h_{side}"] = (dims, np.ones(values.shape))
            data[f"DIC_add_{side}"] = (dims, values)
            data[f"ALK_add_{side}"] = (dims, values * 7)  # not read
            data[f"CDR_OAE_DIC1_add_{side}"] = (dims, values * 5)  # not read
        path = self.out / f"output_uscl.{_stamp(first * DAY)}.nc"
        xr.Dataset(data).to_netcdf(path, unlimited_dims=["time"])

    def held(self, day):
        """Return the mol of DIC - DIC_ALT_CO2 in the domain at the start of ``day``."""
        if day <= self.start:
            return 0.0
        times, rate = self.dosed
        dosed = sum(
            [r for at, r in zip(times, rate) if at * DAY < t + DT / 2][-1] * DT * 1e-3
            for t in range(0, int(day * DAY), DT)
        )
        # nothing differs, so nothing of the difference leaves, before the release
        left = _exported(int(day)) - _exported(int(self.start))
        return _uptake(int(day), self.start) - left + dosed

    def write_rst(self, day):
        t = int(day * DAY)
        records = (t - DT, t)
        zeta = np.stack([_zeta(r) for r in records])
        zeta[:, MASK == 0] = 0
        data = {
            "ocean_time": _clock(records),
            "zeta": (("time", "eta_rho", "xi_rho"), zeta),
        }
        uneven = np.arange(1.0, 4.0)[:, None, None] * (1 + np.arange(5.0) / 10)
        uneven = np.broadcast_to(uneven, (3, *SHAPE))
        twin = 2000.0 + 50 * uneven
        twins, fulls = [], []
        for r in records:
            volume = _volumes(r)
            less = uneven * self.held(day) * 1e3 / (uneven * volume).sum()
            full = np.where(INSIDE, twin + less, 500.0)  # junk on the ring
            alt = np.where(INSIDE, twin, 100.0)
            full[:, MASK == 0] = alt[:, MASK == 0] = 0
            twins.append(alt)
            fulls.append(full)
        dims = ("time", "s_rho", "eta_rho", "xi_rho")
        data["DIC"] = (dims, np.stack(fulls))
        data["DIC_ALT_CO2"] = (dims, np.stack(twins))
        # ALK is read only at or before the release's start
        data["ALK"] = (dims, np.stack(twins) + 300 + (day > self.start))
        data["ALK_ALT_CO2"] = (dims, np.stack(twins) + 300)
        path = self.out / f"output_rst.{_stamp(t)}.nc"
        xr.Dataset(data).to_netcdf(path, unlimited_dims=["time"])
        return path

    def rst(self, month=0):
        return self.file(month, "rst")

    def inventory(self, **kwargs):
        return self.check(way="inventory", time_step=DT, **kwargs)

    def file(self, month=0, stream="bgc_dia_avg"):
        return sorted(self.out.glob(f"output_{stream}.*.nc"))[month]

    def edit(self, change, month=0, stream="bgc_dia_avg"):
        _edit(self.file(month, stream), change)

    def check(self, files=None, output=None, **kwargs):
        (record,) = explicit_efficiency(
            self.out if files is None else files,
            self.grid,
            self.forcing,
            self.table if output is None else output,
            **kwargs,
        )
        return record

    def read(self, output=None):
        path = self.table if output is None else output
        with xr.open_dataset(f"{path}.nc") as ds:
            return ds.load()

    def tracer_table(self):
        """Write the CDR-Lite table of the pair, and return its netCDF's path."""
        output = self.folder / "tables" / "tracer"
        (record,) = cdr_lite.efficiency(self.out, self.grid, self.forcing, output)
        assert record.level == "info", record.message
        return f"{output}.nc"


def _share(day):
    """Return the pair's flux over the explicit one's: it parts most in February."""
    return 0.8 if 31 <= day < 60 else 1.0


def _edit(path, change):
    """Rewrite a file after ``change(dataset)``, which may return a new one."""
    with xr.open_dataset(path, decode_times=False, mask_and_scale=False) as ds:
        ds = ds.load()
    out = change(ds)
    Path(path).unlink()
    out = ds if out is None else out
    out.to_netcdf(path, unlimited_dims=["time"] if "time" in out.dims else [])


@pytest.fixture
def run(tmp_path):
    return Run(tmp_path)


def _unevaluated(record, match, cause=FAULT):
    assert (record.level, record.cause) == (UNEVALUATED, cause), record.message
    assert record.value is None
    assert match in record.message


# -- the explicit efficiency --------------------------------------------------------------


@pytest.mark.parametrize("stream", ["bgc_dia_avg", "cdr"])
def test_the_efficiency_is_the_hand_calculation(run, stream):
    record = run.check(stream=stream)
    assert record.id == "cdr.explicit_efficiency"
    assert (record.quantity, record.level) == ("explicit", "info")
    assert record.value == pytest.approx(_uptake(DAYS) / _added(DAYS), rel=1e-5)
    assert f"way: flux, from the _{stream} files" in record.message
    ds = run.read()
    assert ds.attrs["files"] == f"{run.out} (3 files read)"
    assert (ds.attrs["way"], ds.attrs["stream"]) == ("flux", stream)
    row = ds.isel(release=0)
    assert str(row["kind"].values) == "oae"
    assert str(row["tracers"].values) == "ALK DIC"
    assert row["release_start"].values == START + np.timedelta64(DAY // 2, "s")
    assert (float(row["lon"]), float(row["depth"])) == (1.0, 1.0)
    for day in (1, 2, 20, 31, 60, 91):
        at = row.isel(time=day - 1)
        assert at["co2_uptake"] == pytest.approx(_uptake(day), rel=1e-5)
        assert at["amount_added"] == pytest.approx(_added(day))
        assert at["alkalinity_added"] == pytest.approx(_added(day))
        assert at["dic_removed"] == 0
        assert at["efficiency"] == pytest.approx(_uptake(day) / _added(day), rel=1e-5)
        assert at["days_since_start"] == day - 0.5
    for name in ("alkalinity_in_domain", "dic_left", "share_left"):
        assert np.isnan(row[name]).all()


def test_the_table_stands_in_for_the_cdr_lite_one(run):
    run.check()
    tracer = xr.open_dataset(run.tracer_table())
    explicit = run.read()
    assert set(explicit.variables) == set(tracer.variables)
    for name in tracer.data_vars:
        assert explicit[name].attrs == tracer[name].attrs
        assert explicit[name].dims == tracer[name].dims
    header = [
        Path(f"{p}.csv").read_text().splitlines()[0]
        for p in (run.table, run.folder / "tables" / "tracer")
    ]
    assert header[0] == header[1]


def test_neither_table_replaces_the_other(run):
    run.check()
    run.tracer_table()
    other = run.folder / "tables" / "tracer"
    _unevaluated(run.check(output=other), "is not an efficiency table")
    (record,) = cdr_lite.efficiency(run.out, run.grid, run.forcing, run.table)
    _unevaluated(record, "is not an efficiency table")
    assert run.read().attrs["way"] == "flux"


@pytest.mark.parametrize(
    "explicit, kind, sign",
    [
        ({"DIC": (0, -500, 0, 0)}, "dor", {"ALK": 0, "DIC": -500}),
        (
            {"ALK": ON, "DIC": (0, -500, 0, 0)},
            "mixed",
            {"ALK": 1000, "DIC": -500},
        ),
    ],
)
def test_a_removal_of_dic(tmp_path, explicit, kind, sign):
    run = Run(tmp_path, **explicit)
    record = run.check()
    added = _added(DAYS, rate=sign["ALK"] - sign["DIC"])
    assert record.value == pytest.approx(_uptake(DAYS) / added, rel=1e-5)
    row = run.read().isel(release=0, time=-1)
    assert str(row["kind"].values) == kind
    assert row["dic_removed"] == pytest.approx(_added(DAYS, rate=-sign["DIC"]))
    assert row["alkalinity_added"] == pytest.approx(_added(DAYS, rate=sign["ALK"]))


def test_a_release_in_the_second_month_starts_its_clock_there(tmp_path):
    start = 40.0  # 10 February
    run = Run(tmp_path, start=start)
    record = run.check()
    assert record.value == pytest.approx(
        _uptake(DAYS, start) / _added(DAYS, start), rel=1e-5
    )
    row = run.read().isel(release=0)
    assert row["release_start"].values == START + np.timedelta64(40, "D")
    assert row["days_since_start"][-1] == DAYS - start
    assert row["co2_uptake"][39] == 0
    assert np.isnan(row["efficiency"][39])


def test_a_release_that_has_not_begun_is_not_judged_and_has_no_value(run):
    times, rates = _rates()
    run.write_forcing((0.0, 95.0, 96.0, 100.0), rates)
    for month in range(3):
        run.edit(lambda ds: ds.update({"FG_CO2": ds["FG_ALT_CO2"]}), month)
    record = run.check()
    assert (record.level, record.value) == ("info", None)
    assert "begins at" in record.message


def test_a_file_without_cdr_lite_tracers(run):
    tracers = ("temp", "salt", "DIC", "DIC_ALT_CO2", "ALK", "ALK_ALT_CO2")
    run.write_forcing(
        rates={("ALK", "explicit"): ON}, points=("explicit",), tracers=tracers
    )
    record = run.check()
    assert record.value == pytest.approx(_uptake(DAYS) / _added(DAYS), rel=1e-5)


@pytest.mark.parametrize(
    "rates, kwargs, match, cause",
    [
        ({("CDR_OAE_ALK1", "alkaline"): ON}, {}, "adds nothing to ALK or DIC", None),
        (
            {("ALK", "explicit"): ON, ("DIC", "alkaline"): ON},
            {},
            "releases of different names",
            None,
        ),
        (
            {("ALK", "explicit"): ON, ("ALK_ALT_CO2", "explicit"): ON},
            {},
            "adds to ALK_ALT_CO2",
            None,
        ),
        (
            {("ALK", "explicit"): ON, ("DIC_ALT_CO2", "alkaline"): ON},
            {},
            "adds to DIC_ALT_CO2",
            None,
        ),
        (
            {("ALK", "explicit"): ON, ("ALK", "alkaline"): ON},
            {"names": False},
            "no release_name",
            None,
        ),
        ({("ALK", "explicit"): (0, np.nan, 0, 0)}, {}, "not finite", FAULT),
    ],
)
def test_a_release_without_an_efficiency(run, rates, kwargs, match, cause):
    run.write_forcing(rates=rates, **kwargs)
    _unevaluated(run.check(), match, cause)
    assert np.isnan(run.read()["efficiency"]).all()


def _no_variable(ds):
    return ds.drop_vars("FG_ALT_CO2")


def _units(value):
    def change(ds):
        ds["FG_CO2"].attrs["units"] = value

    return change


def _no_units(ds):
    del ds["FG_ALT_CO2"].attrs["units"]


def _snapshots(ds):
    return ds.drop_vars(["avg_begin_time", "avg_end_time"])


@pytest.mark.parametrize(
    "change, match",
    [
        (_no_variable, "has no FG_ALT_CO2"),
        (_units("nmol/cm^2/s"), "is in 'nmol/cm^2/s'"),
        (_no_units, "FG_ALT_CO2 is in ''"),
        (_snapshots, "the _bgc_dia_avg stream written as averages"),
        (lambda ds: ds.isel(time=slice(0, 0)), "has no records"),
    ],
)
def test_a_file_that_cannot_be_used_is_never_a_pass(run, change, match):
    run.edit(change)
    _unevaluated(run.check(), match)


@pytest.mark.parametrize("content", [b"", b"not a netCDF file"])
def test_an_empty_or_damaged_file(run, content):
    run.file(1).write_bytes(content)
    _unevaluated(run.check(), "cannot be read")


def test_no_files_and_no_forcing(run, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    run.check()
    _unevaluated(run.check(files=empty), "no *_bgc_dia_avg.*.nc file")
    assert not Path(f"{run.table}.nc").exists()  # the earlier table is gone
    run.forcing.unlink()
    _unevaluated(run.check(), "forcing")


def test_a_forcing_that_does_not_cover_the_output(run):
    run.write_forcing((0.0, 0.5, 20.0, 80.0))
    _unevaluated(run.check(), "covers")


def _spoil(day, value, name="FG_CO2", where=(1, 1)):
    def change(ds):
        ds[name][(day, *where)] = value

    return change


def _zeros(day, *names):
    def change(ds):
        for name in names:
            ds[name][day] = 0

    return change


def _equal(day):
    def change(ds):
        ds["FG_CO2"][day] = ds["FG_ALT_CO2"][day]

    return change


def _drop(day):
    def change(ds):
        return ds.isel(time=[i for i in range(ds.sizes["time"]) if i != day])

    return change


@pytest.mark.parametrize(
    "change, match",
    [
        (_drop(9), "has a gap"),
        (_spoil(9, np.nan), "not finite"),
        (_spoil(9, 9.96921e36, "FG_ALT_CO2"), "not finite"),
        (_zeros(9, "FG_CO2"), "not written"),
        (_zeros(9, "FG_ALT_CO2"), "not written"),
        (_zeros(9, "FG_CO2", "FG_ALT_CO2"), "not written"),
        (_equal(9), "not in this run"),
    ],
)
def test_what_spoils_a_window_takes_the_numbers_from_it_on(run, change, match):
    run.edit(change, month=1)  # 10 February is day 40
    _unevaluated(run.check(), match)
    row = run.read().isel(release=0)
    known = np.isfinite(row["co2_uptake"].values)
    assert known[:40].all() and not known[40:].any()


def test_equal_fluxes_in_the_window_the_release_begins_in_are_no_fault(run):
    run.edit(_equal(0))
    record = run.check()
    assert record.level == "info"
    lost = (_delta(0) * AREA)[INSIDE].sum() * DAY * 1e-3
    assert record.value == pytest.approx(
        (_uptake(DAYS) - lost) / _added(DAYS), rel=1e-5
    )


@pytest.mark.parametrize(
    "change, match",
    [
        (_spoil(3, 1.0), "another release is in this run"),
        (_spoil(3, np.nan), "not finite"),
        (_zeros(3, "FG_CO2", "FG_ALT_CO2"), "not written"),
    ],
)
def test_before_the_release_the_two_fluxes_are_one(tmp_path, change, match):
    run = Run(tmp_path, start=40.0)
    run.edit(change)
    _unevaluated(run.check(), match)
    assert np.isnan(run.read()["co2_uptake"]).all()


def test_another_release_whose_fluxes_cancel_over_the_domain(tmp_path):
    run = Run(tmp_path, start=40.0)

    def cancel(ds):  # two cells of one area: the sum over the domain stays 0
        ds["FG_CO2"][3] = ds["FG_ALT_CO2"][3] = 1.0
        ds["FG_CO2"][3, 1, 1] = 1.5
        ds["FG_CO2"][3, 2, 1] = 0.5

    run.edit(cancel)
    _unevaluated(run.check(), "another release is in this run")


def test_the_ring_and_land_are_not_part_of_the_flux(run):
    before = run.check().value
    run.edit(_spoil(9, np.nan, where=(0, 0)))
    run.edit(_spoil(9, np.nan, where=(2, 3)))  # land
    assert run.check().value == before


def test_the_output_that_starts_after_the_release(run):
    run.file(0).unlink()
    _unevaluated(run.check(), "before the output starts")


@pytest.mark.parametrize("kwargs", [{"way": "fluxes"}, {"stream": "bgc"}])
def test_an_argument_that_is_wrong_raises(run, kwargs):
    with pytest.raises(ValueError, match="must be"):
        run.check(**kwargs)


def _suite(tmp_path, call, args, checks):
    """Run a suite of one check page, and return its verdict and its record's level."""
    path = tmp_path / "limits.yaml"
    path.write_text(yaml.safe_dump({"checks": checks}))
    suite = {
        "name": "efficiency",
        "output_dir": str(tmp_path / "out"),
        "limits": str(path),
        "cover": False,
        "pdf": False,
        "pages": [{"title": "Efficiency", "check": {"call": call, "args": args}}],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite))
    result = run_suite(tmp_path / "suite.yaml")
    (record,) = result.checks
    return result.verdict, record.level


@pytest.mark.parametrize(
    "above, files, expected",
    [(100.0, None, "pass"), (0.0, None, "stop"), (100.0, "none", "unevaluated")],
)
def test_a_suite_judges_the_explicit_efficiency(run, tmp_path, above, files, expected):
    args = {
        "files": str(run.out if files is None else run.folder / files),
        "grid": str(run.grid),
        "forcing": str(run.forcing),
        "output": str(run.table),
    }
    checks = {"cdr.explicit_efficiency": {"stop": {"above": above}, "basis": "a test"}}
    found = _suite(
        tmp_path,
        "ocean_metrics.efficiency_checks:explicit_efficiency",
        args,
        checks,
    )
    assert found == (expected, expected)


# -- the inventory way --------------------------------------------------------------------


@pytest.mark.parametrize(
    "explicit, rate",
    [({"ALK": ON}, 1000), ({"DIC": (0, -500, 0, 0)}, 500)],
    ids=["alkalinity", "removal"],
)
def test_the_two_ways_agree(tmp_path, explicit, rate):
    run = Run(tmp_path, **explicit)
    flux = run.check()
    by_flux = run.read()
    record = run.inventory()
    assert (record.level, record.quantity) == ("info", "explicit")
    assert record.value == pytest.approx(flux.value, rel=1e-5)
    assert "way: inventory" in record.message
    assert "taken to have been equal" in record.message
    assert "not counted" not in record.message
    ds = run.read()
    assert (ds.attrs["way"], ds.attrs["export"]) == (
        "inventory",
        "from the _uscl files",
    )
    assert "taken to have been equal" in ds.attrs["twins_at_start"]
    assert ds.attrs["files"] == f"{run.out} (6 files read)"
    row = ds.isel(release=0)
    assert list(ds["time"].values) == [
        START + np.timedelta64(day, "D") for day in (31, 60, 91)
    ]
    assert np.isnat(ds["window_begin"].values).all()
    for i, day in enumerate((31, 60, 91)):
        at = row.isel(time=i)
        added = _added(day, rate=rate)
        assert at["co2_uptake"] == pytest.approx(_uptake(day), rel=1e-5)
        assert at["co2_uptake"] == pytest.approx(
            float(by_flux["co2_uptake"][0, day - 1]), rel=1e-5
        )
        assert at["amount_added"] == pytest.approx(added)
        assert at["efficiency"] == pytest.approx(_uptake(day) / added, rel=1e-5)
        assert at["days_since_start"] == day - 0.5
        assert at["dic_in_domain"] == pytest.approx(run.held(day), rel=1e-5)
        assert at["dic_left"] == pytest.approx(_exported(day))
    assert np.isnan(row["alkalinity_in_domain"]).all()
    assert np.isnan(row["share_left"]).all()


def test_a_table_made_from_restarts_stands_in_for_the_other(run):
    run.check()
    flux = f"{run.table}.nc"
    other = run.folder / "tables" / "inventory"
    run.inventory(output=other)
    for tables in ((f"{other}.nc", flux), (run.tracer_table(), f"{other}.nc")):
        record, table = _compare(tables)
        assert record.level is None, record.message
        assert list(table["month"]) == [1, 2, 3]
    record, _ = _compare((f"{other}.nc", flux))
    assert record.value == pytest.approx(0, abs=1e-5)


def _part_the_twins(ds, name="DIC"):
    ds[name][:, :, 1, 1] += 1e-3


@pytest.mark.parametrize("name", ["DIC", "ALK"])
@pytest.mark.parametrize("start, day", [(0.5, 0.5), (40.0, 31)])
def test_twins_that_differ_before_the_release_begins(tmp_path, start, day, name):
    run = Run(tmp_path, start=start)
    _edit(run.write_rst(day), lambda ds: _part_the_twins(ds, name))
    _unevaluated(run.inventory(), f"{name} and {name}_ALT_CO2: they differ at 2012-0")
    assert not any(_months_known(run))


def test_a_restart_before_the_release_without_alk(tmp_path):
    run = Run(tmp_path, start=40.0)
    _edit(run.write_rst(31), lambda ds: ds.drop_vars("ALK_ALT_CO2"))
    _unevaluated(run.inventory(), "has no ALK_ALT_CO2")


def test_the_export_files_go_on_past_the_start_and_no_restart_does(tmp_path):
    run = Run(tmp_path, start=40.0)
    for month in (2, 1):
        run.rst(month).unlink()
    _unevaluated(run.inventory(), "no restart after the release's start")
    for path in run.out.glob("*_uscl.*"):  # then nothing says that the run went on
        path.unlink()
    assert run.inventory().level == "info"


@pytest.mark.parametrize(
    "start, day, at", [(0.5, 0.5, "2012-01-01T12"), (40.0, 31, "2012-02-01T00")]
)
def test_twins_that_are_equal_before_the_release_begins(tmp_path, start, day, at):
    run = Run(tmp_path, start=start)
    run.write_rst(day)
    record = run.inventory()
    assert record.level == "info", record.message
    assert record.value == pytest.approx(
        _uptake(DAYS, start) / _added(DAYS, start), rel=1e-5
    )
    assert "taken to" not in record.message
    assert f"equal in the restart at {at}" in run.read().attrs["twins_at_start"]


def test_only_the_last_restart_before_the_release_is_read(tmp_path):
    run = Run(tmp_path, start=40.0)
    _edit(run.write_rst(20), _part_the_twins)
    assert run.inventory().level == "info"


def test_a_dic_release_that_begins_between_two_steps(tmp_path):
    start = 0.501  # the model's step that it begins in starts before it
    run = Run(tmp_path, start=start, DIC=(0, -500_000, 0, 0))
    run.inventory()
    row = run.read().isel(release=0)
    for i, day in enumerate((31, 60, 91)):
        assert row["co2_uptake"][i] == pytest.approx(_uptake(day, start), rel=1e-6)


def test_the_models_steps_are_counted_from_the_restart_times(tmp_path):
    # a switch of the forcing just after the middle of a step
    start = 0.5 + 1850 / DAY
    run = Run(tmp_path, start=start, DIC=(0, -500_000, 0, 0))
    # still on at the restarts: a release that has ended has added the same either way
    run.dosed = ((0.0, start, 99.0, 100.0), (0, -500_000, 0, 0))
    run.write_forcing(run.dosed[0], {("DIC", "explicit"): run.dosed[1]})
    for month in range(3):
        run.write_rst(MONTHS[month][1])
    run.inventory()
    row = run.read().isel(release=0)
    for i, day in enumerate((31, 60, 91)):
        assert row["co2_uptake"][i] == pytest.approx(_uptake(day, start), rel=1e-6)


def test_the_amount_added_while_the_release_is_still_on(run):
    times, rates = _rates()
    run.write_forcing((0.0, 0.5, 99.0, 100.0), rates)
    run.inventory()
    added = run.read()["amount_added"].values[0]
    assert list(added) == pytest.approx(
        [1000 * 1e-3 * DAY * (day - 0.5) for day in (31, 60, 91)], rel=1e-9
    )


def test_two_restart_files_that_hold_one_time(run):
    other = run.out / "again_rst.20120201000000.nc"
    shutil.copy(run.rst(0), other)
    record = run.inventory()
    _unevaluated(record, "both hold the time")
    assert other.name in record.message and run.rst(0).name in record.message


def test_one_restart_file_by_two_spellings(run):
    (run.out / "link_rst.20120201000000.nc").symlink_to(run.rst(0))
    assert run.inventory().level == "info"


def test_a_forcing_that_ends_before_the_last_restart(run):
    times, rates = _rates()
    run.write_forcing((0.0, 0.5, 20.0, 60.0), rates)
    _unevaluated(run.inventory(), "covers")


def test_without_uscl_files_what_left_is_not_counted(run):
    for path in run.out.glob("*_uscl.*"):
        path.unlink()
    record = run.inventory()
    assert record.level == "info"
    assert record.value == pytest.approx(
        (_uptake(DAYS) - _exported(DAYS)) / _added(DAYS), rel=1e-5
    )
    assert "what left the domain is not counted" in record.message
    ds = run.read()
    assert ds.attrs["export"] == "not counted: no _uscl files"
    assert np.isnan(ds["dic_left"]).all()


def _months_known(run):
    return list(np.isfinite(run.read()["co2_uptake"].values[0]))


def _missing_twin(ds):
    return ds.drop_vars("DIC_ALT_CO2")


def _bad_cell(name, value):
    def change(ds):
        ds[name][1, ..., 1, 1] = value

    return change


def _all_zero(name):
    def change(ds):
        ds[name][1] = 0

    return change


def _no_release_there(ds):
    ds["DIC"][1] = ds["DIC_ALT_CO2"][1]


@pytest.mark.parametrize(
    "change, match",
    [
        (_missing_twin, "has no DIC_ALT_CO2"),
        (_bad_cell("DIC", np.nan), "not finite"),
        (_bad_cell("DIC_ALT_CO2", 9.96921e36), "not finite"),
        (_bad_cell("zeta", np.nan), "zeta is not finite"),
        (_all_zero("DIC"), "not written"),
        (_all_zero("DIC_ALT_CO2"), "not written"),
        (_no_release_there, "not in this run"),
        (lambda ds: ds.isel(time=[1]), "one record of two"),
    ],
)
def test_a_restart_that_cannot_be_judged(run, change, match):
    _edit(run.rst(1), change)
    _unevaluated(run.inventory(), match)
    assert _months_known(run) == [True, False, True]


def test_a_restart_before_the_release_that_cannot_be_read_takes_every_row(run):
    _edit(run.write_rst(0.5), _missing_twin)
    _unevaluated(run.inventory(), "has no DIC_ALT_CO2")
    assert _months_known(run) == [False, False, False]


def _unwritten_side(ds):
    ds["h_east"][9] = 0


@pytest.mark.parametrize(
    "change, match",
    [
        (_drop(9), "gap or an overlap"),
        (_unwritten_side, "not written"),
        (_spoil(9, np.nan, "DIC_add_north", (1, 2)), "not finite"),
        (lambda ds: ds.drop_vars("DIC_add_north"), "lacks a side"),
    ],
)
def test_uscl_files_that_are_not_complete(run, change, match):
    run.edit(change, month=1, stream="uscl")
    record = run.inventory()
    _unevaluated(record, match)
    known = _months_known(run)
    assert known[1:] == [False, False]


def test_uscl_files_with_other_open_sides(run):
    run.edit(lambda ds: ds.drop_vars(["DIC_add_north", "h_north"]), 1, "uscl")
    _unevaluated(run.inventory(), "open sides")


def test_uscl_files_without_the_dic(run):
    for month in range(3):
        run.edit(
            lambda ds: ds.drop_vars([f"DIC_add_{side}" for side in SIDES]),
            month,
            "uscl",
        )
    _unevaluated(run.inventory(), "no _uscl file has DIC_add")


@pytest.mark.parametrize("stream", ["rst", "uscl"])
@pytest.mark.parametrize("content", [b"", b"not a netCDF file"])
def test_an_empty_or_damaged_file_of_the_inventory(run, stream, content):
    run.file(1, stream).write_bytes(content)
    _unevaluated(run.inventory(), "cannot be read")


def test_no_restart_is_never_a_pass(run):
    for path in run.out.glob("*_rst.*"):
        path.unlink()
    _unevaluated(run.inventory(), "no restart file")


@pytest.mark.parametrize("way", ["flux", "inventory"])
def test_a_release_that_has_not_begun_is_info(run, way):
    times, rates = _rates(95.0)
    run.write_forcing((0.0, 95.0, 96.0, 100.0), rates)
    for month in range(3):
        for path in (run.file(month, "bgc_dia_avg"), run.rst(month)):
            _edit(path, _no_release_yet)
    record = run.check(way=way, time_step=DT)
    assert (record.level, record.value) == ("info", None), record.message
    assert "after the output ends" in record.message
    ds = run.read()
    assert (ds["days_since_start"] < 0).all() and np.isnan(ds["efficiency"]).all()


def test_a_release_that_begins_within_a_second_of_the_last_restart(run):
    start = DAYS - 1 / DAY
    times, rates = _rates(start)
    run.write_forcing((0.0, start, 96.0, 100.0), rates)
    for month in range(3):
        _edit(run.rst(month), _no_release_yet)
    record = run.inventory()
    assert (record.level, record.value) == ("info", None), record.message
    assert "after the output ends" in record.message


def test_twins_that_differ_though_the_release_has_not_begun(run):
    times, rates = _rates(95.0)
    run.write_forcing((0.0, 95.0, 96.0, 100.0), rates)
    _unevaluated(run.inventory(), "they differ at 2012-04-01")


def _no_release_yet(ds):
    pairs = [("FG_CO2", "FG_ALT_CO2")] + [(n, f"{n}_ALT_CO2") for n in ("ALK", "DIC")]
    for name, twin in pairs:
        if name in ds:
            ds[name] = ds[twin].copy()


@pytest.mark.parametrize("way", ["flux", "inventory"])
def test_points_of_one_release_that_cancel(run, way):
    run.write_forcing(
        rates={("ALK", "explicit"): ON, ("ALK", "alkaline"): (0, -1000, 0, 0)},
        points=("alkaline", "explicit"),
        names=False,
    )

    def one_name(ds):
        return ds.assign_coords(release_name=("ncdr", ["both", "both"]))

    _edit(run.forcing, one_name)
    _unevaluated(run.check(way=way, time_step=DT), "add up to 0", None)


@pytest.mark.parametrize(
    "wrong", [{"way": "Flux"}, {"stream": "his"}, {"way": "inventory"}]
)
def test_a_wrong_argument_leaves_no_earlier_table(run, wrong):
    run.check()
    with pytest.raises(ValueError):
        run.check(**wrong)
    assert not Path(f"{run.table}.nc").exists()
    assert not Path(f"{run.table}.csv").exists()


def test_a_time_step_that_is_not_the_models(run):
    _unevaluated(run.check(way="inventory", time_step=1800), "one time_step")


@pytest.mark.parametrize("step", [None, 0, "an hour"])
def test_the_inventory_way_needs_the_time_step(run, step):
    with pytest.raises(ValueError, match="time_step"):
        run.check(way="inventory", time_step=step)


def test_an_interpolated_dic_release_has_no_inventory_efficiency(tmp_path):
    run = Run(tmp_path, DIC=(0, -500, 0, 0))
    record = run.inventory(time_interpolation=True)
    _unevaluated(record, "holds until the next", None)


def test_a_release_without_an_efficiency_by_inventory(run):
    run.write_forcing(rates={("CDR_OAE_ALK1", "alkaline"): ON})
    _unevaluated(run.inventory(), "adds nothing to ALK or DIC", None)
    assert np.isnan(run.read()["efficiency"]).all()


# -- the difference -----------------------------------------------------------------------


@pytest.fixture
def curves(run):
    """Return the tracer's table and the explicit one, of one run."""
    run.check()
    return run.tracer_table(), f"{run.table}.nc"


def _expected(month):
    """Return the two efficiencies at the end of ``month``, by hand."""
    day = ENDS[month]
    tracer = sum(
        (_delta(d) * _share(d) * AREA)[INSIDE].sum() * DAY * 1e-3 for d in range(day)
    )
    return tracer / _added(day), _uptake(day) / _added(day)


def _compare(curves, name="tracer", **kwargs):
    kwargs = {"first_month": 1, "min_months": 3} | kwargs
    result = difference(*curves, name, **kwargs)
    (record,) = result.records
    return record, result.table


def test_the_largest_difference_with_its_month_and_sign(curves):
    record, table = _compare(curves)
    values = {month: _expected(month) for month in ENDS}
    worst = max(values, key=lambda m: abs(values[m][0] - values[m][1]))
    assert worst == 2
    assert record.id == "cdr.efficiency_difference.tracer"
    assert (record.quantity, record.level) == ("alkaline", None)
    assert record.value == pytest.approx(
        abs(values[worst][0] - values[worst][1]), rel=1e-5
    )
    assert record.when == "2012-03-01"
    assert "end of month 2 (2012-03-01)" in record.message
    assert "difference -" in record.message
    assert "3 month end(s) compared, up to 2012-04-01" in record.message
    assert list(table["month"]) == [1, 2, 3]
    assert list(table["time"]) == ["2012-02-01", "2012-03-01", "2012-04-01"]
    for i, month in enumerate(ENDS):
        row = table.iloc[i]
        assert (row["efficiency"], row["reference"]) == pytest.approx(
            values[month], rel=1e-5
        )
        assert row["difference"] == row["efficiency"] - row["reference"]
        assert row["amount_added"] == pytest.approx(_added(ENDS[month]))
        assert row["reference_amount_added"] == pytest.approx(_added(ENDS[month]))
    swapped, _ = _compare(curves[::-1])
    assert swapped.value == record.value and "difference +" in swapped.message


def test_months_count_from_the_month_of_the_release(tmp_path):
    run = Run(tmp_path, start=40.0)
    run.check()
    times, rates = _rates(40.0)
    rates[("CDR_OAE_ALK1", "alkaline")] = ON
    run.write_forcing(times, rates)
    path = f"{run.table}.nc"
    record, table = _compare((path, _copy(path)), first_month=1, min_months=2)
    assert record.value == 0
    assert list(table["month"]) == [1, 2]  # February is month 1
    assert list(table["time"]) == ["2012-03-01", "2012-04-01"]


def test_first_month_leaves_out_what_is_before_it(curves):
    record, table = _compare(curves, first_month=3)
    assert list(table["month"]) == [3]
    assert record.value == pytest.approx(
        abs(_expected(3)[0] - _expected(3)[1]), rel=1e-5
    )
    assert "1 month end(s) compared" in record.message


@pytest.mark.parametrize(
    "above, min_months, expected",
    [(100.0, 3, "pass"), (0.0, 3, "stop"), (100.0, 4, "unevaluated")],
)
def test_a_suite_judges_a_comparison_by_its_own_entry(
    curves, tmp_path, above, min_months, expected
):
    checks = {
        "cdr.efficiency_difference.tracer": {
            "stop": {"above": above},
            "basis": "a test",
        }
    }
    args = {"table": curves[0], "reference": curves[1], "name": "tracer"}
    args |= {"first_month": 2, "min_months": min_months}
    found = _suite(tmp_path, "ocean_metrics.efficiency_checks:difference", args, checks)
    assert found == (expected, expected)


def test_a_comparison_without_an_entry_is_not_judged_by_another(curves, tmp_path):
    entry = {"stop": {"above": 100.0}, "basis": "a test"}
    path = tmp_path / "limits.yaml"
    path.write_text(
        yaml.safe_dump({"checks": {"cdr.efficiency_difference.tracer": entry}})
    )
    other, _ = _compare(curves, name="another", first_month=2)
    assert judge(other, limits.load(path)).level == UNEVALUATED


def _copy(path, name="copy.nc"):
    other = Path(path).with_name(name)
    shutil.copy(path, other)
    return str(other)


def test_amounts_may_differ(curves):
    def double(ds):
        ds["amount_added"] = ds["amount_added"] * 2
        ds["co2_uptake"] = ds["co2_uptake"] * 2

    _edit(curves[1], double)
    record, table = _compare((curves[1], _copy(curves[1])))
    assert record.value == 0
    before = table["reference_amount_added"]
    _edit(curves[0], lambda ds: ds.assign(efficiency=ds["efficiency"] * 0 + 0.5))
    _edit(curves[1], lambda ds: ds.assign(efficiency=ds["efficiency"] * 0 + 0.5))
    record, table = _compare(curves)
    assert record.value == 0 and record.level is None
    assert list(table["amount_added"] * 2) == pytest.approx(list(before))


@pytest.mark.parametrize("spelling", ["same", "dots", "symlink", "hardlink"])
def test_one_table_compared_with_itself(curves, spelling):
    path = Path(curves[1])
    other = {
        "same": str(path),
        "dots": f"{path.parent}/../{path.parent.name}/{path.name}",
        "symlink": str(path.with_name("symlink.nc")),
        "hardlink": str(path.with_name("hardlink.nc")),
    }[spelling]
    if spelling == "symlink":
        os.symlink(path, other)
    if spelling == "hardlink":
        os.link(path, other)
    record, _ = _compare((curves[1], other))
    _unevaluated(record, "are one file")


def test_two_releases_of_one_table(run):
    path = run.tracer_table()
    with xr.open_dataset(path) as ds:
        one = ds.load()
    (name,) = one["release"].values
    other = one.assign(efficiency=one["efficiency"] + 0.25)
    other = other.assign_coords(release=["other"])
    xr.concat([one, other], "release", data_vars="minimal").to_netcdf(path, mode="w")
    names = {"release": "other", "reference_release": str(name)}
    record, _ = _compare((path, path), **names)
    assert record.value == pytest.approx(0.25) and record.level is None
    record, _ = _compare((path, path), **(names | {"reference_release": "other"}))
    _unevaluated(record, "are one file")


@pytest.mark.parametrize(
    "way, said",
    [
        ("flux", "the reference: explicit by flux, from the _bgc_dia_avg files]"),
        ("inventory", "the reference: explicit by inventory]"),
        (
            "no export",
            "the reference: explicit by inventory, what left the domain not counted]",
        ),
    ],
)
def test_the_message_says_what_each_table_is(run, way, said):
    tracer = run.tracer_table()
    if way == "no export":
        for path in run.out.glob("*_uscl.*"):
            path.unlink()
    run.check() if way == "flux" else run.inventory()
    for min_months in (3, 4):  # judged, and not
        record, _ = _compare((tracer, f"{run.table}.nc"), min_months=min_months)
        assert "[the first table: CDR-Lite; " in record.message
        assert said in record.message


def _end_later(seconds):
    def change(ds):
        ds["release_end"] = ds["release_end"].copy(
            data=ds["release_end"].values + seconds / DAY
        )

    return change


def _no_end(ds):
    missing = np.iinfo("int64").min  # NaT, as xarray writes it
    attrs = ds["release_end"].attrs | {"_FillValue": missing}
    ds["release_end"] = (ds["release_end"].dims, np.full(1, missing), attrs)


@pytest.mark.parametrize("change", [_end_later(DAY), _no_end])
def test_releases_that_end_at_other_times(curves, change):
    _edit(curves[1], change)
    record, _ = _compare(curves)
    _unevaluated(record, "release_end")


def test_releases_that_have_no_end_in_either_table(curves):
    _edit(curves[0], _no_end)
    _edit(curves[1], _no_end)
    record, _ = _compare(curves)
    assert record.level is None, record.message


def test_releases_that_start_a_day_apart(curves):
    def later(ds):
        ds["release_start"] = ds["release_start"].copy(
            data=ds["release_start"].values + 1
        )

    _edit(curves[1], later)
    record, _ = _compare(curves)
    _unevaluated(record, "release_start")


def test_two_rows_for_one_month_end(curves):
    _edit(curves[0], lambda ds: ds.isel(time=[*range(ds.sizes["time"]), 30]))
    record, _ = _compare(curves)
    _unevaluated(record, "two rows for 2012-02-01")


def test_a_first_month_past_what_the_tables_reach(curves):
    record, _ = _compare(curves, first_month=5, min_months=6)
    _unevaluated(record, "both tables reach is that of month 3, first_month is 5", None)


def _without(day):
    """Return a change that drops the row that ends with ``day - 1``."""

    def change(ds):
        t = (START - np.datetime64("1970-01-01", "s")).astype(int) + day * DAY
        stamps = xr.decode_cf(ds)["time"].values.astype("datetime64[s]").astype(int)
        return ds.isel(time=np.flatnonzero(stamps != t))

    return change


def _blank_at(day):
    def change(ds):
        ds["efficiency"][0, day - 1] = np.nan

    return change


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("change", [_without(60), _blank_at(60)])
def test_a_month_end_that_a_table_lacks(curves, which, change):
    _edit(curves[which], change)
    record, _ = _compare(curves)
    _unevaluated(record, "2012-03-01")
    record, table = _compare(curves, every_month=False)
    assert record.level is None
    assert list(table["month"]) == [1, 3]


def test_without_every_month_the_last_shared_one_is_held_to_min_months(curves):
    _edit(curves[0], _without(91))
    _edit(curves[1], _blank_at(91))
    record, _ = _compare(curves, every_month=False)
    _unevaluated(record, "month 2", None)


def test_too_few_months_is_no_fault_and_no_pass(curves):
    record, table = _compare(curves, min_months=4)
    _unevaluated(record, "month 3, and it must be that of month 4", None)
    assert list(table["month"]) == [1, 2, 3]
    _edit(curves[0], lambda ds: ds.isel(time=slice(0, 20)))
    record, table = _compare(curves, every_month=False)
    _unevaluated(record, "month 0", None)


def test_a_table_that_ends_early_is_read_to_where_both_reach(curves):
    _edit(curves[0], lambda ds: ds.isel(time=slice(0, 75)))
    record, table = _compare(curves, min_months=2)
    assert list(table["month"]) == [1, 2]
    record, _ = _compare(curves)
    _unevaluated(record, "month 2", None)


def test_a_table_whose_release_starts_a_month_later(curves, tmp_path):
    later = tmp_path / "later"
    later.mkdir()
    run = Run(later, start=31.5)
    run.check()
    record, _ = _compare((curves[0], f"{run.table}.nc"))
    _unevaluated(record, "release_start")


def _set(name, value):
    def change(ds):
        ds[name] = ds[name].copy(data=np.full(ds[name].shape, value))

    return change


@pytest.mark.parametrize(
    "name, value",
    [
        ("lon", 1.02),
        ("lat", 1.02),
        ("depth", 2.0),
        ("lon", np.nan),
        ("depth", np.nan),
        ("kind", "dor"),
    ],
)
def test_two_releases_that_are_not_the_same(curves, name, value):
    _edit(curves[1], _set(name, value))
    record, _ = _compare(curves)
    assert record.cause == FAULT and name in record.message


def test_a_place_within_a_hundredth_of_a_degree_is_the_same(curves):
    _edit(curves[1], _set("lon", 361.005))
    _edit(curves[1], _set("lat", 1.005))
    record, _ = _compare(curves)
    assert record.level is None, record.message


def test_a_release_with_a_problem(curves):
    _edit(curves[1], _set("problem", "something is wrong"))
    record, _ = _compare(curves)
    _unevaluated(record, "something is wrong")


@pytest.mark.parametrize("how", ["missing", "empty", "damaged", "other", "no rows"])
def test_a_table_that_cannot_be_used(curves, how):
    path = Path(curves[1])
    if how == "missing":
        path.unlink()
    elif how == "empty":
        path.write_bytes(b"")
    elif how == "damaged":
        path.write_bytes(path.read_bytes()[:3000])
    elif how == "other":
        _edit(path, lambda ds: ds.assign_attrs(title="something else"))
    else:
        _edit(path, lambda ds: ds.isel(time=slice(0, 0)))
    record, _ = _compare(curves)
    _unevaluated(record, "table")


def test_a_release_is_named_when_a_table_has_more_than_one(curves):
    def two(ds):
        other = ds.copy()
        other = other.assign_coords(release=["second"])
        other["efficiency"] = other["efficiency"] + 1
        return xr.concat(
            [ds, other],
            dim="release",
            data_vars="all",
            coords="different",
            compat="equals",
        ).assign_attrs(ds.attrs)

    _edit(curves[0], two)
    record, _ = _compare(curves)
    _unevaluated(record, "name one")
    record, _ = _compare(curves, release="alkaline")
    assert record.level is None, record.message
    record, _ = _compare(curves[::-1], reference_release="alkaline")
    assert record.level is None, record.message
    record, _ = _compare(curves, release="third")
    _unevaluated(record, "0 releases named")
    _edit(curves[0], lambda ds: ds.assign_coords(release=["alkaline"] * 2))
    record, _ = _compare(curves, release="alkaline")
    _unevaluated(record, "2 releases named")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"first_month": 0},
        {"first_month": 4},
        {"min_months": 2.5},
    ],
)
def test_months_and_a_name_that_are_wrong_raise(curves, kwargs):
    with pytest.raises(ValueError, match="name|first_month"):
        _compare(curves, **kwargs)


def test_first_month_and_min_months_have_no_default(curves):
    with pytest.raises(TypeError):
        difference(*curves, "tracer")


@pytest.mark.parametrize(
    "off, months", [(-0.6, [1, 2, 3]), (0.6, [1, 2, 3]), (-2.0, []), (2.0, [])]
)
def test_a_month_end_is_a_time_within_a_second_of_it(curves, off, months):
    def nudge(ds):
        assert ds["time"].attrs["units"].startswith(("days", "hours"))
        per = DAY if ds["time"].attrs["units"].startswith("days") else 3600
        moved = ds["time"].values + off / per
        ds["time"] = ("time", moved, ds["time"].attrs)

    _edit(curves[0], nudge)
    record, table = _compare(curves, every_month=False)
    assert ([] if table is None or table.empty else list(table["month"])) == months
    assert (record.level is None) == bool(months)


# -- the calcite closure ------------------------------------------------------------------

#: Calcite buried in the real pair and not in the twins, mol by each restart's day.
CALCITE = {31: 2e4, 60: 3e4, 91: 5e4}
#: What leaves of ALK - ALK_ALT_CO2 over what leaves of DIC - DIC_ALT_CO2.
ALK_LEAVES = 0.5


class Calcite(Run):
    """The made-up run with an alkalinity budget that closes too.

    ``calcite`` (times ``sign``) is taken out of one cell, 2 mol of ALK and 1 of DIC
    each; ``lost`` is what else is taken out of ``(ALK, DIC)`` at the last restart.
    """

    def __init__(self, folder, sign=0, lost=(0, 0), **kwargs):
        self.sign, self.lost = sign, lost
        self.alk_rate = kwargs.get("ALK", ON if "DIC" not in kwargs else (0,) * 4)[1]
        super().__init__(folder, **kwargs)

    def write_uscl(self, month):
        super().write_uscl(month)
        path = self.out / f"output_uscl.{_stamp(MONTHS[month][0] * DAY)}.nc"

        def change(ds):
            for side in SIDES:
                ds[f"ALK_add_{side}"] = ds[f"DIC_add_{side}"] * ALK_LEAVES

        _edit(path, change)

    def write_rst(self, day):
        path = super().write_rst(day)
        added = _added(day, self.start, self.alk_rate) if day > self.start else 0
        left = _exported(int(day)) - _exported(int(self.start))
        held = added - ALK_LEAVES * left if day > self.start else 0.0
        calcite = self.sign * CALCITE.get(day, 0)
        lost_alk, lost_dic = self.lost if day == DAYS else (0, 0)
        volume = _volumes(int(day * DAY))

        def change(ds):
            twin = ds["ALK_ALT_CO2"].values[1]
            alk = twin + np.where(INSIDE, held * 1e3 / volume[:, INSIDE].sum(), 0)
            alk[0, 1, 1] -= (2 * calcite + lost_alk) * 1e3 / volume[0, 1, 1]
            ds["ALK"][1] = alk
            ds["DIC"][1, 0, 1, 1] -= (calcite + lost_dic) * 1e3 / volume[0, 1, 1]

        _edit(path, change)
        return path


def _calcite(run, **kwargs):
    """Return the records by day of the restart, and by what of the id is its own."""
    records = calcite_closure(
        kwargs.pop("files", run.out),
        run.grid,
        run.forcing,
        time_step=kwargs.pop("time_step", DT),
        **kwargs,
    )
    out = {}
    for record in records:
        assert record.id.startswith("cdr.calcite_closure")
        day = None
        if record.when:
            day = int((np.datetime64(record.when) - START) / np.timedelta64(1, "D"))
        part = record.id.removeprefix("cdr.calcite_closure").removeprefix(".")
        out.setdefault(day, {})[part] = record
    return out


def _judged(found, days=(31, 60, 91)):
    """Return which of ``days`` have a value."""
    return [found[day][""].value is not None for day in days]


def _shorts(found, day):
    return found[day]["alkalinity"].value, found[day]["carbon"].value


@pytest.mark.parametrize("stream", ["bgc_dia_avg", "cdr"])
def test_a_budget_that_closes_has_no_shortfall(tmp_path, stream):
    run = Calcite(tmp_path)
    found = _calcite(run, stream=stream)
    assert list(found) == [31, 60, 91]
    for day in found:
        assert list(found[day]) == ["", "alkalinity", "carbon"]
        closure = found[day][""]
        assert (closure.quantity, closure.level) == ("explicit", None)
        assert 0 <= closure.value < 1e-6
        assert _shorts(found, day) == pytest.approx((0, 0), abs=1e-6 * _added(day))
        assert "no shortfall of DIC to speak of" in closure.message
        assert "alkalinity to DIC" not in closure.message
        assert found[day]["carbon"].level == "info"
        assert "taken to have been equal" in closure.message
    # what left is counted for each tracer by its own export
    assert f"less {_exported(31):.6g} mol that left" in found[31]["carbon"].message
    assert (
        f"less {ALK_LEAVES * _exported(31):.6g} mol that left"
        in found[31]["alkalinity"].message
    )


@pytest.mark.parametrize(
    "explicit, rate",
    [
        ({}, 1000),
        ({"DIC": (0, -500, 0, 0)}, 500),
        ({"ALK": ON, "DIC": (0, -500, 0, 0)}, 1500),
    ],
    ids=["alkalinity", "removal", "both"],
)
@pytest.mark.parametrize("sign", [1, -1], ids=["buried", "dissolved"])
def test_calcite_is_what_remains_of_neither(tmp_path, sign, explicit, rate):
    run = Calcite(tmp_path, sign=sign, **explicit)
    found = _calcite(run)
    for day, calcite in CALCITE.items():
        closure = found[day][""]
        assert closure.value < 1e-6, closure.message
        assert _shorts(found, day) == pytest.approx(
            (2 * sign * calcite, sign * calcite), rel=1e-6
        )
        assert "alkalinity to DIC 2" in closure.message
        # a release of both is scaled by the larger of the two
        scale = min(rate, 1000) if explicit else rate
        assert f"of {_added(day, rate=scale):.6g} mol, the larger" in closure.message


@pytest.mark.parametrize(
    "lost, value", [((4e4, 0), 2e4), ((0, 4e4), 4e4)], ids=["ALK", "DIC"]
)
def test_a_loss_that_is_not_calcite(tmp_path, lost, value):
    run = Calcite(tmp_path, lost=lost)
    found = _calcite(run)
    assert found[91][""].value == pytest.approx(value / _added(DAYS), rel=1e-5)
    assert _shorts(found, 91) == pytest.approx(lost, abs=1e-6 * _added(DAYS))
    ratio = "no shortfall of DIC" if lost[0] else "alkalinity to DIC"
    assert ratio in found[91][""].message

    limit = {"stop": {"above": 1e-4}, "basis": "a test"}
    path = tmp_path / "limits.yaml"
    path.write_text(yaml.safe_dump({"checks": {"cdr.calcite_closure": limit}}))
    levels = [judge(found[d][""], limits.load(path)).level for d in found]
    assert levels == ["pass", "pass", "stop"]


def test_a_suite_runs_the_calcite_closure(tmp_path):
    run = Calcite(tmp_path, lost=(4e4, 0))
    limit = {"stop": {"above": 1e-4}, "basis": "a test"}
    path = tmp_path / "limits.yaml"
    path.write_text(yaml.safe_dump({"checks": {"cdr.calcite_closure": limit}}))
    args = {"files": str(run.out), "grid": str(run.grid)}
    args |= {"forcing": str(run.forcing), "time_step": DT}
    call = "ocean_metrics.efficiency_checks:calcite_closure"
    suite = {
        "name": "calcite",
        "output_dir": str(tmp_path / "out"),
        "limits": str(path),
        "cover": False,
        "pdf": False,
        "pages": [{"title": "Calcite", "check": {"call": call, "args": args}}],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite))
    result = run_suite(tmp_path / "suite.yaml")
    assert result.verdict == "stop"
    assert len(result.checks) == 9


def test_without_uscl_files_no_restart_is_judged(tmp_path):
    run = Calcite(tmp_path)
    for path in run.out.glob("*_uscl.*"):
        path.unlink()
    found = _calcite(run)
    assert list(found) == [31, 60, 91]
    for day in found:
        assert list(found[day]) == [""]
        _unevaluated(found[day][""], "there is no _uscl file, and what left")


@pytest.mark.parametrize("ends_early", [None, "bgc_dia_avg", "uscl"])
def test_windows_past_the_last_restart(tmp_path, ends_early):
    run = Calcite(tmp_path)
    run.rst(2).unlink()
    if ends_early:
        sorted(run.out.glob(f"output_{ends_early}.*.nc"))[-1].unlink()
    found = _calcite(run)
    assert list(found) == [31, 60, 91]
    assert _judged(found, (31, 60)) == [True, True]
    assert list(found[91]) == [""]
    _unevaluated(found[91][""], "the last restart is missing")
    goes_on = "_uscl" if ends_early == "bgc_dia_avg" else "_bgc_dia_avg"
    if ends_early:
        assert f"the {goes_on} files reach 2012-04-01" in found[91][""].message


def test_the_scale_of_a_release_of_both_is_the_larger_amount(tmp_path):
    rates = {"ALK": (0, 900, 0, 0), "DIC": (0, 890, 0, 0)}
    run = Calcite(tmp_path, lost=(4e4, 0), **rates)
    closure = _calcite(run)[91][""]
    assert closure.value == pytest.approx(2e4 / _added(DAYS, rate=900), rel=1e-5)
    assert f"of {_added(DAYS, rate=900):.6g} mol, the larger" in closure.message


def test_the_dic_added_is_the_models_steps(tmp_path):
    start = 0.5 + 1850 / DAY
    run = Run(tmp_path, start=start, DIC=(0, -500, 0, 0))
    run.write_forcing((0.0, start, 99.0, 100.0), {("DIC", "explicit"): (0, -500, 0, 0)})
    message = _calcite(run)[31]["carbon"].message
    assert f"{-0.5 * (31 * DAY - DAY / 2 - DT):.6g} mol added" in message


def test_twins_may_be_equal_within_a_step_of_the_start(tmp_path):
    run = Calcite(tmp_path, start=31 - DT / 2 / DAY)

    def equal(ds):
        for name in ("ALK", "DIC"):
            ds[name][:] = ds[f"{name}_ALT_CO2"]  # also the step before the start

    _edit(run.rst(0), equal)
    closure = _calcite(run)[31][""]
    assert closure.level is None, closure.message


def test_fluxes_of_another_date_than_the_restarts(tmp_path):
    run = Calcite(tmp_path)

    def another(ds):  # the same instants, counted from a day later
        for name in ("ocean_time", "avg_begin_time", "avg_end_time"):
            ds[name] = ds[name] - DAY
        ds["ocean_time"].attrs["long_name"] = "Time since 2000/01/02"

    for month in range(3):
        run.edit(another, month)
    found = _calcite(run)
    for day in (31, 60, 91):
        _unevaluated(found[day][""], "count their time from different dates")


def test_no_fluxes_and_no_restart_after_the_start_is_a_fault(tmp_path):
    run = Calcite(tmp_path, start=40.0)
    for month in (2, 1):
        run.rst(month).unlink()
    for path in sorted(run.out.glob("output_uscl.*.nc"))[1:]:
        path.unlink()
    for path in run.out.glob("output_bgc_dia_avg.*.nc"):
        path.unlink()
    (record,) = _calcite(run)[None].values()
    _unevaluated(record, "no restart after the release's start")
    assert "there is no _bgc_dia_avg file" in record.message


def test_a_flux_problem_before_the_release_begins(tmp_path):
    run = Calcite(tmp_path, start=40.0)
    run.edit(_spoil(3, 1.0))
    found = _calcite(run)
    for day in (60, 91):
        _unevaluated(found[day][""], "another release is in this run")
        assert list(found[day]) == ["", "alkalinity"]


def test_twins_seen_equal_at_the_start_are_not_said_to_be_taken(tmp_path):
    run = Calcite(tmp_path)
    run.write_rst(0.5)
    found = _calcite(run)
    assert list(found) == [31, 60, 91]
    assert "taken to" not in found[31][""].message


@pytest.mark.parametrize("name", ["DIC", "ALK"])
def test_calcite_with_twins_that_differ_at_the_start(tmp_path, name):
    run = Calcite(tmp_path, start=40.0)
    _edit(run.write_rst(31), lambda ds: _part_the_twins(ds, name))
    found = _calcite(run)
    assert list(found) == [None]
    (record,) = found[None].values()
    _unevaluated(record, f"{name} and {name}_ALT_CO2: they differ at 2012-02-01")


@pytest.mark.parametrize(
    "change, month, judged",
    [
        (_drop(9), 1, [True, False, False]),
        (_drop(30), 2, [True, True, False]),  # no window ends at the last restart
        (_spoil(9, 9.96921e36), 1, [True, False, False]),
        (_spoil(9, np.nan, "FG_ALT_CO2"), 1, [True, False, False]),
    ],
    ids=["gap", "no window at the restart", "fill", "not finite"],
)
def test_a_flux_that_cannot_be_had(tmp_path, change, month, judged):
    run = Calcite(tmp_path)
    run.edit(change, month=month)
    found = _calcite(run)
    assert _judged(found) == judged
    _unevaluated(found[91][""], "could not evaluate")
    assert list(found[91]) == ["", "alkalinity"]


@pytest.mark.parametrize(
    "spoil, match",
    [
        (lambda p: p.unlink(), "there are none"),
        (lambda p: p.write_bytes(b""), "cannot be read"),
        (lambda p: _edit(p, _snapshots), "instantaneous records"),
    ],
    ids=["missing", "empty", "snapshots"],
)
def test_without_the_flux_files_there_is_still_the_alkalinity(tmp_path, spoil, match):
    run = Calcite(tmp_path)
    for month in (2, 1, 0) if match == "there are none" else (0,):
        spoil(run.file(month))
    if match == "there are none":
        match = "there is no _bgc_dia_avg file"
    found = _calcite(run)
    for day in (31, 60, 91):
        _unevaluated(found[day][""], match)
        assert list(found[day]) == ["", "alkalinity"]


def test_a_damaged_restart_takes_its_own_time_only(tmp_path):
    run = Calcite(tmp_path)
    _edit(run.rst(1), _bad_cell("ALK", np.nan))
    found = _calcite(run)
    assert _judged(found) == [True, False, True]
    _unevaluated(found[60][""], "ALK or ALK_ALT_CO2 is not finite")
    assert list(found[60]) == ["", "carbon"]


@pytest.mark.parametrize("name, there", [("ALK", "carbon"), ("DIC", "alkalinity")])
def test_an_export_of_one_tracer_that_is_missing(tmp_path, name, there):
    run = Calcite(tmp_path)
    for month in range(3):
        run.edit(
            lambda ds: ds.drop_vars([f"{name}_add_{side}" for side in SIDES]),
            month,
            "uscl",
        )
    found = _calcite(run)
    _unevaluated(found[31][""], f"no _uscl file has {name}_add")
    assert list(found[31]) == ["", there]


@pytest.mark.parametrize("stream", ["rst", "uscl"])
def test_an_empty_file_of_the_calcite_inventory(tmp_path, stream):
    run = Calcite(tmp_path)
    run.file(1, stream).write_bytes(b"")
    (record,) = _calcite(run)[None].values()
    _unevaluated(record, "cannot be read")


@pytest.mark.parametrize("name", ["DIC", "ALK"])
def test_a_tracer_equal_to_its_twin_after_the_start(tmp_path, name):
    run = Calcite(tmp_path)
    _edit(run.rst(1), lambda ds: ds[name].__setitem__(1, ds[f"{name}_ALT_CO2"][1]))
    found = _calcite(run)
    assert _judged(found) == [True, False, True]
    _unevaluated(found[60][""], "the release is not in this run")
    assert list(found[60]) == [""]


def test_a_dic_release_may_leave_alk_equal_to_its_twin(tmp_path):
    run = Calcite(tmp_path, DIC=(0, -500, 0, 0))
    for month in range(3):
        _edit(run.rst(month), lambda ds: ds["ALK"].__setitem__(1, ds["ALK_ALT_CO2"][1]))
        run.edit(
            lambda ds: ds.update(
                {f"ALK_add_{s}": ds[f"ALK_add_{s}"] * 0 for s in SIDES}
            ),
            month,
            "uscl",
        )
    found = _calcite(run)
    assert _judged(found) == [True, True, True]
    assert all(found[day][""].value < 1e-6 for day in found)


def test_the_amounts_added_are_the_models_steps(tmp_path):
    start = 0.5 + 1850 / DAY  # just after the middle of a step: added from the next
    run = Run(tmp_path, start=start)
    run.write_forcing((0.0, start, 99.0, 100.0), {("ALK", "explicit"): ON})
    message = _calcite(run)[31]["alkalinity"].message
    assert f"{31 * DAY - DAY / 2 - DT:.6g} mol added" in message


def test_an_interpolated_alkalinity_release(run):
    # up from 0 at day 0 to 1000 mmol/s at day 0.5, and down to 0 at day 20
    message = _calcite(run, time_interpolation=True)[31]["alkalinity"].message
    assert f"{10 * DAY:.6g} mol added" in message


@pytest.mark.parametrize(
    "rates, kwargs, match, cause",
    [
        ({("CDR_OAE_ALK1", "alkaline"): ON}, {}, "adds nothing to ALK or DIC", None),
        (
            {("ALK", "explicit"): ON, ("DIC", "alkaline"): ON},
            {},
            "releases of different names",
            None,
        ),
        (
            {("DIC", "explicit"): (0, -500, 0, 0)},
            {"time_interpolation": True},
            "holds until the next",
            None,
        ),
    ],
)
def test_a_release_without_a_calcite_closure(run, rates, kwargs, match, cause):
    run.write_forcing(rates=rates)
    (record,) = _calcite(run, **kwargs)[None].values()
    _unevaluated(record, match, cause)


def test_rates_that_change_sign_leave_no_amount(run):
    run.write_forcing(
        (0.0, 0.5, 10.5, 20.5, 100.0), {("ALK", "explicit"): (0, 1000, -1000, 0, 0)}
    )
    found = _calcite(run)
    _unevaluated(found[31][""], "what was added adds up to 0", None)
    assert list(found[31]) == ["", "alkalinity", "carbon"]


@pytest.mark.parametrize(
    "left_out, cause, match",
    [
        (("uscl",), FAULT, "_bgc_dia_avg files reach 2012-04-01"),
        ((), FAULT, "the _uscl files reach 2012-04-01"),
        (("uscl", "bgc_dia_avg"), NOT_DUE, "no restart after the release's start"),
    ],
    ids=["the fluxes go on", "the export goes on", "not there yet"],
)
def test_no_restart_after_the_start(tmp_path, left_out, cause, match):
    run = Calcite(tmp_path, start=40.0)
    for month in (2, 1):
        run.rst(month).unlink()
    for stream in left_out:  # the last two months' files
        for path in sorted(run.out.glob(f"output_{stream}.*.nc"))[1:]:
            path.unlink()
    (record,) = _calcite(run)[None].values()
    _unevaluated(record, match, cause)


@pytest.mark.parametrize(
    "kwargs", [{"stream": "his"}, {"time_step": 0}, {"time_step": None}]
)
def test_a_wrong_argument_of_the_calcite_closure_raises(run, kwargs):
    with pytest.raises(ValueError, match="stream|time_step"):
        _calcite(run, **kwargs)
