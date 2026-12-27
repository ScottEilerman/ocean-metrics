"""The budget of a CDR-Lite run: added, from the air, in the domain and exported.

The files are made here with the layout of roms-marbl-gpu's restart, ``_cdrtrc`` and
``_uscl`` writers. What each holds is taken from the model's source, not from the reader:

* ``src/host/upscale_out.F90``: ``capture`` sets the flux **out** of the domain on every
  side (west ``rw = -f + fm``, east ``re = f - fm``, south ``rs = -f + fm``, north
  ``rn = f - fm``, ``f`` the flux toward +xi or +eta) through the faces between the outer
  ring and the first interior cells, in mmol/s; a face with land on a side carries 0, and
  the corners of a line are never captured. ``average`` is the mean over every step of the
  window (``avg*(1 - 1/n) + x/n``).
* ``src/host/his_io.F90``: a restart file holds the step before the restart time and the
  restart time.
* ``src/host/cdr_io.F90``: a step takes the last forcing record before its middle.
"""

import json
import re
from pathlib import Path

import netCDF4  # noqa: F401  (imported before xarray opens a file)
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from ocean_metrics import limits
from ocean_metrics.cdr_lite_budget import closure
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, judge
from ocean_metrics.suites.run import run_suite

START = np.datetime64("2012-01-01", "s")
EPOCH = np.datetime64("2000-01-01", "s")
DAY = 86400
DT = 3600

#: The toy grid: 4 x 5 cells, ocean everywhere but in one cell inside the outer ring.
SHAPE = (4, 5)
MASK = np.ones(SHAPE)
MASK[2, 3] = 0
INSIDE = np.zeros(SHAPE, bool)
INSIDE[1:3, 1:4] = True
INSIDE[2, 3] = False
AREA = np.tile([7.0, 1.0, 2.0, 3.0, 7.0], (4, 1)) * 1e6  # m2
DEPTH = 100.0 + 20 * np.arange(20).reshape(SHAPE)  # m
HC = 10.0
SIGMA_W = np.array([-1.0, -0.6, -0.3, 0.0])
CS_W = np.array([-1.0, -0.5, -0.15, 0.0])

ALK, DIC, DOR = "CDR_OAE_ALK1", "CDR_OAE_DIC1", "CDR_DOR_DIC1"
TRACERS = (ALK, DIC, DOR)
SIDES = ("north", "south", "east", "west")

#: Forcing records (days) and the rates into the tracers, mmol/s.
TIMES = (0.0, 0.5, 2.0, 3.0, 10.0)
RATES = {ALK: (0, 1000, 0, 0, 0), DOR: (0, 0, -500, 0, 0)}

WINDOWS = ((0, 1), (1, 2), (2, 3), (3, 4))  # days
#: FG of each DIC tracer in each window, mmol/m2/s.
FLUX = {DIC: (1e-4, 3e-4, 2e-4, 5e-4), DOR: (0.0, 0.0, 4e-4, 6e-4)}
#: What leaves through each side in each window, mmol/s for a whole face column.
LEAVES = {ALK: (0.0, 20.0, 30.0, 40.0), DIC: (0.0, 2.0, 5.0, 7.0)}
LEAVES[DOR] = (0.0, 0.0, -10.0, -15.0)
SIDE_SHARE = {"north": 1.0, "south": 2.0, "east": 3.0, "west": 4.0}


def _line(side):
    """Return which points of a boundary line are faces with ocean on both sides."""
    ring, inner = {
        "north": (MASK[-1], MASK[-2]),
        "south": (MASK[0], MASK[1]),
        "east": (MASK[:, -1], MASK[:, -2]),
        "west": (MASK[:, 0], MASK[:, 1]),
    }[side]
    faces = (ring == 1) & (inner == 1)
    faces[[0, -1]] = False  # the corners are never captured
    return faces


def _outward(tracer, window, side):
    """Return ``(s_rho, along)`` mean outward fluxes, uneven in both directions."""
    faces = _line(side)
    shape = np.outer([1.0, 2.0, 3.0], np.arange(1, len(faces) + 1) * faces)
    return LEAVES[tracer][window] * SIDE_SHARE[side] * shape / shape.sum()


def _zeta(t):
    """Return the surface at time ``t`` (s from START), moving and uneven."""
    return (t / DAY) * 0.3 + 0.01 * np.arange(20).reshape(SHAPE) - 0.1


def _volumes(t):
    """Return each layer's volume in each interior ocean cell, by hand."""
    out = np.zeros((3, *SHAPE))
    zeta = _zeta(t)
    for j, i in zip(*np.nonzero(INSIDE)):
        h = DEPTH[j, i]
        z = [
            zeta[j, i] + (zeta[j, i] + h) * (HC * s + h * c) / (HC + h)
            for s, c in zip(SIGMA_W, CS_W)
        ]
        out[:, j, i] = np.diff(z) * AREA[j, i]
    return out


def _added(times, rate, begin, end):
    """Return the mol that the steps from ``begin`` to ``end`` (s) add, one by one."""
    total = 0.0
    for t in range(int(begin), int(end), DT):
        taken = [r for at, r in zip(times, rate) if at * DAY < t + DT / 2]
        total += taken[-1] * DT * 1e-3 if taken else 0.0
    return total


def _from_air(tracer, t):
    area = (AREA * INSIDE).sum()
    return sum(
        FLUX.get(tracer, (0,) * 4)[w] * area * (b - a) * DAY * 1e-3
        for w, (a, b) in enumerate(WINDOWS)
        if b * DAY <= t
    )


def _exported(tracer, t):
    return sum(
        _outward(tracer, w, side).sum() * (b - a) * DAY * 1e-3
        for w, (a, b) in enumerate(WINDOWS)
        for side in SIDES
        if b * DAY <= t
    )


def _inventory(tracer, t, times=TIMES, rates=RATES):
    """Return the mol in the domain at ``t``: what the budget leaves there."""
    rate = rates.get(tracer, (0,) * len(times))
    return _added(times, rate, 0, t) + _from_air(tracer, t) - _exported(tracer, t)


def _stamp(t):
    return f"{pd.Timestamp(START + np.timedelta64(int(t), 's')):%Y%m%d%H%M%S}"


def _clock(times):
    second = {"long_name": "Time since 2000/01/01", "units": "second"}
    values = [(START - EPOCH) / np.timedelta64(1, "s") + t for t in times]
    return ("time", values, second)


def _windows(spans):
    base = (START - EPOCH) / np.timedelta64(1, "s")
    return {
        "ocean_time": _clock([b * DAY for _, b in spans]),
        "avg_begin_time": ("time", [base + a * DAY for a, _ in spans]),
        "avg_end_time": ("time", [base + b * DAY for _, b in spans]),
    }


class Run:
    """The toy run: two segments of two days, each in its own folder."""

    def __init__(self, folder, times=TIMES, rates=RATES):
        self.folder = Path(folder)
        self.times, self.rates = times, rates
        self.segments = [self.folder / "one", self.folder / "two"]
        for segment in self.segments:
            segment.mkdir()
        self.grid = self.folder / "grid.nc"
        self.forcing = self.folder / "cdr.nc"
        cells = ("eta_rho", "xi_rho")
        xr.Dataset(
            {
                "pm": (cells, 1 / AREA),
                "pn": (cells, np.ones(SHAPE)),
                "mask_rho": (cells, MASK),
                "h": (cells, DEPTH),
                "lon_rho": (cells, np.tile(np.arange(5.0), (4, 1))),
                "lat_rho": (cells, np.tile(np.arange(4.0), (5, 1)).T),
                "sigma_w": ("s_w", SIGMA_W),
                "Cs_w": ("s_w", CS_W),
            },
            attrs={"hc": HC},
        ).to_netcdf(self.grid)
        self.write_forcing(times, rates)
        for n, segment in enumerate(self.segments):
            picked = (0, 1) if n == 0 else (2, 3)
            self.write_cdrtrc(segment, picked)
            self.write_uscl(segment, picked)
            self.write_rst(segment, 2 * DAY * (n + 1))
        self.start_restart = self.write_rst(self.folder, 2 * DAY, name="between")

    def write_forcing(self, times=None, rates=None, **attrs):
        times = self.times if times is None else times
        rates = self.rates if rates is None else rates
        names = ("temp", "salt", *TRACERS)
        flux = np.zeros((len(times), len(names), 2))
        for point, tracer in enumerate((ALK, DOR)):
            flux[:, names.index(tracer), point] = rates.get(tracer, 0)
        n = np.arange(2.0)
        xr.Dataset(
            {
                "cdr_time": (
                    "time",
                    (START - EPOCH) / np.timedelta64(1, "D") + np.array(times),
                    {
                        "long_name": "relative time: days since 2000-01-01 00:00:00",
                        "units": "days",
                        **attrs,
                    },
                ),
                "cdr_trcflx": (("time", "ntracers", "ncdr"), flux),
                **{
                    f"cdr_{k}": ("ncdr", n) for k in ("lon", "lat", "dep", "hsc", "vsc")
                },
            },
            coords={
                "tracer_name": ("ntracers", list(names)),
                "release_name": ("ncdr", ["alkaline", "removal"]),
            },
        ).to_netcdf(self.forcing, mode="w")

    def write_cdrtrc(self, folder, picked):
        spans = [WINDOWS[w] for w in picked]
        data = _windows(spans)
        for tracer, values in FLUX.items():
            field = np.stack(
                [np.where(INSIDE, values[w], 1e3) for w in picked]
            )  # the ring holds junk: it is not part of the budget
            field[:, MASK == 0] = 9.96921e36
            data[f"FG_{tracer}"] = (
                ("time", "eta_rho", "xi_rho"),
                field.astype("float32"),
            )
        path = folder / f"output_cdrtrc.{_stamp(spans[0][1] * DAY)}.nc"
        xr.Dataset(data).to_netcdf(path, unlimited_dims=["time"])

    def write_uscl(self, folder, picked):
        spans = [WINDOWS[w] for w in picked]
        data = _windows(spans)
        for side in SIDES:
            along = "xi_rho" if side in ("north", "south") else "eta_rho"
            dims = ("time", "s_rho", along)
            data[f"h_{side}"] = (dims, np.ones((len(picked), 3, len(_line(side)))))
            for tracer in TRACERS:
                data[f"{tracer}_add_{side}"] = (
                    dims,
                    np.stack([_outward(tracer, w, side) for w in picked]),
                )
        path = folder / f"output_uscl.{_stamp(spans[0][0] * DAY)}.nc"
        xr.Dataset(data).to_netcdf(path, unlimited_dims=["time"])

    def write_rst(self, folder, t, name="output"):
        records = (t - DT, t)
        zeta = np.stack([_zeta(r) for r in records])
        zeta[:, MASK == 0] = 0
        data = {
            "ocean_time": _clock(records),
            "zeta": (("time", "eta_rho", "xi_rho"), zeta),
        }
        uneven = np.arange(1.0, 4.0)[:, None, None] * (1 + np.arange(5.0) / 10)
        uneven = np.broadcast_to(uneven, (3, *SHAPE))
        for tracer in TRACERS:
            fields = []
            for r in records:
                volume = _volumes(r)
                inventory = _inventory(tracer, r, self.times, self.rates)
                field = uneven * inventory * 1e3 / (uneven * volume).sum()
                field = np.where(INSIDE, field, 500.0)  # junk on the ring
                field[:, MASK == 0] = 0
                fields.append(field)
            data[tracer] = (
                ("time", "s_rho", "eta_rho", "xi_rho"),
                np.stack(fields).astype("float32"),
            )
        path = folder / f"{name}_rst.{_stamp(t)}.nc"
        xr.Dataset(data).to_netcdf(path, unlimited_dims=["time"])
        return path

    def file(self, segment, stream):
        (path,) = self.segments[segment].glob(f"*_{stream}.*.nc")
        return path

    def edit(self, path, change):
        """Rewrite a file after ``change(dataset)``, which may return a new one."""
        with xr.open_dataset(path, decode_times=False, mask_and_scale=False) as ds:
            ds = ds.load()
        out = change(ds)
        path.unlink()
        out = ds if out is None else out
        out.to_netcdf(path, unlimited_dims=["time"] if "time" in out.dims else [])

    def check(self, files=None, start="2012-01-01", **kwargs):
        files = self.segments if files is None else files
        return closure(files, self.grid, self.forcing, start, DT, **kwargs)


def _found(result, check="closure"):
    """Return ``{(day, tracer): record}`` of one of the check's ids."""
    return {
        (
            None if r.when is None else pd.Timestamp(r.when).day - 1,
            r.quantity,
        ): r
        for r in result.records
        if r.id == f"cdr_lite.{check}"
    }


def _bad(result, above=1e-5):
    """Return which records miss more than ``above``, and which are unevaluated."""
    found = _found(result)
    return (
        {k for k, r in found.items() if r.value is not None and r.value > above},
        {k for k, r in found.items() if r.level == UNEVALUATED},
    )


ALL = {(day, tracer) for day in (2, 4) for tracer in TRACERS}
DAY_4 = {(4, tracer) for tracer in TRACERS}


@pytest.fixture
def run(tmp_path):
    return Run(tmp_path)


def test_a_sound_run_closes_and_the_table_has_the_hand_calculation(run):
    result = run.check()
    assert _bad(result, above=1e-6) == (set(), set())
    assert set(_found(result)) == ALL
    assert set(_found(result, "exported_share")) == ALL
    table = result.table.set_index([result.table["time"].dt.day - 1, "tracer"])
    for day, tracer in ALL:
        t = day * DAY
        row = table.loc[(day, tracer)]
        assert row["added"] == pytest.approx(
            _added(TIMES, RATES.get(tracer, (0,) * 5), 0, t)
        )
        assert row["from_air"] == pytest.approx(_from_air(tracer, t))
        assert row["in_domain"] == pytest.approx(_inventory(tracer, t), rel=1e-6)
        assert row["in_domain_at_start"] == 0
        assert row["exported"] == pytest.approx(_exported(tracer, t))
        assert abs(row["miss"]) < 0.1  # single precision, of 129,600 mol
    assert table.loc[(4, DIC), "release"] == "alkaline"
    share = _found(result, "exported_share")
    alk = _added(TIMES, RATES[ALK], 0, 4 * DAY)
    dor = _added(TIMES, RATES[DOR], 0, 4 * DAY)
    assert share[4, ALK].value == pytest.approx(_exported(ALK, 4 * DAY) / alk)
    assert share[4, DIC].value == pytest.approx(_exported(DIC, 4 * DAY) / alk)
    # removed DIC is negative, and so is what left: the share is positive
    assert share[4, DOR].value == pytest.approx(_exported(DOR, 4 * DAY) / dor)
    assert share[4, DOR].value > 0
    assert "taken to have held nothing" in _found(result)[4, ALK].message


def test_before_its_release_a_tracer_is_divided_by_all_the_file_will_give(run):
    def stray(ds):
        ds[DOR][1, :, 1, 1] = 1e-3

    run.edit(run.file(0, "rst"), stray)
    result = run.check()
    assert _bad(result) == ({(2, DOR)}, set())
    whole = abs(_added(TIMES, RATES[DOR], 0, 10 * DAY))
    miss = result.table.query("tracer == @DOR")["miss"].iloc[0]
    assert _found(result)[2, DOR].value == pytest.approx(abs(miss) / whole)


@pytest.mark.parametrize("late", [1000, 2000])
def test_a_release_that_starts_inside_a_step_counts_the_steps_that_took_it(
    tmp_path, late
):
    times = (0.0, 0.5 + late / DAY, 2.0, 3.0, 10.0)
    run = Run(tmp_path, times=times)
    assert _bad(run.check(), above=1e-6) == (set(), set())
    row = run.check().table.query("tracer == @ALK").iloc[0]
    steps = 36 if late < DT / 2 else 35  # from step 12, or 13, to step 48
    assert row["added"] == pytest.approx(steps * DT * 1.0)


def test_a_dose_false_by_one_percent_shows_in_its_tracer_alone(run):
    run.write_forcing(rates={**RATES, ALK: (0, 1010, 0, 0, 0)})
    result = run.check()
    assert _bad(result) == ({(2, ALK), (4, ALK)}, set())
    assert _found(result)[4, ALK].value == pytest.approx(0.01 / 1.01, rel=1e-4)


def test_an_export_of_the_wrong_sign_on_one_side_shows(run):
    def flip(ds):
        ds[f"{DOR}_add_west"] = -ds[f"{DOR}_add_west"]

    run.edit(run.file(1, "uscl"), flip)
    result = run.check()
    assert _bad(result) == ({(4, DOR)}, set())


@pytest.mark.parametrize("stream", ["uscl", "cdrtrc"])
def test_a_record_of_zeros_after_one_that_was_not_is_not_judged(run, stream):
    def blank(ds):
        for name in ds.data_vars:
            if ds[name].ndim > 1:
                ds[name][1] = 0

    run.edit(run.file(1, stream), blank)
    result = run.check()
    judged = {(4, ALK)} if stream == "cdrtrc" else set()  # it has no air flux
    assert _bad(result) == (set(), DAY_4 - judged)
    assert all(_found(result)[k].cause == FAULT for k in DAY_4 - judged)
    assert "not written" in _found(result)[4, DIC].message


def test_a_missing_window_takes_only_the_restarts_after_it(run):
    run.edit(run.file(1, "cdrtrc"), lambda ds: ds.isel(time=[1]))
    result = run.check()
    assert _bad(result) == (set(), {(4, DIC), (4, DOR)})
    assert "gap or an overlap" in _found(result)[4, DIC].message


def test_a_missing_export_window_and_a_segment_given_twice(run):
    run.edit(run.file(0, "uscl"), lambda ds: ds.isel(time=[0]))
    assert _bad(run.check()) == (set(), ALL)
    run.write_uscl(run.segments[0], (0, 1, 1))
    assert _bad(run.check()) == (set(), ALL)


def test_a_side_missing_for_one_tracer(run):
    run.edit(run.file(1, "uscl"), lambda ds: ds.drop_vars(f"{DIC}_add_north"))
    result = run.check()
    assert _bad(result) == (set(), {(4, DIC)})
    assert "lacks a side" in _found(result)[4, DIC].message


def test_a_closed_boundary_has_no_side_to_miss(run):
    for segment in (0, 1):
        run.edit(
            run.file(segment, "uscl"),
            lambda ds: ds.drop_vars([v for v in ds.data_vars if v.endswith("north")]),
        )
    result = run.check()
    # the run that made the other files had the side open: what left there is missing
    assert _bad(result)[1] == set()
    assert (4, ALK) in _bad(result)[0]


@pytest.mark.parametrize("value", [np.nan, 9.96921e36])
@pytest.mark.parametrize(
    "stream, name, taken",
    [
        ("uscl", f"{ALK}_add_east", {(4, ALK)}),
        ("cdrtrc", f"FG_{DIC}", {(4, DIC)}),
        ("rst", DIC, {(4, DIC)}),
    ],
)
def test_a_value_that_is_not_finite_takes_its_tracer_alone(
    run, stream, name, taken, value
):
    def spoil(ds):
        ds[name][-1, ..., 1] = value

    run.edit(run.file(1, stream), spoil)
    result = run.check()
    assert _bad(result) == (set(), taken)
    assert {_found(result)[k].cause for k in taken} == {FAULT}


def test_no_export_files_is_a_residual_and_no_closure(run):
    for segment in (0, 1):
        run.file(segment, "uscl").unlink()
    result = run.check()
    assert _bad(result) == (set(), ALL)
    for record in result.records:
        assert record.cause == FAULT
        assert (
            "residual" in record.message and "no closure is claimed" in record.message
        )


def test_a_tracer_of_the_forcing_that_the_output_lacks_and_the_reverse(run):
    for segment in (0, 1):
        run.edit(run.file(segment, "rst"), lambda ds: ds.drop_vars(DOR))
        run.edit(
            run.file(segment, "rst"),
            lambda ds: ds.assign(CDR_DOR_DIC2=ds[ALK]),
        )
    result = run.check()
    extra = {(2, "CDR_DOR_DIC2"), (4, "CDR_DOR_DIC2")}
    assert _bad(result) == (set(), {(2, DOR), (4, DOR)} | extra)
    assert "has no CDR_DOR_DIC1" in _found(result)[4, DOR].message
    assert "the forcing has not" in _found(result)[4, "CDR_DOR_DIC2"].message


def test_a_restart_tracer_of_zeros_was_not_written(run):
    def blank(ds):
        ds[ALK][1] = 0

    run.edit(run.file(1, "rst"), blank)
    result = run.check()
    assert _bad(result) == (set(), {(4, ALK)})
    assert "not written" in _found(result)[4, ALK].message


def test_a_restart_of_zeros_takes_the_dic_of_its_pair_too(run):
    def blank(ds):
        for tracer in TRACERS:
            ds[tracer][1] = 0

    run.edit(run.file(1, "rst"), blank)
    assert _bad(run.check()) == (set(), DAY_4)


@pytest.mark.parametrize("damage", ["short", "zero time", "zeta", "no zeta"])
def test_a_restart_that_is_not_whole(run, damage):
    def spoil(ds):
        if damage == "short":
            return ds.isel(time=[1])
        if damage == "zero time":
            ds["ocean_time"][1] = 0
        elif damage == "zeta":
            ds["zeta"][1, 1, 1] = 9.96921e36
        else:
            return ds.drop_vars("zeta")

    run.edit(run.file(1, "rst"), spoil)
    result = run.check()
    day_2 = {(2, t) for t in TRACERS}
    judged = {k for k, r in _found(result).items() if r.level != UNEVALUATED}
    assert judged == day_2
    assert _bad(result)[0] == set()
    # with a record's time of 0, the file's last time is the step before
    spoiled = {
        k: r for k, r in _found(result).items() if k not in day_2 | {(None, "(all)")}
    }
    assert {r.cause for r in spoiled.values()} == {FAULT}
    said = {"short": "one record of two", "zero time": "one time_step"}
    assert all(said.get(damage, "zeta") in r.message for r in spoiled.values())


def test_the_second_segment_alone_needs_the_restart_at_its_start(run):
    result = run.check([run.segments[1]], start="2012-01-03")
    # the removal begins at start: the domain held nothing of it
    assert _bad(result) == (set(), {(4, ALK), (4, DIC)})
    assert "no restart at that time" in _found(result)[4, ALK].message
    result = run.check([run.segments[1], run.start_restart], start="2012-01-03")
    assert _bad(result, above=1e-6) == (set(), set())
    assert set(_found(result)) == DAY_4
    row = result.table.query("tracer == @ALK").iloc[0]
    assert row["in_domain_at_start"] == pytest.approx(
        _inventory(ALK, 2 * DAY), rel=1e-6
    )
    assert row["added"] == 0
    # divided by what was added since the forcing began, not since start
    assert _found(result, "exported_share")[4, ALK].value == pytest.approx(
        (_exported(ALK, 4 * DAY) - _exported(ALK, 2 * DAY))
        / _added(TIMES, RATES[ALK], 0, 4 * DAY)
    )


def test_a_restart_at_start_that_was_not_written(run):
    def blank(ds):
        for tracer in TRACERS:
            ds[tracer][1] = 0

    run.edit(run.start_restart, blank)
    result = run.check([run.segments[1], run.start_restart], start="2012-01-03")
    # the removal has not begun by then: its zeros are what they should be
    assert _bad(result) == (set(), {(4, ALK), (4, DIC)})


def test_a_start_after_the_release_began_without_a_restart_there(run):
    result = run.check(start="2012-01-02")
    assert _bad(result)[1] == ALL - {(2, DOR), (4, DOR)}
    assert {r.cause for r in _found(result).values() if r.level} == {FAULT}


def test_a_start_at_the_last_restart_is_not_yet_due(run):
    result = run.check(start="2012-01-05")
    assert [(r.quantity, r.level, r.cause) for r in result.records] == [
        ("(all)", UNEVALUATED, NOT_DUE)
    ] * 2


def _other_amount(run):
    run.write_forcing(rates={**RATES, ALK: (0, 1200, 0, 0, 0)})


def _other_cells(run):
    run.edit(run.grid, lambda ds: ds.assign(pm=ds["pm"] / 1.1))


@pytest.mark.parametrize("change", [_other_amount, _other_cells])
def test_another_amount_or_grid_does_not_close(run, change):
    change(run)
    assert (4, ALK) in _bad(run.check(), above=0.01)[0]


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda run: run.forcing.unlink(), "forcing"),
        (lambda run: run.write_forcing(cycle_length=10.0), "cycle"),
        (lambda run: run.write_forcing(times=(0, 0.5, 2, 3, 3.5)), "covers"),
        (lambda run: run.edit(run.grid, lambda ds: ds.drop_vars("h")), "no h"),
        (lambda run: [run.file(n, "rst").unlink() for n in (0, 1)], "no restart"),
    ],
)
def test_what_cannot_be_read_is_not_judged(run, spoil, message):
    spoil(run)
    result = run.check()
    assert [(r.level, r.cause) for r in result.records] == [(UNEVALUATED, FAULT)] * 2
    assert message in result.records[0].message


def test_a_folder_that_is_not_there_is_not_judged(run):
    result = run.check([run.folder / "nowhere"])
    assert result.records[0].cause == FAULT
    assert "nowhere" in result.records[0].message


def test_wrong_arguments_raise(run):
    for kwargs in (
        {"start": "soon"},
        {"reference_date": "1999-01-01"},
        {"reference_date": "2000-01-01 12:00"},
    ):
        with pytest.raises(ValueError):
            run.check(**kwargs)
    with pytest.raises(ValueError, match="time_step"):
        closure(run.segments, run.grid, run.forcing, "2012-01-01", 0)
    with pytest.raises(ValueError, match="no files"):
        run.check([])
    assert _bad(run.check(reference_date="2000-01-01")) == (set(), set())


def test_another_time_step_than_the_models_is_not_judged(run):
    result = closure(run.segments, run.grid, run.forcing, "2012-01-01", 1800)
    assert _bad(result)[1] == ALL


def _signs(result):
    """Return ``{(day, id's end): record}`` of the records on the wrong-signed part."""
    return {
        (pd.Timestamp(r.when).day - 1, r.id.removeprefix("cdr_lite.")): r
        for r in result.records
        if r.id.startswith("cdr_lite.wrong_sign")
    }


def _flip(*cells):
    """Return an edit that makes ``(tracer, layer, eta, xi)`` cells of the other sign."""

    def change(ds):
        for tracer, k, j, i in cells:
            ds[tracer][1, k, j, i] = -ds[tracer][1, k, j, i]

    return change


def test_the_part_of_the_wrong_sign_is_the_hand_calculation(run):
    # layer 2 is the top; a cell of each release there and one of each below
    cells = [(ALK, 2, 1, 1), (ALK, 0, 2, 1), (DOR, 2, 2, 2), (DOR, 1, 1, 3)]
    run.edit(run.file(1, "rst"), _flip(*cells))
    result = run.check(wrong_sign=True)
    with xr.open_dataset(run.file(1, "rst"), decode_times=False) as ds:
        fields = {n: ds[n].values[1].astype(float) for n in (ALK, DOR)}
    volume = _volumes(4 * DAY)
    for tracer, release in ((ALK, "alkaline"), (DOR, "removal")):
        added = _added(TIMES, RATES[tracer], 0, 4 * DAY)
        wrong = top = rest = 0.0
        for k, j, i in np.ndindex(volume.shape):
            mol = fields[tracer][k, j, i] * volume[k, j, i] * 1e-3
            if mol * added < 0:
                wrong += abs(mol)
                top += abs(mol) if k == 2 else 0
            elif k == 2:
                rest += abs(mol)
        assert 0 < top < wrong  # the ring's junk is in none of them
        whole = _signs(result)[4, f"wrong_sign.{release}"]
        surface = _signs(result)[4, f"wrong_sign_surface.{release}"]
        assert whole.quantity == surface.quantity == tracer
        assert whole.value == pytest.approx(wrong / abs(added), rel=1e-6)
        assert surface.value == pytest.approx(top / rest, rel=1e-6)
        assert whole.level is None and surface.level is None


def test_the_wrong_sign_is_an_option_that_changes_nothing_else(run):
    run.edit(run.file(1, "rst"), _flip((ALK, 2, 1, 1)))
    without, with_it = run.check(), run.check(wrong_sign=True)
    assert not _signs(without)
    kept = [r for r in with_it.records if "wrong_sign" not in r.id]
    assert kept == without.records
    pd.testing.assert_frame_equal(with_it.table, without.table)
    kinds = ("wrong_sign", "wrong_sign_surface")
    releases = ("alkaline", "removal")  # the DIC tracer of the pair has none
    assert set(_signs(with_it)) == {
        (day, f"{kind}.{name}") for day in (2, 4) for kind in kinds for name in releases
    }
    with pytest.raises(ValueError, match="wrong_sign"):
        run.check(wrong_sign="no")


def test_the_wrong_sign_is_a_share_of_all_added_wherever_the_budget_begins(run):
    run.edit(run.file(1, "rst"), _flip((ALK, 0, 2, 1)))
    whole = _signs(run.check(wrong_sign=True))[4, "wrong_sign.alkaline"]
    later = run.check(
        [run.segments[1], run.start_restart], start="2012-01-03", wrong_sign=True
    )
    found = _signs(later)
    assert whole.value > 0
    assert {day for day, _ in found} == {4}
    assert found[4, "wrong_sign.alkaline"].value == whole.value
    assert "from its beginning" in whole.message


@pytest.mark.parametrize("end", [None, "2012-01-05"])
def test_a_release_that_has_not_begun_has_no_wrong_sign_yet(run, end):
    found = _signs(run.check(wrong_sign=True, end=end))
    for kind in ("wrong_sign", "wrong_sign_surface"):
        early = found[2, f"{kind}.removal"]  # it begins on day 2
        assert (early.level, early.cause, early.value) == (UNEVALUATED, NOT_DUE, None)
        assert found[2, f"{kind}.alkaline"].value == 0
    assert found[4, "wrong_sign.removal"].value is not None


def test_a_release_that_is_never_fed_has_no_wrong_sign(run):
    run.write_forcing(rates={ALK: RATES[ALK]})
    signs = _signs(run.check(wrong_sign=True))
    found = [r for (day, _), r in signs.items() if day == 4 and r.quantity == DOR]
    assert len(found) == 2
    for record in found:
        assert (record.level, record.cause) == (UNEVALUATED, None)
        assert "adds nothing" in record.message


def _not_finite(ds):
    ds[ALK][1, 0, 1, 1] = np.nan


def _no_tracer(ds):
    return ds.drop_vars(ALK)


def _zeros(ds):
    ds[ALK][:] = 0


def _one_record(ds):
    return ds.isel(time=[1])


@pytest.mark.parametrize("spoil", [_not_finite, _no_tracer, _zeros, _one_record])
def test_a_restart_that_cannot_be_read_has_no_wrong_sign(run, spoil):
    run.edit(run.file(1, "rst"), spoil)
    found = _signs(run.check(wrong_sign=True))
    for kind in ("wrong_sign", "wrong_sign_surface"):
        bad = found[4, f"{kind}.alkaline"]
        assert (bad.level, bad.cause, bad.value) == (UNEVALUATED, FAULT, None)
        assert found[2, f"{kind}.alkaline"].value == 0


def test_a_rate_that_is_not_finite_gives_no_wrong_sign(run):
    run.write_forcing(rates={**RATES, DOR: (0, 0, np.nan, 0, 0)})
    found = _signs(run.check(wrong_sign=True))
    bad = found[4, "wrong_sign.removal"]
    assert (bad.level, bad.cause) == (UNEVALUATED, FAULT)
    assert "rate is not finite" in bad.message
    assert found[4, "wrong_sign.alkaline"].value == 0


def test_the_wrong_sign_needs_no_window_means(run):
    run.file(1, "uscl").unlink()
    run.file(1, "cdrtrc").unlink()
    result = run.check(wrong_sign=True)
    assert _bad(result) == (set(), DAY_4)
    assert _signs(result)[4, "wrong_sign.alkaline"].value == 0


def test_the_wrong_sign_of_a_run_that_stopped_short_is_still_given(run):
    result = run.check(wrong_sign=True, end="2012-01-09")
    assert "must have reached" in _found(result)[None, "(all)"].message
    assert _signs(result)[4, "wrong_sign.alkaline"].value == 0


def test_a_top_layer_without_the_right_sign_has_no_share(run):
    top = [(ALK, 2, *cell) for cell in np.argwhere(INSIDE)]
    run.edit(run.file(1, "rst"), _flip(*top))
    found = _signs(run.check(wrong_sign=True))
    assert found[4, "wrong_sign.alkaline"].value > 0
    none = found[4, "wrong_sign_surface.alkaline"]
    assert (none.level, none.cause) == (UNEVALUATED, None)
    assert "top layer holds nothing" in none.message


@pytest.mark.parametrize("limit, verdict", [(0.001, "pass"), (-1.0, "stop")])
def test_a_suite_runs_the_check(run, tmp_path, limit, verdict):
    checks = tmp_path / "limits.yaml"
    entry = {"stop": {"above": limit}, "basis": "a test"}
    share = {"stop": {"above": 10.0}, "basis": "a test"}
    signs = {f"cdr_lite.{k}.*": share for k in ("wrong_sign", "wrong_sign_surface")}
    names = {"cdr_lite.closure": entry, "cdr_lite.exported_share": share, **signs}
    checks.write_text(yaml.safe_dump({"checks": names}))
    suite = {
        "name": "budget",
        "output_dir": str(tmp_path / "out"),
        "limits": str(checks),
        "cover": False,
        "pdf": False,
        "pages": [
            {
                "title": "Budget",
                "check": {
                    "call": "ocean_metrics.cdr_lite_budget:closure",
                    "args": {
                        "files": [str(s) for s in run.segments],
                        "grid": str(run.grid),
                        "forcing": str(run.forcing),
                        "start": "2012-01-01",
                        "time_step": DT,
                        "wrong_sign": True,
                    },
                },
            }
        ],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    run_suite(path)
    found = [judge(r, limits.load(checks)) for r in run.check().records]
    assert {r.level for r in found if r.id == "cdr_lite.closure"} == {verdict}
    kept = (tmp_path / "out").rglob("*")
    text = "".join(p.read_text() for p in kept if p.suffix in (".csv", ".json"))
    assert "cdr_lite.closure" in text and verdict in text
    (kept,) = (tmp_path / "out").rglob("checks.json")
    levels = {
        r["level"]
        for r in json.loads(kept.read_text())["checks"]
        if r["id"]
        in ("cdr_lite.wrong_sign.alkaline", "cdr_lite.wrong_sign_surface.alkaline")
    }
    assert levels == {"pass"}


def test_a_rate_that_is_not_finite_takes_its_tracer_alone(run):
    run.write_forcing(rates={**RATES, DOR: (0, 0, np.nan, 0, 0)})
    result = run.check()
    assert _bad(result) == (set(), {(2, DOR), (4, DOR)})
    assert "not finite" in _found(result)[4, DOR].message


@pytest.mark.parametrize("stray, cause", [(False, None), (True, FAULT)])
def test_a_tracer_the_forcing_never_feeds(run, stray, cause):
    run.write_forcing(rates={ALK: RATES[ALK]})
    for segment in (0, 1):

        def none(ds):
            ds[DOR][:] = 1e-3 if stray else 0

        run.edit(run.file(segment, "rst"), none)
        run.edit(
            run.file(segment, "cdrtrc"),
            lambda ds: ds.assign({f"FG_{DOR}": ds[f"FG_{DOR}"] * 0}),
        )

        def no_export(ds):
            for side in SIDES:
                ds[f"{DOR}_add_{side}"][:] = 0

        run.edit(run.file(segment, "uscl"), no_export)
    result = run.check()
    record = _found(result)[4, DOR]
    assert (record.level, record.cause) == (UNEVALUATED, cause)
    assert "adds nothing" in record.message
    assert _bad(result)[1] == {(2, DOR), (4, DOR)}


def test_snapshots_of_the_air_flux_are_not_window_means(run):
    for segment in (0, 1):
        run.edit(
            run.file(segment, "cdrtrc"),
            lambda ds: ds.drop_vars(["avg_begin_time", "avg_end_time"]),
        )
    assert _bad(run.check()) == (set(), {(d, t) for d in (2, 4) for t in (DIC, DOR)})


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda ds: ds.assign_attrs(Vtransform=1), "Vtransform"),
        (lambda ds: ds.assign(h=ds["h"].where(ds["h"] != DEPTH[1, 1])), "h is not"),
    ],
)
def test_a_grid_that_gives_no_volumes(run, spoil, message):
    run.edit(run.grid, spoil)
    result = run.check()
    assert result.records[0].cause == FAULT
    assert message in result.records[0].message


def test_a_restart_on_other_layers(run):
    run.edit(run.file(1, "rst"), lambda ds: ds.isel(s_rho=slice(2)))
    result = run.check()
    assert _bad(result) == (set(), DAY_4)
    assert "layers" in _found(result)[4, ALK].message


def test_a_file_named_beside_the_folders_that_is_of_no_stream(run):
    result = run.check([*run.segments, run.grid])
    assert result.records[0].cause == FAULT
    assert "grid.nc" in result.records[0].message


def test_the_files_may_be_named_one_by_one(run):
    files = [p for s in run.segments for p in sorted(s.glob("*.nc"))]
    result = run.check(files)
    assert _bad(result, above=1e-6) == (set(), set())
    assert set(_found(result)) == ALL


def test_a_release_on_from_the_first_record_and_a_restart_of_nothing_there(tmp_path):
    rates = {ALK: (1000, 1000, 0, 0, 0), DOR: RATES[DOR]}
    run = Run(tmp_path, rates=rates)
    start = run.write_rst(run.folder, 0, name="initial")

    def nothing(ds):
        for tracer in TRACERS:
            ds[tracer][:] = 0

    run.edit(start, nothing)
    assert _bad(run.check([*run.segments, start]), above=1e-6) == (set(), set())


def test_a_restart_at_start_that_cannot_be_read_takes_what_needs_it(run):
    def spoil(ds):
        ds[ALK][1, :, 1, 1] = np.nan

    run.edit(run.start_restart, spoil)
    result = run.check([run.segments[1], run.start_restart], start="2012-01-03")
    assert _bad(result) == (set(), {(4, ALK)})
    record = _found(result)[4, ALK]
    assert record.cause == FAULT and "not finite" in record.message


def test_a_missing_last_restart_is_not_passed_over(run):
    run.file(1, "rst").unlink()
    result = run.check()
    found = _found(result)
    day_2 = {(2, t) for t in TRACERS}
    assert set(found) == day_2 | {(None, "(all)")}
    assert {found[k].level for k in day_2} == {None}
    record = found[None, "(all)"]
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert "a restart is missing" in record.message
    assert "still going on" in record.message
    assert (None, "(all)") in _found(result, "exported_share")


def test_no_restart_after_start_though_the_run_went_on(run):
    run.file(1, "rst").unlink()
    result = run.check([run.segments[1], run.start_restart], start="2012-01-03")
    assert [(r.level, r.cause) for r in result.records] == [(UNEVALUATED, FAULT)] * 2


@pytest.mark.parametrize("open_sides", [("east", "west"), ("north", "south")])
def test_a_run_open_on_two_parallel_sides(run, open_sides):
    closed = [s for s in SIDES if s not in open_sides]

    def close(ds):
        return ds.drop_vars([v for v in ds.data_vars if v.split("_")[-1] in closed])

    for segment in (0, 1):
        run.edit(run.file(segment, "uscl"), close)
    result = run.check()
    # read, and what left through the closed sides is what is missing
    assert _bad(result)[1] == set()
    assert (4, ALK) in _bad(result)[0]


ALL_FILES = (None, "(all)")
DAY_2 = {(2, tracer) for tracer in TRACERS}


def _whole(result):
    """Return the message of the record that is about the whole run, a fault."""
    for check in ("closure", "exported_share"):
        record = _found(result, check)[ALL_FILES]
        assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    return _found(result)[ALL_FILES].message


def _from_day_2(run):
    return run.check([run.segments[1], run.start_restart], start="2012-01-03")


@pytest.mark.parametrize(
    "tracer, taken", [(DOR, set()), (ALK, {(4, ALK)})], ids=["unfed", "fed"]
)
def test_a_restart_at_start_without_a_tracer(run, tracer, taken):
    run.edit(run.start_restart, lambda ds: ds.drop_vars(tracer))
    result = _from_day_2(run)
    assert _bad(result, above=1e-6) == (set(), taken)
    record = _found(result)[4, tracer]
    assert f"has no {tracer}" in record.message
    if taken:
        assert record.cause == FAULT
    else:
        assert "taken to have held nothing" in record.message
        assert result.table.query("tracer == @tracer")["in_domain_at_start"].item() == 0


def _no_records(path):
    with xr.open_dataset(path, decode_times=False, mask_and_scale=False) as ds:
        empty = ds.isel(time=slice(0)).load()
    path.unlink()
    empty.to_netcdf(path, unlimited_dims=["time"])


@pytest.mark.parametrize(
    "spoil", [lambda p: p.write_bytes(b"no"), _no_records], ids=["damaged", "empty"]
)
@pytest.mark.parametrize(
    "stream, taken",
    [("rst", set()), ("cdrtrc", {(4, DIC), (4, DOR)}), ("uscl", DAY_4)],
)
def test_a_file_that_cannot_be_used_is_left_out_and_named(run, stream, taken, spoil):
    path = run.file(1, stream)
    spoil(path)
    result = run.check()
    judged = {k for k, r in _found(result).items() if r.level is None}
    there = DAY_2 if stream == "rst" else ALL
    assert judged == there - taken
    assert set(_found(result)) == there | {ALL_FILES}
    assert path.name in _whole(result)
    for key in taken:
        assert path.name in _found(result)[key].message


def test_a_file_that_nothing_needs_is_not_left_out_in_silence(run):
    extra = run.segments[0] / "output_uscl.20990101000000.nc"
    extra.write_bytes(b"no")
    result = run.check()
    assert _bad(result, above=1e-6) == (set(), {ALL_FILES})
    assert extra.name in _whole(result)


def test_an_export_file_of_another_domain_is_left_out(run):
    run.edit(run.file(1, "uscl"), lambda ds: ds.isel(eta_rho=slice(3)))
    result = run.check()
    assert _bad(result) == (set(), DAY_4 | {ALL_FILES})
    assert "another domain" in _whole(result)


def test_no_usable_file_of_a_stream(run):
    for segment in (0, 1):
        run.file(segment, "rst").write_bytes(b"no")
    result = run.check()
    assert [(r.level, r.cause) for r in result.records] == [(UNEVALUATED, FAULT)] * 2
    assert run.file(1, "rst").name in result.records[0].message


@pytest.mark.parametrize(
    "start, end, judged",
    [
        ("2012-01-01", "2012-01-07", ALL),
        ("2012-01-01", "2012-01-03", ALL),
        ("2012-01-05", "2012-01-07", set()),
    ],
    ids=["short", "beyond", "at the last restart"],
)
def test_a_run_that_has_not_reached_the_end_it_must(run, start, end, judged):
    result = run.check(start=start, end=end)
    assert set(_found(result)) == judged | {ALL_FILES}
    message = _whole(result)
    assert "2012-01-05T00:00:00" in message and f"{end}T00:00:00" in message
    assert NOT_DUE not in {r.cause for r in result.records}


def test_the_folder_of_the_segment_before_is_not_a_step_not_yet_due(run):
    result = run.check([run.segments[0]], start="2012-01-03", end="2012-01-05")
    assert [(r.level, r.cause) for r in result.records] == [(UNEVALUATED, FAULT)] * 2


def test_the_end_that_is_reached(run):
    result = run.check(end="2012-01-05")
    assert _bad(result, above=1e-6) == (set(), set())
    assert set(_found(result)) == ALL


@pytest.mark.parametrize("end", ["2012-01-01", "2011-12-31", "later"])
def test_an_end_that_is_not_after_start_is_an_error(run, end):
    with pytest.raises(ValueError, match="end"):
        run.check(end=end)


def _blank_record(run, record, names):
    def blank(ds):
        for name in names(ds):
            ds[name][record] = 0

    run.edit(run.file(1, "uscl"), blank)


@pytest.mark.parametrize(
    "record, names",
    [
        (0, lambda ds: [v for v in ds.data_vars if ds[v].ndim > 1]),
        (1, lambda ds: [v for v in ds.data_vars if v.endswith("_west")]),
    ],
    ids=["the first of a segment checked alone", "one side"],
)
def test_a_record_with_no_thickness_was_not_written(run, record, names):
    _blank_record(run, record, names)
    result = _from_day_2(run)
    assert _bad(result) == (set(), DAY_4)
    assert "not written" in _found(result)[4, ALK].message


@pytest.mark.parametrize("value", [np.nan, 9.96921e36])
@pytest.mark.parametrize("point", [0, 2], ids=["corner", "face"])
def test_one_thickness_that_is_not_usable_takes_the_record(run, value, point):
    def spoil(ds):
        ds["h_east"][1, 0, point] = value

    run.edit(run.file(1, "uscl"), spoil)
    assert _bad(run.check()) == (set(), DAY_4)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_a_side_with_no_thickness_above_0_takes_the_record(run, value):
    def spoil(ds):
        ds["h_east"][1] = value

    run.edit(run.file(1, "uscl"), spoil)
    result = run.check()
    assert _bad(result) == (set(), DAY_4)
    assert "nowhere above 0" in _found(result)[4, ALK].message


def test_land_of_no_depth_on_a_side_is_not_a_record_unwritten(run):
    def land(ds):
        ds["h_east"][:, :, [0, 2]] = 0

    for segment in (0, 1):
        run.edit(run.file(segment, "uscl"), land)
    assert _bad(run.check(), above=1e-6) == (set(), set())


def test_fluxes_of_a_side_without_its_thickness(run):
    run.edit(run.file(1, "uscl"), lambda ds: ds.drop_vars("h_east"))
    result = run.check()
    assert _bad(result) == (set(), DAY_4 | {ALL_FILES})
    assert "h_east" in _found(result)[4, ALK].message


def test_no_export_with_the_thickness_written_is_a_true_zero(run):
    _blank_record(run, 1, lambda ds: [v for v in ds.data_vars if "_add_" in v])
    assert _bad(run.check())[1] == set()


def test_the_dic_of_a_pair_is_not_0_after_it_has_exchanged_gas(run):
    def blank(ds):
        ds[DIC][1] = 0

    run.edit(run.file(1, "rst"), blank)
    result = run.check()
    assert _bad(result) == (set(), {(4, DIC)})
    assert "gas exchange" in _found(result)[4, DIC].message


def test_the_restart_at_start_is_held_to_the_gas_before_it(run):
    def blank(ds):
        ds[DIC][1] = 0

    run.edit(run.file(0, "rst"), blank)
    result = run.check(start="2012-01-03")
    assert _bad(result) == (set(), {(4, DIC)})
    assert "gas exchange" in _found(result)[4, DIC].message


def test_without_export_files_the_residual_is_given_as_a_number(run):
    for segment in (0, 1):
        run.file(segment, "uscl").unlink()
    record = _found(run.check())[4, ALK]
    assert record.value is None and "no closure is claimed" in record.message
    mol, share = re.search(
        r"residual.* is (\S+) mol, (\S+) of", record.message
    ).groups()
    assert float(mol) == pytest.approx(_exported(ALK, 4 * DAY), rel=1e-3)
    amount = _added(TIMES, RATES[ALK], 0, 4 * DAY)
    assert float(share) == pytest.approx(float(mol) / amount, rel=1e-2)


@pytest.mark.parametrize("flaw", ["one record", "wide spacing"])
@pytest.mark.parametrize("flawed_first", [True, False])
@pytest.mark.parametrize("which", ["start", "end"])
def test_a_whole_restart_is_preferred_to_a_broken_one_of_its_time(
    run, which, flawed_first, flaw
):
    sound = run.start_restart if which == "start" else run.file(1, "rst")
    other = run.write_rst(run.folder, (2 if which == "start" else 4) * DAY, name="x")

    def spoil(ds):
        for tracer in TRACERS:
            ds[tracer][:] = 0
        if flaw == "one record":
            return ds.isel(time=[1])
        ds["ocean_time"][0] = ds["ocean_time"][0] - DT

    run.edit(other, spoil)
    first = run.segments[0] if which == "start" else run.start_restart
    files = [sound, other][:: -1 if flawed_first else 1]
    rest = [s for s in run.segments if sound.parent != s]
    rest = [*rest, *(p for p in sound.parent.glob("*.nc") if "_rst." not in p.name)]
    if which == "start":
        rest = [run.segments[1]]
    else:
        rest = [first, run.segments[0]]
        rest += [run.file(1, "cdrtrc"), run.file(1, "uscl")]
    result = run.check(
        [*rest, *files], start="2012-01-03" if which == "start" else "2012-01-01"
    )
    assert _bad(result, above=1e-6) == (set(), set())


@pytest.mark.parametrize("zeros_first", [True, False])
@pytest.mark.parametrize("which", ["start", "end"])
def test_of_two_whole_restarts_of_a_time_the_first_named_is_read(
    run, zeros_first, which
):
    sound = run.start_restart if which == "start" else run.file(1, "rst")
    other = run.write_rst(run.folder, (2 if which == "start" else 4) * DAY, name="x")

    def blank(ds):
        for tracer in TRACERS:
            ds[tracer][:] = 0

    run.edit(other, blank)
    files = [other, sound] if zeros_first else [sound, other]
    if which == "start":
        rest, start = [run.segments[1]], "2012-01-03"
    else:
        rest = [run.segments[0], run.file(1, "cdrtrc"), run.file(1, "uscl")]
        start = "2012-01-01"
    result = run.check([*rest, *files], start=start)
    assert bool(_bad(result)[1]) == zeros_first


def test_a_depth_integral_that_returns_to_0_gives_its_record_away(run):
    for segment in (0, 1):

        def integrals(ds, segment=segment):
            for name in ("FG_CDR_OAE_DIC1", "FG_CDR_DOR_DIC1"):
                ds[name][:] = 0
            values = np.ones((2, *SHAPE), "float32")
            if segment == 1:
                values[1] = 0
            ds[f"int_z_{ALK}"] = (("time", "eta_rho", "xi_rho"), values)

        run.edit(run.file(segment, "cdrtrc"), integrals)
    unevaluated = _bad(run.check())[1]
    assert unevaluated == {(4, DIC), (4, DOR)}


@pytest.mark.parametrize("tracer", [ALK, DIC])
def test_a_release_in_the_last_step_only_is_not_yet_held_to_the_restart(
    tmp_path, tracer
):
    times = (0.0, 4 - DT / DAY, 5.0, 6.0, 10.0)
    run = Run(tmp_path, times=times)
    for segment in (0, 1):

        def no_gas(ds):
            for name in ("FG_CDR_OAE_DIC1", "FG_CDR_DOR_DIC1"):
                ds[name][:] = 0

        run.edit(run.file(segment, "cdrtrc"), no_gas)

    def blank(ds):
        ds[ALK][1] = 0
        ds[DIC][1] = 0

    run.edit(run.file(1, "rst"), blank)
    result = run.check()
    assert _found(result)[4, tracer].level is None


def test_a_forcing_that_begins_after_start_is_not_the_runs(run):
    run.write_forcing(times=(0.5, 1.0, 2.0, 3.0, 10.0))
    result = run.check()
    assert result.records[0].cause == FAULT
    assert "covers" in result.records[0].message


def test_no_residual_is_given_from_a_term_that_is_not_sound(run):
    def blank(ds):
        ds[ALK][1] = 0

    for segment in (0, 1):
        run.file(segment, "uscl").unlink()
    run.edit(run.file(1, "rst"), blank)
    message = _found(run.check())[4, ALK].message
    assert "not written" in message and "the residual," not in message


def test_a_restart_left_out_is_named_where_it_is_missed(run):
    run.start_restart.write_bytes(b"no")
    result = _from_day_2(run)
    assert run.start_restart.name in _found(result)[4, ALK].message


def test_export_files_that_are_all_left_out_are_named(run):
    for segment in (0, 1):
        run.file(segment, "uscl").write_bytes(b"no")
    message = _found(run.check())[4, ALK].message
    assert "no closure is claimed" in message
    assert run.file(1, "uscl").name in message


def test_no_file_that_can_be_used(run):
    for segment in (0, 1):
        for path in run.segments[segment].glob("*.nc"):
            path.write_bytes(b"no")
    result = run.check()
    assert [(r.level, r.cause) for r in result.records] == [(UNEVALUATED, FAULT)] * 2
    assert "no file can be used" in result.records[0].message


def test_a_file_left_out_is_not_hidden_by_a_step_not_yet_due(run):
    extra = run.segments[0] / "output_uscl.20990101000000.nc"
    extra.write_bytes(b"no")
    result = run.check(start="2012-01-05")
    assert [(r.level, r.cause) for r in result.records] == [(UNEVALUATED, FAULT)] * 2
    assert extra.name in result.records[0].message


def test_an_end_given_is_never_not_yet_due(run):
    result = run.check(start="2012-01-04 23:59:59", end="2012-01-05")
    assert {r.cause for r in result.records} == {FAULT}


def test_no_restart_names_the_end_it_must_reach(run):
    for segment in (0, 1):
        run.file(segment, "rst").unlink()
    message = run.check(end="2012-01-05").records[0].message
    assert "no restart" in message and "2012-01-05T00:00:00" in message


def test_the_gas_of_the_window_that_ends_at_the_restart_counts(run):
    for segment in (0, 1):

        def late(ds, segment=segment):
            ds[f"FG_{DIC}"][: 2 if segment == 0 else 1] = 0

        run.edit(run.file(segment, "cdrtrc"), late)

    def blank(ds):
        ds[DIC][1] = 0

    run.edit(run.file(1, "rst"), blank)
    assert "gas exchange" in _found(run.check())[4, DIC].message


def _without_west(run, segment):
    run.edit(
        run.file(segment, "uscl"),
        lambda ds: ds.drop_vars([v for v in ds.data_vars if v.endswith("_west")]),
    )


@pytest.mark.parametrize("segment", [0, 1])
def test_files_of_one_run_that_differ_in_their_open_sides(run, segment):
    _without_west(run, segment)
    result = run.check()
    message = _whole(result)
    assert run.file(segment, "uscl").name in message
    assert "h_west" in message and "other _uscl files" in message


def test_open_sides_are_compared_over_the_files_the_budget_uses(run):
    _without_west(run, 0)
    result = run.check(start="2012-01-03")
    assert _bad(result, above=1e-6) == (set(), set())


def test_the_files_may_be_given_in_any_order(run):
    result = run.check(run.segments[::-1])
    assert _bad(result, above=1e-6) == (set(), set())
    assert set(_found(result)) == ALL


def test_a_thickness_that_cannot_be_read_takes_the_record(run):
    path = run.file(1, "uscl")
    with xr.open_dataset(path, decode_times=False) as ds:
        out = ds.load()
    path.unlink()
    out["h_east"][:] = 1234.5
    out.to_netcdf(
        path, unlimited_dims=["time"], encoding={"h_east": {"fletcher32": True}}
    )
    raw = bytearray(path.read_bytes())
    at = raw.index(np.float64(1234.5).tobytes())
    raw[at] ^= 0xFF  # the checksum of the chunk no longer fits
    path.write_bytes(bytes(raw))
    result = run.check()
    assert _bad(result) == (set(), DAY_4)


def test_the_residual_takes_off_what_the_domain_held_at_start(run):
    run.file(1, "uscl").unlink()
    message = _found(_from_day_2(run))[4, ALK].message
    mol = re.search(r"residual.* is (\S+) mol", message).group(1)
    left = _exported(ALK, 4 * DAY) - _exported(ALK, 2 * DAY)
    assert float(mol) == pytest.approx(left, rel=1e-2)
