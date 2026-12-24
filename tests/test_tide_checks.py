"""Tides at gauges: ``tides_at_gauges`` and ``gauge_list``.

The model runs here are small made-up hourly files written the way the GPU model writes its
history: ``zeta`` with no units, no global ``type``, a fill value nothing declares, and no
grid. Their tide is made the way a tidal forcing file makes it: the astronomical argument
and the nodal factors of one date (2000-01-01), then a constant rate. Those numbers are
pyFES's, which the fit uses too; one test takes them from roms-tools instead. Two gauges
have made-up constants: at ``north`` the tide is semidiurnal and at ``south`` diurnal.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math

import matplotlib

matplotlib.use("Agg")

import netCDF4
import numpy as np
import pytest
import yaml

pyfes = pytest.importorskip("pyfes")

from ocean_metrics import build, limits, sources, tide_checks  # noqa: E402
from ocean_metrics.checks import (  # noqa: E402
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    judge,
    verdict,
)
from ocean_metrics.suites.run import run_suite  # noqa: E402
from ocean_metrics.tide_checks import gauge_list, tides_at_gauges  # noqa: E402

HOUR = np.timedelta64(1, "h")
T0 = np.datetime64("2000-01-01T00:00:00")
BEGIN = np.datetime64("2012-01-01T00:00:00")
FILL = 9.969209968386869e36
NAMES = ["M2", "S2", "N2", "K1", "O1", "K2", "P1"]
JUDGED = ["M2", "S2", "K1", "O1"]
#: amplitude in cm, Greenwich phase lag in degrees
NORTH = {
    "M2": (100.0, 200.0),
    "S2": (30.0, 240.0),
    "N2": (20.0, 170.0),
    "K1": (10.0, 50.0),
    "O1": (8.0, 20.0),
    "K2": (8.0, 235.0),
    "P1": (3.0, 45.0),
}
SOUTH = {
    "M2": (10.0, 80.0),
    "S2": (4.0, 120.0),
    "N2": (2.0, 50.0),
    "K1": (50.0, 150.0),
    "O1": (30.0, 110.0),
    "K2": (1.0, 115.0),
    "P1": (15.0, 145.0),
}
#: rho cells (row, column) of the two gauges
NORTH_CELL, SOUTH_CELL = (6, 2), (2, 7)
NY, NX = 9, 10
LON, LAT = np.meshgrid(10.0 + 0.1 * np.arange(NX), 0.1 * np.arange(NY))
RULE = {"judge_within_km": 15, "report_within_km": 25, "apart_km": 10}
SETTINGS = {
    **RULE,
    "tides_from": "2012-01-01",
    "spin_up_hours": 48,
    "min_days": 29,
    "min_share": 0.95,
    "judged": JUDGED,
    "judged_ratios": ["M2"],
    "reported": ["N2"],
    "units": "m",
}


def tide(times, constants, *, true_dates=False, scale=None):
    """Return the sea level, m, of ``constants`` (cm, degrees) at ``times``.

    As a forcing file gives it: ``f`` and ``V + u`` of 2000-01-01, then a constant rate;
    or, with ``true_dates``, pyFES's own at every time.
    """
    table = pyfes.wave_table_factory(pyfes.DARWIN, list(constants))
    if true_dates:
        f, vu = table.compute_nodal_modulations(times.astype("datetime64[us]"))
    else:
        f, vu = table.compute_nodal_modulations(np.array([T0], "datetime64[us]"))
    h = np.zeros(times.size)
    for k, name in enumerate(table.constituents):
        a, g = constants[name]
        a *= (scale or {}).get(name, 1.0)
        argument = vu[k] - np.radians(g)
        if not true_dates:
            argument = argument + table[name].frequency() * ((times - T0) / HOUR)
        h += 0.01 * a * f[k] * np.cos(argument)
    return h


def write_grid(path, land=((0, 0), (8, 9))):
    mask = np.ones((NY, NX))
    for cell in land:
        mask[cell] = 0.0
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("eta_rho", NY)
        nc.createDimension("xi_rho", NX)
        nc.createDimension("s_rho", 2)
        nc.hc, nc.theta_s, nc.theta_b = 20.0, 5.0, 2.0
        for name in ("sigma_r", "Cs_r"):
            nc.createVariable(name, "f8", ("s_rho",))[:] = [-0.75, -0.25]
        for name, value in {
            "lon_rho": LON,
            "lat_rho": LAT,
            "mask_rho": mask,
            "h": 10.0 + np.arange(NY * NX).reshape(NY, NX),
            "angle": np.zeros((NY, NX)),
        }.items():
            nc.createVariable(name, "f8", ("eta_rho", "xi_rho"))[:] = value
    return path


def write_his(path, times, zeta, *, units=None, window=None):
    """Write hourly ``zeta`` (time, cell) as the GPU model does.

    ``window`` is the length in hours of a mean over each record, whose stamp is its end.
    """
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("eta_rho", NY)
        nc.createDimension("xi_rho", NX)
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        seconds = (times - T0) / np.timedelta64(1, "s")
        t[:] = seconds
        z = nc.createVariable("zeta", "f4", ("time", "eta_rho", "xi_rho"))
        if units is not None:
            z.units = units
        z[:] = zeta
        if window is not None:
            for name, value in (
                ("avg_begin_time", seconds - 3600 * window),
                ("avg_end_time", seconds),
            ):
                nc.createVariable(name, "f8", ("time",))[:] = value
    return path


def field(times, north=NORTH, south=SOUTH, **kw):
    """Return ``zeta``: the tide of ``north`` in the upper rows, of ``south`` below."""
    zeta = np.zeros((times.size, NY, NX))
    zeta[:, 4:] = tide(times, north, **kw)[:, None, None]
    zeta[:, :4] = tide(times, south, **kw)[:, None, None]
    return zeta


def hours(n, start=BEGIN):
    return start + np.arange(n) * HOUR


def gauge(name_, constants_, cell, **kw):
    out = {
        "name": name_,
        "lon": float(LON[cell]) + 0.01,
        "lat": float(LAT[cell]),
        "region": "upper" if cell[0] >= 4 else "lower",
        "use": "judge",
        "type": "Coastal",
        "observations": 1000,
        "constants": {k: list(v) for k, v in constants_.items()},
    }
    out.update(kw)
    return {k: v for k, v in out.items() if v is not None}


def two_gauges(**north):
    return [
        gauge("north", NORTH, NORTH_CELL, **north),
        gauge("south", SOUTH, SOUTH_CELL),
    ]


@pytest.fixture
def gauges(tmp_path):
    """Return ``write(list, units) -> path`` of a gauge file."""
    counter = itertools.count()

    def write(listed=None, units="cm", **top):
        path = tmp_path / f"gauges{next(counter)}.yaml"
        raw = {"units": units, "source": "made up", "gauges": listed or two_gauges()}
        path.write_text(yaml.safe_dump({**raw, **top}))
        return str(path)

    return write


@pytest.fixture
def register(tmp_path, isolated_catalogs):
    """Return ``add(paths) -> source``, the files as one source with every record."""
    counter = itertools.count()

    def add(paths, **entry):
        name = f"his{next(counter)}"
        grid = write_grid(tmp_path / "grid.nc")
        ref = build.make_kerchunk(
            paths, tmp_path / f"{name}.json", grid=grid, keep="all"
        )
        cat = build.new_catalog(title="tides")
        build.add_source(cat, name, str(ref), **entry)
        build.save(cat, isolated_catalogs / f"c{name}.yaml")
        sources.read.cache_clear()
        return f"c{name}:{name}"

    yield add
    sources.read.cache_clear()


@pytest.fixture
def run(tmp_path, register):
    """Return ``build(times, zeta) -> source`` of a run in one file."""
    counter = itertools.count()

    def build_run(times=None, zeta=None, **kw):
        times = hours(35 * 24) if times is None else times
        zeta = field(times) if zeta is None else zeta
        return register(
            [write_his(tmp_path / f"h{next(counter)}.nc", times, zeta, **kw)]
        )

    return build_run


def check(source, path, **kw):
    settings = {k: v for k, v in {**SETTINGS, **kw}.items() if v is not None}
    return tides_at_gauges(source, path, **settings)


def by_id(result):
    out = {r.id: r for r in result.records}
    assert len(out) == len(result.records)
    return out


def lag(a, b):
    return (a - b + 180) % 360 - 180


SITE_LIMITS = """
checks:
  tide.judged_gauges:
    stop: {below: 2}
    basis: "made up"
  tide.pooled_error:
    stop: {above: 0.30}
    basis: "made up"
  tide.pooled_amplitude_ratio.M2:
    stop: {below: 0.80, above: 1.20}
    basis: "made up"
  tide.region_error.upper: &error
    report: {above: 0.30}
    basis: "made up"
  tide.region_amplitude_ratio.upper.M2: &ratio
    report: {below: 0.80, above: 1.20}
    basis: "made up"
  tide.region_error.lower: *error
  tide.region_amplitude_ratio.lower.M2: *ratio
"""


@pytest.fixture
def judged(tmp_path):
    """Return ``judge(result) -> (verdict, records by id)`` by the limits above.

    ``count`` is the least number of judged gauges.
    """
    path = tmp_path / "limits.yaml"

    def apply(result, count=2):
        path.write_text(SITE_LIMITS.replace("below: 2}", f"below: {count}}}"))
        records = [judge(r, limits.load(path)) for r in result.records]
        return verdict(records), {r.id: r for r in records}

    return apply


# -- the acceptance test: a tide of known constants ------------------------------------


def test_a_right_tide_gives_back_its_constants_and_passes(run, gauges, judged):
    result = check(run(), gauges())
    table = result.table.set_index("constituent", append=True)
    for name, constants in (("north", NORTH), ("south", SOUTH)):
        for k in [*JUDGED, "N2"]:
            row = table.loc[(name, k)]
            a, g = constants[k]
            assert row.model_cm == pytest.approx(a, abs=max(0.02 * a, 0.5) / 10)
            assert abs(lag(row.model_deg, g)) < 0.2
    level, records = judged(result)
    assert level == "info"  # the worst of pass and info
    assert records["tide.pooled_error"].level == "pass"
    assert records["tide.pooled_error"].value < 0.005
    assert "2 of 2 judged gauge(s)" in records["tide.pooled_error"].message
    assert "K2 inferred from S2, P1 inferred from K1" in result.records[0].message
    assert "nodal factors of 2000-01-01" in result.records[0].message


#: What roms-tools 3 puts in a tidal forcing file with the reference date 2000-01-01, by
#: constituent: the frequency (rad/s), the amplitude factor, and the argument on that date
#: (degrees). None of it is from pyFES.
FORCING = {
    "M2": (0.0001405189, 1.0217, 134.69),
    "S2": (0.0001454441, 1.0, 359.94),
    "N2": (0.0001378797, 1.0217, 6.30),
    "K2": (0.0001458423, 0.8550, 184.52),
    "K1": (7.292117e-05, 0.9434, 2.22),
    "O1": (6.759774e-05, 0.9076, 136.55),
    "P1": (7.252295e-05, 1.0, 350.09),
}


def test_a_tide_forced_by_roms_tools_gives_back_its_constants(run, gauges, judged):
    """The tolerance is 2 % or 0.5 cm, whichever is larger, and 2 degrees from 5 cm on."""
    times = hours(35 * 24)
    seconds = (times - T0) / np.timedelta64(1, "s")
    zeta = np.zeros((times.size, NY, NX))
    for rows, constants in ((slice(4, None), NORTH), (slice(0, 4), SOUTH)):
        for k, (rate, factor, at_t0) in FORCING.items():
            a, g = constants[k]
            wave = np.cos(rate * seconds + np.radians(at_t0 - g))
            zeta[:, rows] += (0.01 * a * factor * wave)[:, None, None]
    result = check(run(times, zeta), gauges())
    table = result.table.set_index("constituent", append=True)
    for name, constants in (("north", NORTH), ("south", SOUTH)):
        for k in [*JUDGED, "N2"]:
            row, (a, g) = table.loc[(name, k)], constants[k]
            assert row.model_cm == pytest.approx(a, abs=max(0.02 * a, 0.5))
            if a >= 5:
                assert abs(lag(row.model_deg, g)) < 2
    _, records = judged(result)
    assert records["tide.pooled_error"].value < 0.01
    assert records["tide.pooled_error"].level == "pass"


@pytest.mark.parametrize("small", [True, False])
def test_nodal_factors_of_the_true_date_show_as_their_difference(run, gauges, small):
    """The forcing's date is in the fit, the record's own in the series.

    With no K2 and P1 the constants move by exactly what the factors differ by, the phase
    lag against ``u``. With them S2 and K1 move by a mix of theirs and their neighbor's,
    and K2's own difference, 8.5 %, reaches M2 too. A least-squares fit written apart from
    the package gives the same numbers.
    """
    times = hours(35 * 24)
    without = {"K2": (0.0, 0.0), "P1": (0.0, 0.0)} if small else {}
    north, south = {**NORTH, **without}, {**SOUTH, **without}
    zeta = field(times, north, south, true_dates=True)
    listed = [gauge("north", north, NORTH_CELL), gauge("south", south, SOUTH_CELL)]
    result = check(run(times, zeta), gauges(listed))
    table = result.table.set_index("constituent", append=True).loc["south"]
    moved = {k: lag(table.model_deg[k], south[k][1]) for k in JUDGED}
    grown = {k: 100 * (table.model_cm[k] / south[k][0] - 1) for k in JUDGED}
    assert moved["O1"] == pytest.approx(21.0, abs=0.3)
    assert grown["O1"] == pytest.approx(6.2, abs=0.4)
    assert moved["M2"] == pytest.approx(-3.8, abs=0.1)
    assert grown["M2"] == pytest.approx(-1.0 if small else -1.2, abs=0.1)
    k1, k1_size, s2 = (-16.7, 3.7, 0.0) if small else (-13.8, -1.8, 3.1)
    assert moved["K1"] == pytest.approx(k1, abs=0.3)
    assert grown["K1"] == pytest.approx(k1_size, abs=0.4)
    assert moved["S2"] == pytest.approx(s2, abs=0.3)

    records = by_id(result)
    assert records["tide.region_error.lower"].value > 0.25
    true = records["tide.pooled_error_true_dates"]
    assert true.level == "info"
    assert true.value < 0.005
    assert "O1 -21.1 deg and +6.2 %" in true.message
    assert "K1 +16.7 deg and +3.7 %" in true.message
    assert "M2 +3.8 deg and -1.0 %" in true.message


def test_the_true_date_differences_are_reported_beside_a_right_tide(run, gauges):
    records = by_id(check(run(), gauges()))
    assert records["tide.pooled_error"].value < 0.005
    # the same factors, the other way round
    assert 0.1 < records["tide.pooled_error_true_dates"].value < 0.4


def test_nodal_date_overrides_the_reference_date(run, gauges):
    times = hours(35 * 24)
    source = run(times, field(times, true_dates=True))
    assert by_id(check(source, gauges()))["tide.pooled_error"].value > 0.08
    middle = by_id(check(source, gauges(), nodal_date="2012-01-19"))
    assert middle["tide.pooled_error"].value < 0.005
    assert "nodal factors of 2012-01-19" in middle["tide.pooled_error"].message


def out_of_limits(records):
    return {k: r.level for k, r in records.items() if r.level in ("report", "stop")}


def test_m2_a_third_too_weak_fails_on_its_ratio_and_passes_the_error(
    run, gauges, judged
):
    """``E`` alone would pass it: a false M2 is only M2's share of all the tides."""
    times = hours(35 * 24)
    zeta = field(times, scale={"M2": 0.7})
    level, records = judged(check(run(times, zeta), gauges()))
    assert level == "stop"
    assert out_of_limits(records) == {
        "tide.pooled_amplitude_ratio.M2": "stop",
        "tide.region_amplitude_ratio.upper.M2": "report",
        "tide.region_amplitude_ratio.lower.M2": "report",
    }
    failed = records["tide.pooled_amplitude_ratio.M2"]
    assert failed.value == pytest.approx(0.7, abs=1e-3)
    assert "M2 amplitude, model over observed: 0.70" in failed.message
    every = [NORTH[k][0] for k in JUDGED] + [SOUTH[k][0] for k in JUDGED]
    false = 0.3 * math.hypot(NORTH["M2"][0], SOUTH["M2"][0])
    error = records["tide.pooled_error"]
    assert error.level == "pass"
    assert error.value == pytest.approx(false / math.hypot(*every), abs=2e-3)


def test_every_tide_a_third_too_weak_fails_on_the_error_and_on_the_ratio(
    run, gauges, judged
):
    times = hours(35 * 24)
    zeta = field(times, scale=dict.fromkeys(NAMES, 0.65))
    level, records = judged(check(run(times, zeta), gauges()))
    assert level == "stop"
    assert records["tide.pooled_error"].level == "stop"
    assert records["tide.pooled_error"].value == pytest.approx(0.35, abs=2e-3)
    assert records["tide.pooled_amplitude_ratio.M2"].level == "stop"
    assert records["tide.pooled_amplitude_ratio.M2"].value == pytest.approx(
        0.65, abs=1e-3
    )


def test_every_tide_20_degrees_late_fails_on_the_error_and_passes_the_ratio(
    run, gauges, judged
):
    times = hours(35 * 24)
    late = [
        {k: (a, g + 20) for k, (a, g) in constants.items()}
        for constants in (NORTH, SOUTH)
    ]
    level, records = judged(check(run(times, field(times, *late)), gauges()))
    assert level == "stop"
    assert out_of_limits(records) == {
        "tide.pooled_error": "stop",
        "tide.region_error.upper": "report",
        "tide.region_error.lower": "report",
    }
    # the chord of 20 degrees
    expected = 2 * math.sin(math.radians(10))
    assert records["tide.pooled_error"].value == pytest.approx(expected, abs=2e-3)
    ratio = records["tide.pooled_amplitude_ratio.M2"]
    assert ratio.level == "pass"
    assert ratio.value == pytest.approx(1.0, abs=1e-3)
    assert "phase lag, model minus observed: +20.0 deg" in ratio.message


@pytest.mark.parametrize("wrong", ["scaled", "late"])
def test_k2_and_p1_left_right_change_the_error_a_little(run, gauges, judged, wrong):
    """The four judged tides wrong and K2 and P1 right: S2 and K1 take up the rest."""
    times = hours(35 * 24)
    if wrong == "scaled":
        zeta = field(times, scale=dict.fromkeys(JUDGED, 0.65))
    else:
        zeta = field(
            times,
            *(
                {k: (a, g + 20 * (k in JUDGED)) for k, (a, g) in constants.items()}
                for constants in (NORTH, SOUTH)
            ),
        )
    _, records = judged(check(run(times, zeta), gauges()))
    error = records["tide.pooled_error"]
    assert error.level == "stop"
    assert error.value == pytest.approx(0.35, abs=0.03)
    ratio = records["tide.pooled_amplitude_ratio.M2"].level
    assert ratio == ("stop" if wrong == "scaled" else "pass")


def test_a_judged_ratio_without_a_limit_is_not_a_pass(run, gauges, tmp_path):
    path = tmp_path / "one.yaml"
    path.write_text('checks: {tide.pooled_error: {stop: {above: 0.3}, basis: "x"}}')
    records = [judge(r, limits.load(path)) for r in check(run(), gauges()).records]
    found = {r.id: r.level for r in records}
    assert found["tide.judged_gauges"] == UNEVALUATED
    assert found["tide.pooled_error"] == "pass"
    assert found["tide.pooled_amplitude_ratio.M2"] == UNEVALUATED
    assert found["tide.pooled_amplitude_ratio.S2"] == "info"
    assert verdict(records) == UNEVALUATED


def test_one_hour_late_stops_and_no_tide_is_an_error_of_one(run, gauges, judged):
    times = hours(35 * 24)
    late = run(times, field(times - HOUR))
    level, records = judged(check(late, gauges()))
    assert records["tide.region_error.upper"].value == pytest.approx(0.49, abs=0.03)
    assert level == "stop"
    result = check(run(times, np.zeros((times.size, NY, NX))), gauges())
    _, records = judged(result)
    assert records["tide.pooled_error"].value == pytest.approx(1.0)
    assert records["tide.pooled_error"].level == "stop"
    title = result.figures["gauges"]().get_suptitle()
    assert title == "All judged gauges: E 1.00, M2 amplitude ratio 0.00"


def test_long_records_fit_k2_and_p1_and_short_ones_infer_them(run, gauges):
    """Wrong K2 and P1 constants in the file mislead a short record and not a long one."""
    wrong = {"K2": (30.0, 60.0), "P1": (10.0, 230.0)}
    listed = [gauge("north", {**NORTH, **wrong}, NORTH_CELL)]
    short = by_id(check(run(), gauges(listed)))["tide.pooled_error"]
    assert short.value > 0.05
    assert "inferred" in short.message
    long = by_id(check(run(hours(190 * 24)), gauges(listed)))["tide.pooled_error"]
    assert long.value < 0.005
    assert "inferred" not in long.message


# -- the record --------------------------------------------------------------------------


@pytest.mark.parametrize("enough", [True, False])
def test_the_shortest_record_is_min_days_of_hours(run, gauges, judged, enough):
    # 48 hours left out, then 29 days: 696 hourly values
    result = check(run(hours(48 + 696 - (not enough))), gauges())
    level, records = judged(result)
    pooled = records["tide.pooled_error"]
    if enough:
        assert pooled.level == "pass"
        assert "696 of 696 hours" in pooled.message
        return
    assert level == UNEVALUATED
    assert {r.level for r in records.values()} == {UNEVALUATED, "pass"}
    assert {r.id for r in result.records if r.level == UNEVALUATED} == {
        "tide.pooled_error",
        "tide.pooled_amplitude_ratio.M2",
        "tide.without_largest_error",
        "tide.without_largest_amplitude_ratio.M2",
        "tide.region_error.upper",
        "tide.region_amplitude_ratio.upper.M2",
        "tide.region_error.lower",
        "tide.region_amplitude_ratio.lower.M2",
    }
    assert pooled.cause == NOT_DUE
    assert pooled.value is None
    assert result.table is None


def test_records_need_not_be_exactly_on_the_hour(run, gauges):
    """A time step that does not divide the hour puts them up to one step off it."""
    times = hours(35 * 24)
    off = times + np.tile([0, 240, -240, 90, -60], times.size)[: times.size].astype(
        "timedelta64[s]"
    )
    pooled = check(run(off, field(off)), gauges()).records[0]
    assert pooled.value < 0.005
    assert "792 of 792 hours" in pooled.message


def test_half_hourly_records_are_two_to_an_hour(run, gauges):
    times = BEGIN + np.arange(35 * 48) * np.timedelta64(30, "m")
    pooled = check(run(times), gauges()).records[0]
    assert pooled.value < 0.005
    assert "792 of 792 hours" in pooled.message
    short = check(run(times[: 2 * (48 + 695)]), gauges()).records[0]
    assert short.cause == NOT_DUE


def test_records_out_of_order_are_put_in_order(tmp_path, register, gauges):
    times = hours(35 * 24)
    zeta, late = field(times), 20 * 24
    paths = [
        write_his(tmp_path / "a.nc", times[late:], zeta[late:]),
        write_his(tmp_path / "b.nc", times[:late], zeta[:late]),
    ]
    pooled = check(register(paths), gauges()).records[0]
    assert pooled.value < 0.005
    assert "792 of 792 hours" in pooled.message


def test_a_record_with_no_time_raises(run, gauges, monkeypatch):
    source, opened = run(), tide_checks.open_run

    def broken(name):
        found = opened(name)
        times = found.ds["time"].values.copy()
        times[7] = np.datetime64("NaT")
        return dataclasses.replace(found, ds=found.ds.assign_coords(time=times))

    monkeypatch.setattr(tide_checks, "open_run", broken)
    with pytest.raises(ValueError, match="no valid time"):
        check(source, gauges())


def test_a_run_that_has_only_spun_up_is_not_yet_due(run, gauges):
    pooled = by_id(check(run(hours(48)), gauges()))["tide.pooled_error"]
    assert pooled.level == UNEVALUATED
    assert pooled.cause == NOT_DUE


@pytest.mark.parametrize(
    ("lost", "fault"), [(range(300, 330), False), (range(300, 345), True)]
)
def test_gaps_up_to_the_share_are_allowed(run, gauges, lost, fault):
    times = np.delete(hours(35 * 24), lost)  # of 792 hours, 30 or 45
    pooled = by_id(check(run(times), gauges()))["tide.pooled_error"]
    if not fault:
        assert pooled.value < 0.005
        assert "762 of 792 hours" in pooled.message
        return
    assert pooled.level == UNEVALUATED
    assert pooled.cause == FAULT
    assert "747 of the 792 hours" in pooled.message


def test_a_gap_is_a_fault_also_in_a_record_that_is_too_short(run, gauges):
    times = np.delete(hours(20 * 24), range(200, 300))
    pooled = by_id(check(run(times), gauges()))["tide.pooled_error"]
    assert pooled.cause == FAULT


def test_output_that_begins_late_is_a_fault_unless_start_says_so(run, gauges):
    source = run(hours(35 * 24, BEGIN + 240 * HOUR))
    pooled = by_id(check(source, gauges()))["tide.pooled_error"]
    assert pooled.cause == FAULT
    assert "begins later than start" in pooled.message
    pooled = by_id(check(source, gauges(), start="2012-01-11"))["tide.pooled_error"]
    assert pooled.value < 0.005


def test_a_run_that_does_not_reach_end_is_a_fault(run, gauges):
    source = run(hours(40 * 24))
    pooled = by_id(check(source, gauges(), end="2012-03-01"))["tide.pooled_error"]
    assert pooled.level == UNEVALUATED
    assert pooled.cause == FAULT
    assert "stopped early" in pooled.message
    pooled = by_id(check(source, gauges(), end="2012-02-05"))["tide.pooled_error"]
    assert "792 of 792 hours, 2012-01-03T00:00:00 to 2012-02-04T23:00:00" in (
        pooled.message
    )


def two_months(tmp_path, change=0.0):
    """Write a run in two segments that both write 2012-01-21T00:00, and return the files.

    As the model does, the first segment's last file holds that record alone.
    """
    times = hours(35 * 24 + 1)
    zeta = field(times).astype("f4")
    seam = 20 * 24
    again = zeta[seam:].copy()
    again[0, 4:] += change  # the cells of the north gauge
    return [
        write_his(tmp_path / "a1.nc", times[:seam], zeta[:seam]),
        write_his(tmp_path / "a2.nc", times[seam : seam + 1], zeta[seam : seam + 1]),
        write_his(tmp_path / "b1.nc", times[seam:], again),
    ]


def test_a_record_written_twice_counts_once_if_the_copies_agree(
    tmp_path, register, gauges
):
    pooled = check(register(two_months(tmp_path)), gauges()).records[0]
    assert pooled.value < 0.005
    assert "793 of 793 hours" in pooled.message
    assert "1 record(s) written twice" in pooled.message


@pytest.mark.parametrize("keep", ["last", "first"])
def test_a_source_that_may_have_dropped_a_copy_is_refused(
    tmp_path, isolated_catalogs, gauges, keep
):
    ref = build.make_kerchunk(
        two_months(tmp_path, 0.3),
        tmp_path / "r.json",
        grid=write_grid(tmp_path / "grid.nc"),
        keep=keep,
    )
    cat = build.new_catalog(title="tides")
    build.add_source(cat, "his", str(ref))
    build.save(cat, isolated_catalogs / "dropped.yaml")
    sources.read.cache_clear()
    with pytest.raises(ValueError, match="not built with keep: all"):
        check("dropped:his", gauges())


def test_two_different_copies_are_a_fault_at_the_gauges_where_they_differ(
    tmp_path, register, gauges
):
    records = by_id(check(register(two_months(tmp_path, 0.001)), gauges()))
    north = records["tide.gauge.north"]
    assert north.level == UNEVALUATED
    assert north.cause == FAULT
    assert "two records at 2012-01-21T00:00:00 that differ" in north.message
    assert records["tide.region_error.upper"].level == UNEVALUATED
    assert records["tide.region_error.lower"].value < 0.005


@pytest.mark.parametrize("bad", [np.nan, FILL])
def test_a_fault_at_one_gauge_leaves_the_others_judged(run, gauges, judged, bad):
    times = hours(35 * 24)
    zeta = field(times)
    zeta[100, NORTH_CELL[0], NORTH_CELL[1]] = bad
    level, records = judged(check(run(times, zeta), gauges()))
    assert level == UNEVALUATED
    assert records["tide.gauge.north"].level == UNEVALUATED
    assert records["tide.gauge.north"].cause is None  # the other records are usable
    assert "not finite, or is a fill, in 1 of 792 records" in (
        records["tide.gauge.north"].message
    )
    assert "tide.gauge_error.north.M2" not in records
    assert records["tide.pooled_error"].level == "pass"
    assert "1 of 2 judged gauge(s)" in records["tide.pooled_error"].message
    assert "not in it: north" in records["tide.pooled_error"].message
    assert records["tide.gauge_error.south.K1"].value < 0.005


def test_a_fault_at_a_gauge_that_is_only_reported_is_reported(run, gauges, judged):
    times = hours(35 * 24)
    zeta = field(times)
    zeta[100, NORTH_CELL[0], NORTH_CELL[1]] = np.nan
    result = check(run(times, zeta), gauges(two_gauges(use="report")))
    level, records = judged(result, count=1)
    assert records["tide.gauge.north"].level == "report"
    assert "judges nothing" in records["tide.gauge.north"].message
    assert level == "report"


def test_a_gauge_with_no_usable_record_is_a_fault(run, gauges):
    times = hours(35 * 24)
    zeta = field(times)
    zeta[:, NORTH_CELL[0], NORTH_CELL[1]] = FILL
    records = by_id(check(run(times, zeta), gauges()))
    assert records["tide.gauge.north"].cause == FAULT
    assert records["tide.region_error.upper"].cause == FAULT
    assert records["tide.pooled_error"].value < 0.005


def test_every_gauge_lost_to_some_nans_has_no_cause(run, gauges):
    times = hours(35 * 24)
    zeta = field(times)
    zeta[100] = np.nan
    pooled = check(run(times, zeta), gauges()).records[0]
    assert (pooled.level, pooled.cause) == (UNEVALUATED, None)
    assert "none of its judged gauges" in pooled.message


def test_no_judged_gauge_left_is_a_fault(run, gauges):
    times = hours(35 * 24)
    pooled = check(run(times, np.full((times.size, NY, NX), FILL)), gauges()).records[0]
    assert pooled.level == UNEVALUATED
    assert pooled.cause == FAULT
    assert pooled.message.startswith("none of its judged gauges")
    listed = [g | {"use": "report"} for g in two_gauges()]
    records = by_id(check(run(), gauges(listed)))
    assert records["tide.pooled_error"].level == UNEVALUATED
    assert records["tide.pooled_error"].cause == FAULT
    assert records["tide.judged_gauges"].value == 0
    assert records["tide.gauge_error.north.M2"].value < 0.005
    points = [g | {"use": "amplitude", "constants": {"M2": 80.0}} for g in two_gauges()]
    result = check(run(), gauges(points))
    assert by_id(result)["tide.pooled_error"].level == UNEVALUATED
    result.figures["gauges"]()  # with no phase to draw
    far = [g | {"lon": 100.0} for g in two_gauges()]
    records = by_id(check(run(), gauges(far)))
    assert records["tide.pooled_error"].cause == FAULT
    assert records["tide.pooled_error"].message.startswith("every gauge is left")
    assert "outside the grid" in records["tide.judged_gauges"].message


# -- units and averaging -----------------------------------------------------------------


def test_sea_level_in_another_unit_is_converted(run, gauges):
    times = hours(35 * 24)
    pooled = check(
        run(times, 100 * field(times), units="cm"), gauges(), units=None
    ).records[0]
    assert pooled.value < 0.005
    assert "sea level in 'cm'" in pooled.message
    source = run(times, 100 * field(times))
    assert check(source, gauges(), units="centimeter").records[0].value < 0.005


@pytest.mark.parametrize(
    ("own", "given", "match"),
    [
        (None, None, "names no units"),
        ("furlong_ish", None, "not a unit of length"),
        ("degC", None, "not a unit of length"),
        ("1", None, "not a unit of length"),
        (None, "s", "not a unit of length"),
        ("m", "cm", "units argument says 'cm'"),
    ],
)
def test_unknown_units_of_the_sea_level_raise(run, gauges, own, given, match):
    with pytest.raises(ValueError, match=match):
        check(run(units=own), gauges(), units=given)


def test_units_of_the_gauge_file(run, gauges):
    source = run()
    for unit, scale in (("m", 0.01), ("mm", 10.0)):
        listed = two_gauges()
        for g in listed:
            g["constants"] = {k: [a * scale, p] for k, (a, p) in g["constants"].items()}
        assert check(source, gauges(listed, unit)).records[0].value < 0.005
    with pytest.raises(ValueError, match="not a unit of length"):
        check(source, gauges(units="cmm"))


def test_hourly_means_are_corrected_for_the_averaging(run, gauges):
    """The mean over an hour of each constituent, stamped at the hour's end."""
    times = hours(35 * 24)
    fine = [field(times - HOUR * 0 - np.timedelta64(m, "m")) for m in range(1, 60, 2)]
    result = check(run(times, np.mean(fine, axis=0), window=1.0), gauges())
    table = result.table.set_index("constituent", append=True)
    assert table.model_cm[("north", "M2")] == pytest.approx(100.0, rel=1e-3)
    assert abs(lag(table.model_deg[("north", "M2")], 200.0)) < 0.1
    assert "means over 1 h, each amplitude corrected" in result.records[0].message
    # uncorrected, M2 would be 1.1 % low
    assert result.records[0].value < 0.004


def test_means_that_do_not_say_where_their_stamp_falls_raise(
    tmp_path, register, gauges
):
    path = write_his(tmp_path / "avg.nc", hours(35 * 24), field(hours(35 * 24)))
    with netCDF4.Dataset(path, "a") as nc:
        nc.type = "ROMS averages file"
    with (
        pytest.warns(UserWarning, match="declares no time_stamp"),
        pytest.raises(ValueError, match="Declare time_stamp"),
    ):
        check(register([path]), gauges())
    pooled = check(register([path], time_stamp="center"), gauges()).records[0]
    assert "means over 1 h" in pooled.message


def test_the_message_says_when_a_source_does_not_say_what_it_holds(run, gauges):
    message = check(run(), gauges()).records[0].message
    assert "taken as snapshots (the source does not say" in message


# -- the gauges --------------------------------------------------------------------------


def test_which_gauges_are_judged_reported_and_left_out(tmp_path, run, gauges):
    lat = float(LAT[NORTH_CELL])
    listed = [
        gauge("near", NORTH, NORTH_CELL),
        gauge("river", NORTH, (4, 8), type="River"),
        gauge(
            "river_in", NORTH, (4, 5), type="River", despite_type="on the open coast"
        ),
        gauge("bay", NORTH, (8, 5), use="report", note="a bay too small for the grid"),
        gauge("outside", NORTH, NORTH_CELL, lon=9.9),
        gauge("busier", NORTH, (1, 2), observations=9000),
        gauge("quieter", NORTH, (1, 2), lat=float(LAT[1, 2]) + 0.08),
        # inside the grid, over the land that the next test puts there
        gauge("inland", NORTH, (4, 1), lon=10.05, lat=lat),
    ]
    listed[-1]["observations"] = 10
    table = gauge_list(
        write_grid(tmp_path / "g.nc"), gauges(listed), types=["coastal"], **RULE
    )
    use = table.set_index("gauge").use.to_dict()
    assert use == {
        "near": "judged",
        "river": "left out",
        "river_in": "judged",
        "bay": "reported",
        "outside": "left out",
        "busier": "judged",
        "quieter": "left out",
        "inland": "judged",
    }
    why = table.set_index("gauge").why
    assert why["river"] == "its type is 'River'"
    assert why["river_in"] == "on the open coast"
    assert why["bay"] == "a bay too small for the grid"
    assert why["outside"] == "outside the grid"
    assert why["quieter"] == "busier, 8.9 km away, has more observations"
    assert table.set_index("gauge").eta_rho["near"] == NORTH_CELL[0]
    assert table.set_index("gauge").depth_m["near"] == 10.0 + 6 * NX + 2

    # the check uses the same rule
    result = check(run(), gauges(listed), types=["coastal"])
    counted = by_id(result)["tide.judged_gauges"]
    assert counted.value == 4
    assert "upper: 3 judged, 2 left out, 1 reported" in counted.message
    assert "river (its type is 'River')" in counted.message
    assert set(result.table.index[result.table.in_E == True]) == {  # noqa: E712
        "near",
        "river_in",
        "busier",
        "inland",
    }


def test_the_distances_decide_between_judged_reported_and_left_out(tmp_path, gauges):
    # a block of land; the gauge moves into it from the wet column 2
    land = [(j, i) for j in range(3, 6) for i in range(3, 9)]
    grid = write_grid(tmp_path / "g.nc", land)
    use = {}
    for km in (14, 16, 24, 26):
        listed = [gauge("g", NORTH, (4, 2), lon=10.2 + km / 111.195)]
        # the land is 3 rows high, so from the middle row the column is what is nearest
        grid = write_grid(
            tmp_path / "g.nc", [(j, i) for j in range(9) for i in range(3, 10)]
        )
        row = gauge_list(grid, gauges(listed), **RULE).iloc[0]
        assert row.distance_km == pytest.approx(km, rel=1e-3)
        use[km] = row.use
    assert use == {14: "judged", 16: "reported", 24: "reported", 26: "left out"}


def test_close_gauges_need_their_observations(tmp_path, gauges):
    listed = [
        gauge("a", NORTH, NORTH_CELL),
        gauge("b", NORTH, NORTH_CELL, observations=None),
    ]
    with pytest.raises(ValueError, match="give both their observations"):
        gauge_list(write_grid(tmp_path / "g.nc"), gauges(listed), **RULE)


@pytest.mark.parametrize("shift", [0.0, 360.0, -360.0])
def test_a_grid_across_the_date_line(shift):
    lon = 175.0 + np.arange(10.0) + shift
    lon, lat = np.meshgrid(lon, np.arange(5.0))
    edge = tide_checks._edge(lon), tide_checks._edge(lat)
    wrapped = (edge[0] + 180) % 360 - 180, edge[1]
    for line in (edge, wrapped):
        for x in (176.5, -178.0, 182.0):
            assert tide_checks._inside(x, 2.0, *line)
        for x, y in ((174.0, 2.0), (-174.0, 2.0), (178.0, 4.5), (0.0, 2.0)):
            assert not tide_checks._inside(x, y, *line)


def test_amplitudes_alone_are_reported_and_judge_nothing(run, gauges):
    point = gauge("point", NORTH, NORTH_CELL, use="amplitude", type=None)
    point["constants"] = {"M2": 80.0, "K1": 0.0}
    result = check(run(), gauges([*two_gauges(), point]))
    records = by_id(result)
    m2 = records["tide.gauge_amplitude_ratio.point.M2"]
    assert m2.level == "info"
    assert m2.value == pytest.approx(100 / 80, rel=2e-3)
    assert m2.message.startswith("model 100.0 cm, observed 80.0 cm; cell ")
    assert records["tide.gauge_amplitude_ratio.point.K1"].value is None
    assert (
        "the model's with P1 in it"
        in records["tide.gauge_amplitude_ratio.point.K1"].message
    )
    assert "2 of 2 judged gauge(s)" in records["tide.pooled_error"].message
    assert records["tide.judged_gauges"].value == 2


def test_a_gauge_that_drops_out_stops_by_the_limit_on_their_number(run, gauges, judged):
    """No tide at all in the lower region, and its gauge's longitude has a wrong sign."""
    times = hours(35 * 24)
    zeta = field(times)
    zeta[:, :4] = 0.0
    listed = two_gauges()
    listed[1]["lon"] *= -1
    level, records = judged(check(run(times, zeta), gauges(listed)))
    assert records["tide.pooled_error"].level == "pass"
    assert records["tide.judged_gauges"].value == 1
    assert records["tide.judged_gauges"].level == level == "stop"
    assert "lower: 1 left out" in records["tide.judged_gauges"].message


def test_nothing_observed_is_not_evaluated(run, gauges, judged):
    listed = two_gauges()
    for g in listed:
        g["constants"]["M2"] = [0.0, 0.0]
    _, records = judged(check(run(), gauges(listed)))
    ratio = records["tide.pooled_amplitude_ratio.M2"]
    assert (ratio.level, ratio.value) == (UNEVALUATED, None)
    assert "nothing is observed" in ratio.message


def test_a_gauge_only_reported_is_not_in_the_error(run, gauges):
    wrong = two_gauges(use="report")
    wrong[0]["constants"]["M2"] = [30.0, 200.0]
    records = by_id(check(run(), gauges(wrong)))
    assert records["tide.pooled_error"].value < 0.005
    assert records["tide.gauge_error.north.M2"].value > 1
    assert "only reported" in records["tide.gauge_error.north.M2"].message
    assert "tide.region_error.upper" not in records


@pytest.mark.parametrize("lost", ["O1", "K2", "P1"])
def test_a_constant_the_gauge_file_lacks_is_that_gauges_fault(run, gauges, lost):
    listed = two_gauges()
    del listed[0]["constants"][lost]
    records = by_id(check(run(), gauges(listed)))
    assert records["tide.gauge.north"].level == UNEVALUATED
    assert records["tide.gauge.north"].cause == FAULT
    assert f"gives it no {lost}" in records["tide.gauge.north"].message
    assert records["tide.region_error.lower"].value < 0.005


def test_a_reported_constituent_the_gauge_file_lacks_is_left_out(run, gauges):
    listed = two_gauges()
    del listed[0]["constants"]["N2"]
    records = by_id(check(run(), gauges(listed)))
    assert "tide.gauge_error.north.N2" not in records
    assert records["tide.pooled_error"].value < 0.005
    assert "tide.region_amplitude_ratio.upper.N2" not in records


def test_regions_and_what_each_record_says(run, gauges):
    times = hours(35 * 24)
    zeta = field(times, scale={"M2": 0.8, "K1": 0.9})
    records = by_id(check(run(times, zeta), gauges()))
    for region, constants in (("upper", NORTH), ("lower", SOUTH)):
        size = math.hypot(*(constants[k][0] for k in JUDGED))
        off = math.hypot(0.2 * constants["M2"][0], 0.1 * constants["K1"][0])
        error = records[f"tide.region_error.{region}"]
        # the scale is on K1 and not on P1, which moves K1 a little more
        assert error.value == pytest.approx(off / size, abs=0.03)
        assert error.level is None
        ratio = records[f"tide.region_amplitude_ratio.{region}.M2"]
        assert ratio.value == pytest.approx(0.8, abs=2e-3)
        assert ratio.level is None
        assert records[f"tide.region_amplitude_ratio.{region}.K1"].level == "info"
    m2 = records["tide.gauge_error.north.M2"]
    assert m2.value == pytest.approx(0.2, abs=2e-3)
    assert m2.message == (
        "model 80.0 cm at 200.0 deg, observed 100.0 cm at 200.0 deg: 20.0 cm apart; "
        "judged; "
        "cell eta_rho=6, xi_rho=2, 1.1 km away, 72 m deep"
    )
    ratio = records["tide.gauge_amplitude_ratio.north.M2"]
    assert (ratio.value, ratio.level) == (pytest.approx(0.8, abs=2e-3), "info")
    assert "tide.gauge_amplitude_ratio.north.S2" not in records
    assert m2.where == pytest.approx({"lon": 10.2, "lat": 0.6, "depth": 72.0})
    assert m2.when == "2012-01-03T00:00:00/2012-02-04T23:00:00"


def test_the_records_and_their_order(run, gauges):
    """The second reading is beside the others, and changes none of them."""
    ids = [r.id for r in check(run(), gauges()).records]
    every = [*JUDGED, "N2"]
    assert [i for i in ids if "without_largest" not in i] == [
        "tide.pooled_error",
        *(f"tide.pooled_amplitude_ratio.{k}" for k in every),
        "tide.pooled_error_true_dates",
        "tide.region_error.upper",
        *(f"tide.region_amplitude_ratio.upper.{k}" for k in every),
        "tide.region_error.lower",
        *(f"tide.region_amplitude_ratio.lower.{k}" for k in every),
        "tide.judged_gauges",
        *(
            f"tide.gauge_{what}.{name}.{k}"
            for name in ("north", "south")
            for k, what in [
                ("M2", "error"),
                ("M2", "amplitude_ratio"),
                *((k, "error") for k in every[1:]),
            ]
        ),
    ]
    assert [i for i in ids if "without_largest" in i] == [ERROR_2, RATIO_2]


# -- the second reading, and gauges left out -----------------------------------------------

ERROR_2 = "tide.without_largest_error"
RATIO_2 = "tide.without_largest_amplitude_ratio.M2"


def off(name, constants, cell, m2, **kw):
    """Return a gauge whose observed M2 is ``m2`` cm, and not the model's."""
    return gauge(name, {**constants, "M2": (m2, constants["M2"][1])}, cell, **kw)


def four_gauges(big=200.0, **twin):
    """Return gauges of M2 off by ``big`` - 100, 10 and 4 cm, and a twin of the first."""
    near = {"lat": float(LAT[NORTH_CELL]) + 0.05, "observations": 500}  # 5.6 km
    return [
        off("north", NORTH, (6, 7), 110.0),
        off("big", NORTH, NORTH_CELL, big),
        off("twin", NORTH, NORTH_CELL, big, **{**near, **twin}),
        off("south", SOUTH, SOUTH_CELL, 14.0),
    ]


def size(constants, m2):
    """Return the root of the summed squared amplitudes over the judged tides."""
    return math.hypot(m2, *(constants[k][0] for k in JUDGED if k != "M2"))


def test_one_gauge_that_dominates_is_named_and_left_out_once(run, gauges):
    records = by_id(check(run(), gauges(four_gauges())))
    pooled, second, ratio = (
        records[i] for i in ("tide.pooled_error", ERROR_2, RATIO_2)
    )
    rest = math.hypot(size(NORTH, 110), size(SOUTH, 14))
    assert pooled.value == pytest.approx(
        math.hypot(100, 10, 4) / math.hypot(size(NORTH, 200), rest), abs=1e-3
    )
    assert second.value == pytest.approx(math.hypot(10, 4) / rest, abs=1e-3)
    assert ratio.value == pytest.approx(
        math.hypot(100, 10) / math.hypot(110, 14), abs=1e-3
    )
    assert (second.level, ratio.level) == ("info", "info")
    assert second.quantity == pooled.quantity
    assert second.when == pooled.when
    # 100^2 of 100^2 + 10^2 + 4^2
    without = (
        "over the 2 judged gauge(s) left without big, which has 98.9% of the pooled sum "
        "of squared differences, the largest share"
    )
    assert second.message == f"E = {second.value:.4f} {without}"
    assert ratio.message == (
        f"M2 amplitude, model over observed: {ratio.value:.4f}, {without}"
    )


def test_each_judged_gauges_share_is_in_the_table(run, gauges):
    point = gauge("point", NORTH, (8, 2), use="amplitude", constants={"M2": 80.0})
    shown = off("shown", NORTH, (8, 5), 300.0, use="report")
    table = check(run(), gauges([*four_gauges(), point, shown])).table
    assert table.columns[-1] == "error_share"
    share = table.error_share.groupby("gauge")
    assert (share.nunique() <= 1).all()
    total = 100**2 + 10**2 + 4**2
    expected = {"north": 10**2 / total, "big": 100**2 / total, "south": 4**2 / total}
    assert share.first().dropna().to_dict() == pytest.approx(expected, abs=1e-3)
    assert share.first().sum() == pytest.approx(1.0)


def test_no_judged_gauge_has_an_empty_share(run, gauges):
    listed = [g | {"use": "report"} for g in two_gauges()]
    table = check(run(), gauges(listed)).table
    assert table.error_share.dtype == float
    assert table.error_share.isna().all()


def test_the_second_reading_is_the_first_one_of_a_list_without_that_gauge(run, gauges):
    source = run()
    first = by_id(check(source, gauges(four_gauges())))
    marked = four_gauges()
    for g in marked[1:3]:
        g["use"] = "report"
    by_file = by_id(check(source, gauges(marked)))
    by_name = by_id(check(source, gauges(four_gauges()), leave_out=["big"]))
    for records in (by_file, by_name):
        assert first[ERROR_2].value == records["tide.pooled_error"].value
        m2 = records["tide.pooled_amplitude_ratio.M2"]
        assert first[RATIO_2].value == m2.value
        assert records["tide.judged_gauges"].value == 2
        assert "2 of 2 judged gauge(s)" in records["tide.pooled_error"].message
    assert {i: r.value for i, r in by_file.items()} == {
        i: r.value for i, r in by_name.items()
    }
    # and it has a second reading of its own
    assert "without north, which has 86.2% of" in by_name[ERROR_2].message
    assert "upper: 1 judged, 1 reported, 1 left out" in (
        by_name["tide.judged_gauges"].message
    )
    assert "Reported: big (named in leave_out)" in by_name["tide.judged_gauges"].message


@pytest.mark.parametrize("observations", [500, 2000])
@pytest.mark.parametrize("named", ["big", "twin"])
def test_a_twin_of_a_gauge_left_out_does_not_come_back(
    tmp_path, gauges, named, observations
):
    """Whichever of the two is named, and whichever the thinning keeps."""
    path = gauges(four_gauges(observations=observations))
    grid = write_grid(tmp_path / "g.nc")
    kept, dropped = ("big", "twin") if observations < 1000 else ("twin", "big")
    before = gauge_list(grid, path, **RULE).set_index("gauge")
    after = gauge_list(grid, path, **RULE, leave_out=[named]).set_index("gauge")
    assert before.use[[kept, dropped]].to_list() == ["judged", "left out"]
    assert after.use[[kept, dropped]].to_list() == ["reported", "left out"]
    assert after.why[kept] == (
        "named in leave_out"
        if named == kept
        else f"{named}, 5.6 km away, is named in leave_out"
    )
    assert after.use[["north", "south"]].to_list() == ["judged", "judged"]


def test_a_gauge_left_out_takes_its_neighbors_with_it_only_so_far(tmp_path, gauges):
    """Also where the grid has already left the named one out."""
    lon = float(LON[NORTH_CELL])
    listed = [
        gauge("named", NORTH, NORTH_CELL, type="River"),
        gauge("near", NORTH, NORTH_CELL, lon=lon + 0.08, observations=None),
        gauge("far", NORTH, NORTH_CELL, lon=lon + 0.2),
        gauge("own", NORTH, NORTH_CELL, lon=lon - 0.07, use="report", note="a bay"),
    ]
    listed[0]["lon"] = lon
    grid = write_grid(tmp_path / "g.nc")
    args = {**RULE, "types": ["coastal"], "leave_out": ["named"]}
    table = gauge_list(grid, gauges(listed), **args).set_index("gauge")
    assert table.use.to_dict() == {
        "named": "left out",
        "near": "reported",
        "far": "judged",
        "own": "reported",
    }
    assert table.why["named"] == "its type is 'River'"
    assert table.why["near"] == "named, 8.9 km away, is named in leave_out"
    assert table.why["own"] == "a bay"


def test_a_gauge_with_a_fault_is_not_the_one_left_out(run, gauges):
    times = hours(35 * 24)
    zeta = field(times)
    zeta[100, NORTH_CELL[0], NORTH_CELL[1]] = np.nan
    second = by_id(check(run(times, zeta), gauges(four_gauges())))[ERROR_2]
    assert second.value == pytest.approx(4 / size(SOUTH, 14), abs=1e-3)
    assert "over the 1 judged gauge(s) left without north, which has 86.2%" in (
        second.message
    )
    assert second.message.endswith("; not in it: big")


@pytest.mark.parametrize("order", [1, -1])
def test_a_tie_goes_to_the_first_of_the_file(run, gauges, order):
    listed = [
        off("one", NORTH, (6, 2), 120.0),
        off("two", NORTH, (6, 7), 120.0),
        gauge("south", SOUTH, SOUTH_CELL),
    ][::order]
    message = by_id(check(run(), gauges(listed)))[ERROR_2].message
    assert f"without {'one' if order == 1 else 'two'}, which has 50.0% of" in message


def test_no_difference_at_all_leaves_out_the_first(run, gauges, monkeypatch):
    def exact(site, observed, *_):
        return tide_checks._Tide(site, observed, observed, observed)

    monkeypatch.setattr(tide_checks, "_fit_site", exact)
    result = check(run(), gauges())
    records = by_id(result)
    assert (records[ERROR_2].value, records[RATIO_2].value) == (0.0, 1.0)
    for i in (ERROR_2, RATIO_2):
        assert (
            "without north, the first: the pooled sum of squared differences is 0"
            in (records[i].message)
        )
        assert "no gauge has a share" in records[i].message
    assert result.table.error_share.isna().all()


@pytest.mark.parametrize("lost", [False, True])
def test_one_judged_gauge_has_no_second_reading_and_stops_nothing(
    run, gauges, tmp_path, lost
):
    """Alone in the list, or the only one without a fault; a limit has nothing to judge."""
    times = hours(35 * 24)
    zeta = field(times)
    if lost:
        zeta[100, SOUTH_CELL[0], SOUTH_CELL[1]] = np.nan
    listed = two_gauges() if lost else two_gauges()[:1]
    path = tmp_path / "limits.yaml"
    path.write_text(f'checks: {{{ERROR_2}: {{stop: {{above: 0}}, basis: "x"}}}}')
    records = by_id(check(run(times, zeta), gauges(listed)))
    assert records["tide.pooled_error"].value < 0.005
    for i in (ERROR_2, RATIO_2):
        found = judge(records[i], limits.load(path))
        assert (found.level, found.value, found.cause) == ("info", None, None)
        assert found.message == (
            "no second reading: north is the only judged gauge"
            + (" without a fault; not in it: south" if lost else "")
        )


@pytest.mark.parametrize("cause", [NOT_DUE, FAULT, None])
def test_the_second_reading_cannot_be_had_where_the_first_cannot(run, gauges, cause):
    times = hours((20 if cause == NOT_DUE else 35) * 24)
    zeta = field(times)
    if cause != NOT_DUE:
        zeta[slice(None) if cause == FAULT else 100] = np.nan
    records = by_id(check(run(times, zeta), gauges()))
    for i, pooled in (
        (ERROR_2, "tide.pooled_error"),
        (RATIO_2, "tide.pooled_amplitude_ratio.M2"),
    ):
        found, first = records[i], records[pooled]
        assert (found.level, found.cause) == (UNEVALUATED, cause)
        assert (first.level, first.cause) == (UNEVALUATED, cause)
        assert (found.value, found.message) == (None, first.message)


@pytest.mark.parametrize("where", ["nowhere", "at the largest"])
def test_nothing_observed_in_the_second_reading(run, gauges, where):
    """Where the first reading has no ratio either it is not evaluated, else no reading."""
    listed = two_gauges()
    listed[1]["constants"]["M2"] = [0.0, 0.0]
    listed[0]["constants"]["M2"] = [0.0 if where == "nowhere" else 150.0, 200.0]
    records = by_id(check(run(), gauges(listed)))
    ratio = records[RATIO_2]
    assert (ratio.value, ratio.cause) == (None, None)
    assert "nothing is observed" in ratio.message
    if where == "nowhere":
        assert ratio.level == UNEVALUATED
    else:
        assert ratio.level == "info"
        assert "without north" in ratio.message
    assert records[ERROR_2].value > 0


@pytest.mark.parametrize("limit", [None, 0.05, 0.10])
def test_only_a_limit_of_its_own_makes_the_second_reading_stop(
    run, gauges, tmp_path, limit
):
    """Pooled, ``E`` is 0.13 and inside its limit; without the largest it is 0.083."""
    path = tmp_path / "limits.yaml"
    own = f'  {ERROR_2}: {{stop: {{above: {limit}}}, basis: "made up"}}\n'
    path.write_text(SITE_LIMITS + (own if limit else ""))
    result = check(run(), gauges(four_gauges(big=120.0)))
    records = [judge(r, limits.load(path)) for r in result.records]
    found = {r.id: r.level for r in records}
    assert found["tide.pooled_error"] == "pass"
    assert found[ERROR_2] == {None: "info", 0.05: "stop", 0.10: "pass"}[limit]
    assert found[RATIO_2] == "info"
    # the ratio of the lower region is out of its limit too, which only reports
    assert verdict(records) == ("stop" if limit == 0.05 else "report")


# -- mistakes in the settings and the gauge file -------------------------------------------


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"min_days": 20}, "M2 and N2 cannot be told apart in less than 27.6 days"),
        ({"judged": []}, "names no constituent"),
        ({"judged": "M2"}, "must be a list"),
        ({"judged": ["M2", "m2"]}, "twice"),
        ({"judged": ["M9"]}, "unknown tidal constituent"),
        ({"reported": ["M2"]}, "both judged and reported"),
        ({"judged_ratios": ["N2"]}, "must be among judged"),
        ({"judged_ratios": "M2"}, "must be a list"),
        ({"min_share": 95}, "at most 1"),
        ({"spin_up_hours": -1}, "at least 0"),
        ({"judge_within_km": 30}, "must not be more than"),
        ({"apart_km": "10"}, "apart_km must be a number"),
        ({"types": "coastal"}, "types must be a list"),
        (
            {"leave_out": "north"},
            "leave_out must be a list of gauge names, not 'north'",
        ),
        ({"leave_out": [3]}, "leave_out must be a list of gauge names"),
        ({"leave_out": ["north", "north"]}, r"more than once: \['north'\]"),
        ({"leave_out": ["south", "nroth"]}, r"no gauge\(s\) \['nroth'\]"),
        ({"tides_from": "January"}, "tides_from is not an ISO time"),
        ({"tides_from": 2012}, "tides_from is not an ISO time"),
        ({"tides_from": "2012-01-01T00:00Z"}, "no zone"),
        ({"start": "2012-01-02"}, "are left out"),
        ({"end": "2012-01-20"}, "less than min_days"),
    ],
)
def test_malformed_settings_raise(gauges, change, match):
    with pytest.raises(ValueError, match=match):
        check("never:read", gauges(), **change)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"use": "judged"}, "use"),
        ({"lat": 95.0}, "lat"),
        ({"lon": float("nan")}, "lon"),
        ({"name": "north pier"}, "name"),
        ({"lonn": 3.0}, "lonn"),
        ({"constants": {"M2": 80.0}}, "needs use: amplitude"),
        ({"constants": {"M2": [-1.0, 0.0]}}, "negative"),
        ({"constants": {"M2": [float("nan"), 0.0]}}, "constants"),
        ({"constants": {"M2": [1.0, 0.0], "m2": [1.0, 0.0]}}, "twice"),
        ({"use": "amplitude"}, "a phase is given"),
        ({"name": "south"}, "more than once"),
    ],
)
def test_a_malformed_gauge_file_raises(tmp_path, gauges, change, match):
    path = gauges(two_gauges(**change))
    with pytest.raises(ValueError, match=match):
        gauge_list(write_grid(tmp_path / "g.nc"), path, **RULE)


def test_a_name_given_twice_in_the_gauge_file_raises(tmp_path):
    """YAML itself keeps the last, here an M2 of half the size."""
    path = tmp_path / "twice.yaml"
    text = yaml.safe_dump({"units": "cm", "source": "s", "gauges": two_gauges()})
    path.write_text(text.replace("    N2:", "    M2: [50.0, 200.0]\n    N2:", 1))
    with pytest.raises(ValueError, match=r"'M2' is given twice \(line \d+\)"):
        gauge_list(write_grid(tmp_path / "g.nc"), path, **RULE)
    path.write_text(text + "gauges: []\n")
    with pytest.raises(ValueError, match="'gauges' is given twice"):
        gauge_list(tmp_path / "g.nc", path, **RULE)


def test_an_amplitude_of_nothing_that_is_fitted_raises(run, gauges):
    point = gauge("p", NORTH, NORTH_CELL, use="amplitude", constants={"M4": 2.0})
    with pytest.raises(ValueError, match="gives M4, which is neither"):
        check(run(), gauges([*two_gauges(), point]))


# -- in a suite --------------------------------------------------------------------------


def suite_run(tmp_path, files, path, **args):
    """Run the check from a suite that catalogs ``files``, each a glob, as C-Star does."""
    site = tmp_path / "limits.yaml"
    site.write_text(SITE_LIMITS)
    settings = {k: v for k, v in {**SETTINGS, **args}.items() if v is not None}
    suite = {
        "name": "tides",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "limits": str(site),
        "catalog_search_paths": [str(tmp_path / "cat")],
        "refresh": {
            "catalog": str(tmp_path / "cat" / "run.yaml"),
            "sources": [
                {
                    "name": "sea_level",
                    "files": [str(f) for f in files],
                    "grid": str(write_grid(tmp_path / "grid.nc")),
                    "ref": str(tmp_path / "refs" / "sea_level.parquet"),
                    "keep": "all",
                }
            ],
        },
        "pages": [
            {
                "title": "Tides at the gauges",
                "check": {
                    "call": "ocean_metrics.tide_checks:tides_at_gauges",
                    "args": {
                        "source": "run:sea_level",
                        "gauges": str(path),
                        **settings,
                    },
                },
            }
        ],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite))
    sources.read.cache_clear()
    result = run_suite(tmp_path / "suite.yaml")
    sources.read.cache_clear()
    return result


def test_a_suite_judges_the_tide_and_writes_its_table_and_figure(
    tmp_path, isolated_catalogs, gauges
):
    result = suite_run(tmp_path, two_months(tmp_path), gauges())
    assert result.exit_code == 0, result.problems
    assert result.verdict == "info"
    records = {r.id: r for r in result.checks}
    assert records["tide.pooled_error"].level == "pass"
    assert "1 record(s) written twice" in records["tide.pooled_error"].message
    report = result.checks_file.parent
    assert json.loads(result.checks_file.read_text())["verdict"] == "info"
    (csv,) = (report / "metrics").glob("*.csv")
    lines = csv.read_text().splitlines()
    assert len(lines) == 1 + 2 * 5
    assert lines[0].startswith("gauge,region,use,why,")
    assert [p for p in report.rglob("*.png") if p.stem.endswith("-gauges")]


def test_a_suite_sees_two_different_copies(tmp_path, isolated_catalogs, gauges):
    result = suite_run(tmp_path, two_months(tmp_path, 0.001), gauges())
    assert result.verdict == UNEVALUATED
    assert {r.id for r in result.checks if r.level == UNEVALUATED} == {
        "tide.gauge.north",
        "tide.region_error.upper",
        "tide.region_amplitude_ratio.upper.M2",
    }


def test_a_suite_stops_on_a_false_tide(tmp_path, isolated_catalogs, gauges):
    times = hours(35 * 24)
    zeta = field(times, scale={"M2": 0.5})
    path = write_his(tmp_path / "h.nc", times, zeta)
    result = suite_run(tmp_path, [path], gauges())
    assert result.verdict == "stop"


def test_a_run_file_without_records_ends_the_suite(tmp_path, isolated_catalogs, gauges):
    """Before any page, so with no records: a workflow sees an error, not a verdict."""
    model = write_his(tmp_path / "h.nc", hours(0), np.zeros((0, NY, NX)))
    with pytest.raises(ValueError, match="no time records"):
        suite_run(tmp_path, [model], gauges())


@pytest.mark.parametrize("what", ["no run", "empty run", "no gauges", "empty gauges"])
def test_missing_and_empty_files_are_could_not_evaluate(
    tmp_path, isolated_catalogs, gauges, what
):
    path, model = gauges(), tmp_path / "h.nc"
    if what == "empty run":
        model.write_bytes(b"")
    elif what != "no run":
        write_his(model, hours(35 * 24), field(hours(35 * 24)))
    if what == "no gauges":
        path = str(tmp_path / "absent.yaml")
    elif what == "empty gauges":
        (tmp_path / "empty.yaml").write_text("")
        path = str(tmp_path / "empty.yaml")
    result = suite_run(tmp_path, [model], path)
    assert result.verdict == UNEVALUATED
    # a run's file that is missing or empty has a record of its own
    lost = ["refresh.files"] if what.endswith("run") else []
    assert sorted(r.id for r in result.checks) == ["check.page", *lost]
    assert {r.cause for r in result.checks} == {FAULT}
