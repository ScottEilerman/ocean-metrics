"""Release checks for a CDR run: ``release_source``, ``delta_omega`` and ``zero_test``.

The runs here are small synthetic ``_cdr``-style files (daily averages, 3 levels, a
3 x 4 grid with one land cell) read through a catalog, with a site-like limits file.
"""

from __future__ import annotations

import textwrap

import netCDF4
import numpy as np
import pytest

from ocean_metrics import build, limits, sources
from ocean_metrics.checks import UNEVALUATED, judge
from ocean_metrics.release_checks import delta_omega, release_source, zero_test

NS, NY, NX = 3, 3, 4
H, HC = 100.0, 20.0
LAND = (0, 0)
EPOCH = np.datetime64("2000-01-01T00:00:00")
DAY = 86400.0
DT = 120.0
#: steps in a daily window
N = round(DAY / DT)
FIRST_DAY = (np.datetime64("2012-01-01") - np.datetime64("2000-01-01")).astype(int)
SIGMA_W = np.linspace(-1.0, 0.0, NS + 1)
CS_W = (np.exp(2.0 * SIGMA_W) - np.exp(-2.0)) / (1.0 - np.exp(-2.0)) - 1.0
#: layer thicknesses at zeta = 0 of the one depth every column has
Z_W = H * (HC * SIGMA_W + H * CS_W) / (HC + H)
DZ = np.diff(Z_W)

SITE = """
checks:
  cdr.source_rate: {stop: {above: 1.0e-3}, basis: b}
  cdr.source_spread: {stop: {above: 1.0e-3}, basis: b}
  cdr.dic_source: {stop: {above: 0}, basis: b}
  cdr.depth_profile: {stop: {above: 0.05}, basis: b}
  cdr.domega_max: {report: {above: 0.5}, basis: b}
  cdr.domega_second_max: {stop: {above: 1.0}, basis: b}
"""

BASE = {
    "ALK_source": 0.0,
    "DIC_source": 0.0,
    "ALK_ALT_source": 0.0,
    "DIC_ALT_source": 0.0,
    "CO3": 3.0,
    "CO3_ALT_CO2": 3.0,
    "co3_sat_arag": 2.0,
    "ALK": 2300.0,
    "ALK_ALT_CO2": 2300.0,
}
BASE2D = {"FG_CO2": 0.0, "FG_ALT_CO2": 0.0}


def _record_values(value, n):
    """Return ``value`` as ``(n, NS, NY, NX)``: a scalar, or a function of the record."""
    out = np.empty((n, NS, NY, NX))
    for i in range(n):
        v = value(i) if callable(value) else value
        out[i] = v
    return out


def write_run(path, n=2, omit=(), vtransform=2, h=None, dt=DT, **fields):
    """Write ``n`` daily records; ``fields`` replace the defaults of ``BASE``.

    A field is a scalar, an ``(NS, NY, NX)`` array, or a function of the record number
    returning one. ``FG_CO2`` and ``FG_ALT_CO2`` are 2-D.
    """
    rho = ("eta_rho", "xi_rho")
    begins = (FIRST_DAY + np.arange(n)) * DAY
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("s_rho", NS)
        nc.createDimension("s_w", NS + 1)
        nc.createDimension("eta_rho", NY)
        nc.createDimension("xi_rho", NX)
        nc.hc, nc.theta_s, nc.theta_b = HC, 6.0, 3.0
        if vtransform is not None:
            nc.Vtransform = vtransform
        if dt is not None:
            nc.dt = dt
        lon, lat = np.meshgrid(200.0 + np.arange(NX), 10.0 + np.arange(NY))
        mask = np.ones((NY, NX))
        mask[LAND] = 0.0
        for name, value in (
            ("lon_rho", lon),
            ("lat_rho", lat),
            ("h", np.full((NY, NX), H) if h is None else h),
            ("mask_rho", mask),
            ("angle", np.zeros((NY, NX))),
            ("pm", np.full((NY, NX), 1 / 5000.0)),
            ("pn", np.full((NY, NX), 1 / 5000.0)),
        ):
            nc.createVariable(name, "f8", rho)[:] = value
        sigma_r = (SIGMA_W[1:] + SIGMA_W[:-1]) / 2
        cs_r = (CS_W[1:] + CS_W[:-1]) / 2
        nc.createVariable("sigma_r", "f8", ("s_rho",))[:] = sigma_r
        nc.createVariable("Cs_r", "f8", ("s_rho",))[:] = cs_r
        if "sigma_w" not in omit:
            nc.createVariable("sigma_w", "f8", ("s_w",))[:] = SIGMA_W
            nc.createVariable("Cs_w", "f8", ("s_w",))[:] = CS_W
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        t[:] = begins + DAY
        for name, values in (
            ("avg_begin_time", begins),
            ("avg_end_time", begins + DAY),
        ):
            var = nc.createVariable(name, "f8", ("time",))
            var.units = "second"
            var[:] = values
        for name, default in {**BASE, **BASE2D}.items():
            if name in omit:
                continue
            value = fields.get(name, default)
            if name in BASE2D:
                var = nc.createVariable(name, "f8", ("time", *rho))
                var[:] = np.stack(
                    [
                        np.broadcast_to(
                            value(i) if callable(value) else value, (NY, NX)
                        )
                        for i in range(n)
                    ]
                )
            else:
                var = nc.createVariable(name, "f8", ("time", "s_rho", *rho))
                var[:] = np.stack(
                    [
                        np.broadcast_to(
                            value(i) if callable(value) else value, (NS, NY, NX)
                        )
                        for i in range(n)
                    ]
                )
        zeta = nc.createVariable("zeta", "f8", ("time", *rho))
        zeta[:] = np.zeros((n, NY, NX))
    return path


def write_forcing(path, days, rates, tracers=("DIC", "ALK"), units="days"):
    """Write a forcing file: ``rates[i]`` is ALK's rate at ``days[i]`` (days since 2000)."""
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("ncdr_time", len(days))
        nc.createDimension("ntracer", len(tracers))
        nc.createDimension("ncdr", 2)
        nc.createDimension("namelen", 8)
        t = nc.createVariable("cdr_time", "f8", ("ncdr_time",))
        if units:
            t.units = units
        t.long_name = "relative time: days since 2000-01-01 00:00:00"
        t[:] = days
        names = nc.createVariable("tracer_name", "S1", ("ntracer", "namelen"))
        for i, name in enumerate(tracers):
            names[i] = netCDF4.stringtochar(np.array([name], dtype="S8"))
        flux = np.zeros((len(days), len(tracers), 2))
        if "ALK" in tracers:
            k = tracers.index("ALK")
            flux[:, k, 0] = np.asarray(rates) * 0.25  # two sources that add up
            flux[:, k, 1] = np.asarray(rates) * 0.75
        flux[:, 0, :] += 7.0  # another tracer, which must not count
        nc.createVariable("cdr_trcflx", "f8", ("ncdr_time", "ntracer", "ncdr"))[:] = (
            flux
        )
    return path


def uniform_release(rate, column=(1, 1)):
    """Return a source of ``rate`` in one column, uniform per unit volume."""
    a = np.zeros((NS, NY, NX))
    a[:, column[0], column[1]] = rate * DZ / DZ.sum()
    return a


@pytest.fixture
def register(tmp_path, isolated_catalogs):
    """Return ``register(path) -> source name`` for a run in its own catalog."""
    counter = iter(range(1000))

    def add(path):
        name = f"run{next(counter)}"
        cat = build.new_catalog(title="release")
        build.add_source(cat, name, str(path))
        build.save(cat, isolated_catalogs / f"rel{name}.yaml")
        sources.read.cache_clear()
        return f"rel{name}:{name}"

    yield add
    sources.read.cache_clear()


@pytest.fixture
def site(tmp_path):
    path = tmp_path / "site.yaml"
    path.write_text(textwrap.dedent(SITE))
    return limits.load(path)


def judged(records, site):
    return {r.id: judge(r, site) for r in records}


def run_release(
    tmp_path, register, site, rate_days=(FIRST_DAY - 10,), rates=(100.0,), **kw
):
    n = len(list(tmp_path.glob("run*.nc")))  # a run file stays open in the cache
    forcing = write_forcing(tmp_path / f"frc{n}.nc", list(rate_days), list(rates))
    name = register(write_run(tmp_path / f"run{n}.nc", **kw))
    return judged(release_source(name, forcing), site)


# -- release_source ---------------------------------------------------------------------


def test_a_good_release_passes_every_check(tmp_path, register, site):
    got = run_release(tmp_path, register, site, n=3, ALK_source=uniform_release(100.0))
    assert got["cdr.source_rate"].level == "pass"
    assert got["cdr.source_rate"].value == pytest.approx(0.0, abs=1e-12)
    assert got["cdr.source_spread"].level == "pass"
    assert got["cdr.depth_profile"].level == "pass"
    assert got["cdr.depth_profile"].value == pytest.approx(0.0, abs=1e-9)
    assert got["cdr.dic_source"].value == 0.0
    assert got["cdr.alt_source"].level == "pass"
    assert got["cdr.source_while_off"].level == "info"
    assert got["cdr.source_while_off"].value is None
    # the largest column is where the release is
    assert got["cdr.source_rate"].where == {"lon": 201.0, "lat": 11.0}
    assert got["cdr.source_rate"].when.startswith("2012-01-0")


def test_a_wrong_rate_and_spread_stop(tmp_path, register, site):
    got = run_release(
        tmp_path,
        register,
        site,
        n=2,
        ALK_source=lambda i: uniform_release(100.0 * (1.0 + 0.01 * i)),
    )
    assert got["cdr.source_rate"].level == "stop"
    assert got["cdr.source_rate"].value == pytest.approx(0.01)
    assert got["cdr.source_spread"].level == "stop"
    assert got["cdr.source_spread"].value == pytest.approx(0.01 / 1.005)


def test_a_non_uniform_release_gives_a_known_depth_deviation(tmp_path, register, site):
    a = np.zeros((NS, NY, NX))
    # all of it in the bottom layer: c = rate / dz_0, ref = rate / sum(dz)
    a[0, 1, 1] = 100.0
    got = run_release(tmp_path, register, site, n=1, ALK_source=a)
    expected = abs(DZ.sum() / DZ[0] - 1.0)  # in the bottom layer; others are -1
    assert got["cdr.depth_profile"].value == pytest.approx(max(expected, 1.0))
    assert got["cdr.depth_profile"].level == "stop"
    assert got["cdr.depth_profile"].where == {"lon": 201.0, "lat": 11.0}


def test_only_release_columns_count_for_the_profile(tmp_path, register, site):
    a = uniform_release(100.0)
    a[0, 2, 2] = 0.5  # 0.5 % of the release: not a release column
    got = run_release(
        tmp_path,
        register,
        site,
        n=1,
        ALK_source=a,
    )
    assert got["cdr.depth_profile"].level == "pass"


def test_dic_and_counterfactual_sources_must_be_zero(tmp_path, register, site):
    ok = run_release(tmp_path, register, site, n=1, ALK_source=uniform_release(100.0))
    assert ok["cdr.alt_source"].level == "pass"
    bad = run_release(
        tmp_path,
        register,
        site,
        n=1,
        ALK_source=uniform_release(100.0),
        DIC_ALT_source=lambda i: uniform_release(1e-3, (2, 3)),
        DIC_source=uniform_release(2.0, (2, 2)),
    )
    assert bad["cdr.alt_source"].level == "stop"
    assert bad["cdr.alt_source"].value == pytest.approx(1e-3 * DZ.max() / DZ.sum())
    assert bad["cdr.alt_source"].where == {"lon": 203.0, "lat": 12.0}
    assert bad["cdr.dic_source"].value == pytest.approx(2.0 * DZ.max() / DZ.sum())


@pytest.mark.parametrize("value", [np.nan, 9.96921e36])
@pytest.mark.parametrize("field", ["ALK_source", "DIC_source", "ALK_ALT_source"])
def test_a_source_field_with_no_value_in_a_record_raises(
    tmp_path, register, site, field, value
):
    """A raise is a fault, where a NaN total would only be unevaluated."""
    fields = {"ALK_source": uniform_release(100.0)}
    good = fields.get(field, np.zeros((NS, NY, NX)))
    dead = np.full((NS, NY, NX), value)
    fields[field] = lambda i: dead if i == 1 else good
    with pytest.raises(ValueError, match=f"{field} is not finite, or is a fill .* ev"):
        run_release(tmp_path, register, site, n=3, **fields)


def test_release_off_in_every_record(tmp_path, register, site):
    got = run_release(tmp_path, register, site, rates=(0.0,), n=2)
    for id in ("cdr.source_rate", "cdr.source_spread", "cdr.depth_profile"):
        assert got[id].level == "info" and got[id].value is None
        assert "not applicable" in got[id].message
    assert got["cdr.source_while_off"].value == 0.0
    assert got["cdr.source_while_off"].level == "pass"  # shipped limit: stop above 0
    leaking = run_release(
        tmp_path, register, site, rates=(0.0,), n=2, ALK_source=uniform_release(1e-9)
    )
    assert leaking["cdr.source_while_off"].level == "stop"


def run_records(tmp_path, register, rate_days, rates, **kw):
    """Return the raw records of a release run, for tests that look at several."""
    n = len(list(tmp_path.glob("run*.nc")))
    forcing = write_forcing(tmp_path / f"frc{n}.nc", list(rate_days), list(rates))
    return release_source(register(write_run(tmp_path / f"run{n}.nc", **kw)), forcing)


def transitions(records):
    return [r for r in records if r.id == "cdr.release_transition"]


def test_a_month_that_switches_on(tmp_path, register, site):
    # forcing: off before day 2, on from day 2. The window of day 2 starts with the new
    # record: inside a segment the model applies it one step late
    days = [FIRST_DAY - 5, FIRST_DAY + 2]
    got = run_release(
        tmp_path,
        register,
        site,
        rate_days=days,
        rates=(0.0, 100.0),
        n=4,
        ALK_source=lambda i: uniform_release([0.0, 0.0, 100.0 * (1 - 1 / N), 100.0][i]),
    )
    assert got["cdr.source_while_off"].value == 0.0
    assert got["cdr.source_rate"].level == "pass"
    assert got["cdr.source_spread"].value == pytest.approx(0.0, abs=1e-12)
    # day 1 [D1, D2) is off by both rules: a release there is a release while off
    early = run_release(
        tmp_path,
        register,
        site,
        rate_days=days,
        rates=(0.0, 100.0),
        n=4,
        ALK_source=lambda i: uniform_release(100.0 if i >= 1 else 0.0),
    )
    assert early["cdr.source_while_off"].level == "stop"


def test_the_window_after_a_release_ends_inside_a_segment_is_info(
    tmp_path, register, site
):
    # off from day 1: the model still applies the old rate during the window of day 1
    records = run_records(
        tmp_path,
        register,
        [FIRST_DAY - 5, FIRST_DAY + 1],
        (100.0, 0.0),
        n=3,
        ALK_source=lambda i: uniform_release([100.0, 60.0, 0.0][i]),
    )
    got = judged(records, site)
    (transition,) = transitions(records)
    assert transition.level == "info"
    assert transition.when.startswith("2012-01-02")
    assert got["cdr.source_rate"].level == "pass"
    assert got["cdr.source_while_off"].level == "pass"
    assert got["cdr.source_while_off"].value == 0.0


def test_a_forcing_time_inside_a_window_is_info(tmp_path, register, site):
    records = run_records(
        tmp_path,
        register,
        [FIRST_DAY - 1, FIRST_DAY + 0.5],
        (10.0, 20.0),
        n=2,
        ALK_source=lambda i: uniform_release([15.0, 20.0][i]),
    )
    got = judged(records, site)
    (transition,) = transitions(records)
    assert "10" in transition.message and "20" in transition.message
    assert "cdr.source_spread judges" in transition.message
    assert transition.level == "info"
    assert got["cdr.source_rate"].value == pytest.approx(0.0, abs=1e-12)


def test_a_forcing_time_inside_a_window_with_no_dt_is_unevaluated(
    tmp_path, register, site
):
    # without dt the change cannot be placed: it may fall in the window's last step
    records = run_records(
        tmp_path,
        register,
        [FIRST_DAY - 1, FIRST_DAY + 0.5],
        (10.0, 20.0),
        n=2,
        dt=None,
        ALK_source=lambda i: uniform_release([15.0, 20.0][i]),
    )
    (transition,) = transitions(records)
    assert transition.level == UNEVALUATED
    assert judge(transition, site).level == UNEVALUATED


def test_the_window_after_a_transition_is_judged_normally(tmp_path, register, site):
    days = [FIRST_DAY - 5, FIRST_DAY + 2]
    got = run_release(
        tmp_path,
        register,
        site,
        rate_days=days,
        rates=(0.0, 100.0),
        n=4,
        ALK_source=lambda i: uniform_release([0.0, 0.0, 100.0 * (1 - 1 / N), 150.0][i]),
    )
    assert got["cdr.source_rate"].value == pytest.approx(0.5)
    assert got["cdr.source_rate"].level == "stop"
    off = run_release(
        tmp_path,
        register,
        site,
        rate_days=[FIRST_DAY - 5, FIRST_DAY + 1],
        rates=(100.0, 0.0),
        n=3,
        ALK_source=lambda i: uniform_release([100.0, 60.0, 1e-9][i]),
    )
    assert off["cdr.source_while_off"].level == "stop"


def test_the_forcing_is_a_step_function_the_model_reads_one_step_late(
    tmp_path, register, site
):
    # the time at D+1 is the start of window 1: the model runs its first step at 10
    records = run_records(
        tmp_path,
        register,
        [FIRST_DAY - 1, FIRST_DAY + 1, FIRST_DAY + 3.5],
        (10.0, 20.0, 30.0),
        n=3,
        ALK_source=lambda i: uniform_release(
            [10.0, 10.0 / N + 20.0 * (N - 1) / N, 20.0][i]
        ),
    )
    got = judged(records, site)
    assert not transitions(records)
    assert got["cdr.source_rate"].value == pytest.approx(0.0, abs=1e-12)


def test_a_restart_turn_on_is_judged_on_its_first_day(tmp_path, register, site):
    rate = 92370.0
    days, rates = [FIRST_DAY - 92, FIRST_DAY], (0.0, rate)
    for day1, level in ((rate, "pass"), (0.5 * rate, "stop")):
        got = run_release(
            tmp_path,
            register,
            site,
            rate_days=days,
            rates=rates,
            n=3,
            ALK_source=lambda i: uniform_release([day1, rate, rate][i]),
        )
        assert got["cdr.source_rate"].level == level
    assert got["cdr.source_rate"].value == pytest.approx(0.5, abs=1e-2)


def test_a_mid_segment_first_day_is_judged_but_not_in_the_spread(
    tmp_path, register, site
):
    rate = 100.0
    got = run_release(
        tmp_path,
        register,
        site,
        rate_days=[FIRST_DAY - 10, FIRST_DAY + 1],
        rates=(0.0, rate),
        n=3,
        ALK_source=lambda i: uniform_release([0.0, rate * (1 - 1 / N), rate][i]),
    )
    assert got["cdr.source_rate"].level == "pass"
    assert got["cdr.source_spread"].value == pytest.approx(0.0, abs=1e-12)
    assert got["cdr.source_while_off"].level == "pass"


def _daily_varying(i):
    """Return the total of window ``i`` when its record at the start is applied a step late."""
    before, now = 100.0 + 10 * i, 110.0 + 10 * i
    return before / N + now * (N - 1) / N


def test_daily_varying_forcing_is_judged_and_its_spread_is_info(
    tmp_path, register, site
):
    days = [FIRST_DAY - 1 + i for i in range(5)]
    rates = [100.0 + 10 * i for i in range(5)]
    got = run_release(
        tmp_path,
        register,
        site,
        rate_days=days,
        rates=rates,
        n=3,
        ALK_source=lambda i: uniform_release(_daily_varying(i)),
    )
    assert got["cdr.source_rate"].level == "pass"
    assert got["cdr.depth_profile"].level == "pass"
    assert got["cdr.source_spread"].level == "info"
    assert got["cdr.source_spread"].value is None
    wrong = run_release(
        tmp_path,
        register,
        site,
        rate_days=days,
        rates=rates,
        n=3,
        ALK_source=lambda i: uniform_release(
            _daily_varying(i) * (1.01 if i == 1 else 1)
        ),
    )
    assert wrong["cdr.source_rate"].level == "stop"


@pytest.mark.parametrize(("dt", "is_transition"), [(DT, False), (None, True)])
def test_a_record_in_the_last_step_belongs_to_the_next_window(
    tmp_path, register, site, dt, is_transition
):
    frc = write_forcing(
        tmp_path / "frc.nc", [FIRST_DAY - 10, FIRST_DAY + 1 - 60 / DAY], [100.0, 0.0]
    )
    name = register(
        write_run(
            tmp_path / "cdr.nc",
            n=2,
            dt=dt,
            ALK_source=lambda i: uniform_release([100.0, 0.0][i]),
        )
    )
    records = release_source(name, frc)
    assert bool(transitions(records)) is is_transition
    if not is_transition:
        got = judged(records, site)
        assert got["cdr.source_rate"].level == "pass"
        assert got["cdr.source_while_off"].level == "pass"


def test_a_turn_off_at_a_window_start_is_a_transition(tmp_path, register):
    records = run_records(
        tmp_path,
        register,
        [FIRST_DAY - 5, FIRST_DAY + 1],
        (100.0, 0.0),
        n=3,
        ALK_source=lambda i: uniform_release([100.0, 100.0 / N, 0.0][i]),
    )
    (transition,) = transitions(records)
    assert "cannot be told apart" in transition.message
    assert "release-off windows after it" in transition.message
    assert transition.level == "info"


@pytest.mark.parametrize(
    ("dt", "why"), [(None, "no usable dt"), (7000.0, "not a whole number of dt")]
)
def test_a_start_change_with_no_usable_dt_is_unevaluated_not_an_error(
    tmp_path, register, site, dt, why
):
    records = run_records(
        tmp_path,
        register,
        [FIRST_DAY - 10, FIRST_DAY + 1],
        (0.0, 100.0),
        n=3,
        dt=dt,
        ALK_source=lambda i: uniform_release([0.0, 100.0, 100.0][i]),
    )
    (transition,) = transitions(records)
    assert why in transition.message
    assert transition.level == UNEVALUATED
    assert judge(transition, site).level == UNEVALUATED


def test_the_depth_profile_is_built_at_the_release_columns_only(
    tmp_path, register, site, monkeypatch
):
    from ocean_metrics import roms

    forcing = write_forcing(tmp_path / "frc.nc", [FIRST_DAY - 10], [100.0])
    name = register(
        write_run(tmp_path / "run.nc", n=1, ALK_source=uniform_release(100.0))
    )
    release_source(name, forcing)  # opening the source builds its own depths
    seen = []
    real = roms._s_to_z

    def spy(sigma, cs, h, zeta, hc, vtransform):
        seen.append(np.shape(h))
        return real(sigma, cs, h, zeta, hc, vtransform)

    monkeypatch.setattr(roms, "_s_to_z", spy)
    release_source(name, forcing)
    assert seen == [(1, 1)]


def test_a_source_that_states_no_vtransform_is_judged(tmp_path, register, site):
    got = run_release(
        tmp_path,
        register,
        site,
        n=1,
        vtransform=None,
        ALK_source=uniform_release(100.0),
    )
    assert got["cdr.depth_profile"].value == pytest.approx(0.0, abs=1e-9)


def test_the_depth_profile_uses_the_h_of_the_release_columns(tmp_path, register, site):
    h = np.full((NY, NX), H)
    h[1, 1], h[2, 2] = 40.0, 400.0
    a = np.zeros((NS, NY, NX))
    for row, col in ((1, 1), (2, 2)):
        dz = np.diff(
            h[row, col] * (HC * SIGMA_W + h[row, col] * CS_W) / (HC + h[row, col])
        )
        a[:, row, col] = 50.0 * dz / dz.sum()
    got = run_release(tmp_path, register, site, n=1, h=h, ALK_source=a)
    assert got["cdr.depth_profile"].value == pytest.approx(0.0, abs=1e-9)
    assert got["cdr.depth_profile"].level == "pass"


@pytest.mark.parametrize(
    ("alk_alt", "dic_alt", "field"),
    [
        (0.0, np.nan, "DIC_ALT_source"),
        (np.nan, 5.0, "ALK_ALT_source"),
        (9.96921e36, 0.0, "ALK_ALT_source"),
    ],
)
def test_a_non_finite_or_filled_counterfactual_source_is_unevaluated(
    tmp_path, register, site, alk_alt, dic_alt, field
):
    def cell(value):
        a = np.zeros((NS, NY, NX))
        a[1, 1, 1] = value
        return a

    got = run_release(
        tmp_path,
        register,
        site,
        n=1,
        ALK_source=uniform_release(100.0),
        ALK_ALT_source=cell(alk_alt),
        DIC_ALT_source=cell(dic_alt),
    )
    assert got["cdr.alt_source"].level == "unevaluated"
    assert field in got["cdr.alt_source"].message
    assert got["cdr.source_rate"].level == "pass"


def test_a_filled_counterfactual_cell_on_land_is_ignored(tmp_path, register, site):
    a = np.zeros((NS, NY, NX))
    a[:, LAND[0], LAND[1]] = np.nan
    got = run_release(
        tmp_path,
        register,
        site,
        n=1,
        ALK_source=uniform_release(100.0),
        ALK_ALT_source=a,
    )
    assert got["cdr.alt_source"].level == "pass"


def test_a_forcing_time_without_units_raises(tmp_path, register):
    frc = write_forcing(tmp_path / "frc.nc", [FIRST_DAY - 1], [1.0], units=None)
    name = register(write_run(tmp_path / "cdr.nc", n=1))
    # the long_name still states an epoch, but no unit
    with pytest.raises(ValueError, match="cdr_time"):
        release_source(name, frc)


def test_a_forcing_without_alk_raises(tmp_path, register):
    frc = write_forcing(
        tmp_path / "frc.nc", [FIRST_DAY - 1], [1.0], tracers=("DIC", "DOC")
    )
    name = register(write_run(tmp_path / "cdr.nc", n=1))
    with pytest.raises(ValueError, match="no ALK tracer"):
        release_source(name, frc)


def test_a_forcing_starting_after_the_first_window_raises(tmp_path, register):
    frc = write_forcing(tmp_path / "frc.nc", [FIRST_DAY + 5], [1.0])
    name = register(write_run(tmp_path / "cdr.nc", n=1))
    with pytest.raises(ValueError, match="starts at"):
        release_source(name, frc)


def test_a_missing_variable_raises(tmp_path, register):
    frc = write_forcing(tmp_path / "frc.nc", [FIRST_DAY - 1], [1.0])
    name = register(write_run(tmp_path / "cdr.nc", n=1, omit=("DIC_ALT_source",)))
    with pytest.raises(ValueError, match="DIC_ALT_source"):
        release_source(name, frc)


def test_another_vtransform_raises(tmp_path, register):
    frc = write_forcing(tmp_path / "frc.nc", [FIRST_DAY - 1], [100.0])
    name = register(
        write_run(
            tmp_path / "cdr.nc", n=1, vtransform=1, ALK_source=uniform_release(100.0)
        )
    )
    with pytest.raises(ValueError, match="Vtransform"):
        release_source(name, frc)


# -- delta_omega ------------------------------------------------------------------------


def _omega(i, peak):
    """CO3 above its counterfactual by ``peak`` * the saturation (2.0) in one cell."""
    co3 = np.full((NS, NY, NX), 3.0)
    co3[1, 1, 2] += 2.0 * peak
    return co3


def test_domega_max_and_second_max(tmp_path, register, site):
    peaks = [0.2, 0.7, 0.4]
    name = register(
        write_run(tmp_path / "cdr.nc", n=3, CO3=lambda i: _omega(i, peaks[i]))
    )
    got = judged(delta_omega(name), site)
    assert got["cdr.domega_max"].value == pytest.approx(0.7)
    assert got["cdr.domega_max"].level == "report"
    assert got["cdr.domega_max"].where == {"lon": 202.0, "lat": 11.0}
    assert got["cdr.domega_second_max"].value == pytest.approx(0.4)
    assert got["cdr.domega_second_max"].level == "pass"


def test_domega_above_the_limit_on_two_days_stops(tmp_path, register, site):
    peaks = [1.5, 1.2]
    name = register(
        write_run(tmp_path / "cdr.nc", n=2, CO3=lambda i: _omega(i, peaks[i]))
    )
    got = judged(delta_omega(name), site)
    assert got["cdr.domega_second_max"].level == "stop"


def test_domega_with_one_record_has_no_second_max(tmp_path, register, site):
    name = register(write_run(tmp_path / "cdr.nc", n=1, CO3=lambda i: _omega(i, 0.3)))
    got = judged(delta_omega(name), site)
    assert got["cdr.domega_max"].value == pytest.approx(0.3)
    assert got["cdr.domega_second_max"].level == "info"
    assert got["cdr.domega_second_max"].value is None


def test_domega_skips_cells_that_are_not_valid(tmp_path, register, site):
    co3 = np.full((NS, NY, NX), 3.0)
    co3[0, 1, 1] = 1e35  # a fill
    sat = np.full((NS, NY, NX), 2.0)
    sat[0, 2, 2] = 0.0  # not above 0
    co3[0, 2, 2] = 50.0
    name = register(write_run(tmp_path / "cdr.nc", n=1, CO3=co3, co3_sat_arag=sat))
    got = judged(delta_omega(name), site)
    assert got["cdr.domega_max"].value == pytest.approx(0.0)


def test_domega_skips_a_filled_counterfactual(tmp_path, register, site):
    alt = np.full((NS, NY, NX), 3.0)
    alt[0, 1, 1] = -1e37  # without the |alt| clause this cell would give a huge value
    name = register(write_run(tmp_path / "cdr.nc", n=1, CO3_ALT_CO2=alt))
    got = judged(delta_omega(name), site)
    assert got["cdr.domega_max"].value == pytest.approx(0.0)


def test_a_record_with_no_valid_cell_is_unevaluated(tmp_path, register, site):
    name = register(
        write_run(tmp_path / "cdr.nc", n=2, co3_sat_arag=lambda i: 2.0 if i else 0.0)
    )
    got = judged(delta_omega(name), site)
    assert got["cdr.domega_max"].level == "unevaluated"
    assert got["cdr.domega_second_max"].level == "unevaluated"
    assert "no valid cell" in got["cdr.domega_max"].message
    assert got["cdr.domega_max"].cause is None  # one record still has valid cells


@pytest.mark.parametrize("field", ["CO3", "CO3_ALT_CO2", "co3_sat_arag"])
def test_one_record_that_was_never_written_is_a_fault(tmp_path, register, site, field):
    fill = {field: lambda i: 9.96921e36 if i == 1 else 2.0}
    name = register(write_run(tmp_path / "cdr.nc", n=3, **fill))
    got = judged(delta_omega(name), site)
    for check_id in ("cdr.domega_max", "cdr.domega_second_max"):
        assert (got[check_id].level, got[check_id].cause) == ("unevaluated", "fault")


def test_no_valid_cell_in_any_record_is_a_fault(tmp_path, register, site):
    name = register(write_run(tmp_path / "cdr.nc", n=2, co3_sat_arag=0.0))
    got = judged(delta_omega(name), site)
    for check_id in ("cdr.domega_max", "cdr.domega_second_max"):
        assert got[check_id].cause == "fault"


def test_domega_missing_variable_raises(tmp_path, register):
    name = register(write_run(tmp_path / "cdr.nc", n=1, omit=("co3_sat_arag",)))
    with pytest.raises(ValueError, match="co3_sat_arag"):
        delta_omega(name)


# -- zero_test --------------------------------------------------------------------------


def test_zero_test_passes_on_identical_fields(tmp_path, register, site):
    name = register(write_run(tmp_path / "z.nc", n=2))
    (record,) = [judge(r, site) for r in zero_test(name)]
    assert record.id == "cdr.zero_test"
    assert record.value == 0.0 and record.level == "pass"


@pytest.mark.parametrize(
    ("fields", "expected", "quantity"),
    [
        ({"ALK": lambda i: 2300.0 + (0.5 if i else 0.0)}, 0.5, "ALK - ALK_ALT_CO2"),
        ({"FG_CO2": 0.25}, 0.25, "FG_CO2 - FG_ALT_CO2"),
    ],
)
def test_zero_test_stops_on_a_difference(
    tmp_path, register, site, fields, expected, quantity
):
    name = register(write_run(tmp_path / "z.nc", n=2, **fields))
    (record,) = [judge(r, site) for r in zero_test(name)]
    assert record.value == pytest.approx(expected)
    assert record.quantity == quantity
    assert record.level == "stop"


def test_zero_test_missing_variable_raises(tmp_path, register):
    name = register(write_run(tmp_path / "z.nc", n=1, omit=("FG_ALT_CO2",)))
    with pytest.raises(ValueError, match="FG_ALT_CO2"):
        zero_test(name)


def test_zero_test_with_a_non_finite_value_is_unevaluated(tmp_path, register, site):
    alk = np.full((NS, NY, NX), 2300.0)
    alk[1, 1, 1] = np.nan
    name = register(write_run(tmp_path / "z.nc", n=1, ALK=alk))
    (record,) = [judge(r, site) for r in zero_test(name)]
    assert record.level == "unevaluated"
    assert record.value is None
    assert record.cause is None  # most of the field is usable


@pytest.mark.parametrize("field", ["ALK", "ALK_ALT_CO2"])
def test_zero_test_of_a_field_with_no_usable_wet_cell_is_a_fault(
    tmp_path, register, site, field
):
    dead = np.full((NS, NY, NX), np.nan)
    name = register(write_run(tmp_path / "z.nc", n=1, **{field: dead}))
    (record,) = [judge(r, site) for r in zero_test(name)]
    assert (record.level, record.cause) == ("unevaluated", "fault")


def test_zero_test_reads_on_past_a_bad_cell_to_a_record_with_no_value(
    tmp_path, register, site
):
    alk = np.full((3, NS, NY, NX), 2300.0)
    alk[0, 1, 1, 1] = np.nan
    name = register(write_run(tmp_path / "z.nc", n=3, ALK=lambda i: alk[i]))
    (record,) = [judge(r, site) for r in zero_test(name)]
    assert (record.level, record.cause) == ("unevaluated", None)
    assert "2012-01-0" in record.message
    alk[1] = np.nan
    name = register(write_run(tmp_path / "y.nc", n=3, ALK=lambda i: alk[i]))
    (record,) = [judge(r, site) for r in zero_test(name)]
    assert (record.level, record.cause) == ("unevaluated", "fault")


def test_zero_test_with_a_fill_in_both_fields_is_unevaluated(tmp_path, register, site):
    fill = np.full((NS, NY, NX), 2300.0)
    fill[1, 1, 1] = 9.96921e36
    name = register(write_run(tmp_path / "z.nc", n=1, ALK=fill, ALK_ALT_CO2=fill))
    (record,) = [judge(r, site) for r in zero_test(name)]
    assert record.level == "unevaluated"
    assert "fill" in record.message


def test_land_cells_do_not_count(tmp_path, register, site):
    alk = np.full((NS, NY, NX), 2300.0)
    alk[:, LAND[0], LAND[1]] = np.nan  # land holds junk
    name = register(write_run(tmp_path / "z.nc", n=1, ALK=alk))
    (record,) = [judge(r, site) for r in zero_test(name)]
    assert record.level == "pass"


# -- through the suite runner -----------------------------------------------------------


def _suite(tmp_path, name, forcing, limits_file):
    import yaml

    suite = {
        "name": "release",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "limits": str(limits_file),
        "pages": [
            {
                "title": "release source",
                "check": {
                    "call": "ocean_metrics.release_checks:release_source",
                    "args": {"source": name, "forcing": str(forcing)},
                },
            },
            {
                "title": "zero",
                "check": {
                    "call": "ocean_metrics.release_checks:zero_test",
                    "args": {"source": name},
                },
            },
        ],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.dump(suite))
    return path


@pytest.mark.parametrize(("scale", "verdict"), [(1.0, "info"), (1.5, "stop")])
def test_a_suite_of_check_pages_gives_the_verdict(tmp_path, register, scale, verdict):
    import matplotlib.pyplot as plt

    from ocean_metrics.suites.run import run_suite

    # a release-on window, a transition window (info), and a release-off window
    frc = write_forcing(
        tmp_path / "frc.nc", [FIRST_DAY - 1, FIRST_DAY + 1], [100.0, 0.0]
    )
    name = register(
        write_run(
            tmp_path / "cdr.nc",
            n=3,
            ALK_source=lambda i: uniform_release(100.0 * scale if i == 0 else 0.0),
        )
    )
    site = tmp_path / "site-limits.yaml"
    site.write_text(textwrap.dedent(SITE))
    try:
        result = run_suite(_suite(tmp_path, name, frc, site))
    finally:
        plt.close("all")
    assert result.verdict == verdict


def test_an_all_on_month_through_the_suite_runner_is_info(tmp_path, register):
    import matplotlib.pyplot as plt

    from ocean_metrics.suites.run import run_suite

    frc = write_forcing(tmp_path / "frc.nc", [FIRST_DAY - 1], [100.0])
    name = register(
        write_run(tmp_path / "cdr.nc", n=3, ALK_source=uniform_release(100.0))
    )
    site = tmp_path / "site-limits.yaml"
    site.write_text(textwrap.dedent(SITE))
    try:
        result = run_suite(_suite(tmp_path, name, frc, site))
    finally:
        plt.close("all")
    assert result.verdict == "info"


def test_an_explicit_dt_stands_in_for_a_missing_attribute(tmp_path, register, site):
    rate = 100.0
    for day1, level in ((rate, "pass"), (0.5 * rate, "stop")):
        n = len(list(tmp_path.glob("run*.nc")))
        forcing = write_forcing(
            tmp_path / f"frc{n}.nc", [FIRST_DAY - 10, FIRST_DAY], [0.0, rate]
        )
        name = register(
            write_run(
                tmp_path / f"run{n}.nc",
                n=3,
                dt=None,
                ALK_source=lambda i, d=day1: uniform_release([d, rate, rate][i]),
            )
        )
        got = judged(release_source(name, forcing, dt=DT), site)
        assert got["cdr.source_rate"].level == level


@pytest.mark.parametrize("dt", [DT * 2, 0.0, float("nan")])
def test_a_bad_or_conflicting_dt_raises(tmp_path, register, dt):
    forcing = write_forcing(tmp_path / "frc.nc", [FIRST_DAY - 10], [100.0])
    name = register(
        write_run(tmp_path / "run.nc", n=1, ALK_source=uniform_release(100.0))
    )
    with pytest.raises(ValueError, match="dt"):
        release_source(name, forcing, dt=dt)
