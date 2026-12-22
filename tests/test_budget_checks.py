"""The budget check of a CDR run: ``budget_closure``.

The runs here are small synthetic ``_rst``, ``_cdr`` and ``_uscl`` files that carry no
grid, registered with a separate grid file (``make_kerchunk(..., grid=)``). The grid
has one interior and one edge land cell. The dose is 100 meq/s for three days,
25920 mol, of which 2 meq/s leaves through the east boundary.
"""

from __future__ import annotations

import json
import textwrap

import netCDF4
import numpy as np
import pytest
import xarray as xr

from ocean_metrics import build, limits, run_reading, sources
from ocean_metrics.budget_checks import budget_closure
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, judge

NS, NY, NX = 3, 5, 6
HC = 20.0
SIGMA_W = np.array([-1.0, -2 / 3, -1 / 3, 0.0])
CS_W = np.array([-1.0, -0.25, -0.05, 0.0])
LAND = ((2, 3), (0, 1))  # one inside the outer ring, one on it
CELL = (1, 1)  # a wet interior cell
DAY = 86400.0
#: day number of 2012-01-01, the release start, since 2000-01-01
D0 = int((np.datetime64("2012-01-01") - np.datetime64("2000-01-01")).astype(int))
RATE, EAST = 100.0, 2.0  # meq/s
DOSE = 3 * DAY * RATE  # meq
EXPORT = 3 * DAY * EAST  # meq
#: 11 wet interior cells of 100 m water and 1e6 m2
VOLUME = 11 * 100.0 * 1e6
EXCESS = (DOSE - EXPORT) / VOLUME
RHO = ("eta_rho", "xi_rho")

SITE = """
checks:
  cdr.budget_closure: {stop: {above: 0.02}, basis: b}
"""


def interior_wet():
    wet = np.zeros((NY, NX), dtype=bool)
    wet[1:-1, 1:-1] = True
    for cell in LAND:
        wet[cell] = False
    return wet


def write_grid(path, h=None, pm=None, pn=None, omit=(), edges=slice(None)):
    """Write a grid file; ``edges`` picks the layer edges its ``_w`` profiles keep."""
    lon, lat = np.meshgrid(200.0 + np.arange(NX), 10.0 + np.arange(NY))
    mask = np.ones((NY, NX))
    for cell in LAND:
        mask[cell] = 0.0
    flat = np.full((NY, NX), 1e-3)
    static = {
        "lon_rho": lon,
        "lat_rho": lat,
        "mask_rho": mask,
        "h": np.full((NY, NX), 100.0) if h is None else h,
        "angle": np.zeros((NY, NX)),
        "pm": flat if pm is None else pm,
        "pn": flat if pn is None else pn,
    }
    profiles = {
        "sigma_w": SIGMA_W[edges],
        "Cs_w": CS_W[edges],
        "sigma_r": (SIGMA_W[1:] + SIGMA_W[:-1]) / 2,
        "Cs_r": (CS_W[1:] + CS_W[:-1]) / 2,
    }
    with netCDF4.Dataset(path, "w") as nc:
        for name, size in (
            ("s_rho", NS),
            ("s_w", SIGMA_W[edges].size),
            *zip(RHO, (NY, NX)),
        ):
            nc.createDimension(name, size)
        nc.hc, nc.theta_s, nc.theta_b = HC, 5.0, 2.0
        for name, value in static.items():
            if name not in omit:
                nc.createVariable(name, "f8", RHO)[:] = value
        for name, value in profiles.items():
            if name not in omit:
                dim = "s_w" if name.endswith("_w") else "s_rho"
                nc.createVariable(name, "f8", (dim,))[:] = value
    return path


def write_output(path, ends, fields, window=None):
    """Write a file of records ending at ``ends`` (seconds since 2000).

    ``fields`` maps a name to ``(dims after time, values)``; values broadcast over
    ``(len(ends), *dims)``. ``window`` is each record's length, ``None`` for a restart.
    """
    sizes = {"s_rho": NS, "eta_rho": NY, "xi_rho": NX}
    ends = np.asarray(ends, dtype="float64")
    with netCDF4.Dataset(path, "w") as nc:
        nc.title = "run"  # no grid, hc or theta_s, as the model writes them
        nc.createDimension("time", None)
        for name, size in sizes.items():
            nc.createDimension(name, size)
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        t[:] = ends
        if window is not None:
            for name, values in (
                ("avg_begin_time", ends - window),
                ("avg_end_time", ends),
            ):
                var = nc.createVariable(name, "f8", ("time",))
                var.units = "second"
                var[:] = values
        for name, (dims, value) in fields.items():
            shape = (len(ends), *(sizes[d] for d in dims))
            nc.createVariable(name, "f8", ("time", *dims))[:] = np.broadcast_to(
                value, shape
            )
    return path


def cell_field(value, cell=CELL, level=0, background=0.0):
    """Return a 3-D field of ``background`` with ``value`` at one point."""
    a = np.full((NS, NY, NX), background)
    a[(level, *cell)] = value
    return a


def rst_fields(excess=EXCESS, zeta=0.0, omit=()):
    alt = np.full((NS, NY, NX), 2300.0)
    fields = {
        "ALK": (("s_rho", *RHO), alt + excess),
        "ALK_ALT_CO2": (("s_rho", *RHO), alt),
        "zeta": (RHO, zeta),
    }
    return {n: f for n, f in fields.items() if n not in omit}


def side(point, value, along="eta_rho"):
    """Return a boundary export of ``value`` at one point of the side."""
    a = np.zeros((NS, NY if along == "eta_rho" else NX))
    a[point] = value
    return (("s_rho", along), a)


@pytest.fixture
def run(tmp_path, isolated_catalogs):
    """Return ``build_run(**overrides) -> budget_closure's four arguments``.

    Each stream is a list of files, a file ``(record ends in days after D0, fields)``.
    """
    counter = iter(range(1000))

    def register(stream, files, window, grid):
        n = next(counter)
        name = f"{stream}{n}"
        paths = [
            write_output(
                tmp_path / f"{name}_{i}.nc",
                (D0 + np.asarray(days)) * DAY,
                fields,
                window,
            )
            for i, (days, fields) in enumerate(files)
        ]
        ref = build.make_kerchunk(
            paths, tmp_path / f"{name}.json", grid=grid, keep="all"
        )
        cat = build.new_catalog(title="budget")
        build.add_source(cat, name, str(ref))
        build.save(cat, isolated_catalogs / f"c{name}.yaml")
        sources.read.cache_clear()
        return f"c{name}:{name}"

    def build_run(
        rst=None, cdr=None, uscl=None, rates=(RATE,), days=(0,), grid=None, **windows
    ):
        n = next(counter)
        grid = write_grid(tmp_path / f"grid{n}.nc", **(grid or {}))
        if rst is None:
            rst = [([3], rst_fields())]
        if cdr is None:
            cdr = [([1, 2, 3], dose_fields())]
        if uscl is None:
            uscl = [(hours(0, 3), {"ALK_add_east": side((0, 1), EAST)})]
        forcing = write_forcing(tmp_path / f"frc{n}.nc", D0 + np.asarray(days), rates)
        return {
            "restart": register("rst", rst, None, grid),
            "release": register("cdr", cdr, windows.get("cdr_window", DAY), grid),
            "export": register("uscl", uscl, windows.get("uscl_window", 3600.0), grid),
            "forcing": forcing,
        }

    yield build_run
    sources.read.cache_clear()


def hours(first, last):
    """Return the ends of the hourly windows from day ``first`` to day ``last``."""
    return first + np.arange(1, round((last - first) * 24) + 1) / 24


def dose_fields(value=None):
    value = cell_field(RATE) if value is None else value
    return {"ALK_source": (("s_rho", *RHO), value)}


def write_forcing(path, days, rates, with_flux=True):
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("ncdr_time", len(days))
        nc.createDimension("ntracer", 2)
        nc.createDimension("ncdr", 1)
        nc.createDimension("namelen", 8)
        t = nc.createVariable("cdr_time", "f8", ("ncdr_time",))
        t.units = "days"
        t.long_name = "relative time: days since 2000-01-01 00:00:00"
        t[:] = days
        names = nc.createVariable("tracer_name", "S1", ("ntracer", "namelen"))
        names[:] = netCDF4.stringtochar(np.array(["DIC", "ALK"], dtype="S8"))
        if with_flux:
            flux = np.full((len(days), 2, 1), 7.0)
            flux[:, 1, 0] = rates
            dims = ("ncdr_time", "ntracer", "ncdr")
            nc.createVariable("cdr_trcflx", "f8", dims)[:] = flux
    return path


@pytest.fixture
def site(tmp_path):
    path = tmp_path / "site.yaml"
    path.write_text(textwrap.dedent(SITE))
    return limits.load(path)


def by_id(records):
    return {r.id: r for r in records}


def mols(got):
    return tuple(
        got[f"cdr.budget_{what}"].value for what in ("inventory", "export", "dose")
    )


def assert_closes(records, site):
    got = by_id(records)
    closure = got["cdr.budget_closure"]
    assert closure.value == pytest.approx(0.0, abs=1e-9)
    assert judge(closure, site).level == "pass"
    assert mols(got) == pytest.approx((25401.6, 518.4, 25920.0))


def assert_unevaluated(records, match, known, cause=None):
    got = by_id(records)
    closure = got.pop("cdr.budget_closure")
    assert closure.level == UNEVALUATED
    assert closure.cause == cause
    assert closure.value is None
    assert match in closure.message
    assert set(got) == {f"cdr.budget_{k}" for k in known}


ALL = ("inventory", "export", "dose")


def test_a_closed_budget_passes(run, site):
    records = budget_closure(**run())
    assert [r.id for r in records] == [
        "cdr.budget_closure",
        "cdr.budget_inventory",
        "cdr.budget_export",
        "cdr.budget_dose",
    ]
    assert_closes(records, site)
    assert records[0].level is None
    assert records[0].when.startswith("2012-01-04T00:00")
    # with no limit of the site's, the closure is not judged and the rest are reported
    levels = [judge(r, limits.load()).level for r in records]
    assert levels == [UNEVALUATED, "info", "info", "info"]


def test_the_outer_ring_and_land_are_left_out(run, site):
    excess = np.full((NS, NY, NX), 1e3)
    excess[:, interior_wet()] = EXCESS
    assert_closes(budget_closure(**run(rst=[([3], rst_fields(excess))])), site)


def test_the_inventory_uses_zeta_depth_and_cell_area(run):
    j, i = np.mgrid[0:NY, 0:NX]
    h, zeta = 40.0 + 7 * i + 3 * j, 0.1 * i - 0.2 * j
    pm, pn = 1e-3 / (1 + 0.1 * i), 1e-3 / (1 + 0.05 * j)
    records = budget_closure(
        **run(rst=[([3], rst_fields(0.5, zeta))], grid={"h": h, "pm": pm, "pn": pn})
    )
    wet = interior_wet()
    expected = 0.5 * ((h + zeta) / (pm * pn))[wet].sum() / 1000
    assert by_id(records)["cdr.budget_inventory"].value == pytest.approx(expected)


def test_each_layer_has_its_own_thickness(run):
    excess = np.broadcast_to(np.array([1.0, 2.0, 3.0]).reshape(NS, 1, 1), (NS, NY, NX))
    records = budget_closure(**run(rst=[([3], rst_fields(excess))]))
    # bottom to top the layers are 1225/18, 400/18 and 175/18 m thick
    expected = 11 * 1e6 * (1 * 1225 + 2 * 400 + 3 * 175) / 18 / 1000
    assert by_id(records)["cdr.budget_inventory"].value == pytest.approx(expected)


def test_every_boundary_present_is_summed(run):
    fields = {
        "ALK_add_east": side((0, 1), 2.0),
        "ALK_add_west": side((2, 3), -0.5),
        "ALK_add_north": side((1, 4), 0.25, "xi_rho"),
        "ALK_add_south": side((0, 0), 1.0, "xi_rho"),
    }
    for names, rate in ((list(fields), 2.75), (list(fields)[1::2], 0.5)):
        uscl = [(hours(0, 3), {n: fields[n] for n in names})]
        got = by_id(budget_closure(**run(uscl=uscl)))
        assert got["cdr.budget_export"].value == pytest.approx(3 * DAY * rate / 1000)


def test_an_export_file_with_no_boundary_raises(run):
    args = run(uscl=[(hours(0, 3), {"other": side((0, 0), 1.0)})])
    with pytest.raises(ValueError, match="no boundary export"):
        budget_closure(**args)


def two_records(first, second):
    """Join the fields of two restart records into one file's."""
    sizes = {"s_rho": NS, "eta_rho": NY, "xi_rho": NX}
    out = {}
    for name, (dims, _) in first.items():
        shape = tuple(sizes[d] for d in dims)
        values = [np.broadcast_to(f[name][1], shape) for f in (first, second)]
        out[name] = (dims, np.stack(values))
    return out


def test_monthly_files_out_of_order_use_the_last_restart_by_time(run, site, tmp_path):
    wrong = rst_fields(5.0)
    rst = [([2.99, 3], two_records(wrong, rst_fields())), ([0.99, 1], wrong)]
    cdr = [([3], dose_fields()), ([1, 2], dose_fields())]
    east = {"ALK_add_east": side((0, 1), EAST)}
    uscl = [(hours(2, 3), east), (hours(0, 1), east), (hours(1, 2), east)]
    args = run(rst=rst, cdr=cdr, uscl=uscl)
    assert not sources.read(args["restart"]).indexes["time"].is_monotonic_increasing
    records = budget_closure(**args)
    assert_closes(records, site)
    assert records[0].when.startswith("2012-01-04T00:00")


def test_a_dose_the_run_did_not_get_stops(run, site):
    args = run(cdr=[([1, 2, 3], dose_fields(cell_field(1.05 * RATE)))])
    closure = judge(budget_closure(**args)[0], site)
    assert closure.level == "stop"
    assert closure.value == pytest.approx(1 - 1 / 1.05)


@pytest.mark.parametrize("bad", [np.nan, 9.96921e36])
def test_a_bad_value_in_the_export_is_not_evaluated(run, bad):
    a = np.zeros((72, NS, NY))
    a[30, 1, 2] = bad
    args = run(uscl=[(hours(0, 3), {"ALK_add_east": (("s_rho", "eta_rho"), a)})])
    records = budget_closure(**args)
    assert_unevaluated(records, "ALK_add_east is not finite", ("inventory", "dose"))
    assert "2012-01-02T06:00" in records[0].message


@pytest.mark.parametrize("bad", [np.nan, 9.96921e36])
def test_a_bad_wet_value_is_not_evaluated_and_land_is_ignored(run, site, bad):
    args = run(rst=[([3], rst_fields(cell_field(bad, background=EXCESS)))])
    assert_unevaluated(budget_closure(**args), "ALK not finite", ("export", "dose"))
    args = run(cdr=[([1, 2, 3], dose_fields(cell_field(bad)))])
    assert_unevaluated(
        budget_closure(**args), "ALK_source is not finite", ("inventory", "export")
    )
    # on land, neither is read
    rst = [([3], rst_fields(cell_field(bad, LAND[0], background=EXCESS)))]
    source = cell_field(RATE)
    source[(0, *LAND[0])] = bad
    args = run(rst=rst, cdr=[([1, 2, 3], dose_fields(source))])
    assert_closes(budget_closure(**args), site)


@pytest.mark.parametrize("name", ["h", "pm"])
def test_a_bad_grid_cell_is_not_evaluated(run, name):
    field = np.full((NY, NX), {"h": 100.0, "pm": 1e-3}[name])
    field[CELL] = np.nan
    records = budget_closure(**run(grid={name: field}))
    assert_unevaluated(records, "the inventory is not finite", ("export", "dose"))


EAST_FIELDS = {"ALK_add_east": side((0, 1), EAST)}
#: the amount each stream gives
KNOWN = {"cdr": "dose", "uscl": "export"}


@pytest.mark.parametrize(
    ("streams", "match", "known", "cause"),
    [
        (
            {"uscl": [(hours(0, 1), EAST_FIELDS), (hours(2, 3), EAST_FIELDS)]},
            "a gap of 86400 s is between a window that ends at 2012-01-02T00:00:00",
            ("inventory", "dose"),
            FAULT,
        ),
        (
            {"uscl": [(hours(0, 3), EAST_FIELDS), (hours(1, 2), EAST_FIELDS)]},
            "an overlap of",
            ("inventory", "dose"),
            None,
        ),
        (
            {"uscl": [(hours(1, 3), EAST_FIELDS)]},
            "the first window after the release start 2012-01-01T00:00:00 begins at "
            "2012-01-02T00:00:00",
            ("inventory", "dose"),
            FAULT,
        ),
        (
            {"cdr": [([1, 2], dose_fields())]},
            "the last window ends at 2012-01-03T00:00:00, before the last restart",
            ("inventory", "export"),
            FAULT,
        ),
        (
            {"cdr": [([1, 3], dose_fields())]},
            "a gap of",
            ("inventory", "export"),
            FAULT,
        ),
        (
            # one day twice and one missing: the total length is right
            {"cdr": [([1, 3], dose_fields()), ([3], dose_fields())]},
            "a gap of",
            ("inventory", "export"),
            FAULT,
        ),
        (
            {"cdr": [([-2, -1], dose_fields())]},
            "no averaging window ends between the release start 2012-01-01T00:00:00 and "
            "the last restart at 2012-01-04T00:00:00: a file may be missing",
            ("inventory", "export"),
            FAULT,
        ),
    ],
    ids=["gap", "overlap", "late", "short", "cdr-gap", "swapped-day", "none"],
)
def test_windows_that_do_not_cover_the_release_are_not_evaluated(
    run, streams, match, known, cause
):
    args = run(**streams)
    records = budget_closure(**args)
    assert_unevaluated(records, match, known, cause)
    stream, source = (
        ("the boundary export", args["export"])
        if "uscl" in streams
        else ("the release diagnostics", args["release"])
    )
    assert records[0].message.startswith(f"{stream} ({source!r}): ")


@pytest.mark.parametrize("behind", [("cdr",), ("uscl",), ("cdr", "uscl")])
def test_output_past_the_last_restart_is_not_evaluated(run, behind):
    # the newest restart is gone: the one before it closes the budget of its own time
    streams = {
        "rst": [([2], rst_fields(EXCESS * 2 / 3))],
        "cdr": [([1, 2], dose_fields())],
        "uscl": [(hours(0, 2), EAST_FIELDS)],
    }
    assert budget_closure(**run(**streams))[0].value == pytest.approx(0.0, abs=1e-9)
    later = {"cdr": ([3], dose_fields()), "uscl": (hours(2, 3), EAST_FIELDS)}
    for stream in behind:
        streams[stream].append(later[stream])
    records = budget_closure(**run(**streams))
    past = (
        "run to 2012-01-04T00:00:00, past the last restart at 2012-01-03T00:00:00: a "
        "restart file may be missing or unreadable, or the run has written output since "
        "its last restart"
    )
    known = {"inventory", *(k for s, k in KNOWN.items() if s not in behind)}
    assert_unevaluated(records, past, known, FAULT)
    assert records[0].message.count(past) == len(behind)
    assert records[0].when == "2012-01-03T00:00:00"


def test_each_window_counts_for_its_own_length(run):
    # one day at 100 meq/s then two at 40; 6 hours at 2 meq/s then 66 at 8
    source = np.stack([cell_field(100.0), cell_field(40.0)])
    east = np.zeros((2, NS, NY))
    east[:, 0, 1] = 2.0, 8.0
    args = run(
        cdr=[([1, 3], dose_fields(source))],
        cdr_window=np.array([1, 2]) * DAY,
        uscl=[([0.25, 3], {"ALK_add_east": (("s_rho", "eta_rho"), east)})],
        uscl_window=np.array([0.25, 2.75]) * DAY,
    )
    got = by_id(budget_closure(**args))
    assert mols(got)[1:] == pytest.approx((22.5 * DAY / 1000, 180 * DAY / 1000))


def test_a_gap_is_judged_and_named_by_itself(run, site):
    # two windows a second short: each gap is within the tolerance
    window = np.full(72, 3600.0)
    window[[5, 40]] -= 1
    records = budget_closure(**run(uscl_window=window))
    assert judge(records[0], site).level == "pass"
    # with an hour missing as well, the message is about the hour
    ends = np.delete(hours(0, 3), 30)
    args = run(uscl=[(ends, EAST_FIELDS)], uscl_window=np.delete(window, 30))
    assert_unevaluated(
        budget_closure(**args),
        "a gap of 3600 s is between a window that ends at 2012-01-02T06:00:00 "
        "and the next, which begins at 2012-01-02T07:00:00",
        ("inventory", "dose"),
        FAULT,
    )


def test_a_missing_month_is_named_in_whole_seconds(run):
    args = run(
        rst=[([33], rst_fields())],
        cdr=[([1, 33], dose_fields())],
        uscl=[(hours(0, 33), EAST_FIELDS)],
    )
    assert_unevaluated(
        budget_closure(**args),
        "a gap of 2678400 s is between",
        ("inventory", "export"),
        FAULT,
    )


def test_a_release_that_starts_in_a_later_month_closes(run, site):
    # two days before the release, with an export that must not be counted
    cdr = [([-1, 0], dose_fields(0.0 * cell_field(0))), ([1, 2, 3], dose_fields())]
    before = {"ALK_add_east": side((0, 1), 999.0)}
    uscl = [(hours(-2, 0), before), (hours(0, 3), EAST_FIELDS)]
    args = run(cdr=cdr, uscl=uscl, days=(-10, 0), rates=(0.0, RATE))
    assert_closes(budget_closure(**args), site)


def test_a_release_that_starts_inside_a_window_is_not_evaluated(run):
    args = run(days=(0.5,))
    assert_unevaluated(
        budget_closure(**args),
        "the release starts at 2012-01-01T12:00:00, inside the window from "
        "2012-01-01T00:00:00 to 2012-01-02T00:00:00",
        ("inventory", "export"),
    )
    # a day lost later on is still a fault
    args = run(days=(0.5,), cdr=[([1, 3], dose_fields())])
    records = budget_closure(**args)
    assert_unevaluated(records, "a gap of", ("inventory", "export"), FAULT)


def test_a_restart_inside_a_window_is_no_fault_unless_a_window_is_missing(run):
    """Half a day of a daily window is not output that a file could hold."""
    uscl = [(hours(0, 2.5), EAST_FIELDS)]
    for ends, cause, why in (
        ([1, 2], None, "too short for a whole window"),
        ([1], FAULT, "before the last restart at"),
    ):
        args = run(rst=[([2.5], rst_fields())], cdr=[(ends, dose_fields())], uscl=uscl)
        records = budget_closure(**args)
        assert_unevaluated(records, why, ("inventory", "export"), cause)
        assert "a file may be missing" in records[0].message


#: The calendar months' ends, in days after 2012-01-01, and their lengths.
MONTHS = np.cumsum([31, 29, 31, 30])
LENGTHS = np.diff(MONTHS, prepend=0)
STEP = 600 / 86400


@pytest.mark.parametrize(
    ("lost", "restart", "cause"),
    [
        ((), 121, "closes"),
        # the shortest month, lost in the middle or at the end
        ((1,), 91, FAULT),
        ((1,), 60, FAULT),
        ((0,), 91, FAULT),
        ((3,), 121, FAULT),
        # a restart on 30 March, 28 February or 31 January: the month is still open
        ((2, 3), 89, None),
        ((1, 2, 3), 58, None),
        ((1, 2, 3), 59.99999, FAULT),
    ],
)
def test_a_lost_month_is_a_fault_and_an_open_one_is_not(run, lost, restart, cause):
    """Averages over calendar months, as the model writes them."""
    keep = [m for m in range(4) if m not in lost and MONTHS[m] <= np.ceil(restart)]
    uscl = [(hours(0, restart), EAST_FIELDS)]
    args = run(
        rst=[([restart], rst_fields())],
        cdr=[(MONTHS[keep], dose_fields())],
        cdr_window=LENGTHS[keep] * DAY,
        uscl=uscl,
    )
    records = budget_closure(**args)
    if cause == "closes":
        assert by_id(records)["cdr.budget_closure"].level != UNEVALUATED
    else:
        match = "the release diagnostics"
        assert_unevaluated(records, match, ("inventory", "export"), cause)


@pytest.mark.parametrize(
    ("windows", "restart", "cause"),
    [
        # a run from the 15th that averages over calendar months, its next one open
        ([(14, 31)], 55, None),
        ([(14, 31)], 60, FAULT),
        ([(14, 31), (31, 60)], 85, None),
        ([(14, 31), (31, 60)], 91, FAULT),
        # 31-day windows, of which the first is also January
        ([(0, 31), (31, 62)], 92, None),
        ([(0, 31), (31, 62)], 93, FAULT),
        # 30-day windows, of which the first is also April
        ([(91, 121), (121, 151)], 180, None),
        ([(91, 121), (121, 151)], 181, FAULT),
        # daily windows up to the end of a month, and the next ones lost
        ([(29, 30), (30, 31)], 33, FAULT),
        # a month, then daily windows, the first ones lost
        ([(0, 31), (41, 42)], 42, FAULT),
        # months that close a 10-minute step early, or a step late
        ([(0, 31 - STEP), (31 - STEP, 60 - STEP)], 89, None),
        ([(0, 31 - STEP), (31 - STEP, 60 - STEP)], 91 - STEP, FAULT),
        ([(0, 31 - STEP)], 60, FAULT),
        ([(0, 31 + STEP), (31 + STEP, 60 + STEP)], 90, None),
        ([(0, 31 + STEP), (31 + STEP, 60 + STEP)], 91, FAULT),
        # a month, then daily windows
        ([(0, 31), (31, 32)], 32.5, None),
        ([(0, 31), (31, 32)], 33, FAULT),
        # daily windows from the last day of a month, the second one lost
        ([(30, 31), (32, 33)], 33, FAULT),
        # a run that averages over calendar months, continued from the 15th
        ([(0, 31), (31, 60), (74, 91)], 91, None),
        ([(0, 31), (31, 60), (74, 91)], 120, None),
        ([(0, 31), (31, 60), (91, 121)], 121, FAULT),
        # 5-day windows, continued from the end of a month, and with one lost there
        ([(25, 30), (31, 36)], 36, None),
        ([(25, 30), (36, 41)], 41, FAULT),
        # a two-month window is no calendar month
        ([(0, 60)], 110, None),
    ],
)
def test_only_time_that_could_hold_a_window_is_a_fault(run, windows, restart, cause):
    begins, ends = np.array(windows, dtype=float).T
    args = run(
        rst=[([restart], rst_fields())],
        cdr=[(ends, dose_fields())],
        cdr_window=(ends - begins) * DAY,
        uscl=[([restart], EAST_FIELDS)],
        uscl_window=(restart - begins[0]) * DAY,
        days=(begins[0],),
    )
    match = "the release diagnostics"
    assert_unevaluated(budget_closure(**args), match, ("inventory", "export"), cause)


@pytest.mark.parametrize(
    ("windows", "release", "restart", "cause"),
    [
        # calendar months, a release on 1 March, and March still open or lost
        ([(0, 31), (31, 60)], 60, 89, None),
        ([(0, 31), (31, 60)], 60, 91, FAULT),
        # daily windows, the one with the release start lost
        ([(0, 1), (1, 2), (3, 4)], 2.5, 4, FAULT),
        # 5-day windows, a run that continues from day 7, and a release at its start,
        # before it, and in a window lost before that
        ([(0, 5), (7, 12)], 7, 12, "closes"),
        ([(0, 5), (7, 12)], 5.5, 12, None),
        ([(0, 5), (12, 17)], 5.5, 17, FAULT),
        # no window before the release tells what is missing
        ([(1, 2), (2, 3)], 0, 3, FAULT),
    ],
)
def test_a_window_lost_at_the_release_start_is_a_fault(
    run, windows, release, restart, cause
):
    begins, ends = np.array(windows, dtype=float).T
    args = run(
        rst=[([restart], rst_fields())],
        cdr=[(ends, dose_fields())],
        cdr_window=(ends - begins) * DAY,
        uscl=[(hours(0, restart), EAST_FIELDS)],
        days=(release,),
    )
    records = budget_closure(**args)
    if cause == "closes":
        assert by_id(records)["cdr.budget_closure"].level != UNEVALUATED
    else:
        match = "the release diagnostics"
        assert_unevaluated(records, match, ("inventory", "export"), cause)


def test_a_gap_beside_a_larger_overlap_is_a_fault(run):
    ends = np.append(np.delete(hours(0, 3), 30), 1.0)
    window = np.append(np.full(71, 3600.0), 6 * 3600.0)
    args = run(uscl=[(ends, EAST_FIELDS)], uscl_window=window)
    records = budget_closure(**args)
    assert_unevaluated(records, "a gap of 3600 s", ("inventory", "dose"), FAULT)


NEVER = {"days": (0,), "rates": (0.0,)}
LATER = {"days": (10,)}


@pytest.mark.parametrize(
    ("kw", "match", "cause"),
    [
        (NEVER, "never releases", None),
        ({"days": (3,)}, "not before the restart", NOT_DUE),
        (LATER, "not before the restart", NOT_DUE),
        # not yet due only while no file of the run can be missing
        ({**LATER, "cdr": [([1, 2], dose_fields())]}, "a file may be missing", FAULT),
        ({**LATER, "cdr": [([1, 3], dose_fields())]}, "a gap of", FAULT),
        ({**LATER, "rst": [([2], rst_fields())]}, "a restart file may be", FAULT),
        ({**NEVER, "rst": [([2], rst_fields())]}, "a restart file may be", FAULT),
    ],
    ids=[
        "never",
        "at-the-restart",
        "later",
        "later-short",
        "later-gap",
        "later-no-last-restart",
        "never-no-last-restart",
    ],
)
def test_no_release_before_the_restart_is_not_evaluated(run, kw, match, cause):
    assert_unevaluated(budget_closure(**run(**kw)), match, ("inventory",), cause)


def test_a_bad_value_before_the_release_is_not_called_not_yet_due(run):
    bad = [([3], rst_fields(cell_field(np.nan)))]
    records = budget_closure(**run(rst=bad, **LATER))
    assert_unevaluated(records, "ALK not finite", (), None)


@pytest.mark.parametrize("bad", [np.nan, 9.96921e36])
def test_a_field_with_no_value_at_all_is_a_fault(run, bad):
    """As a record that was never written: a fill everywhere."""
    empty = np.full((NS, NY, NX), bad)
    some = cell_field(bad)
    side_dims = ("s_rho", "eta_rho")
    # one value of the first record is bad too: the empty one after it still counts
    hourly = np.zeros((72, NS, NY))
    hourly[3, 0, 0] = bad
    hourly[40] = bad
    for kw, match, known in (
        ({"rst": [([3], rst_fields(empty))]}, "ALK not finite", ("export", "dose")),
        (
            {"cdr": [([1, 2, 3], dose_fields(np.stack([some, empty, some])))]},
            "ALK_source is not finite, or is a fill, in a wet cell of the record at "
            "2012-01-02",
            ("inventory", "export"),
        ),
        (
            {"uscl": [(hours(0, 3), {"ALK_add_east": (side_dims, hourly)})]},
            "ALK_add_east is not finite, or is a fill, in the record of the window that "
            "begins at 2012-01-02T16:00",
            ("inventory", "dose"),
        ),
    ):
        assert_unevaluated(budget_closure(**run(**kw)), match, known, FAULT)


def test_a_restart_without_a_time_raises(run):
    args = run(rst=[([3, np.nan], rst_fields())])
    with pytest.raises(ValueError, match="rst.*no valid time"):
        budget_closure(**args)


def forcing_as(path, out, *, records=None, cut=0):
    """Copy a forcing file as netCDF-3, with ``records`` times, ``cut`` bytes short."""
    ds = xr.open_dataset(path, decode_times=False).load()
    ds = ds.isel(ncdr_time=slice(records))
    unlimited = [] if records is None else ["ncdr_time"]
    ds.to_netcdf(out, format="NETCDF3_64BIT", unlimited_dims=unlimited)
    if cut:
        out.write_bytes(out.read_bytes()[:-cut])
    return out


def test_a_forcing_file_that_is_not_whole_raises(run, site, tmp_path):
    args = run()
    good = args["forcing"]
    whole = forcing_as(good, tmp_path / "whole.nc")
    assert_closes(budget_closure(**{**args, "forcing": whole}), site)
    # the netCDF library opens a file cut short, and reads its missing end as zeros
    short = forcing_as(good, tmp_path / "short.nc", cut=16)
    with xr.open_dataset(short, decode_times=False) as ds:
        assert (ds["cdr_trcflx"].values == 0).all()
    empty = tmp_path / "empty.nc"
    empty.touch()
    for path, error, match in (
        (short, ValueError, "short.nc' cannot be read: truncated"),
        (forcing_as(good, tmp_path / "none.nc", records=0), ValueError, "no records"),
        (empty, ValueError, "empty.nc' cannot be read: empty"),
        (tmp_path / "gone.nc", FileNotFoundError, "gone.nc"),
    ):
        with pytest.raises(error, match=match):
            budget_closure(**{**args, "forcing": path})


def test_a_release_the_model_did_not_get_is_not_evaluated(run):
    args = run(cdr=[([1, 2, 3], dose_fields(0.0 * cell_field(0)))])
    assert_unevaluated(budget_closure(**args), "the dose is 0 mol", ALL)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (
            {"rst": [([3], rst_fields(omit=("ALK_ALT_CO2",)))]},
            "rst.*ALK_ALT_CO2",
        ),
        ({"rst": [([3], rst_fields(omit=("zeta",)))]}, "rst.*zeta"),
        (
            {"rst": [([3], {**rst_fields(), "ALK": (RHO, 2300.0)})]},
            "'ALK' has dimensions",
        ),
        ({"cdr": [([1, 2, 3], {"x": (RHO, 0.0)})]}, "cdr.*ALK_source"),
        (
            {"cdr": [([1, 2, 3], {"ALK_source": (RHO, 0.0)})]},
            "cdr.*'ALK_source' has dimensions",
        ),
        ({"cdr_window": None}, "cdr.*no averaging windows.*dose"),
        ({"uscl_window": None}, "uscl.*no averaging windows.*export"),
        (
            {"uscl": [(hours(0, 3), {"ALK_add_east": (("eta_rho",), 0.0)})]},
            "'ALK_add_east' has dimensions",
        ),
        ({"grid": {"omit": ("sigma_w", "Cs_w")}}, "rst.*sigma_w"),
        (
            {"grid": {"edges": slice(None, None, 2)}},
            "rst.*have 3 and 3 levels but the grid has 1 layers",
        ),
        ({"grid": {"omit": ("pm", "pn")}}, "rst.*has no cell_area"),
    ],
    ids=[
        "no-alt",
        "no-zeta",
        "alk-2d",
        "no-source",
        "source-2d",
        "cdr-windows",
        "export-windows",
        "side-dims",
        "no-vertical-grid",
        "other-layers",
        "no-area",
    ],
)
def test_malformed_input_raises(run, kw, match):
    args = run(**kw)
    with pytest.raises(ValueError, match=match):
        budget_closure(**args)


def test_a_forcing_file_without_a_flux_raises(run, tmp_path):
    args = run()
    args["forcing"] = write_forcing(tmp_path / "bad.nc", [D0], [RATE], with_flux=False)
    with pytest.raises(ValueError, match="cdr_trcflx"):
        budget_closure(**args)


def test_the_reads_are_bounded(run, monkeypatch):
    rst = [([1, 2], rst_fields()), ([3], rst_fields())]
    args = run(rst=rst)
    blocks, reads = [], []
    compute, read = xr.Dataset.compute, run_reading.Run.read

    def spy_compute(ds, **kw):
        if "ALK_add_east" in ds.data_vars:
            blocks.append(ds.sizes["time"])
        return compute(ds, **kw)

    def spy_read(self, native, record, level=None):
        reads.append((native, record))
        return read(self, native, record, level)

    monkeypatch.setattr(xr.Dataset, "compute", spy_compute)
    monkeypatch.setattr(run_reading.Run, "read", spy_read)
    budget_closure(**args)
    assert blocks == [24, 24, 24]  # a day of hours at a time, not one record or all
    assert sorted(r for r in reads if r[0] != "ALK_source") == [
        ("ALK", 2),
        ("ALK_ALT_CO2", 2),
        ("zeta", 2),
    ]


@pytest.mark.parametrize(("scale", "verdict"), [(1.0, "info"), (1.05, "stop")])
def test_a_suite_check_page_gives_the_level(run, tmp_path, scale, verdict):
    import yaml

    from ocean_metrics.suites.run import run_suite

    args = run(cdr=[([1, 2, 3], dose_fields(cell_field(scale * RATE)))])
    (tmp_path / "site-limits.yaml").write_text(textwrap.dedent(SITE))
    suite = {
        "name": "budget",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "limits": str(tmp_path / "site-limits.yaml"),
        "pages": [
            {
                "title": "budget",
                "check": {
                    "call": "ocean_metrics.budget_checks:budget_closure",
                    "args": {**args, "forcing": str(args["forcing"])},
                },
            }
        ],
    }
    (tmp_path / "suite.yaml").write_text(yaml.dump(suite))
    result = run_suite(tmp_path / "suite.yaml")
    assert result.verdict == verdict
    written = json.loads((tmp_path / "out" / "budget" / "checks.json").read_text())
    levels = {r["id"]: r["level"] for r in written["checks"]}
    assert levels["cdr.budget_closure"] == ("pass" if scale == 1.0 else "stop")
    assert levels["cdr.budget_dose"] == "info"


@pytest.mark.parametrize(
    ("broken", "cause"),
    [
        (None, {}),
        ("early", {"cdr.budget_closure": NOT_DUE}),
        ("empty", {"refresh.files": FAULT, "cdr.budget_closure": FAULT}),
        ("missing", {"refresh.files": FAULT, "cdr.budget_closure": FAULT}),
        ("no-forcing", {"check.page": FAULT}),
    ],
)
def test_a_refreshed_suite_gives_the_cause(tmp_path, broken, cause):
    """The last of the three days of the ``_cdr`` output is broken, or the forcing is."""
    import yaml

    from ocean_metrics.suites.run import run_suite

    grid = write_grid(tmp_path / "grid.nc")
    write_output(tmp_path / "rst.nc", [(D0 + 3) * DAY], rst_fields())
    write_output(tmp_path / "uscl.nc", (D0 + hours(0, 3)) * DAY, EAST_FIELDS, 3600.0)
    for day in (1, 2, 3):
        path = tmp_path / f"cdr.{day}.nc"
        write_output(path, [(D0 + day) * DAY], dose_fields(), DAY)
    start = D0 + (10 if broken == "early" else 0)
    forcing = write_forcing(tmp_path / "forcing.nc", [start], [RATE])
    if broken == "empty":
        path.write_bytes(b"")
    elif broken == "missing":
        path.unlink()
    elif broken == "no-forcing":
        forcing.unlink()
    (tmp_path / "limits.yaml").write_text(textwrap.dedent(SITE))
    globs = {
        "rst": str(tmp_path / "rst.nc"),
        "cdr": [str(tmp_path / f"cdr.{day}.nc") for day in (1, 2, 3)],
        "uscl": str(tmp_path / "uscl.nc"),
    }
    suite = {
        "name": "budget",
        "output_dir": str(tmp_path / "out"),
        "catalog_search_paths": [str(tmp_path)],
        "cover": False,
        "pdf": False,
        "limits": str(tmp_path / "limits.yaml"),
        "refresh": {
            "catalog": str(tmp_path / "run.yaml"),
            "sources": [
                {
                    "name": name,
                    "files": files,
                    "grid": str(grid),
                    "ref": str(tmp_path / f"{name}.parquet"),
                }
                for name, files in globs.items()
            ],
        },
        "pages": [
            {
                "title": "budget",
                "check": {
                    "call": "ocean_metrics.budget_checks:budget_closure",
                    "args": {
                        "restart": "rst",
                        "release": "cdr",
                        "export": "uscl",
                        "forcing": str(forcing),
                    },
                },
            }
        ],
    }
    (tmp_path / "suite.yaml").write_text(yaml.dump(suite))
    result = run_suite(tmp_path / "suite.yaml")
    written = json.loads((tmp_path / "out" / "budget" / "checks.json").read_text())
    found = {r["id"]: r["cause"] for r in written["checks"] if r["cause"]}
    assert found == cause
    assert result.verdict == (UNEVALUATED if broken else "info")
