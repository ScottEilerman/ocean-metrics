"""Transport through a strait: ``section_transport`` and ``net_transport``.

The runs here are small synthetic velocity (``_avg``) and salinity (``_cdr``) files that
carry no grid, registered with a separate grid file. The channel runs north through
columns 1 and 2, closed by land in rows 0 and 4; its section is the three wet faces of
``u`` column 1, each 10 km long. Two layers of 50 m: the deep one flows out at 0.1 m/s
with salinity 40, the shallow one in at 0.05 m/s with salinity 36, so 0.15 Sv leaves
below 50 m and 0.075 Sv enters above it.
"""

from __future__ import annotations

import dataclasses
import json
import re
import textwrap
import warnings

import netCDF4
import numpy as np
import pytest

from ocean_metrics import build, limits, roms, run_reading, section_checks, sources
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, judge
from ocean_metrics.section_checks import net_transport, section_transport

NS, NY, NX = 2, 5, 4
SIGMA_W = np.array([-1.0, -0.5, 0.0])  # Cs_w is the same: layers are (h + zeta) / 2
DAY = 86400.0
#: day number of 2012-01-01 since 2000-01-01
D0 = int((np.datetime64("2012-01-01") - np.datetime64("2000-01-01")).astype(int))
SPACING = 1e4  # m, so 1/pm and 1/pn
CELL = 11119.5  # m, 0.1 degrees at the equator
FILL = 9.969209968386869e36
IDS = [
    "section.deep_outflow",
    "section.outflow_salinity",
    "section.outflow_minus_inflow_salinity",
    "section.inflow_salinity",
]
START, END = [10.15, 20.1], [10.15, 20.3]
#: the faces of v row 1 in the channel turned to run east
V_START, V_END = [10.1, 20.15], [10.3, 20.15]


def channel(ny=NY, nx=NX):
    """Return the grid fields of the channel, land in the first and last row."""
    lon, lat = np.meshgrid(10.0 + 0.1 * np.arange(nx), 20.0 + 0.1 * np.arange(ny))
    mask = np.ones((ny, nx))
    mask[[0, -1]] = 0.0
    flat = np.full((ny, nx), 1 / SPACING)
    return {
        "lon_rho": lon,
        "lat_rho": lat,
        "mask_rho": mask,
        "h": np.full((ny, nx), 100.0),
        "angle": np.zeros((ny, nx)),
        "pm": flat,
        "pn": flat,
    }


def turned_channel():
    """Return the grid of the channel turned to run east: rows and columns swapped."""
    grid = channel(NX, NY)
    grid["mask_rho"] = channel()["mask_rho"].T
    return grid


def rotated(xi, eta, angle=np.pi / 6):
    """Return ``[lon, lat]`` of a point of a grid of 0.1 degrees turned by ``angle``."""
    c, s = np.cos(angle), np.sin(angle)
    return [float(10 + 0.1 * (xi * c - eta * s)), float(0.1 * (xi * s + eta * c))]


def rotated_grid():
    xi, eta = np.meshgrid(np.arange(5), np.arange(5))
    lon, lat = np.vectorize(lambda i, j: tuple(rotated(i, j)))(xi, eta)
    flat = np.full((5, 5), 1 / CELL)
    return {
        **channel(5, 5),
        "lon_rho": lon,
        "lat_rho": lat,
        "mask_rho": np.ones((5, 5)),
        "pm": flat,
        "pn": flat,
    }


def narrow_point(kind, across, along, angle=0.0, north=0.0):
    """Return ``[lon, lat]`` of a point of ``narrow_grid``, in cells from its corner."""
    x, y = 0.02 * across, 0.1 * along
    if kind == "v":
        x, y = y, x
    c, s = np.cos(angle), np.sin(angle)
    lon = 10 + (x * c - y * s) / np.cos(np.radians(north))
    return [float(lon), float(north + x * s + y * c)]


def narrow_grid(kind, angle=0.0, north=0.0):
    """Return a grid whose cells are five times longer along the line than across it.

    The line is one of ``kind`` faces, land at both ends, and the grid is turned by
    ``angle`` at the latitude ``north``.
    """
    lon, lat = np.empty((2, 5, 12))
    for j, i in np.ndindex(5, 12):
        lon[j, i], lat[j, i] = narrow_point(kind, i, j, angle, north)
    mask = np.ones((5, 12))
    mask[[0, -1]] = 0.0
    across, along = (np.full((5, 12), 1 / d) for d in (0.2 * CELL, CELL))
    grid = {
        "lon_rho": lon,
        "lat_rho": lat,
        "mask_rho": mask,
        "h": np.full((5, 12), 100.0),
        "angle": np.full((5, 12), angle),
        "pm": across if kind == "u" else along,
        "pn": along if kind == "u" else across,
    }
    return grid if kind == "u" else {name: x.T for name, x in grid.items()}


def write_grid(path, static, omit=(), cs_w=SIGMA_W, levels=NS):
    ny, nx = static["lon_rho"].shape
    sigma_w, cs_w = SIGMA_W[-levels - 1 :], cs_w[-levels - 1 :]
    profiles = {
        "sigma_w": sigma_w,
        "Cs_w": cs_w,
        "sigma_r": (sigma_w[1:] + sigma_w[:-1]) / 2,
        "Cs_r": (cs_w[1:] + cs_w[:-1]) / 2,
    }
    with netCDF4.Dataset(path, "w") as nc:
        for name, size in (("s_rho", levels), ("s_w", levels + 1), ("eta_rho", ny)):
            nc.createDimension(name, size)
        nc.createDimension("xi_rho", nx)
        nc.hc, nc.theta_s, nc.theta_b = 20.0, 5.0, 2.0
        for name, value in static.items():
            if name not in omit:
                nc.createVariable(name, "f8", ("eta_rho", "xi_rho"))[:] = value
        for name, value in profiles.items():
            if name not in omit:
                dim = "s_w" if name.endswith("_w") else "s_rho"
                nc.createVariable(name, "f8", (dim,))[:] = value
    return path


def write_output(
    path, days, fields, shape, *, stamp, windows=True, units="second", levels=NS
):
    """Write daily means of the days ``days`` after 2012-01-01.

    ``stamp`` is where in its day ``ocean_time`` falls (0.5 mid-window, 1.0 the end);
    ``fields`` maps a name to ``(dims after time, values)``, values broadcasting over
    ``(len(days), *dims)``.
    """
    ny, nx = shape
    sizes = {
        "s_rho": levels,
        "eta_rho": ny,
        "eta_v": ny - 1,
        "xi_rho": nx,
        "xi_u": nx - 1,
    }
    begin = (D0 + np.asarray(days, dtype="float64")) * DAY
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        for name, size in {**sizes, "s_w": levels + 1}.items():
            nc.createDimension(name, size)
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        t[:] = begin + stamp * DAY
        if windows:
            for name, values in (
                ("avg_begin_time", begin),
                ("avg_end_time", begin + DAY),
            ):
                var = nc.createVariable(name, "f8", ("time",))
                var.units = units
                var[:] = values
        for name, (dims, value) in fields.items():
            size = (len(days), *(sizes[d] for d in dims))
            nc.createVariable(name, "f8", ("time", *dims))[:] = np.broadcast_to(
                value, size
            )
    return path


U_DIMS = ("s_rho", "eta_rho", "xi_u")
V_DIMS = ("s_rho", "eta_v", "xi_rho")
RHO3 = ("s_rho", "eta_rho", "xi_rho")
RHO = ("eta_rho", "xi_rho")


def layers(deep, shallow, shape):
    """Return a field of ``shape`` per layer, ``(2, *shape)``."""
    return np.stack([np.full(shape, deep), np.full(shape, shallow)]).astype(float)


def channel_u(deep=0.1, shallow=-0.05):
    return layers(deep, shallow, (NY, NX - 1))


def channel_salt():
    """Return salt whose mean over columns 1 and 2 is 40 deep and 36 shallow."""
    salt = layers(40.0, 36.0, (NY, NX))
    salt[..., 1] -= 1.0
    salt[..., 2] += 1.0
    return salt


@pytest.fixture
def register(tmp_path, isolated_catalogs):
    """Return ``add(stream, path, grid) -> source``, each in a catalog of its own."""
    counter = iter(range(1000))

    def add(stream, path, grid):
        name = f"{stream}{next(counter)}"
        ref = build.make_kerchunk(
            [path], tmp_path / f"{name}.json", grid=grid, keep="all"
        )
        cat = build.new_catalog(title="section")
        build.add_source(cat, name, str(ref))
        build.save(cat, isolated_catalogs / f"c{name}.yaml")
        sources.read.cache_clear()
        return f"c{name}:{name}"

    yield add
    sources.read.cache_clear()


@pytest.fixture
def restart(tmp_path, register):
    """Return ``write(*days) -> source`` of restarts, in days after 2012-01-01 00:00."""

    def write(*days):
        path = tmp_path / "rst.nc"
        zeta = {"zeta": (RHO, 0.0)}
        write_output(path, days, zeta, (NY, NX), stamp=0.0, windows=False)
        return register("rst", path, write_grid(tmp_path / "rst_grid.nc", channel()))

    return write


@pytest.fixture
def run(tmp_path, register):
    """Return ``build_run(**overrides) -> (velocity, salinity)`` source names."""
    counter = iter(range(1000))

    def build_run(
        u=None,
        v=None,
        salt=None,
        zeta=0.0,
        vel_days=range(30),
        sal_days=range(30),
        grid=None,
        sal_grid=None,
        omit=(),
        grid_omit=(),
        sal_windows=True,
        vel_extra=None,
        vel_levels=NS,
        vel_stamp=0.5,
        vel_windows=True,
        cs_w=SIGMA_W,
    ):
        n = next(counter)
        grid = channel() if grid is None else grid
        shape = grid["lon_rho"].shape
        ny, nx = shape
        u = layers(0.1, -0.05, (ny, nx - 1)) if u is None else u
        v = np.zeros((NS, ny - 1, nx)) if v is None else v
        if salt is None:
            salt = channel_salt() if shape == (NY, NX) else layers(40.0, 36.0, shape)
        vel = {"u": (U_DIMS, u), "v": (V_DIMS, v), **(vel_extra or {})}
        sal = {"salt": (RHO3, salt), "zeta": (RHO, zeta)}
        vel, sal = (
            {name: f for name, f in fields.items() if name not in omit}
            for fields in (vel, sal)
        )
        vel_grid = write_grid(tmp_path / f"g{n}.nc", grid, grid_omit, cs_w, vel_levels)
        other = grid if sal_grid is None else sal_grid
        sal_grid_path = write_grid(tmp_path / f"sg{n}.nc", other, grid_omit, cs_w)
        vel_path = write_output(
            tmp_path / f"avg{n}.nc",
            vel_days,
            vel,
            shape,
            stamp=vel_stamp,
            windows=vel_windows,
            levels=vel_levels,
        )
        sal_path = write_output(
            tmp_path / f"cdr{n}.nc",
            sal_days,
            sal,
            other["lon_rho"].shape,
            stamp=1.0,
            windows=sal_windows,
            units="seconds",
        )
        return (
            register("avg", vel_path, vel_grid),
            register("cdr", sal_path, sal_grid_path),
        )

    return build_run


def check(names, start=START, end=END, split=50.0, **kw):
    records = section_transport(*names, start, end, split, **kw)
    assert [r.id for r in records] == IDS
    return records


def assert_values(records, flow, s_out, s_in):
    expected = [flow, s_out, s_out - s_in, s_in]
    assert [r.value for r in records] == pytest.approx(expected, rel=1e-9)
    assert [r.level for r in records] == [None] * 4


def assert_unevaluated(records, *words, cause=None):
    assert [r.level for r in records] == [UNEVALUATED] * 4
    assert [r.cause for r in records] == [cause] * 4
    assert [r.value for r in records] == [None] * 4
    for word in words:
        assert word in records[0].message


def test_a_two_layer_channel(run):
    names = run()
    records = check(names)
    assert_values(records, 0.15, 40.0, 36.0)
    assert {r.when for r in records} == {"2012-01-01/2012-01-30"}
    assert {r.source for r in records} == {names[1]}
    for word in (
        "u line xi_u=1, eta_rho 1 to 3",
        "0.00 km from start and 0.00 km from end",
        "3 wet faces, 30 km",
        "2012-01-01 to 2012-01-30",
        "+u, toward increasing xi",
    ):
        assert word in records[0].message


def test_one_source_may_hold_everything(run):
    velocity, _ = run(vel_extra={"salt": (RHO3, channel_salt()), "zeta": (RHO, 0.0)})
    assert_values(check((velocity, velocity)), 0.15, 40.0, 36.0)


@pytest.mark.parametrize(
    ("kind", "forward", "back"),
    [
        ("u", "+u, toward increasing xi", "-u, toward decreasing xi"),
        ("v", "-v, toward decreasing eta", "+v, toward increasing eta"),
    ],
)
def test_reversing_the_ends_swaps_outflow_and_inflow(run, kind, forward, back):
    if kind == "u":
        names, ends = run(), (START, END)
    else:
        # to the right of a walk east is south, so -v leaves
        names = run(
            grid=turned_channel(),
            u=np.zeros((NS, NX, NY - 1)),
            v=layers(-0.1, 0.05, (NX - 1, NY)),
            salt=channel_salt().transpose(0, 2, 1),
        )
        ends = (V_START, V_END)
    # both layers lie below 10 m, so the deep outflow is whatever leaves
    records = check(names, *ends, split=10.0)
    assert_values(records, 0.15, 40.0, 36.0)
    assert forward in records[0].message and f"{kind} line" in records[0].message
    records = check(names, *ends[::-1], split=10.0)
    assert_values(records, 0.075, 36.0, 40.0)
    assert back in records[0].message


def alternating(even, odd):
    return np.where(np.arange(30) % 2 == 0, even, odd).astype(float)


def test_mean_velocity_times_mean_thickness(run):
    u = np.broadcast_to(channel_u(), (30, NS, NY, NX - 1)).copy()
    u[:, 0] = alternating(0.3, 0.1)[:, None, None]
    salt = np.broadcast_to(channel_salt(), (30, NS, NY, NX)).copy()
    salt[1::2, 0] -= 2.0
    zeta = alternating(10.0, -10.0)[:, None, None]
    records = check(run(u=u, salt=salt, zeta=zeta))
    # mean u 0.2 times mean thickness 50 m, not mean(u * h) = 10.5
    # salinity: (40 * 0.3 * 55 + 38 * 0.1 * 45) / 2 / (0.2 * 50)
    assert_values(records, 0.3, 41.55, 36.0)


@pytest.mark.parametrize("kind", ["u", "v"])
def test_uneven_metrics_depth_and_free_surface(run, kind):
    grid = channel()
    grid["h"], grid["pn"] = grid["h"].copy(), grid["pn"].copy()
    grid["pm"] = np.full((NY, NX), 1 / 3e4)  # a u face's length is from pn alone
    grid["h"][1:4, 1:3] = [[100, 140], [200, 200], [80, 120]]
    grid["pn"][1:4, 1:3] = [[1e-4, 5e-5], [1e-4, 1e-4], [2.5e-4, 1.25e-4]]
    zeta = np.zeros((NY, NX))
    zeta[1:4, 1:3] = [[2, -2], [4, 4], [0, 0]]
    salt = channel_salt()
    salt[0, 1:4] += np.array([0.0, -2.0, 2.0])[:, None]
    if kind == "u":
        records = check(run(grid=grid, zeta=zeta, salt=salt))
    else:
        # the same channel turned to run east: rows and columns swapped
        turned = turned_channel()
        turned["h"], turned["pm"], turned["pn"] = (
            grid["h"].T,
            grid["pn"].T,
            grid["pm"].T,
        )
        names = run(
            grid=turned,
            u=np.zeros((NS, NX, NY - 1)),
            v=layers(-0.1, 0.05, (NX - 1, NY)),
            zeta=zeta.T,
            salt=salt.transpose(0, 2, 1),
        )
        records = check(names, V_START, V_END)
    # per face: thickness 60, 102, 50 m and length 15, 10, 6 km, at 0.1 m/s
    q = np.array([90000.0, 102000.0, 30000.0])
    assert q.sum() == 222000.0
    assert_values(records, 0.222, 8736.0 / 222.0, 36.0)


def test_thickness_is_the_mean_of_the_two_cells(run):
    grid = channel()
    grid["h"][:, 1], grid["h"][:, 2] = 80.0, 180.0
    records = check(run(grid=grid, cs_w=np.array([-1.0, -0.2, 0.0])))
    # the deep interface is (20 * -0.5 + h * -0.2) h / (20 + h): -20.8 and -41.4 m,
    # so deep layers of 59.2 and 138.6 m; the thickness of the mean h would be 98.8
    assert records[0].value == pytest.approx(0.1 * 98.9 * 30000 / 1e6, rel=1e-9)


def test_longitudes_on_either_side_of_zero(run):
    grid = channel()
    grid["lon_rho"] = (359.85 + 0.1 * np.arange(NX) * np.ones((NY, 1))) % 360.0
    records = check(run(grid=grid), [0.0, 20.1], [0.0, 20.3])
    assert_values(records, 0.15, 40.0, 36.0)


def test_the_two_sources_may_count_longitude_differently(run):
    west = {**channel(), "lon_rho": channel()["lon_rho"] - 360.0}
    assert_values(check(run(sal_grid=west)), 0.15, 40.0, 36.0)


def test_the_line_that_fits_both_ends_on_a_rotated_grid(run):
    u = layers(0.9, -0.05, (5, 4))
    u[0, :, 1] = 0.1
    names = run(grid=rotated_grid(), u=u)
    # nearest faces: start on column 1, end on column 2; column 1 misses it by 0.6
    records = check(names, rotated(1.5, 1), rotated(2.1, 3))
    assert records[0].value == pytest.approx(0.1 * 50 * CELL * 3 / 1e6, rel=1e-9)
    assert "u line xi_u=1, eta_rho 1 to 3" in records[0].message
    assert "6.67 km from end" in records[0].message
    # the other end nearest column 1: still the line with the smaller larger miss
    records = check(names, rotated(2.1, 3), rotated(1.5, 1))
    assert "u line xi_u=1, eta_rho 1 to 3" in records[0].message
    records = check(names, rotated(0.5, 1), rotated(3.5, 3))
    assert_unevaluated(records, "not on one grid line", "km from start")


def test_the_line_with_the_smallest_larger_miss(run):
    # column 0 is 1 km from start but 20 km from end; column 1 is 9.4 km from both
    records = check(run(), [10.06, 20.1], [10.24, 20.3])
    assert_values(records, 0.15, 40.0, 36.0)
    assert "u line xi_u=1," in records[0].message


@pytest.mark.parametrize(
    ("angle", "north", "across_zero"),
    [
        (0.0, 0.0, False),
        (np.pi / 6, 0.0, False),
        (np.pi / 6, 60.0, False),
        (np.pi / 6, 0.0, True),
    ],
    ids=["straight", "turned", "far-north", "across-zero"],
)
@pytest.mark.parametrize("kind", ["u", "v"])
def test_one_cell_is_allowed_in_each_direction(run, kind, angle, north, across_zero):
    grid = narrow_grid(kind, angle, north)
    west = 0.0
    if across_zero:
        # longitudes from 0 to 360, with 0 on the face nearest the first start point
        west = narrow_point(kind, 6.5, 1, angle, north)[0]
        grid["lon_rho"] = (grid["lon_rho"] - west) % 360.0

    def ends(*points):
        lonlat = (narrow_point(kind, *point, angle, north) for point in points)
        return [[lon - west, lat] for lon, lat in lonlat]

    def misses(records):
        found = re.findall(r"([\d.]+) km from", records[0].message)
        return [float(km) for km in found]

    flow = {
        "u": {"u": layers(0.1, -0.05, (5, 11))},
        "v": {"v": layers(-0.1, 0.05, (11, 5))},
    }
    names = run(grid=grid, **flow[kind])
    # 0.45 of a cell away along the line, which is 5 km: more than two cells across it
    records = check(names, *ends((6.5, 1.45), (6.5, 2.55)))
    assert_values(records, 0.1 * 50 * CELL * 3 / 1e6, 40.0, 36.0)
    assert f"{kind} line" in records[0].message
    assert misses(records) == pytest.approx([5.0, 5.0], abs=0.02)
    # four cells away across the line, which is 8.9 km: less than one cell along it
    records = check(names, *ends((2.5, 1), (10.5, 3)))
    assert_unevaluated(records, "not on one grid line", "2.22 x 11.1 km at end")
    assert misses(records) == pytest.approx([8.9, 8.9], abs=0.1)


def test_end_points_on_land(run):
    names = run()
    # rows 0 and 4 are land, where pm and pn read as NaN
    records = check(names, [10.15, 20.0], [10.15, 20.4])
    assert_values(records, 0.15, 40.0, 36.0)
    assert "eta_rho 0 to 4" in records[0].message
    assert "3 wet faces" in records[0].message
    records = check(names, [10.15, 19.5], END)
    assert_unevaluated(
        records,
        "not on one grid line",
        "55.60 km from start",
        "10 x 10 km at start",
        "[lon, lat]",
    )


def test_ends_on_one_face_have_no_direction(run):
    assert_unevaluated(check(run(), START, START), "nearest the same face")


@pytest.mark.parametrize("columns", [[2], [1, 2]], ids=["one-side", "both-sides"])
def test_no_wet_face(run, columns):
    grid = channel()
    grid["mask_rho"][:, columns] = 0.0
    assert_unevaluated(
        check(run(grid=grid)),
        "no wet face on u line xi_u=1 between eta_rho 1 and 3",
        "0.00 km from start",
    )


def test_swapped_longitude_and_latitude(run):
    # both ends then lie nearest a land corner of the grid
    records = check(run(), START[::-1], END[::-1])
    assert_unevaluated(records, "no wet face on", "start and end are [lon, lat]")


@pytest.mark.parametrize("bad", [np.nan, FILL], ids=["nan", "fill"])
def test_dry_faces_and_land_are_ignored(run, bad):
    grid = channel()
    grid["mask_rho"][2, 2] = 0.0
    u, salt = channel_u(), channel_salt()
    zeta = np.zeros((NY, NX))
    u[:, [0, 2, 4], 1] = bad
    salt[:, grid["mask_rho"] == 0] = bad
    zeta[grid["mask_rho"] == 0] = bad
    records = check(run(grid=grid, u=u, salt=salt, zeta=zeta))
    assert_values(records, 0.10, 40.0, 36.0)
    assert "2 wet faces, 20 km" in records[0].message


@pytest.mark.parametrize("bad", [np.nan, FILL, 1e35], ids=["nan", "fill", "1e35"])
@pytest.mark.parametrize("name", ["u", "salt", "zeta"])
def test_a_bad_value_on_the_section(run, name, bad):
    fields = {
        "u": np.broadcast_to(channel_u(), (30, NS, NY, NX - 1)).copy(),
        "salt": np.broadcast_to(channel_salt(), (30, NS, NY, NX)).copy(),
        "zeta": np.zeros((30, NY, NX)),
    }
    fields[name][3, ..., 2, 1] = bad
    names = run(**fields)
    source = names[0] if name == "u" else names[1]
    assert_unevaluated(
        check(names), f"{source!r}: {name} is not finite, or is a fill", "2012-01-04"
    )


GAP = [d for d in range(30) if d != 10]


@pytest.mark.parametrize(
    ("kw", "short"),
    [
        ({"vel_days": range(29), "sal_days": range(29)}, (0, 1)),
        ({"vel_days": GAP}, (0,)),
        ({"sal_days": GAP}, (1,)),
        ({"sal_days": range(29)}, (1,)),
        ({"vel_days": range(29)}, (0,)),
    ],
    ids=["29-days", "velocity-gap", "salinity-gap", "salinity-late", "velocity-late"],
)
def test_missing_days(run, kw, short):
    if kw.get("vel_days") == range(29) and kw.get("sal_days") == range(29):
        # 29 days in both: the 30 end on the latest, so the day before is missing
        first = "the first 2011-12-31"
    elif GAP in kw.values():
        first = "the first 2012-01-11"
    else:
        first = "the first 2012-01-30"
    names = run(**kw)
    records = check(names)
    # nothing says how long a run without its restarts has lasted
    cause = None if len(short) == 2 else FAULT
    assert_unevaluated(records, "missing 1 of the 30 days", first, cause=cause)
    both = "29-days" if len(short) == 2 else "30-days"
    spans = {"29-days": "2011-12-31/2012-01-29", "30-days": "2012-01-01/2012-01-30"}
    assert {r.when for r in records} == {spans[both]}
    for i, name in enumerate(names):
        assert (repr(name) in records[0].message) == (i in short)


@pytest.mark.parametrize(
    "restarts",
    [(30.0,), (30.6,), (30.0 - 1 / DAY,), (30.0, 0.0)],
    ids=["midnight", "later-that-day", "a-second-short", "not-the-last-in-the-file"],
)
def test_streams_that_end_at_the_restart(run, restart, restarts):
    records = check(run(), restart=restart(*restarts))
    assert_values(records, 0.15, 40.0, 36.0)
    assert {r.when for r in records} == {"2012-01-01/2012-01-30"}


@pytest.mark.parametrize(
    ("first", "after", "ends", "why"),
    [
        (-1, 29, "2012-01-29", "the run may have stopped early"),
        (-5, 25, "2012-01-25", "the run may have stopped early"),
        (0, 31, "2012-01-31", "a restart file may be missing"),
        (0, 35, "2012-02-04", "a restart file may be missing"),
    ],
    ids=["a-day-early", "five-days-early", "a-day-late", "five-days-late"],
)
@pytest.mark.parametrize("which", [(0, 1), (0,), (1,)], ids=["both", "vel", "sal"])
def test_streams_that_do_not_end_at_the_restart(
    run, restart, which, first, after, ends, why
):
    # the streams hold every one of the 30 days up to the day they end on
    days = {("vel_days", "sal_days")[i]: range(first, after) for i in which}
    names = run(**days)
    records = check(names, restart=restart(30.0))
    message = records[0].message
    found = f"ends on {ends}, not on 2012-01-30, the last full day before the last "
    assert_unevaluated(records, found, "2012-01-31T00:00:00", why, cause=FAULT)
    assert {r.when for r in records} == {"2012-01-01/2012-01-30"}
    assert message.count("ends on") == len(which)
    assert "days" not in message
    for i, name in enumerate(names):
        assert (repr(name) in message) == (i in which)


@pytest.mark.parametrize("i", [0, 1], ids=["velocity", "salinity"])
def test_an_averaged_stream_is_refused_as_the_restart(run, i):
    names = run()
    with pytest.raises(ValueError, match=f"restart is '{names[i]}', the source of an"):
        check(names, restart=names[i])


@pytest.mark.parametrize("restarts", [(np.nan,), (30.0, np.nan)], ids=["all", "one"])
def test_a_restart_without_a_time_is_refused(run, restart, restarts):
    source = restart(*restarts)
    with pytest.raises(ValueError, match=f"{source}' has a record with no valid time"):
        check(run(), restart=source)


def test_without_the_restart_the_days_move_back_with_the_streams(run):
    records = check(run(vel_days=range(-5, 25), sal_days=range(-5, 25)))
    assert_values(records, 0.15, 40.0, 36.0)
    assert {r.when for r in records} == {"2011-12-27/2012-01-25"}


def test_a_day_missing_before_the_restart(run, restart):
    records = check(run(vel_days=GAP, sal_days=GAP), restart=restart(30.0))
    assert_unevaluated(
        records, "missing 1 of the 30 days", "the first 2012-01-11", cause=FAULT
    )


SHORT = {"vel_days": range(10, 30), "sal_days": range(10, 30)}


@pytest.mark.parametrize(
    ("kw", "restarts", "cause", "why"),
    [
        # its first restart is not the run's start: files before it may be lost
        (SHORT, (30.0,), None, "is younger than 30 days, or its first files are"),
        (SHORT, (10.5, 20.0, 30.0), None, "or its first files are missing"),
        # a run that has a restart from before its output has made more of it
        (SHORT, (10.0, 30.0), FAULT, "a restart at 2012-01-11T00:00:00, no later than"),
        (SHORT, (0.0, 30.0), FAULT, "a restart at 2012-01-01T00:00:00, no later than"),
        ({**SHORT, "sal_days": range(12, 30)}, (30.0,), FAULT, "is missing 12 of"),
        ({**SHORT, "vel_days": range(10, 29)}, (30.0,), FAULT, "ends on 2012-01-29"),
        (
            {"vel_days": GAP[5:], "sal_days": GAP[5:]},
            (30.0,),
            FAULT,
            "is missing 6 of",
        ),
    ],
    ids=[
        "first-segment",
        "three-restarts",
        "earlier-segment-lost",
        "earlier-segments-lost",
        "one-stream-starts-late",
        "one-stream-ends-early",
        "short-with-a-gap",
    ],
)
def test_a_run_shorter_than_the_days_is_a_fault_only_if_files_are_surely_lost(
    run, restart, kw, restarts, cause, why
):
    records = check(run(**kw), restart=restart(*restarts))
    assert_unevaluated(records, why, cause=cause)


def test_a_run_shorter_than_the_days_without_its_restarts_has_no_cause(run):
    records = check(run(**SHORT))
    assert_unevaluated(records, "missing 10 of the 30 days", "begins on 2012-01-11")


def test_a_section_that_is_not_one_still_reports_a_lost_day(run, restart):
    off = [START[0], START[1] + 0.02]  # nearest the same face as the start
    names = run()
    assert_unevaluated(check(names, end=off), "the section has no direction")
    names = run(vel_days=GAP)
    records = check(names, end=off, restart=restart(30.0))
    assert_unevaluated(records, "no direction", "the first 2012-01-11", cause=FAULT)
    # a short run's section is wrong now, and would be when the days are there
    records = check(run(**SHORT), end=off, restart=restart(30.0))
    assert_unevaluated(records, "no direction")


@pytest.mark.parametrize("name", ["u", "salt", "zeta"])
def test_a_day_with_no_value_at_all_is_a_fault(run, name):
    """As a record that was never written: a fill everywhere, after a bad cell."""
    fields = {
        "u": np.broadcast_to(channel_u(), (30, NS, NY, NX - 1)).copy(),
        "salt": np.broadcast_to(channel_salt(), (30, NS, NY, NX)).copy(),
        "zeta": np.zeros((30, NY, NX)),
    }
    fields[name][3, ..., 2, 1] = np.nan
    fields[name][20] = FILL
    records = check(run(**fields))
    assert_unevaluated(records, f"{name} is not finite", "2012-01-21", cause=FAULT)


def test_only_the_last_days_are_read(run, monkeypatch):
    u = np.broadcast_to(channel_u(), (40, NS, NY, NX - 1)).copy()
    u[:10] *= 7.0
    names = run(u=u, vel_days=range(40), sal_days=range(40))
    seen: dict[str, set[int]] = {}

    def logged(name):
        opened = run_reading.open_run(name)
        ds = opened.ds.copy()
        for var, da in opened.ds.data_vars.items():
            if da.ndim < 3:
                continue

            def note(x, block_info=None, var=var):
                if block_info:
                    seen.setdefault(var, set()).add(block_info[0]["chunk-location"][0])
                return x

            ds[var] = da.copy(data=da.data.map_blocks(note, meta=da.data._meta))
        return dataclasses.replace(opened, ds=ds)

    monkeypatch.setattr(section_checks, "open_run", logged)
    assert_values(check(names), 0.15, 40.0, 36.0)
    assert len(seen) == 3  # u, salt and zeta; a u line never reads v
    assert all(records == set(range(10, 40)) for records in seen.values())


@pytest.mark.parametrize("sal_windows", [True, False], ids=["windows", "end-stamped"])
def test_days_are_matched_across_the_two_stamps(run, sal_windows):
    day = np.arange(30.0)[:, None, None]
    u = np.broadcast_to(channel_u(), (30, NS, NY, NX - 1)).copy()
    u[:, 0] = 0.1 + 0.002 * day
    salt = np.broadcast_to(channel_salt(), (30, NS, NY, NX)).copy()
    salt[:, 0] += 0.1 * day
    records = check(run(u=u, salt=salt, sal_windows=sal_windows))
    # sum u = 3.87 and sum S u = 160.861 over the 30 days
    assert_values(records, 3.87 / 30 * 50 * 30000 / 1e6, 160.861 / 3.87, 36.0)
    # five earlier days in the velocity source, so a day's record numbers differ
    longer = np.concatenate([np.full((5, NS, NY, NX - 1), 7.0), u])
    names = run(u=longer, vel_days=range(-5, 30), salt=salt, sal_windows=sal_windows)
    records = check(names)
    assert_values(records, 3.87 / 30 * 50 * 30000 / 1e6, 160.861 / 3.87, 36.0)


def test_a_stamp_just_short_of_midday(run):
    # a float time can fall a little early, and is still that day's mean
    names = run(vel_stamp=0.5 - 1 / DAY, vel_windows=False)
    assert_values(check(names), 0.15, 40.0, 36.0)


SITE = """
checks:
  section.deep_outflow: {stop: {below: 0.07}, basis: b}
"""


def test_no_deep_outflow_is_zero_and_can_stop(run, tmp_path):
    records = check(run(u=channel_u(-0.1, 0.05)))
    flow, s_out, diff, s_in = records
    assert flow.value == 0.0 and flow.level is None
    assert s_out.level == diff.level == UNEVALUATED
    assert "no outflow below 50 m" in s_out.message
    assert s_in.value == pytest.approx(40.0)
    (tmp_path / "site.yaml").write_text(textwrap.dedent(SITE))
    assert judge(flow, limits.load(tmp_path / "site.yaml")).level == "stop"


def test_no_inflow(run):
    names = run(u=channel_u(0.1, 0.05))
    with np.errstate(divide="raise", invalid="raise"):
        flow, s_out, diff, s_in = check(names)
    assert flow.value == pytest.approx(0.15)
    assert s_out.value == pytest.approx(40.0)
    assert diff.level == s_in.level == UNEVALUATED
    assert diff.value is None and s_in.value is None
    assert diff.message == "no inflow on the section to compare with"
    assert s_in.message == "no inflow on the section"


def test_a_split_below_the_deepest_layer_center(run):
    assert_unevaluated(
        check(run(), split=80.0),
        "split_depth 80 m is deeper than the deepest layer center on the section, 75 m",
    )


def test_depth_is_measured_from_zero_not_the_surface(run):
    # layers of 55 m centered 72.5 and 17.5 m below z = 0, 82.5 and 27.5 m below zeta
    records = check(run(u=channel_u(0.1, 0.05), zeta=10.0), split=25.0)
    assert records[0].value == pytest.approx(0.1 * 55 * 30000 / 1e6)


def test_a_zero_mean_velocity_makes_no_nan(run):
    u = np.broadcast_to(channel_u(), (30, NS, NY, NX - 1)).copy()
    u[:, 0, 2, 1] = alternating(0.1, -0.1)
    names = run(u=u)
    with np.errstate(divide="raise", invalid="raise"), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert_values(check(names), 0.10, 40.0, 36.0)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"omit": ("u",)}, "avg.*no variable 'u'"),
        ({"omit": ("v",)}, "avg.*no variable 'v'"),
        ({"omit": ("salt",)}, "cdr.*no variable 'salt'"),
        ({"omit": ("zeta",)}, "cdr.*no variable 'zeta'"),
        ({"vel_extra": {"u": (RHO3, 0.0)}}, "'u' has dimensions"),
        ({"grid_omit": ("sigma_w", "Cs_w")}, "cdr.*sigma_w"),
        # a bad grid is an error even when the days cannot be had either
        ({"grid_omit": ("sigma_w", "Cs_w"), "sal_days": range(29)}, "cdr.*sigma_w"),
        ({"grid_omit": ("pm", "pn")}, r"cdr.*no \['pm', 'pn'\]"),
        (
            {"sal_grid": {**channel(), "lon_rho": channel()["lon_rho"] + 0.05}},
            "different grids: their lon",
        ),
        (
            {"sal_grid": {**channel(), "lat_rho": channel()["lat_rho"] + 0.02}},
            "different grids: their lat",
        ),
        ({"sal_grid": channel(NY + 1, NX)}, "different grids: rho"),
        ({"grid": {**channel(), "h": np.full((NY, NX), np.nan)}}, "grid's h"),
        ({"vel_days": [*range(30), 29]}, "both fall on|do not increase"),
        (
            {"vel_levels": 1, "u": 0.1, "v": 0.0},
            "u has 1 levels and salt 2, the grid 2 layers",
        ),
    ],
    ids=[
        "no-u",
        "no-v",
        "no-salt",
        "no-zeta",
        "u-on-rho",
        "no-vertical-grid",
        "no-vertical-grid-and-a-day-missing",
        "no-metrics",
        "shifted-east",
        "shifted-north",
        "other-shape",
        "no-depth",
        "a-day-twice",
        "one-level",
    ],
)
def test_malformed_input_raises(run, kw, match):
    if "sal_grid" in kw and kw["sal_grid"]["lon_rho"].shape != (NY, NX):
        ny, nx = kw["sal_grid"]["lon_rho"].shape
        kw = {**kw, "salt": layers(40.0, 36.0, (ny, nx))}
    names = run(**kw)
    with pytest.raises(ValueError, match=match):
        section_transport(*names, START, END, 50.0)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((START, END, 0.0), "split_depth"),
        ((START, END, -50.0), "split_depth"),
        ((START, END, "50"), "split_depth must be a number"),
        ((START, END, True), "split_depth must be a number"),
        ((START, END, 50.0, 0), "days"),
        ((START, END, 50.0, 2.5), "days must be a whole number"),
        ((START, END, 50.0, "30"), "days must be a whole number"),
        ((START, END, 50.0, True), "days must be a whole number"),
        (([10.15], END, 50.0), "start"),
        ((START, ["a", 20.3], 50.0), "end"),
        ((START, [np.nan, 20.3], 50.0), "end"),
    ],
)
def test_bad_arguments_raise(args, match):
    with pytest.raises(ValueError, match=match):
        section_transport("run:avg", "run:cdr", *args)


def test_grid_fields_from_the_grid_file(tmp_path):
    path = write_grid(tmp_path / "grid.nc", channel())
    meta = {"grid": str(path)}
    found = roms.grid_fields("run:x", None, meta, ("pm", "pn"))
    np.testing.assert_array_equal(found["pn"], np.full((NY, NX), 1 / SPACING))
    with pytest.raises(ValueError, match=r"run:x.*no \['f'\]"):
        roms.grid_fields("run:x", None, meta, ("pm", "f"))


def test_a_suite_check_page_gives_the_levels(run, restart, tmp_path):
    import yaml

    from ocean_metrics.suites.run import run_suite

    velocity, salinity = run()
    (tmp_path / "site-limits.yaml").write_text(
        textwrap.dedent(
            """
            checks:
              section.deep_outflow: {report: {below: 0.2}, basis: b}
              section.outflow_salinity: {report: {above: 50}, basis: b}
              section.outflow_minus_inflow_salinity: {report: {below: 1}, basis: b}
              section.inflow_salinity: {report: {above: 50}, basis: b}
            """
        )
    )
    args = {
        "velocity": velocity,
        "salinity": salinity,
        "start": START,
        "end": END,
        "split_depth": 50,
        "restart": restart(30.0),
    }
    suite = {
        "name": "section",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "limits": str(tmp_path / "site-limits.yaml"),
        "pages": [
            {
                "title": "strait",
                "check": {
                    "call": "ocean_metrics.section_checks:section_transport",
                    "args": args,
                },
            }
        ],
    }
    (tmp_path / "suite.yaml").write_text(yaml.dump(suite))
    result = run_suite(tmp_path / "suite.yaml")
    assert result.verdict == "report"
    written = json.loads((tmp_path / "out" / "section" / "checks.json").read_text())
    levels = {r["id"]: r["level"] for r in written["checks"]}
    assert levels == {
        "section.deep_outflow": "report",
        "section.outflow_salinity": "pass",
        "section.outflow_minus_inflow_salinity": "pass",
        "section.inflow_salinity": "pass",
    }


@pytest.mark.parametrize(
    ("broken", "cause"),
    [
        (None, set()),
        ("early", {("section.deep_outflow", None)}),
        ("empty", {("refresh.files", FAULT), ("section.deep_outflow", FAULT)}),
        ("missing", {("refresh.files", FAULT), ("section.deep_outflow", FAULT)}),
    ],
)
def test_a_refreshed_suite_gives_the_cause(tmp_path, broken, cause):
    """The second of three files of the run's 30 days is broken, or its days too few."""
    import yaml

    from ocean_metrics.suites.run import run_suite

    grid = write_grid(tmp_path / "grid.nc", channel())
    shape = (NY, NX)
    zero = np.zeros((NS, NY - 1, NX))
    fields = {
        "u": (U_DIMS, channel_u()),
        "v": (V_DIMS, zero),
        "salt": (RHO3, channel_salt()),
        "zeta": (RHO, 0.0),
    }
    first = 10 if broken == "early" else 0
    files = {"avg": [], "rst": [str(tmp_path / "rst.nc")]}
    for a, b in ((first, 15), (15, 20), (20, 30)):
        path = tmp_path / f"avg.{a}.nc"
        write_output(path, range(a, b), fields, shape, stamp=0.5)
        files["avg"].append(str(path))
    if broken == "empty":
        (tmp_path / "avg.15.nc").write_bytes(b"")
    elif broken == "missing":
        (tmp_path / "avg.15.nc").unlink()
    zeta = {"zeta": (RHO, 0.0)}
    write_output(tmp_path / "rst.nc", [30.0], zeta, shape, stamp=0.0, windows=False)
    limits_file = tmp_path / "limits.yaml"
    limit = "{stop: {below: 0.07}, basis: b}"
    limits_file.write_text(
        "checks:\n" + "".join(f"  {check_id}: {limit}\n" for check_id in IDS)
    )
    args = {"velocity": "avg", "salinity": "avg", "restart": "rst"}
    suite = {
        "name": "section",
        "output_dir": str(tmp_path / "out"),
        "catalog_search_paths": [str(tmp_path)],
        "cover": False,
        "pdf": False,
        "limits": str(limits_file),
        "refresh": {
            "catalog": str(tmp_path / "run.yaml"),
            "sources": [
                {
                    "name": name,
                    "files": globs,
                    "grid": str(grid),
                    "ref": str(tmp_path / f"{name}.parquet"),
                }
                for name, globs in files.items()
            ],
        },
        "pages": [
            {
                "title": "strait",
                "check": {
                    "call": "ocean_metrics.section_checks:section_transport",
                    "args": {**args, "start": START, "end": END, "split_depth": 50},
                },
            }
        ],
    }
    (tmp_path / "suite.yaml").write_text(yaml.dump(suite))
    result = run_suite(tmp_path / "suite.yaml")
    written = json.loads((tmp_path / "out" / "section" / "checks.json").read_text())
    found = {
        (r["id"], r["cause"]) for r in written["checks"] if r["level"] == UNEVALUATED
    }
    assert {f for f in found if f[0] not in IDS[1:]} == cause
    assert result.verdict == (UNEVALUATED if broken else "pass")


def test_each_day_of_a_section_is_read_at_the_cost_of_its_chunks(run, monkeypatch):
    names = run()
    read = []
    real = section_checks.values_of
    monkeypatch.setattr(
        section_checks, "values_of", lambda x: read.append(x.dims) or real(x)
    )
    check(names)
    assert len(read) == 3 * 30  # u, salt and zeta of each day


# -- net_transport ----------------------------------------------------------------------

JAN, FEB = "2012-01", "2012-02"
JAN_FEB = {"vel_days": range(60), "sal_days": range(60)}  # 31 and 29 days
NET, MEAN, SEASON = (f"section.net_transport{end}" for end in ("", "_mean", "_season"))


def net(names, start=START, end=END, above=60.0, first=JAN, last=JAN, **kw):
    records = net_transport(*names, start, end, above, first, last, **kw)
    ids = [r.id for r in records]
    months = len(records) - 1 - ("season" in kw)
    assert ids == [NET] * months + [MEAN] + [SEASON] * ("season" in kw)
    return records


def parts(record):
    """Return ``(one way, the other)`` of a month's message, Sv."""
    found = re.search(r"([\d.e+-]+) Sv positive less ([\d.e+-]+) Sv", record.message)
    return [float(x) for x in found.groups()]


def month_of_31(value):
    """Return a January run, velocity ``value`` broadcast over its days."""
    return {"vel_days": range(31), "sal_days": range(31), **value}


@pytest.mark.parametrize("kind", ["u", "v"])
def test_net_transport_of_a_line_walked_both_ways(run, kind):
    # no salt in the surface source: only zeta is needed
    kw = month_of_31({"omit": ("salt",)})
    if kind == "u":
        names, ends = run(**kw), (START, END)
        signs = ("+u, toward increasing xi", "-u, toward decreasing xi")
        line = "u line xi_u=1, eta_rho 1 to 3"
    else:
        names = run(
            grid=turned_channel(),
            u=np.zeros((NS, NX, NY - 1)),
            v=layers(-0.1, 0.05, (NX - 1, NY)),
            **kw,
        )
        ends = (V_START, V_END)
        signs = ("-v, toward decreasing eta", "+v, toward increasing eta")
        line = "v line eta_v=1, xi_rho 1 to 3"
    # 60 m: all 50 m of the shallow layer at -0.05 and 10 m of the deep one at 0.1,
    # over three faces of 10 km
    out, back = 3 * 1e4 * 10 * 0.1 / 1e6, 3 * 1e4 * 50 * 0.05 / 1e6
    month, mean = net(names, *ends)
    assert month.value == pytest.approx(out - back, rel=1e-9)
    assert mean.value == pytest.approx(out - back, rel=1e-9)
    assert parts(month) == pytest.approx([out, back])
    assert [month.level, mean.level] == [None, None]
    assert (month.quantity, mean.quantity) == (JAN, f"{JAN}/{JAN}")
    assert month.when == mean.when == "2012-01-01/2012-01-31"
    assert month.source == names[1]
    for word in (
        line,
        "0.00 km from start and 0.00 km from end",
        "3 wet faces, 30 km",
        f"positive (outflow) is {signs[0]}",
        "31 days",
        "net above 60 m",
    ):
        assert word in month.message
    month, mean = net(names, *ends[::-1])
    assert month.value == pytest.approx(back - out, rel=1e-9)
    assert parts(month) == pytest.approx([back, out])
    assert f"positive (outflow) is {signs[1]}" in month.message


@pytest.mark.parametrize(
    ("above", "shallow", "deep"),
    [(20.0, 20, 0), (60.0, 50, 10), (90.0, 50, 40), (100.0, 50, 50), (500.0, 50, 50)],
)
def test_net_transport_counts_the_share_of_a_cut_layer(run, above, shallow, deep):
    month, _ = net(run(**month_of_31({})), above=above)
    expected = 3 * 1e4 * (deep * 0.1 - shallow * 0.05) / 1e6
    assert month.value == pytest.approx(expected, rel=1e-9)


def test_net_transport_clips_the_layers_of_the_face_not_of_each_cell(run):
    grid = channel()
    grid["h"][:, 1], grid["h"][:, 2] = 80.0, 180.0
    month, _ = net(run(grid=grid, **month_of_31({})), above=70.0)
    # the face is 130 m deep, two layers of 65 m: 5 m of the deep one are above 70 m.
    # Clipping each cell's own layers first would give 15 m deep and 55 m shallow
    assert month.value == pytest.approx(3 * 1e4 * (5 * 0.1 - 65 * 0.05) / 1e6)


def test_net_transport_over_water_shallower_than_the_depth(run):
    grid = channel()
    grid["h"] = np.full((NY, NX), 40.0)
    month, _ = net(run(grid=grid, **month_of_31({})), above=60.0)
    # two layers of 20 m, both counted whole
    assert month.value == pytest.approx(3 * 1e4 * 20 * (0.1 - 0.05) / 1e6)


def test_net_transport_each_way_on_one_line(run):
    u = channel_u()
    u[1, :, 1] = [0.0, 0.2, -0.05, -0.1, 0.0]
    month, _ = net(run(u=u, **month_of_31({})), above=40.0)
    one, other = 1e4 * 40 * 0.2 / 1e6, 1e4 * 40 * (0.05 + 0.1) / 1e6
    assert month.value == pytest.approx(one - other, rel=1e-9)
    assert parts(month) == pytest.approx([one, other])


def test_net_transport_with_a_surface_that_moves_each_day(run):
    even = np.arange(31) % 2 == 0
    u = np.broadcast_to(channel_u(), (31, NS, NY, NX - 1)).copy()
    u[:, 1] = np.where(even, -0.1, -0.3)[:, None, None]
    zeta = np.where(even, 10.0, -10.0)[:, None, None]
    month, _ = net(run(u=u, zeta=zeta, **month_of_31({})))
    # zeta 10: layers of 55 m, 15 m of the deep one above z = -60 (not 5 m, as below
    # the surface); zeta -10: layers of 45 m, 5 m of the deep one
    high = 3 * 1e4 * (15 * 0.1 - 55 * 0.1) / 1e6
    low = 3 * 1e4 * (5 * 0.1 - 45 * 0.3) / 1e6
    assert month.value == pytest.approx((16 * high + 15 * low) / 31, rel=1e-9)


def test_net_transport_of_months_of_different_length(run):
    days = np.arange(-5, 65)
    # 0.001 m/s per day since 1 January, in both layers; far larger outside the months
    speed = np.where((days >= 0) & (days < 60), 0.001 * days, 7.0)
    u = speed[:, None, None, None] * np.ones((NS, NY, NX - 1))
    names = run(u=u, vel_days=days, sal_days=days)
    jan, feb, mean = net(names, above=100.0, last=FEB)
    per_day = 3 * 1e4 * 100 * 0.001 / 1e6
    expected_jan = per_day * sum(range(31)) / 31
    expected_feb = per_day * sum(range(31, 60)) / 29
    assert [jan.value, feb.value] == pytest.approx([expected_jan, expected_feb])
    # each month weighs the same, not each day
    assert mean.value == pytest.approx((expected_jan + expected_feb) / 2)
    assert (jan.quantity, feb.quantity, mean.quantity) == (JAN, FEB, f"{JAN}/{FEB}")
    assert feb.when == "2012-02-01/2012-02-29"
    assert mean.when == "2012-01-01/2012-02-29"
    assert "29 days" in feb.message
    assert "u line" in jan.message and "u line" not in feb.message


def by_month(*speeds):
    """Return January to March of 2012, each month at its own speed in both layers."""
    speed = np.repeat(speeds, [31, 29, 31])
    return speed[:, None, None, None] * np.ones((NS, NY, NX - 1))


def test_net_transport_season(run):
    days = {"vel_days": range(91), "sal_days": range(91)}
    names = run(u=by_month(0.01, 0.02, 0.05), **days)
    season = {"higher": [3], "lower": [1, 2]}
    records = net(names, above=100.0, last="2012-03", season=season)
    jan, feb, mar = (3 * 1e4 * 100 * speed / 1e6 for speed in (0.01, 0.02, 0.05))
    assert records[-2].value == pytest.approx((jan + feb + mar) / 3)
    assert records[-1].value == pytest.approx(mar - (jan + feb) / 2)
    assert records[-1].level is None
    assert records[-1].quantity == "higher 3 less lower 1,2"


@pytest.mark.parametrize("stream", ["vel_days", "sal_days"])
def test_net_transport_with_a_missing_day(run, stream):
    days = {"vel_days": range(91), "sal_days": range(91)}
    days[stream] = [d for d in range(91) if d not in (40, 45)]
    names = run(**days)
    season = {"higher": [3], "lower": [1]}
    jan, feb, mar, mean, diff = net(names, last="2012-03", season=season)
    value = 3 * 1e4 * (10 * 0.1 - 50 * 0.05) / 1e6
    assert [jan.value, mar.value] == pytest.approx([value, value])
    assert (feb.value, feb.level, feb.cause) == (None, UNEVALUATED, FAULT)
    source = names[stream == "sal_days"]
    assert f"source {source!r}, whose days run from" in feb.message
    assert "is missing 2 of the 29 days of 2012-02" in feb.message
    assert "such as 2012-02-10" in feb.message
    assert "2012-01-01 to 2012-03-31" in feb.message
    assert (mean.value, mean.level, mean.cause) == (None, UNEVALUATED, FAULT)
    assert "no value for 2012-02" in mean.message
    # the season needs neither February nor its days
    assert diff.value == pytest.approx(0.0, abs=1e-12) and diff.level is None
    season = {"higher": [3], "lower": [2]}
    diff = net(names, last="2012-03", season=season)[-1]
    assert (diff.value, diff.level, diff.cause) == (None, UNEVALUATED, FAULT)


@pytest.mark.parametrize(
    ("days", "lost", "cause"),
    [(range(31, 60), 0, None), (range(31), 1, NOT_DUE), (range(50), 1, NOT_DUE)],
    ids=["before-the-output", "after-the-output", "the-output-ends-in-it"],
)
def test_net_transport_of_a_month_without_output(run, days, lost, cause):
    records = net(run(vel_days=days, sal_days=days), last=FEB)
    month, other = records[lost], records[1 - lost]
    assert (month.value, month.level, month.cause) == (None, UNEVALUATED, cause)
    assert "is missing" in month.message
    assert other.value is not None and other.level is None
    assert (records[2].level, records[2].cause) == (UNEVALUATED, cause)
    # the first month's message describes the line even without a value
    assert "u line xi_u=1" in records[0].message


@pytest.mark.parametrize(
    ("vel_days", "sal_days", "cause", "named"),
    [
        # one source has the day: the run made output for it
        (range(60), range(3, 60), FAULT, "2012-01-01"),
        (range(3, 60), range(60), FAULT, "2012-01-01"),
        (range(60), range(28), FAULT, "2012-01-29"),
        # a hole after a start within the month is named, not the day before the start
        ([*range(9, 19), *range(20, 60)], range(9, 60), FAULT, "2012-01-20"),
        (range(9, 60), range(9, 60), None, "2012-01-01"),
        # it starts and ends within the month: the days before it never come
        (range(9, 19), range(9, 19), None, "2012-01-01"),
    ],
)
def test_net_transport_tells_a_hole_from_the_ends_of_the_output(
    run, vel_days, sal_days, cause, named
):
    month, mean = net(run(vel_days=vel_days, sal_days=sal_days))
    assert (month.level, month.cause) == (UNEVALUATED, cause)
    assert f"such as {named}" in month.message
    assert (mean.level, mean.cause) == (UNEVALUATED, cause)


def test_net_transport_of_one_source_says_a_missing_day_once(run):
    velocity, _ = run(vel_days=range(30), vel_extra={"zeta": (RHO, 0.0)})
    month, _ = net((velocity, velocity))
    assert month.message.count("is missing") == 1


@pytest.mark.parametrize(
    ("days", "first", "cause"),
    [
        # February to come beside a January before the output, and beside one with a hole
        (range(10, 40), JAN, None),
        ([d for d in range(40) if d != 5], JAN, FAULT),
        (range(40), FEB, NOT_DUE),
    ],
)
def test_net_transport_mean_of_months_missing_for_different_causes(
    run, days, first, cause
):
    mean = net(run(vel_days=days, sal_days=days), first=first, last="2012-03")[-1]
    assert (mean.level, mean.cause) == (UNEVALUATED, cause)


@pytest.mark.parametrize("bad", [np.nan, FILL], ids=["nan", "fill"])
@pytest.mark.parametrize("name", ["u", "zeta"])
def test_net_transport_with_a_bad_value_on_the_line(run, name, bad):
    fields = {
        "u": np.broadcast_to(channel_u(), (60, NS, NY, NX - 1)).copy(),
        "zeta": np.zeros((60, NY, NX)),
    }
    # in u, the deep layer, which lies wholly below the depth
    fields[name][(40, 0, 2, 1) if name == "u" else (40, 2, 1)] = bad
    names = run(**fields, **JAN_FEB)
    jan, feb, mean = net(names, above=20.0, last=FEB)
    assert jan.value == pytest.approx(-3 * 1e4 * 20 * 0.05 / 1e6)
    assert (feb.value, feb.level, feb.cause) == (None, UNEVALUATED, None)
    source = names[name == "zeta"]
    assert f"{source!r}: {name} is not finite, or is a fill" in feb.message
    assert "2012-02-10" in feb.message
    assert (mean.level, mean.cause) == (UNEVALUATED, None)
    # a record with no value at all, after the bad cell, is a fault
    fields[name][50] = FILL
    _, feb, mean = net(run(**fields, **JAN_FEB), above=20.0, last=FEB)
    assert (feb.cause, mean.cause) == (FAULT, FAULT)
    assert "2012-02-20" in feb.message


@pytest.mark.parametrize(
    ("end", "reason"),
    [
        ([10.15, 19.5], "not on one grid line"),
        (START, "nearest the same face"),
    ],
    ids=["off-the-line", "one-face"],
)
def test_net_transport_of_no_section(run, end, reason):
    season = {"higher": [2], "lower": [1]}
    records = net(run(**JAN_FEB), end=end, last=FEB, season=season)
    assert len(records) == 4
    for record in records:
        assert (record.value, record.level, record.cause) == (None, UNEVALUATED, None)
        assert reason in record.message
    # a lost day is still reported
    names = run(vel_days=[d for d in range(60) if d != 40], sal_days=range(60))
    for record in net(names, end=end, last=FEB, season=season):
        assert record.cause == FAULT
        assert reason in record.message and "2012-02-10" in record.message


def test_net_transport_with_no_wet_face(run):
    grid = channel()
    grid["mask_rho"][:, 2] = 0.0
    for record in net(run(grid=grid, **month_of_31({}))):
        assert (record.value, record.level) == (None, UNEVALUATED)
        assert "no wet face on u line xi_u=1" in record.message


def test_net_transport_refuses_sources_that_do_not_match(run):
    shifted = {**channel(), "lat_rho": channel()["lat_rho"] + 0.02}
    names = run(sal_grid=shifted, **month_of_31({}))
    with pytest.raises(ValueError, match="different grids: their lat"):
        net(names)
    names = run(vel_levels=1, u=0.1, v=0.0, **month_of_31({}))
    with pytest.raises(ValueError, match="u has 1 levels, the grid 2 layers"):
        net(names)
    with pytest.raises(ValueError, match="cdr.*no variable 'zeta'"):
        net(run(omit=("zeta",), **month_of_31({})))


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"above_depth": 0.0}, "above_depth must be a number above 0"),
        ({"above_depth": -60.0}, "above_depth"),
        ({"above_depth": np.nan}, "above_depth"),
        ({"above_depth": "60"}, "above_depth"),
        ({"above_depth": True}, "above_depth"),
        ({"first_month": "2012-1"}, "first_month must be a month as 'YYYY-MM'"),
        ({"first_month": "2012-01-01"}, "first_month must be"),
        ({"last_month": "2012-13"}, "last_month must be"),
        ({"last_month": 2012}, "last_month must be"),
        ({"first_month": "2012-07"}, "2012-07 is after last_month 2012-06"),
        ({"season": {}}, "keys 'higher' and 'lower'"),
        ({"season": {"higher": [5]}}, "keys 'higher' and 'lower'"),
        ({"season": {"higher": [5], "lower": [1], "mid": [3]}}, "and no others"),
        ({"season": [[5], [1]]}, "keys 'higher' and 'lower'"),
        ({"season": {"higher": [], "lower": [1]}}, "must be a list of calendar"),
        ({"season": {"higher": [5], "lower": 1}}, "must be a list of calendar"),
        ({"season": {"higher": [13], "lower": [1]}}, "calendar months are 1 to 12"),
        ({"season": {"higher": [5], "lower": [0]}}, "calendar months are 1 to 12"),
        ({"season": {"higher": [5.0], "lower": [1]}}, "calendar months are 1 to 12"),
        ({"season": {"higher": [True], "lower": [2]}}, "calendar months are 1 to 12"),
        ({"season": {"higher": [5, 1], "lower": [1]}}, r"\[1\] in both"),
        ({"season": {"higher": [5], "lower": [11]}}, r"\[11\], which the months"),
        ({"start": [10.15]}, "start"),
        ({"end": [np.nan, 20.3]}, "end"),
    ],
)
def test_net_transport_bad_arguments_raise(run, kw, match):
    args = {"start": START, "end": END, "above_depth": 60.0}
    args |= {"first_month": JAN, "last_month": "2012-06", **kw}
    names = run(**month_of_31({}))  # so that an argument let through is not an error
    with pytest.raises(ValueError, match=match):
        net_transport(*names, **args)


def test_net_transport_reads_the_line_of_the_days_asked_for(run, monkeypatch):
    names = run(**JAN_FEB)
    read = []
    real = section_checks.values_of

    def logged(x):
        values = real(x)
        read.append(values.shape)
        return values

    monkeypatch.setattr(section_checks, "values_of", logged)
    net(names, first=FEB, last=FEB)
    # u on 3 faces and zeta on their 2 cells, of each day of February
    assert sorted(read) == sorted([(NS, 3), (2, 3)] * 29)


def test_net_transport_from_a_suite_check_page(run, tmp_path):
    from ocean_metrics.suites.run import run_suite

    velocity, surface = run(**JAN_FEB)
    (tmp_path / "site-limits.yaml").write_text(
        textwrap.dedent(
            f"""
            checks:
              {NET}: {{report: {{below: 0}}, basis: b}}
              {MEAN}: {{report: {{below: -1}}, basis: b}}
              {SEASON}: {{report: {{above: 1}}, basis: b}}
            """
        )
    )
    page = f"""
    name: section
    output_dir: {tmp_path / "out"}
    cover: false
    pdf: false
    limits: {tmp_path / "site-limits.yaml"}
    pages:
      - title: strait
        check:
          call: "ocean_metrics.section_checks:net_transport"
          args:
            velocity: "{velocity}"
            surface: "{surface}"
            start: {START}
            end: {END}
            above_depth: 60
            first_month: "2012-01"
            last_month: "2012-02"
            season: {{higher: [2], lower: [1]}}
    """
    (tmp_path / "suite.yaml").write_text(textwrap.dedent(page))
    result = run_suite(tmp_path / "suite.yaml")
    assert result.verdict == "report"
    written = json.loads((tmp_path / "out" / "section" / "checks.json").read_text())
    found = [(r["id"], r["quantity"], r["level"]) for r in written["checks"]]
    assert found == [
        (NET, JAN, "report"),
        (NET, FEB, "report"),
        (MEAN, f"{JAN}/{FEB}", "pass"),
        (SEASON, "higher 2 less lower 1", "pass"),
    ]
