"""Empty points in open-boundary files, on made-up files with counted answers."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest
import xarray as xr
import yaml

from ocean_metrics.boundary_checks import empty_points
from ocean_metrics.checks import FAULT, UNEVALUATED
from ocean_metrics.suites.run import run_suite

# 5 rows of 7: not square, and each edge with its own land
NY, NX, NZ, NT = 5, 7, 3, 2
SIDES = ("south", "north", "west", "east")
LAND = {"south": [1], "north": [4, 5], "west": [2], "east": [1, 3]}


def mask():
    m = np.ones((NY, NX))
    m[0, LAND["south"]] = 0
    m[-1, LAND["north"]] = 0
    m[LAND["west"], 0] = 0
    m[LAND["east"], -1] = 0
    return m


def write_grid(path, m=None):
    m = mask() if m is None else m
    lat, lon = np.meshgrid(np.arange(NY) - 10.0, np.arange(NX) + 50.0, indexing="ij")
    names = {"mask_rho": m, "lon_rho": lon, "lat_rho": lat}
    xr.Dataset({k: (("eta_rho", "xi_rho"), v) for k, v in names.items()}).to_netcdf(
        path
    )
    return path


def length(side):
    return NX if side in ("south", "north") else NY


def column(side, tracers=("temp", "salt"), nt=NT, n=None):
    """Return a side's fields, full of ones."""
    along = "xi_rho" if side in ("south", "north") else "eta_rho"
    shape = (nt, NZ, n or length(side))
    return {
        f"{t}_{side}": (("bry_time", "s_rho", along), np.ones(shape, "float32"))
        for t in tracers
    }


def fields(sides=SIDES, **kw):
    out = {}
    for side in sides:
        out |= column(side, **kw)
    return out


def write(path, data, **encoding):
    xr.Dataset(data).to_netcdf(path, encoding=encoding)
    return path


def values(data, name):
    return data[name][1]


def by(result, kind, side, tracer="salt"):
    (record,) = [
        r
        for r in result.records
        if r.id == f"boundary.empty_{kind}.{side}" and r.quantity == tracer
    ]
    return record


def the_files(result):
    (record,) = [r for r in result.records if r.id == "boundary.files"]
    return record


def counts(result, tracer="salt"):
    return {
        side: (
            by(result, "wet", side, tracer).value,
            by(result, "land", side, tracer).value,
        )
        for side in SIDES
    }


NONE = {side: (0, 0) for side in SIDES}


@pytest.fixture
def grid(tmp_path):
    return write_grid(tmp_path / "grid.nc")


@pytest.mark.parametrize("nothing", [0.0, np.nan])
def test_empty_columns_wet_and_land_on_every_side(tmp_path, grid, nothing):
    data = fields()
    # south: wet 3, land 1. north: wet 0, 2, land 4. west: wet 1, 4. east: land 1, 3
    for side, points in {
        "south": [3, 1],
        "north": [0, 2, 4],
        "west": [4, 1],
        "east": [1, 3],
    }.items():
        values(data, f"salt_{side}")[..., points] = nothing
    result = empty_points(grid, write(tmp_path / "bry.nc", data))
    assert counts(result) == {
        "south": (1, 1),
        "north": (2, 1),
        "west": (2, 0),
        "east": (0, 2),
    }
    assert counts(result, "temp") == NONE
    record = by(result, "wet", "north")
    assert "in 1 of 1 file(s)" in record.message
    assert "0 (lon 50, lat -6), 2 (lon 52, lat -6)" in record.message
    assert str(tmp_path / "bry.nc") in record.message
    assert record.where == {"lon": 50.0, "lat": -6.0}
    assert record.level is None
    assert by(result, "wet", "west").where == {"lon": 50.0, "lat": -9.0}
    assert the_files(result).level == "info"
    assert the_files(result).value == 1
    row = result.table.loc[("north", "salt")]
    assert list(row) == [1, 5, 2, 2, 1]
    assert list(result.table.columns) == [
        "files",
        "wet_points",
        "land_points",
        "empty_wet",
        "empty_land",
    ]


def test_one_depth_or_one_record_is_enough_not_to_be_empty(tmp_path, grid):
    data = fields()
    salt = values(data, "salt_south")
    salt[..., 2] = 0
    salt[:, 1, 2] = 35  # one depth
    salt[..., 3] = 0
    salt[1, :, 3] = 35  # one record
    salt[..., 4] = np.nan
    salt[0, :, 4] = 0  # zeros and NaN together are empty
    result = empty_points(grid, write(tmp_path / "bry.nc", data))
    assert by(result, "wet", "south").value == 1
    assert "4 (lon 54" in by(result, "wet", "south").message


def test_empty_in_one_file_of_three(tmp_path, grid):
    paths = []
    for n in range(3):
        data = fields()
        if n:
            values(data, "salt_south")[..., n + 2] = 0  # points 3 and 4
        paths.append(write(tmp_path / f"bry_{n}.nc", data))
    result = empty_points(grid, str(tmp_path / "bry_*.nc"))
    record = by(result, "wet", "south")
    assert record.value == 2
    assert f"in 2 of 3 file(s), first in {paths[1]}" in record.message
    assert the_files(result).value == 3
    # a file named twice is read once
    again = empty_points(grid, [paths[0], str(tmp_path / "bry_*.nc")])
    assert the_files(again).value == 3


def test_no_more_than_five_points_are_named(tmp_path, grid):
    data = fields()
    values(data, "salt_north")[..., :] = 0
    record = by(empty_points(grid, write(tmp_path / "b.nc", data)), "wet", "north")
    assert record.value == 5
    assert ", and " not in record.message
    grid2 = write_grid(tmp_path / "wet.nc", np.ones((NY, NX)))
    record = by(empty_points(grid2, tmp_path / "b.nc"), "wet", "north")
    assert record.value == 7
    assert "4 (lon 54, lat -6), and 2 more" in record.message
    assert "5 (lon" not in record.message


def test_a_declared_fill_and_zero_as_a_value(tmp_path, grid):
    data = fields(tracers=("salt", "dye_a"))
    values(data, "salt_south")[..., 2] = -999.0
    values(data, "dye_a_south")[..., 2] = 0.0
    values(data, "dye_a_south")[..., 3] = np.nan
    values(data, "dye_a_south")[..., 4] = -999.0
    path = write(
        tmp_path / "bry.nc",
        data,
        salt_south={"_FillValue": -999.0},
        dye_a_south={"_FillValue": -999.0},
    )
    result = empty_points(grid, path)
    assert by(result, "wet", "south").value == 1
    assert by(result, "wet", "south", "dye_a").value == 3
    result = empty_points(grid, path, zero_is_a_value=["dye_a"])
    assert by(result, "wet", "south", "dye_a").value == 2
    assert by(result, "wet", "south").value == 1
    with pytest.raises(ValueError, match="a list of tracer names"):
        empty_points(grid, path, zero_is_a_value="dye_a")


def test_velocities_and_2d_fields_are_not_looked_at(tmp_path, grid):
    data = fields()
    zeros = np.zeros((NT, NZ, NX))
    data["u_south"] = (("bry_time", "s_rho", "xi_u"), zeros[..., 1:])
    data["v_south"] = (("bry_time", "s_rho", "xi_rho"), zeros)
    data["w_south"] = (("bry_time", "s_w", "xi_rho"), zeros)
    data["zeta_south"] = (("bry_time", "xi_rho"), zeros[:, 0])
    result = empty_points(grid, write(tmp_path / "bry.nc", data))
    assert {r.quantity for r in result.records} == {"(all)", "temp", "salt"}
    assert the_files(result).level == "info"


def test_the_order_of_the_dimensions_does_not_matter(tmp_path, grid):
    data = fields()
    values(data, "salt_west")[..., 3] = 0
    ds = xr.Dataset(data).transpose("eta_rho", "bry_time", "xi_rho", "s_rho")
    ds.to_netcdf(tmp_path / "bry.nc")
    result = empty_points(grid, tmp_path / "bry.nc")
    assert by(result, "wet", "west").value == 1
    assert "3 (lon 50" in by(result, "wet", "west").message


def test_an_edge_that_is_all_land(tmp_path):
    m = mask()
    m[0] = 0
    data = fields()
    values(data, "salt_south")[..., :] = 0
    result = empty_points(
        write_grid(tmp_path / "g.nc", m), write(tmp_path / "b.nc", data)
    )
    record = by(result, "wet", "south")
    assert record.value == 0
    assert "all land" in record.message
    assert by(result, "land", "south").value == 7


def test_two_files_with_different_tracers(tmp_path, grid):
    one = write(tmp_path / "a.nc", fields(tracers=("temp",)))
    two = write(tmp_path / "b.nc", fields(tracers=("salt",)))
    result = empty_points(grid, [one, two])
    assert the_files(result).level == "info"
    assert not [r for r in result.records if r.level == UNEVALUATED]
    assert set(result.table["files"]) == {1}


def test_a_missing_side_does_not_hide_the_counts_of_other_files(tmp_path, grid):
    whole = fields()
    values(whole, "salt_north")[..., 0] = 0
    short = fields()
    del short["salt_north"]
    one = write(tmp_path / "a.nc", whole)
    two = write(tmp_path / "b.nc", short)
    result = empty_points(grid, [one, two])
    for kind, value in (("wet", 1), ("land", 0)):
        found = [
            r
            for r in result.records
            if r.id == f"boundary.empty_{kind}.north" and r.quantity == "salt"
        ]
        assert [(r.level, r.cause, r.value) for r in found] == [
            (None, None, value),
            (UNEVALUATED, FAULT, None),
        ]
        assert str(two) in found[1].message
    alone = empty_points(grid, two)
    assert by(alone, "wet", "north").cause == FAULT
    assert ("north", "salt") not in alone.table.index


def test_a_side_the_file_has_only_in_a_velocity(tmp_path, grid):
    data = fields(sides=("south",))
    data["zeta_north"] = (("bry_time", "xi_rho"), np.zeros((NT, NX)))
    result = empty_points(grid, write(tmp_path / "a.nc", data))
    assert by(result, "wet", "north").cause == FAULT
    assert not [r for r in result.records if r.id.endswith(("west", "east"))]


def check_fault(result, *said):
    record = the_files(result)
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    for text in said:
        assert str(text) in record.message


@pytest.mark.parametrize("side", SIDES)
def test_a_wrong_length_leaves_the_whole_file_out(tmp_path, grid, side):
    good = write(tmp_path / "good.nc", fields())
    data = fields()
    n = length(side) + 1
    pair, others = ("south", "north"), ("west", "east")
    if side in others:
        pair, others = others, pair
    data |= fields(pair, n=n)  # the two sides share a dimension
    values(data, f"salt_{others[0]}")[..., 0] = 0
    bad = write(tmp_path / "bad.nc", data)
    result = empty_points(grid, [bad, good])
    check_fault(result, bad, f"has {n} points", f"edge {length(side)}")
    assert f"{pair[0]}" in the_files(result).message
    assert the_files(result).value == 1
    assert counts(result) == NONE


def test_a_field_on_other_dimensions_is_not_passed_over(tmp_path, grid):
    good = write(tmp_path / "good.nc", fields())
    data = fields(tracers=("temp",))
    data["salt_south"] = (("bry_time", "depth", "xi_rho"), np.zeros((NT, NZ, NX)))
    bad = write(tmp_path / "bad.nc", data)
    result = empty_points(grid, [good, bad])
    check_fault(result, bad, "salt_south", "depth", "not s_rho and xi_rho")
    assert the_files(result).value == 1
    assert counts(result) == NONE


def test_a_field_of_text(tmp_path, grid):
    data = fields()
    values(data, "temp_west")[..., 0] = 0
    good = write(tmp_path / "good.nc", data)
    shape = (NT, NZ, NX)
    data = fields() | {
        "salt_south": (("bry_time", "s_rho", "xi_rho"), np.full(shape, "a"))
    }
    bad = write(tmp_path / "bad.nc", data)
    result = empty_points(grid, [bad, good])
    check_fault(result, bad, "salt_south holds no numbers")
    assert by(result, "wet", "west", "temp").value == 1


@pytest.mark.parametrize("how", ["missing", "empty", "cut", "cut3", "no records"])
def test_a_file_that_cannot_be_judged_beside_a_good_one(tmp_path, grid, how):
    data = fields()
    values(data, "salt_south")[..., 3] = 0
    good = write(tmp_path / "good.nc", data)
    bad = tmp_path / "bad.nc"
    if how == "empty":
        bad.write_bytes(b"")
    elif how == "cut":
        bad.write_bytes(good.read_bytes()[:-500])
    elif how == "cut3":  # netCDF-3 opens, and would read zeros
        xr.Dataset(data).to_netcdf(bad, format="NETCDF3_64BIT")
        bad.write_bytes(bad.read_bytes()[:-200])
    elif how == "no records":
        write(bad, fields(nt=0))
    result = empty_points(grid, [good, bad])
    check_fault(result, bad)
    assert the_files(result).value == 1
    assert by(result, "wet", "south").value == 1
    assert by(result, "land", "south").value == 0


def test_a_file_that_fails_while_it_is_read_counts_for_nothing(tmp_path, grid):
    data = fields()
    values(data, "salt_south")[..., 3] = 0
    good = write(tmp_path / "good.nc", data)
    data = fields()
    values(data, "temp_south")[..., 4] = 0  # read before the damaged salt_south
    bad = write(
        tmp_path / "bad.nc", data, salt_south={"zlib": True, "fletcher32": True}
    )
    with h5py.File(bad) as f:
        chunk = f["salt_south"].id.get_chunk_info(0)
    raw = bytearray(bad.read_bytes())
    raw[chunk.byte_offset + chunk.size // 2] ^= 0xFF
    bad.write_bytes(raw)
    with xr.open_dataset(bad) as ds:  # it opens, and only this variable fails
        assert ds["temp_south"].values.size
        with pytest.raises((OSError, RuntimeError)):
            ds["salt_south"].load()
    result = empty_points(grid, [bad, good])
    check_fault(result, bad, "cannot be read")
    assert the_files(result).value == 1
    assert by(result, "wet", "south").value == 1
    assert by(result, "wet", "south", "temp").value == 0


@pytest.mark.parametrize("how", ["no field", "pattern", "no file given"])
def test_nothing_to_check(tmp_path, grid, how):
    data = {"zeta_south": (("bry_time", "xi_rho"), np.zeros((NT, NX)))}
    files = {
        "no field": write(tmp_path / "bry.nc", data),
        "pattern": str(tmp_path / "none_*.nc"),
        "no file given": [],
    }[how]
    result = empty_points(grid, files)
    check_fault(result, files or "no file was given")
    assert len(result.records) == 1
    assert result.table is None


@pytest.mark.parametrize("how", ["missing", "no mask", "mask of 2", "shapes"])
def test_a_grid_that_cannot_be_used(tmp_path, how):
    path = tmp_path / "bad-grid.nc"
    if how == "no mask":
        xr.open_dataset(write_grid(tmp_path / "g.nc")).drop_vars("mask_rho").to_netcdf(
            path
        )
    elif how == "mask of 2":
        write_grid(path, mask() * 2)
    elif how == "shapes":
        ds = xr.open_dataset(write_grid(tmp_path / "g.nc"))
        other = (("y", "x"), np.zeros((NY, NX + 1)))
        ds.assign(lon_rho=other).to_netcdf(path)
    result = empty_points(path, write(tmp_path / "bry.nc", fields()))
    check_fault(result, path)
    assert len(result.records) == 1


LIMITS = {
    "checks": {
        "boundary.empty_wet.*": {"stop": {"above": 0}, "basis": "made up"},
        "boundary.empty_land.*": {"report": {"above": 0}, "basis": "made up"},
    }
}


@pytest.mark.parametrize(
    ("point", "verdict"), [(None, "info"), (3, "stop"), (1, "report")]
)
def test_as_a_suite_page(tmp_path, grid, point, verdict):
    data = fields()
    if point is not None:  # 3 is wet on the south edge, 1 is land
        values(data, "salt_south")[..., point] = 0
    args = {"grid": str(grid), "files": str(write(tmp_path / "bry.nc", data))}
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump(LIMITS))
    call = "ocean_metrics.boundary_checks:empty_points"
    suite = tmp_path / "suite.yaml"
    page = {"title": "Boundary", "check": {"call": call, "args": args}}
    doc = {"name": "bry", "output_dir": str(tmp_path / "out"), "limits": "limits.yaml"}
    suite.write_text(yaml.safe_dump(doc | {"pages": [page]}))
    result = run_suite(suite)
    assert result.verdict == verdict
    records = json.loads(result.checks_file.read_text())["checks"]
    assert len(records) == 17
