"""Region tables: which cells a table's regions hold, and ``region_sizes``.

The grids are small and made up. In most, the cell in row ``j``, column ``i`` is at
longitude ``i`` and latitude ``j``, so the expected cells can be counted by hand.
"""

from __future__ import annotations

import json

import netCDF4
import numpy as np
import pytest
import yaml

from ocean_metrics.checks import FAULT, UNEVALUATED
from ocean_metrics.regions import (
    is_region_table,
    read_region_table,
    region_cells,
    region_sizes,
)
from ocean_metrics.suites.run import run_suite


def table(tmp_path, *regions, **top):
    path = tmp_path / "regions.yaml"
    doc = {"source": "made up", "regions": list(regions), **top}
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def box(name, lon=None, lat=None, **kw):
    out = {"name": name, **kw}
    if lon is not None:
        out["lon"] = list(lon)
    if lat is not None:
        out["lat"] = list(lat)
    return out


def poly(name, *corners, **kw):
    return {"name": name, "polygon": [list(c) for c in corners], **kw}


def grid_xy(ny=4, nx=6):
    lon, lat = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    return lon, lat, np.ones((ny, nx), dtype=bool)


def cells_of(tmp_path, lon, lat, wet, *regions, **top):
    listed = read_region_table(table(tmp_path, *regions, **top))
    return region_cells(listed, lon, lat, wet)


def at(mask):
    """Return the ``(row, column)`` of the cells of a mask."""
    return {(int(j), int(i)) for j, i in zip(*np.nonzero(mask), strict=True)}


# -- the cells ----------------------------------------------------------------------------


def test_a_box_holds_its_lower_numbers_and_not_its_upper_ones(tmp_path):
    got = cells_of(tmp_path, *grid_xy(), box("a", lon=(1, 3), lat=(1, 3)))
    assert at(got["a"]) == {(1, 1), (1, 2), (2, 1), (2, 2)}


def test_land_is_never_in_a_region(tmp_path):
    lon, lat, wet = grid_xy()
    wet[1, 1] = False
    got = cells_of(
        tmp_path, lon, lat, wet, box("a", lon=(1, 3), lat=(1, 3)), {"name": "all"}
    )
    assert at(got["a"]) == {(1, 2), (2, 1), (2, 2)}
    assert got["all"].sum() == 23


def turned(i, j):
    """Return the longitude and latitude of ``(i, j)`` on a grid turned by 30 degrees."""
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    return c * i - s * j, s * i + c * j


def test_a_grid_turned_so_that_rows_do_not_follow_latitudes(tmp_path):
    j, i = np.mgrid[0:5, 0:5].astype(float)
    lon, lat = turned(i, j)
    corners = [
        [float(v) for v in turned(*ij)]
        for ij in ((0.5, 0.5), (3.5, 0.5), (3.5, 2.5), (0.5, 2.5))
    ]
    got = cells_of(
        tmp_path,
        lon,
        lat,
        np.ones((5, 5), dtype=bool),
        poly("tilted", *corners),
        box("south", lat=(0, 0.9)),
    )
    assert at(got["tilted"]) == {(j, i) for j in (1, 2) for i in (1, 2, 3)}
    # latitude 0, 0.5 and 0.866: from two rows
    assert at(got["south"]) == {(0, 0), (0, 1), (1, 0)}


def test_a_polygon_with_an_inward_corner(tmp_path):
    ell = poly(
        "ell",
        (-0.5, -0.5),
        (3.5, -0.5),
        (3.5, 0.5),
        (0.5, 0.5),
        (0.5, 3.5),
        (-0.5, 3.5),
    )
    got = cells_of(tmp_path, *grid_xy(), ell)
    assert at(got["ell"]) == {(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0)}


def test_a_polygon_closed_by_hand_is_the_same(tmp_path):
    corners = [(0.5, 0.5), (3.5, 0.5), (3.5, 2.5)]
    got = cells_of(
        tmp_path,
        *grid_xy(),
        poly("open", *corners),
        poly("shut", *corners, corners[0]),
    )
    assert got["open"].sum() > 0
    np.testing.assert_array_equal(got["open"], got["shut"])


def test_cells_on_sides_two_boxes_share_are_in_one_of_them(tmp_path):
    # corners on cell centers: the shared side is at longitude 2
    west = poly("west", (0, 0), (2, 0), (2, 3), (0, 3))
    east = poly("east", (2, 3), (4, 3), (4, 0), (2, 0))
    got = cells_of(tmp_path, *grid_xy(), west, east)
    assert at(got["west"]) == {(j, i) for j in range(3) for i in (0, 1)}
    assert at(got["east"]) == {(j, i) for j in range(3) for i in (2, 3)}


def test_cells_on_a_slanted_shared_side_are_in_one_polygon(tmp_path):
    # the side is the diagonal: a cell on it is not left of it
    low, high = (-0.5, -0.5), (4.5, 4.5)
    upper = poly("upper", low, high, (-0.5, 4.5))
    lower = poly("lower", high, low, (4.5, -0.5))
    got = cells_of(tmp_path, *grid_xy(5, 5), upper, lower)
    assert got["upper"].sum() == 10
    assert got["lower"].sum() == 15
    assert not (got["upper"] & got["lower"]).any()


def test_a_shared_side_with_corners_that_are_not_round(tmp_path):
    rng = np.random.default_rng(0)
    share = np.linspace(0.01, 0.99, 201)
    for _ in range(50):
        a = (float(rng.uniform(10, 11)), float(rng.uniform(0, 1)))
        b = (float(rng.uniform(13, 14)), float(rng.uniform(3, 4)))
        # centers on the shared side, to the last bit or so
        lon = a[0] + share * (b[0] - a[0])
        lat = a[1] + share * (b[1] - a[1])
        got = cells_of(
            tmp_path,
            lon,
            lat,
            np.ones(share.size, dtype=bool),
            poly("one", a, b, (9.0, 5.0)),
            poly("two", b, a, (15.0, -1.0)),
        )
        assert (got["one"].astype(int) + got["two"] == 1).all()


def test_without_exclude_and_polygon_with_range_together(tmp_path):
    triangle = [(-0.5, -0.5), (6.5, -0.5), (-0.5, 6.5)]  # lon + lat < 6
    got = cells_of(
        tmp_path,
        *grid_xy(),
        poly("corner", *triangle),
        poly("corner_west", *triangle, lon=[0, 2]),
        box("shelf", lon=(0, 6), lat=(2, 4), without=["corner"]),
        {"name": "rest", "without": ["corner", "shelf"]},
        exclude=[{"lon": [5, 6]}, {"polygon": [[-1, -1], [2, -1], [-1, 2]]}],
    )
    every = {(j, i) for j in range(4) for i in range(6)}
    free = {(j, i) for j, i in every if i != 5} - {(0, 0)}
    corner = {(j, i) for j, i in free if i + j < 6}
    assert at(got["corner"]) == corner
    assert at(got["corner_west"]) == {(j, i) for j, i in corner if i < 2}
    shelf = {(j, i) for j, i in free if j >= 2} - corner
    assert at(got["shelf"]) == shelf == {(2, 4), (3, 3), (3, 4)}
    assert at(got["rest"]) == free - corner - shelf


def test_one_region_alone_is_the_same_as_among_all(tmp_path):
    listed = read_region_table(
        table(
            tmp_path,
            box("a", lon=(0, 2)),
            box("b", lon=(0, 3), without=["a"]),
            box("c", lon=(0, 4), without=["b"]),
        )
    )
    every = region_cells(listed, *grid_xy())
    one = region_cells(listed, *grid_xy(), "c")
    assert list(one) == ["c"]
    np.testing.assert_array_equal(one["c"], every["c"])
    # c is less b, and b is less a: the columns of a are back in c
    assert at(every["c"]) == {(j, i) for j in range(4) for i in (0, 1, 3)}
    with pytest.raises(ValueError, match=r"no region 'd'.*'a', 'b', 'c'"):
        region_cells(listed, *grid_xy(), "d")


@pytest.mark.parametrize(
    ("grid_lons", "written"),
    [
        ([188.0, 190.0, 192.0, 194.0], (-171, -167)),  # table in -180 to 180
        ([-172.0, -170.0, -168.0, -166.0], (189, 193)),  # table in 0 to 360
        ([-2.0, 0.0, 2.0, 4.0], (359, 363)),
    ],
)
def test_both_longitude_conventions(tmp_path, grid_lons, written):
    lon = np.array([grid_lons])
    lat = np.zeros_like(lon)
    west, east = written
    got = cells_of(
        tmp_path,
        lon,
        lat,
        np.ones(lon.shape, dtype=bool),
        box("range", lon=written),
        poly("outline", (west, -1), (east, -1), (east, 1), (west, 1)),
    )
    for name in ("range", "outline"):
        assert at(got[name]) == {(0, 1), (0, 2)}


@pytest.mark.parametrize("wrap", [False, True])
def test_a_shape_across_the_date_line(tmp_path, wrap):
    lon = np.array([[165.0, 175.0, 185.0, 195.0]])
    if wrap:
        lon = (lon + 180) % 360 - 180
    got = cells_of(
        tmp_path,
        lon,
        np.zeros_like(lon),
        np.ones(lon.shape, dtype=bool),
        box("range", lon=(170, 190)),
        poly("outline", (170, -1), (190, -1), (190, 1), (170, 1)),
    )
    for name in ("range", "outline"):
        assert at(got[name]) == {(0, 1), (0, 2)}


def test_a_side_of_180_degrees_is_taken(tmp_path):
    lon, lat, wet = grid_xy()
    got = cells_of(tmp_path, lon, lat, wet, poly("a", (0, 0), (180, 0), (0, 9)))
    assert at(got["a"]) == at(wet)


@pytest.mark.parametrize("value", [np.nan, np.inf, 1e37])
def test_the_coordinates_of_land_are_not_looked_at(tmp_path, value):
    lon, lat, wet = grid_xy()
    wet[0, 0] = False
    regions = (box("west", lon=(0, 3)), {"name": "rest", "without": ["west"]})
    want = cells_of(tmp_path, lon, lat, wet, *regions)
    lon[0, 0] = lat[0, 0] = value
    got = cells_of(tmp_path, lon, lat, wet, *regions)
    for name in ("west", "rest"):
        assert got[name].shape == wet.shape
        np.testing.assert_array_equal(got[name], want[name])


@pytest.mark.parametrize("which", [0, 1])
def test_a_wet_cell_without_a_place_is_refused(tmp_path, which):
    lon, lat, wet = grid_xy()
    (lon, lat)[which][1, 2] = np.nan
    with pytest.raises(ValueError, match="1 wet cell"):
        cells_of(tmp_path, lon, lat, wet, {"name": "rest"})


# -- refusals -----------------------------------------------------------------------------

TRIANGLE = [[0, 0], [1, 0], [0, 1]]


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ({"polygon": TRIANGLE[:2]}, "fewer than three corners"),
        ({"polygon": [[0, 0], [1, 0], [0, 0]]}, "fewer than three corners"),
        ({"polygon": [[0, 0], [1, 0], [0, 91]]}, "less than or equal to 90"),
        ({"lat": [-91, 0]}, "greater than or equal to -90"),
        ({"lat": [1, 1]}, "does not increase"),
        ({"lon": [190, 170]}, "does not increase"),
        ({"lon": [0, 360]}, "360 degrees wide or more"),
        ({"polygon": [[0, 0], [360, 0], [0, 1]]}, "360 degrees wide or more"),
        ({"lon": [0, float("nan")]}, "finite"),
        ({"depth": [0, 1]}, "Extra inputs"),
        ({"polygon": None}, "polygon: it is empty"),
        ({"polygon": None, "lon": [0, 10]}, "polygon: it is empty"),
        ({"lon": None}, "lon: it is empty"),
        ({"lat": None, "polygon": TRIANGLE}, "lat: it is empty"),
        ({"lon": [1920, 1980]}, "less than or equal to 720"),  # 32:00 and 33:00
        ({"lon": [-361, 0]}, "greater than or equal to -360"),
        ({"lon": ["10", 20]}, "valid number"),
        ({"lat": [False, 20]}, "valid number"),
        (
            {"polygon": [[170, -10], [-170, -10], [-170, 10], [170, 10]]},
            "from longitude 170 to -170 is more than 180",
        ),
        ({"polygon": [[0, 0], [90, 10], [181, 0]]}, "from longitude 181 to 0"),
    ],
)
def test_a_bad_region_is_refused_by_its_name(tmp_path, entry, match):
    path = table(tmp_path, {"name": "fine"}, {"name": "odd_one", **entry})
    with pytest.raises(ValueError, match=rf"odd_one.*{match}"):
        read_region_table(path)


@pytest.mark.parametrize(
    ("regions", "top", "match"),
    [
        ([{"name": "a"}, {"name": "a"}], {}, "region 'a' is given more than once"),
        ([{"name": "a.b"}], {}, "region 'a.b': name"),
        ([{"name": "a b"}], {}, "region 'a b': name"),
        ([{"name": "a", "without": ["b"]}, {"name": "b"}], {}, "'a': without.*'b'"),
        ([{"name": "a", "without": ["a"]}], {}, "'a': without.*'a'"),
        ([{"lon": [0, 1]}], {}, "region 1: name"),
        ([], {}, "regions"),
        ([{"name": "a"}], {"exclude": [{}]}, "exclude entry 1: it has no shape"),
        ([{"name": "a"}], {"exclude": [{"lat": [2, 1]}]}, "exclude entry 1: lat"),
        ([{"name": "a"}], {"exclud": []}, "exclud"),
        ([{"name": "a"}], {"source": ""}, "source"),
    ],
)
def test_a_bad_table_is_refused(tmp_path, regions, top, match):
    with pytest.raises(ValueError, match=match):
        read_region_table(table(tmp_path, *regions, **top))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "it is empty"),
        ("source: x\nregions: [", "regions.yaml"),
        ("source: x\nsource: y\nregions: [{name: a}]\n", "twice"),
        ("- a\n", "regions.yaml"),
    ],
)
def test_a_file_that_is_no_table_is_refused(tmp_path, text, match):
    path = tmp_path / "regions.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        read_region_table(path)


@pytest.mark.parametrize("name", ["a.yaml", "a.yml", "A.YML", "dir/a.Yaml"])
def test_a_table_is_known_by_its_ending(name):
    assert is_region_table(name)
    assert not is_region_table(name + ".nc")


def test_a_missing_table_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_region_table(tmp_path / "none.yaml")


# -- region_sizes -------------------------------------------------------------------------

NY, NX = 3, 4


def write_grid(path, lon0=0.0, mask=None, omit=()):
    """Write a 3 x 4 grid: cells of 1 km2, 2 km2 in row 1; 10 m a column, 100 m a row."""
    lon, lat = np.meshgrid(lon0 + np.arange(NX), np.arange(NY, dtype=float))
    if mask is None:
        mask = np.ones((NY, NX))
        mask[0, 0] = 0
    pn = np.full((NY, NX), 1 / 1000.0)
    pn[1] = 1 / 2000.0
    fields = {
        "lon_rho": lon,
        "lat_rho": lat,
        "mask_rho": mask,
        "pm": np.full((NY, NX), 1 / 1000.0),
        "pn": pn,
        "h": 10.0 * np.arange(1, NX + 1) + 100.0 * np.arange(NY)[:, None],
    }
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("eta_rho", NY)
        nc.createDimension("xi_rho", NX)
        for name, value in fields.items():
            if name not in omit:
                nc.createVariable(name, "f8", ("eta_rho", "xi_rho"))[:] = value
    return path


# a, b and c all hold the cell (1, 2); none of them holds "far"
SIZES = (
    box("a", lon=(1, 3), lat=(0, 2)),
    box("b", lon=(2, 4), lat=(1, 3)),
    box("c", lon=(2, 3), lat=(1, 2)),
    box("far", lon=(20, 30)),
)


def test_the_sizes_overlaps_and_gaps_are_the_hand_counted_ones(tmp_path):
    result = region_sizes(write_grid(tmp_path / "grid.nc"), table(tmp_path, *SIZES))
    got = {r.id: r for r in result.records}
    assert list(got) == [
        "regions.cells.a",
        "regions.cells.b",
        "regions.cells.c",
        "regions.cells.far",
        "regions.overlap",
        "regions.none",
    ]
    # a: 1 km2 cells of 20 and 30 m, and 2 km2 cells of 120 and 130 m
    a = got["regions.cells.a"]
    assert (a.value, a.level) == (4, "info")
    assert "4 wet cells, 6 km2, mean depth 91.67 m" in a.message
    # b: 2 km2 cells of 130 and 140 m, and 1 km2 cells of 230 and 240 m
    assert "4 wet cells, 6 km2, mean depth 168.3 m" in got["regions.cells.b"].message
    far = got["regions.cells.far"]
    assert (far.level, far.cause, far.value) == (UNEVALUATED, FAULT, None)
    overlap = got["regions.overlap"]
    assert (overlap.value, overlap.level) == (1, "info")  # one cell, three pairs
    for pair in ("a and b: 1", "a and c: 1", "b and c: 1"):
        assert pair in overlap.message
    none = got["regions.none"]
    assert (none.value, none.level) == (4, "info")  # 11 wet, 4 + 4 - 1 in a or b
    assert "4 of 11 wet cells (36.4 %)" in none.message

    frame = result.table
    assert list(frame.index) == ["a", "b", "c", "far"]
    assert list(frame["cells"]) == [4, 4, 1, 0]
    assert frame.loc["a", "area_km2"] == pytest.approx(6.0)
    assert frame.loc["a", "mean_depth_m"] == pytest.approx(550 / 6)
    assert list(frame.loc["a", ["lon_min", "lon_max", "lat_min", "lat_max"]]) == [
        1,
        2,
        0,
        1,
    ]
    assert frame.loc["a", "overlaps"] == "b: 1; c: 1"
    assert frame.loc["far", "overlaps"] == ""
    assert np.isnan(frame.loc["far", "mean_depth_m"])

    fig = result.figures["map"]()
    fig.savefig(tmp_path / "map.png")
    assert "hatched" in fig.get_suptitle()
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels == ["land", "no region", "a", "b", "c", "far"]


def test_a_range_of_longitudes_across_the_grids_seam_is_the_narrow_one(tmp_path):
    grid = write_grid(tmp_path / "grid.nc")
    with netCDF4.Dataset(grid, "a") as nc:
        nc["lon_rho"][:] = (nc["lon_rho"][:] + 178 + 180) % 360 - 180
    result = region_sizes(grid, table(tmp_path, {"name": "all"}))
    row = result.table.loc["all"]
    assert (row["lon_min"], row["lon_max"]) == (178, 181)


def test_a_grid_without_a_wet_cell_could_not_be_evaluated(tmp_path):
    grid = write_grid(tmp_path / "grid.nc", mask=np.zeros((NY, NX)))
    result = region_sizes(grid, table(tmp_path, {"name": "all"}))
    assert [(r.level, r.cause) for r in result.records] == [(UNEVALUATED, FAULT)] * 3


@pytest.mark.parametrize(
    ("break_it", "error", "match"),
    [
        (lambda p: p.unlink(), FileNotFoundError, None),
        (lambda p: p.write_bytes(b""), ValueError, "cannot be read: empty"),
        (lambda p: write_grid(p, omit=("pn",)), ValueError, r"has no \['pn'\]"),
        (
            lambda p: write_grid(p, mask=np.full((NY, NX), 2.0)),
            ValueError,
            "only 0 and 1",
        ),
    ],
)
def test_a_grid_that_cannot_be_read_raises(tmp_path, break_it, error, match):
    grid = write_grid(tmp_path / "grid.nc")
    break_it(grid)
    with pytest.raises(error, match=match):
        region_sizes(grid, table(tmp_path, {"name": "all"}))


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("lon_rho", np.nan, "lon_rho is not finite"),
        ("h", np.nan, "h is not finite"),
        ("pm", 0.0, "pm is not positive"),
    ],
)
def test_a_wet_cell_without_a_usable_grid_value_raises(tmp_path, field, value, match):
    grid = write_grid(tmp_path / "grid.nc")
    with netCDF4.Dataset(grid, "a") as nc:
        nc[field][1, 1] = value
    with pytest.raises(ValueError, match=match):
        region_sizes(grid, table(tmp_path, {"name": "all"}))


def test_grid_fields_of_different_shapes_raise(tmp_path):
    grid = write_grid(tmp_path / "grid.nc", omit=("h",))
    with netCDF4.Dataset(grid, "a") as nc:
        nc.createDimension("other", NX + 1)
        nc.createVariable("h", "f8", ("eta_rho", "other"))[:] = 1.0
    with pytest.raises(ValueError, match="not of one 2-D shape"):
        region_sizes(grid, table(tmp_path, {"name": "all"}))


@pytest.mark.parametrize("there", [True, False])
def test_region_sizes_as_a_suite_page(tmp_path, there):
    if there:
        write_grid(tmp_path / "grid.nc")
    args = {
        "grid": str(tmp_path / "grid.nc"),
        "regions": str(table(tmp_path, *SIZES[:3])),
    }
    suite = tmp_path / "suite.yaml"
    call = "ocean_metrics.regions:region_sizes"
    page = {"title": "Regions", "check": {"call": call, "args": args}}
    doc = {"name": "regions", "output_dir": str(tmp_path / "out"), "pages": [page]}
    suite.write_text(yaml.safe_dump(doc))
    result = run_suite(suite)
    records = json.loads(result.checks_file.read_text())["checks"]
    if there:
        assert result.verdict == "info"
        assert len(records) == 5
    else:
        assert result.verdict == UNEVALUATED
