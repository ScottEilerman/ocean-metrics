"""A grid file with one more cell on every side than the output: ``grid_rim:``."""

from __future__ import annotations

import netCDF4
import numpy as np
import pytest
import xarray as xr

from ocean_metrics import build, roms, sources

NY, NX = 4, 5  # the output's cells


def write_grid(path, fmt="NETCDF4", ny=NY + 2, nx=NX + 2):
    """Write a grid of ``ny`` x ``nx`` rho cells, with its u, v and psi variables."""
    x, y = np.meshgrid(0.1 * np.arange(nx), 0.1 * np.arange(ny))
    mask = np.ones((ny, nx))
    mask[2, 2] = 0.0  # a real 0, which must not read back as missing
    with netCDF4.Dataset(path, "w", format=fmt) as nc:
        for name, size in (("eta_rho", ny), ("xi_rho", nx), ("eta_v", ny - 1)):
            nc.createDimension(name, size)
        for name, size in (("xi_u", nx - 1), ("s_rho", 2)):
            nc.createDimension(name, size)
        nc.hc = 20.0
        for name, value in (
            ("lon_rho", x),
            ("lat_rho", y),
            ("h", 100 + 10 * y + x),
            ("mask_rho", mask),
        ):
            nc.createVariable(name, "f8", ("eta_rho", "xi_rho"))[:] = value
        nc.createVariable("Cs_r", "f8", ("s_rho",))[:] = [-0.75, -0.25]
        nc.createVariable("sigma_r", "f8", ("s_rho",))[:] = [-0.75, -0.25]
        nc.createVariable("mask_u", "f8", ("eta_rho", "xi_u"))[:] = 1.0
        nc.createVariable("mask_v", "f8", ("eta_v", "xi_rho"))[:] = 1.0
        nc.createVariable("mask_psi", "f8", ("eta_v", "xi_u"))[:] = 1.0
    return path


def write_output(path):
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("eta_rho", NY)
        nc.createDimension("xi_rho", NX)
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        t[:] = [86400.0, 172800.0]
        nc.createVariable("zeta", "f8", ("time", "eta_rho", "xi_rho"))[:] = 0.5
    return path


def inner(grid, name):
    with xr.open_dataset(grid) as ds:
        return ds[name].values[1:-1, 1:-1]


@pytest.fixture
def output(tmp_path, isolated_catalogs):
    sources.read.cache_clear()
    yield write_output(tmp_path / "avg.nc")
    sources.read.cache_clear()


def entry(tmp_path, catalogs, ref, name, **metadata):
    cat = build.new_catalog(title="rim")
    build.add_source(
        cat, name, str(ref), model="roms", vertical={"hc": 20.0}, **metadata
    )
    build.save(cat, catalogs / f"{name}.yaml")
    sources.read.cache_clear()
    return f"{name}:{name}"


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF3_64BIT_OFFSET"])
def test_the_reference_holds_the_trimmed_grid(tmp_path, output, fmt):
    grid = write_grid(tmp_path / "grid.nc", fmt)
    ref = build.make_kerchunk(
        [output], tmp_path / "ref.json", grid=grid, grid_rim=True, keep="all"
    )
    with xr.open_dataset(str(ref), engine="kerchunk", decode_times=False) as ds:
        for name in ("lon_rho", "lat_rho", "h", "mask_rho"):
            np.testing.assert_array_equal(ds[name].values, inner(grid, name))
        assert ds["Cs_r"].values.tolist() == [-0.75, -0.25]
        assert ds.attrs["hc"] == 20.0
        assert not {"mask_u", "mask_v", "mask_psi"} & set(ds.variables)


def test_without_the_key_the_rim_does_not_fit(tmp_path, output):
    grid = write_grid(tmp_path / "grid.nc")
    with pytest.raises(ValueError, match="eta_rho"):
        build.make_kerchunk([output], tmp_path / "ref.json", grid=grid)


@pytest.mark.parametrize(("ny", "nx"), [(NY, NX), (NY + 2, NX + 4), (NY + 4, NX + 2)])
def test_a_trimmed_grid_that_does_not_fit(tmp_path, output, ny, nx):
    grid = write_grid(tmp_path / "grid.nc", ny=ny, nx=nx)
    said = f"{ny} x {nx} cells, which gives {ny - 2} x {nx - 2}.*has {NY} x {NX}"
    with pytest.raises(ValueError, match=said):
        build.make_kerchunk(
            [output], tmp_path / "ref.json", grid=grid, grid_rim=True, keep="all"
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"grid_rim": True}, "needs a grid"), ({"grid_rim": "false"}, "true or false")],
)
def test_bad_arguments(tmp_path, output, kwargs, match):
    with pytest.raises(ValueError, match=match):
        build.make_kerchunk([output], tmp_path / "ref.json", **kwargs)


def test_an_entry_with_a_separate_grid_file(tmp_path, output, isolated_catalogs):
    grid = write_grid(tmp_path / "grid.nc")
    ref = build.make_kerchunk([output], tmp_path / "ref.json", keep="all")
    name = entry(tmp_path, isolated_catalogs, ref, "rim", grid=str(grid), grid_rim=True)
    ds = sources.read(name)
    np.testing.assert_array_equal(ds["lon"].values, inner(grid, "lon_rho"))
    np.testing.assert_array_equal(ds["h"].values, inner(grid, "h"))
    meta = sources.resolve(name).metadata
    found = roms.grid_fields(name, ds, meta, ("h", "mask_rho"))
    np.testing.assert_array_equal(found["mask_rho"], inner(grid, "mask_rho"))
    # the outline the entry records is of the trimmed grid
    lons = [lon for lon, _ in meta["domain_outline"]]
    assert (min(lons), max(lons)) == (pytest.approx(0.1), pytest.approx(0.5))
    with pytest.raises(ValueError, match="no \\['mask_u'\\]"):
        roms.grid_fields(name, ds, meta, ("mask_u",))


def test_a_separate_grid_without_the_key(tmp_path, output, isolated_catalogs):
    grid = write_grid(tmp_path / "grid.nc")
    ref = build.make_kerchunk([output], tmp_path / "ref.json", keep="all")
    name = entry(tmp_path, isolated_catalogs, ref, "full", grid=str(grid))
    with pytest.raises(ValueError, match="eta_rho"):
        sources.read(name)
    # the fields are read as the file has them
    meta = sources.resolve(name).metadata
    assert roms.grid_fields(name, None, meta, ("h",))["h"].shape == (NY + 2, NX + 2)


@pytest.mark.parametrize(
    ("metadata", "nx", "match"),
    [
        ({"grid_rim": "false"}, NX + 2, "true or false"),
        ({"grid_rim": True}, NX + 4, "but the output has 4 x 5"),
    ],
)
def test_a_separate_grid_that_does_not_fit(
    tmp_path, output, isolated_catalogs, metadata, nx, match
):
    grid = write_grid(tmp_path / "grid.nc", nx=nx)
    ref = build.make_kerchunk([output], tmp_path / "ref.json", keep="all")
    name = entry(tmp_path, isolated_catalogs, ref, "bad", grid=str(grid), **metadata)
    with pytest.raises(ValueError, match=match):
        sources.read(name)


def test_grid_fields_of_a_grid_that_does_not_fit(tmp_path, output):
    grid = write_grid(tmp_path / "grid.nc", nx=NX + 4)
    meta = {"grid": str(grid), "grid_rim": True}
    with (
        xr.open_dataset(output, decode_times=False) as ds,
        pytest.raises(ValueError, match="but the output has 4 x 5"),
    ):
        roms.grid_fields("run:x", ds, meta, ("h",))


@pytest.mark.parametrize(
    ("rim", "match"),
    [(True, "no grid file to trim"), ("false", "true or false"), (1, "true or false")],
)
def test_the_key_on_an_entry_with_the_grid_merged(
    tmp_path, output, isolated_catalogs, rim, match
):
    grid = write_grid(tmp_path / "grid.nc", ny=NY, nx=NX)
    ref = build.make_kerchunk([output], tmp_path / "ref.json", grid=grid, keep="all")
    name = entry(tmp_path, isolated_catalogs, ref, "own", grid_rim=rim)
    meta = sources.resolve(name).metadata
    assert meta["self_contained_grid"]
    with pytest.raises(ValueError, match=match):
        sources.read(name)
    with (
        xr.open_dataset(str(ref), engine="kerchunk", decode_times=False) as ds,
        pytest.raises(ValueError, match=match),
    ):
        roms.grid_fields(name, ds, meta, ("h",))


def test_false_on_an_entry_with_the_grid_merged(tmp_path, output, isolated_catalogs):
    grid = write_grid(tmp_path / "grid.nc", ny=NY, nx=NX)
    ref = build.make_kerchunk([output], tmp_path / "ref.json", grid=grid, keep="all")
    name = entry(tmp_path, isolated_catalogs, ref, "own", grid_rim=False)
    assert sources.read(name)["h"].shape == (NY, NX)
