"""``values_of`` and ``Run.read``: the values of a selection, at the cost of its chunks."""

from __future__ import annotations

import dask.array
import dask.blockwise
import numpy as np
import pytest
import xarray as xr
from dask.highlevelgraph import HighLevelGraph

from ocean_metrics import build, sources
from ocean_metrics.run_reading import open_run, values_of
from ocean_metrics.suites.run import _refresh_sources
from tests.test_region_checks import NS, NX, NY, write_run

KINDS = ("netcdf", "many", "kerchunk")


def _days(n):
    return np.datetime64("2010-01-01") + np.arange(n)


def _salt(i):
    return np.arange(NS * NY * NX, dtype="float64").reshape(NS, NY, NX) + 100 * i


def _open(folder, isolated_catalogs, kind, n, by_layer=True):
    """Return a run of ``n`` records: one netCDF file, many, or a reference to many."""
    folder.mkdir()
    name = f"cost{folder.name}"
    catalog = isolated_catalogs / f"{name}.yaml"
    if kind != "netcdf":
        files = [
            write_run(folder / f"avg.{i:03d}.nc", [day], salt=_salt(i))
            for i, day in enumerate(_days(n))
        ]
    if kind == "kerchunk":
        entry = {
            "name": name,
            "files": str(folder / "avg.*.nc"),
            "ref": str(folder / "run.parquet"),
            "keep": "all",
        }
        _refresh_sources([entry], catalog)
    else:
        cat = build.new_catalog(title="cost")
        if kind == "many":  # open_mfdataset: a dask layer and more for every file
            joined = {
                "combine": "nested",
                "concat_dim": "time",
                "data_vars": "minimal",
                "coords": "minimal",
                "compat": "override",
            }
            build.add_source(cat, name, [str(f) for f in files], reader_kwargs=joined)
        else:
            path = write_run(folder / "avg.nc", _days(n), salt=_salt)
            build.add_source(cat, name, str(path))
        build.save(cat, catalog)
    sources.read.cache_clear()
    run = open_run(f"{name}:{name}", by_layer=by_layer)
    assert len(run.steps) == n
    return run


@pytest.fixture
def written_out(monkeypatch):
    """Return a list that gets the number of tasks of each blockwise plan written out."""
    sizes = []
    real = dask.blockwise._make_blockwise_graph

    def spy(*args, **kwargs):
        graph = real(*args, **kwargs)
        sizes.append(len(graph))
        return graph

    monkeypatch.setattr(dask.blockwise, "_make_blockwise_graph", spy)
    return sizes


def test_cutting_the_plan_of_many_files_does_not_search_its_layers(
    tmp_path, isolated_catalogs, monkeypatch
):
    """A key of a layered graph is looked for layer by layer: a file has its layers."""
    searched = []
    real = HighLevelGraph.__getitem__

    def spy(graph, key):
        searched.append(len(graph.layers))
        return real(graph, key)

    costs = []
    for n in (3, 24):
        run = _open(tmp_path / f"many{n}", isolated_catalogs, "many", n)
        with monkeypatch.context() as patched:
            patched.setattr(HighLevelGraph, "__getitem__", spy)
            searched.clear()
            run.read("salt", 1, level=-1)
            costs.append(sum(searched))
    assert costs[1] == costs[0]


# not "many": dask's cut leaves the plans of the files after the one read whole
@pytest.mark.parametrize("kind", ["netcdf", "kerchunk"])
@pytest.mark.parametrize("level", [-1, None])
def test_the_tasks_of_a_read_do_not_grow_with_the_records(
    tmp_path, isolated_catalogs, written_out, kind, level
):
    tasks = []
    for n in (3, 24):
        run = _open(tmp_path / f"{kind}{n}", isolated_catalogs, kind, n)
        written_out.clear()
        run.read("salt", 1, level=level)
        tasks.append(sum(written_out))
    assert tasks[0] > 0, "no plan was seen: has dask renamed what writes it?"
    assert tasks[1] == tasks[0]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("by_layer", [True, False])
def test_a_read_gives_the_values_of_the_selection(
    tmp_path, isolated_catalogs, kind, by_layer
):
    run = _open(tmp_path / f"{kind}{by_layer}", isolated_catalogs, kind, 3, by_layer)
    da = run.variable("salt")
    assert da.chunks is not None
    for record in (0, 2, -1):
        for level in (0, -1, None):
            pick = {run.tdim: record}
            if level is not None:
                pick["s_rho"] = level
            expected = da.isel(pick).values[..., run.wet]
            got = run.read("salt", record, level=level)
            np.testing.assert_array_equal(got, expected)
            assert got.dtype == expected.dtype
    with pytest.raises(IndexError):
        run.read("salt", 3)


def _numbers(dtype, records=3):
    values = np.arange(records * 2 * 3 * 4, dtype=dtype).reshape(records, 2, 3, 4)
    return xr.DataArray(values, dims=("time", "s_rho", "eta_rho", "xi_rho"), name="x")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("records", [1, 3])
def test_values_of_equals_values_for_dask_and_plain_arrays(dtype, records):
    plain = _numbers(dtype, records)
    chunked = plain.chunk({"time": 1, "s_rho": 1})
    for da in (plain, chunked, chunked * 1.5, chunked.rename("y"), chunked.variable):
        for pick in ({"time": records - 1}, {"time": 0, "s_rho": -1}, {}):
            got = values_of(da.isel(pick))
            expected = da.isel(pick).values
            np.testing.assert_array_equal(got, expected)
            assert got.dtype == expected.dtype
            assert got.shape == expected.shape


def test_values_of_reads_a_dask_array_without_a_graph_of_layers():
    data = dask.array.Array(
        {("plain", 0): np.arange(4.0)}, "plain", ((4,),), dtype="float64"
    )
    da = xr.DataArray(data, dims="x")
    np.testing.assert_array_equal(values_of(da.isel(x=slice(1, 3))), [1.0, 2.0])
