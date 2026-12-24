"""Two runs compared: files equal to the last bit, namelists equal but for what may differ."""

from __future__ import annotations

import contextlib
import json
import sys

import numpy as np
import pytest
import yaml

from ocean_metrics import run_compare
from ocean_metrics.run_compare import equal_files, namelists
from ocean_metrics.suites.run import run_suite

netCDF4 = pytest.importorskip("netCDF4")

SHAPE = (6, 4, 5)  # s_rho, eta_rho, xi_rho


def state() -> dict:
    values = np.arange(np.prod(SHAPE), dtype="f8").reshape(SHAPE) + 1.0
    return {
        "temp": np.stack([values, values * 2]),
        "salt": np.stack([values * 3, values * 4]).astype("f4"),
        "time_step": np.array([[1] * 6, [2] * 6], dtype="i4"),
        "ocean_time": np.array([100.0, 200.0]),
    }


DIMS = {
    "temp": ("time", "s_rho", "eta_rho", "xi_rho"),
    "salt": ("time", "s_rho", "eta_rho", "xi_rho"),
    "time_step": ("time", "auxil"),
    "ocean_time": ("time",),
}


def write(path, data=None, *, dims=None, unlimited="time", **kwargs):
    """Write a restart-like file, chunked by one level."""
    data = state() if data is None else data
    dims = DIMS | (dims or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w", **kwargs) as ds:
        for name, values in data.items():
            for dim, size in zip(dims[name], values.shape):
                if dim not in ds.dimensions:
                    ds.createDimension(dim, None if dim == unlimited else size)
            kind = str if values.dtype == object else values.dtype
            chunks = None
            if values.ndim == 4 and not kwargs:
                chunks = (1, 1, *values.shape[2:])
            variable = ds.createVariable(name, kind, dims[name], chunksizes=chunks)
            variable.set_auto_maskandscale(False)
            variable[:] = values
    return path


def by_id(result) -> dict:
    return {r.id: r for r in result.records}


def differ(result):
    return by_id(result)["equal_files.differ"]


def check_fault(record, *said):
    assert record.level == "unevaluated", record
    assert record.cause == "fault"
    assert record.value is None or record.id.endswith(".compared")
    for words in said:
        assert words in record.message


@pytest.fixture
def pair(tmp_path):
    """Return ``make(change)``: a file, and a reference that ``change`` altered."""

    def make(change=None, **kwargs):
        data = state()
        if change:
            change(data)
        return (
            write(tmp_path / "a" / "rst.nc", **kwargs),
            write(tmp_path / "b" / "rst.nc", data, **kwargs),
        )

    return make


def test_equal_files_pass(pair):
    result = equal_files(*pair())
    records = by_id(result)
    assert records["equal_files.differ"].value == 0
    assert records["equal_files.differ"].level is None
    assert records["equal_files.compared"].level == "info"
    assert "1 pair(s), 4 variable(s) and 494 value(s)" in (
        records["equal_files.compared"].message
    )
    assert list(result.table["differ"]) == [0, 0, 0, 0]
    assert list(result.table.index.names) == ["pair", "variable"]


@pytest.mark.parametrize("budget", [1, 200, 700, 2**20])
@pytest.mark.parametrize(
    "cell", [(0, 0, 0, 0), (0, 3, 1, 2), (1, 5, 3, 4)], ids=["first", "middle", "last"]
)
@pytest.mark.parametrize("name", ["temp", "salt"])
def test_one_last_bit_is_found_and_named(monkeypatch, pair, budget, cell, name):
    monkeypatch.setattr(run_compare, "_BLOCK_BYTES", budget)

    def change(data):
        data[name][cell] = np.nextafter(data[name][cell], data[name].dtype.type(np.inf))

    result = equal_files(*pair(change))
    record = differ(result)
    assert record.value == 1
    assert name in record.message and "1 of 240 cell(s)" in record.message
    assert record.where == dict(zip(DIMS[name], cell))
    row = result.table.loc[(1, name)]
    assert (row["cells"], row["differ"]) == (240, 1)
    size = np.spacing(state()[name][cell])
    assert row["largest"] == size
    assert row["where"] == ", ".join(f"{d}={i}" for d, i in zip(DIMS[name], cell))


@pytest.mark.parametrize(
    ("shape", "chunk", "budget", "block"),
    [
        ((1, 100, 70, 90), (1, 1, 70, 90), 32000, [1, 5, 70, 90]),
        ((10, 8), (3, 2), 16, [3, 4]),
        ((10, 8), (3, 2), 48, [6, 8]),
        ((10, 8), (10, 8), 16, [2, 8]),  # a chunk that is too large is split
        ((), (), 16, []),
    ],
)
def test_block_is_whole_chunks_within_the_budget(
    monkeypatch, shape, chunk, budget, block
):
    monkeypatch.setattr(run_compare, "_BLOCK_BYTES", budget * 8)
    assert run_compare._block(list(shape), list(chunk), 8) == block


@pytest.mark.parametrize(("budget", "piece"), [(8, 2**20), (2**20, 7)])
def test_largest_difference_over_blocks(monkeypatch, pair, budget, piece):
    monkeypatch.setattr(run_compare, "_BLOCK_BYTES", budget)
    monkeypatch.setattr(run_compare, "_PIECE", piece)

    def change(data):
        data["temp"][0, 1, 1, 1] += 5
        data["temp"][1, 4, 2, 3] -= 9
        data["temp"][1, 5, 0, 0] += 2

    result = equal_files(*pair(change))
    row = result.table.loc[(1, "temp")]
    assert (row["differ"], row["largest"]) == (3, 9)
    assert row["where"] == "time=1, s_rho=4, eta_rho=2, xi_rho=3"


def test_bits_not_values(tmp_path):
    data = state()
    data["temp"][0, 0, 0, :3] = [np.nan, 0.0, 1.0]
    one = write(tmp_path / "a.nc", data)
    assert differ(equal_files(one, write(tmp_path / "same.nc", data))).value == 0
    data["temp"][0, 0, 0, 1] = -0.0
    result = equal_files(one, write(tmp_path / "zero.nc", data))
    assert differ(result).value == 1
    assert result.table.loc[(1, "temp"), "largest"] == 0
    assert result.table.loc[(1, "temp"), "where"].endswith("xi_rho=1")
    data["temp"][0, 0, 0, 2] = np.nan
    result = equal_files(one, write(tmp_path / "nan.nc", data))
    assert result.table.loc[(1, "temp"), "differ"] == 2
    assert result.table.loc[(1, "temp"), "largest"] == np.inf


@pytest.mark.parametrize(
    ("kind", "low", "high"),
    [("i1", -128, 127), ("i8", -(2**63), 2**63 - 1), ("u8", 0, 2**64 - 1)],
)
def test_integers_do_not_wrap(tmp_path, kind, low, high):
    files = [
        write(tmp_path / f"{i}.nc", {"n": np.array([v], kind)}, dims={"n": ("x",)})
        for i, v in enumerate([low, high])
    ]
    result = equal_files(*files)
    assert result.table.loc[(1, "n"), "largest"] == float(high - low)


def test_stored_values_not_scaled_or_masked(tmp_path):
    for name, raw, scale in [("a", 10, 2.0), ("b", 20, 1.0)]:
        with netCDF4.Dataset(tmp_path / f"{name}.nc", "w") as ds:
            ds.createDimension("x", 2)
            variable = ds.createVariable("n", "i2", ("x",), fill_value=-1)
            variable.scale_factor = scale
            variable.set_auto_maskandscale(False)
            variable[:] = [raw, -1]
    result = equal_files(tmp_path / "a.nc", tmp_path / "b.nc")
    assert result.table.loc[(1, "n"), "differ"] == 1
    assert result.table.loc[(1, "n"), "largest"] == 10


def test_text_and_scalar(tmp_path):
    dims = {"word": ("x",), "letter": ("x",), "one": (), "big": ("x",)}

    def data(word, letter, one):
        return {
            "word": np.array([word, "b"], dtype=object),
            "letter": np.array([letter, b"b"], dtype="S1"),
            "one": np.array(one, "f8"),
            "big": np.array([1.5, 2.5]),
        }

    first = write(tmp_path / "a.nc", data("a", b"a", 1.0), dims=dims)
    same = write(tmp_path / "s.nc", data("a", b"a", 1.0), dims=dims)
    assert differ(equal_files(first, same)).value == 0
    other = write(tmp_path / "o.nc", data("z", b"z", 2.0), dims=dims)
    assert differ(equal_files(first, other)).value == 3


@pytest.mark.parametrize("format", ["NETCDF3_64BIT_OFFSET", "NETCDF4"])
def test_one_record_against_two(tmp_path, format):
    two = write(tmp_path / "two.nc", format=format)
    data = {k: v[1:] for k, v in state().items()}
    one = write(tmp_path / "one.nc", data, format=format)
    check_fault(differ(equal_files(two, one)), "another model time", "100.0, 200.0")
    result = equal_files(two, one, record="last")
    assert differ(result).value == 0
    assert "last record" in by_id(result)["equal_files.compared"].message
    data["temp"][0, 2, 1, 1] += 1
    result = equal_files(
        two, write(tmp_path / "off.nc", data, format=format), record="last"
    )
    assert differ(result).where == {"time": 1, "s_rho": 2, "eta_rho": 1, "xi_rho": 1}


def test_record_last_without_an_unlimited_dimension(tmp_path):
    two = write(tmp_path / "two.nc", unlimited=None)
    data = {k: v[1:] for k, v in state().items()}
    one = write(tmp_path / "one.nc", data, unlimited=None)
    assert differ(equal_files(two, one, record="last")).value == 0
    bare = write(tmp_path / "bare.nc", {"temp": data["temp"]}, unlimited=None)
    check_fault(
        differ(equal_files(bare, bare.parent / "one.nc", record="last")),
        "record dimension",
    )


def test_skip(pair):
    def change(data):
        data["time_step"][:] = 7

    files = pair(change)
    assert differ(equal_files(*files)).value == 1
    result = equal_files(*files, skip=["time_step"])
    assert differ(result).value == 0
    assert "skipped: time_step" in by_id(result)["equal_files.compared"].message
    check_fault(differ(equal_files(*files, skip=["time_step", "tstep"])), "tstep")
    with pytest.raises(ValueError, match="list of names"):
        equal_files(*files, skip="time_step")
    with pytest.raises(ValueError, match="record"):
        equal_files(*files, record="first")


@pytest.mark.parametrize("how", ["missing", "empty", "text", "truncated"])
def test_unreadable_is_a_fault(tmp_path, how):
    good = write(tmp_path / "a.nc", format="NETCDF3_64BIT_OFFSET")
    bad = tmp_path / "b.nc"
    if how == "empty":
        bad.write_bytes(b"")
    elif how == "text":
        bad.write_text("not netCDF")
    elif how == "truncated":
        bad.write_bytes(good.read_bytes()[:-500])
    result = equal_files(good, bad)
    check_fault(differ(result), "b.nc", "nothing was compared")
    assert result.table is None


def test_other_pairs_are_still_compared(tmp_path):
    def change(data):
        data["temp"][0, 0, 0, 0] += 1

    data = state()
    change(data)
    write(tmp_path / "a" / "1.nc")
    write(tmp_path / "a" / "2.nc")
    write(tmp_path / "b" / "1.nc", data)
    result = equal_files([tmp_path / "a" / "1.nc", tmp_path / "a" / "2.nc"],
                         [tmp_path / "b" / "1.nc", tmp_path / "b" / "2.nc"])  # fmt: skip
    assert differ(result).value == 1
    check_fault(by_id(result)["equal_files.compared"], "2.nc")


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda d: d.pop("salt"), "has no salt"),
        (lambda d: d.update(salt=d["salt"].astype("f8")), "salt is float32"),
        (lambda d: d.update(salt=d["salt"][..., :3]), "salt has shape"),
        (lambda d: d.update(ocean_time=d["ocean_time"] + 1), "101.0, 201.0"),
    ],
)
def test_what_cannot_be_compared_is_a_fault(tmp_path, change, said):
    data = state()
    change(data)
    dims = {"salt": ("time", "s_rho", "eta_rho", "x2")} if "shape" in said else None
    result = equal_files(
        write(tmp_path / "a.nc"), write(tmp_path / "b.nc", data, dims=dims)
    )
    check_fault(differ(result), said)


def test_found_difference_stands_beside_a_fault(pair):
    def change(data):
        data.pop("salt")
        data["temp"][0, 0, 0, 0] += 1

    result = equal_files(*pair(change))
    assert differ(result).value == 1
    check_fault(by_id(result)["equal_files.compared"], "has no salt")


def test_damaged_variable_keeps_the_rest(monkeypatch, pair):
    real = run_compare._compare_variable

    def fails(one, *args):
        if one.name == "salt":
            raise RuntimeError("NetCDF: HDF error")
        return real(one, *args)

    monkeypatch.setattr(run_compare, "_compare_variable", fails)

    def change(data):
        data["temp"][0, 0, 0, 0] += 1

    result = equal_files(*pair(change))
    assert differ(result).value == 1
    check_fault(by_id(result)["equal_files.compared"], "salt", "HDF error")


def test_groups_are_a_fault(tmp_path):
    for name in ("a.nc", "b.nc"):
        with netCDF4.Dataset(tmp_path / name, "w") as ds:
            ds.createGroup("g")
    check_fault(differ(equal_files(tmp_path / "a.nc", tmp_path / "b.nc")), "groups")


def test_nothing_compared(tmp_path, pair):
    one, other = pair()
    every = list(state())
    check_fault(differ(equal_files(one, other, skip=every)), "nothing was compared")
    check_fault(differ(equal_files(one, one)), "same file on both sides")
    check_fault(differ(equal_files([], [])), "nothing was compared")
    check_fault(differ(equal_files(tmp_path / "no*.nc", other)), "no*.nc")
    (tmp_path / "hollow").mkdir()
    check_fault(differ(equal_files(tmp_path / "hollow", other)), "hollow")
    check_fault(differ(equal_files([one], [other, one])), "cannot be paired")


def test_an_entry_with_no_file_leaves_nothing_to_pair(tmp_path, pair):
    one, other = pair()
    nowhere = tmp_path / "no*.nc"
    result = equal_files([nowhere, one], [nowhere, other])
    check_fault(differ(result), "nothing was compared")


def test_variables_without_a_record_are_not_compared(tmp_path):
    data = {k: v[:0] for k, v in state().items()} | {"grid": np.array([1.0])}
    dims = {"grid": ("one",)}
    files = [write(tmp_path / f"{n}.nc", data, dims=dims) for n in ("a", "b")]
    result = equal_files(*files)
    check_fault(differ(result), "temp holds no value")
    assert list(result.table.index) == [(1, "grid")]


def test_other_dimension_names_are_not_compared(tmp_path):
    for name, dims in [("a", ("eta", "xi")), ("b", ("xi", "eta"))]:
        write(tmp_path / f"{name}.nc", {"h": np.ones((3, 3))}, dims={"h": dims})
    result = equal_files(tmp_path / "a.nc", tmp_path / "b.nc")
    check_fault(differ(result), "('eta', 'xi') and ('xi', 'eta')")


def write_chunked(path, values, chunks):
    with netCDF4.Dataset(path, "w") as ds:
        dims = [f"d{i}" for i in range(values.ndim)]
        for dim, size in zip(dims, values.shape):
            ds.createDimension(dim, size)
        ds.createVariable("v", "f8", dims, chunksizes=chunks, zlib=True)[:] = values
    return path


def test_the_files_chunks_set_the_blocks(monkeypatch, tmp_path):
    values = np.zeros((4, 6, 8))
    one = write_chunked(tmp_path / "a.nc", values, (2, 3, 8))
    other = write_chunked(tmp_path / "b.nc", values, (1, 6, 4))
    seen = []
    real = run_compare._parts

    def parts(shape, chunk, itemsize):
        seen.append(chunk)
        return real(shape, chunk, itemsize)

    monkeypatch.setattr(run_compare, "_parts", parts)
    assert differ(equal_files(one, other)).value == 0
    assert seen == [[2, 6, 8]]


def test_a_large_chunk_is_finished_before_the_next(monkeypatch):
    monkeypatch.setattr(run_compare, "_BLOCK_BYTES", 4 * 8)
    reads = list(run_compare._parts([2, 4, 4], [2, 2, 4], 8))
    chunks = [(o[0] // 2, o[1] // 2) for o, _ in reads]
    assert chunks == sorted(chunks)  # no chunk is returned to
    cells = np.zeros((2, 4, 4), int)
    for origin, size in reads:
        assert np.prod(size) <= 4
        cells[tuple(slice(o, o + n) for o, n in zip(origin, size))] += 1
    assert (cells == 1).all()


@pytest.mark.parametrize(("budget", "cached"), [(2**20, False), (64, True)])
def test_one_chunk_is_cached_only_while_a_large_one_is_read(
    monkeypatch, tmp_path, budget, cached
):
    monkeypatch.setattr(run_compare, "_BLOCK_BYTES", budget)
    values = np.arange(64.0).reshape(8, 8)
    files = [write_chunked(tmp_path / f"{n}.nc", values, (4, 8)) for n in "ab"]
    caches = []
    real = run_compare._compare_variable

    def compare(one, other, record):
        caches.extend([one, other])
        sizes = [v.get_var_chunk_cache()[0] for v in (one, other)]
        assert sizes == ([4 * 8 * 8] * 2 if cached else [0, 0])
        try:
            return real(one, other, record)
        finally:
            caches.append(sizes)

    after = []
    real_context = run_compare._one_chunk_cached

    @contextlib.contextmanager
    def context(variable, itemsize):
        with real_context(variable, itemsize):
            yield
        after.append(variable.get_var_chunk_cache()[0])

    monkeypatch.setattr(run_compare, "_compare_variable", compare)
    monkeypatch.setattr(run_compare, "_one_chunk_cached", context)
    result = equal_files(*files)
    assert differ(result).value == 0, differ(result).message
    assert caches and after == [0, 0]


def test_no_record_with_record_last(tmp_path):
    data = {k: v[:0] for k, v in state().items()}
    files = [write(tmp_path / f"{n}.nc", data) for n in "ab"]
    check_fault(differ(equal_files(*files, record="last")), "has no record")


@pytest.mark.parametrize("order", [("big", "little"), ("little", "big")])
def test_byte_order_is_no_difference(tmp_path, order):
    for endian in order:
        with netCDF4.Dataset(tmp_path / f"{endian}.nc", "w") as ds:
            ds.createDimension("x", 2)
            ds.createVariable("n", "f8", ("x",), endian=endian)[:] = [1.5, 2.5]
    result = equal_files(*(tmp_path / f"{e}.nc" for e in order))
    assert differ(result).value == 0


def test_two_truncated_files_are_not_equal(tmp_path):
    whole = write(tmp_path / "w.nc", format="NETCDF3_64BIT_OFFSET")
    for name in ("a.nc", "b.nc"):
        (tmp_path / name).write_bytes(whole.read_bytes()[:-500])
    check_fault(differ(equal_files(tmp_path / "a.nc", tmp_path / "b.nc")), "a.nc")


def test_text_is_compared_as_characters_and_placed(tmp_path):
    for name, last in [("a", b"d"), ("b", b"e")]:
        with netCDF4.Dataset(tmp_path / f"{name}.nc", "w") as ds:
            ds.createDimension("x", 2)
            ds.createDimension("n", 2)
            variable = ds.createVariable("c", "S1", ("x", "n"))
            variable._Encoding = "ascii"
            variable.set_auto_chartostring(False)
            variable[:] = np.array([[b"a", b"b"], [b"c", last]], "S1")
    result = equal_files(tmp_path / "a.nc", tmp_path / "b.nc")
    assert differ(result).value == 1
    assert differ(result).where == {"x": 1, "n": 1}


def test_folders_and_patterns_pair_by_name(tmp_path):
    for side, order in [("a", ("x", "y")), ("b", ("y", "x"))]:
        for i, name in enumerate(order):
            data = state()
            data["temp"] += name == "y"
            write(tmp_path / side / f"d{i}" / f"{name}.nc", data)
            write(tmp_path / side / f"{name}.nc", data)
    result = equal_files(tmp_path / "a", str(tmp_path / "b" / "*" / "*.nc"))
    assert differ(result).value == 0
    assert "2 pair(s)" in by_id(result)["equal_files.compared"].message


# -- namelists ----------------------------------------------------------------------------

NAMELIST = """\
&time_stepping
  ntimes = 100, dt = 86400, ndtfast = 30
  reference_date = 2000, 1, 1
/
&forcing_files
  frcfile = '/d/one.nc',
            '/d/two.nc',
            '/d/three.nc',
            '/d/four.nc',
            '/d/five.nc',
            '/d/six.nc',
/
&mixing
  tnu2 = 0.0, 0.0, 0.0,
         0.0, 0.0, 0.0,
         0.0
/
&io_settings
  pio_stride = ,
  restore = .true.
  title = 'Run One'
  zob = 1.0e-2
/
"""


def nml(tmp_path, name, *changes, text=NAMELIST):
    pytest.importorskip("f90nml")
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    path = tmp_path / f"{name}.nml"
    path.write_text(text)
    return path


def compare(tmp_path, *changes, **kwargs):
    files = {"base": nml(tmp_path, "base"), "other": nml(tmp_path, "other", *changes)}
    return namelists(files, **kwargs)


def refused(result):
    return by_id(result)["namelists.differ"]


def test_same_values_written_otherwise_pass(tmp_path):
    result = compare(
        tmp_path,
        ("dt = 86400,", "DT = 86400.0,"),
        ("&mixing", "&Mixing"),
        ("0.0, 0.0, 0.0,\n         0.0, 0.0, 0.0,\n         0.0", "7*0.0"),
        ("zob = 1.0e-2", "zob = 0.01d0 ! a comment, x = 2"),
        ("reference_date = 2000, 1, 1", "reference_date(1:3)=2000,1,1"),
    )
    assert refused(result).value == 0
    assert refused(result).level is None
    info = by_id(result)["namelists.compared"]
    assert info.level == "info" and info.value == 10
    assert result.table is None
    assert [r.id for r in result.records] == ["namelists.differ", "namelists.compared"]


@pytest.mark.parametrize(
    ("old", "new", "key", "said"),
    [
        ("zob = 1.0e-2", "zob = 2.0e-2", "io_settings.zob", "base=0.01, other=0.02"),
        ("'Run One'", "'run one'", "io_settings.title", "'run one'"),
        (".true.", ".false.", "io_settings.restore", "other=.false."),
        (".true.", "1", "io_settings.restore", "base=.true., other=1"),
        ("pio_stride = ,", "pio_stride = 4", "io_settings.pio_stride", "base=null"),
        ("  zob = 1.0e-2\n", "", "io_settings.zob", "other=absent"),
        ("2000, 1, 1", "2000, 1", "time_stepping.reference_date", "[2000, 1]"),
        ("2000, 1, 1", "2000, 1, 2", "time_stepping.reference_date", "[2000, 1, 2]"),
        ("2000, 1, 1", "2000", "time_stepping.reference_date", "other=2000"),
        ("reference_date =", "reference_date(2:4) =", "time_stepping.reference_date", "from element 2"),
        ("/d/five.nc", "/d/FIVE.nc", "forcing_files.frcfile", "element 5 is '/d/FIVE.nc'"),
        ("zob = 1.0e-2", "zob = 1.0e-2\n  t%a = 1", "io_settings.t%a", "base=absent"),
    ],
)  # fmt: skip
def test_a_difference_is_counted_and_named(tmp_path, old, new, key, said):
    result = compare(tmp_path, (old, new))
    assert refused(result).value == 1
    assert key in refused(result).message and said in refused(result).message
    assert list(result.table.index) == [key]
    assert not result.table.loc[key, "allowed"]


def test_elements_of_a_derived_type(tmp_path):
    files = {
        "a": nml(tmp_path, "a", text="&g t(1)%a = 1, t(2)%a = 2 /"),
        "b": nml(tmp_path, "b", text="&g t(1)%a = 1, t(2)%a = 3 /"),
    }
    result = namelists(files)
    assert list(result.table.index) == ["g.t(2)%a"]


def test_empty_and_absent_groups(tmp_path):
    result = compare(tmp_path, ("&mixing", "&empty /\n&mixing"))
    assert list(result.table.index) == ["empty"]
    assert result.table.loc["empty", "base"] == "absent"
    assert (
        compare(tmp_path, ("&mixing", "&empty /\n&mixing"), may_differ=["empty.*"])
        .records[0]
        .value
        == 0
    )
    result = compare(tmp_path, ("&mixing\n", "&mixed\n"))
    assert set(result.table.index) == {"mixing.tnu2", "mixed.tnu2"}


def test_allowed_and_must_agree(tmp_path):
    changes = [("zob = 1.0e-2", "zob = 2.0e-2"), ("/d/one.nc", "/d/uno.nc")]
    result = compare(
        tmp_path, *changes, may_differ=["Forcing_Files.*", "IO_settings.zob", "no.*"]
    )
    assert refused(result).value == 0
    message = by_id(result)["namelists.compared"].message
    assert "io_settings.zob: base=0.01, other=0.02" in message
    assert "forcing_files.frcfile" in message
    assert "match nothing: no.*" in message and "io_settings.zob," not in message
    assert list(result.table["allowed"]) == [True, True]
    result = compare(
        tmp_path, *changes, may_differ=["*"], must_agree=["io_settings.ZOB"]
    )
    assert refused(result).value == 1
    assert list(result.table["allowed"]) == [True, False]
    lacking = compare(tmp_path, ("  zob = 1.0e-2\n", ""), may_differ=["*"],
                      must_agree=["io_settings.zob"])  # fmt: skip
    assert refused(lacking).value == 1


def test_expected(tmp_path):
    expected = {
        "*": {"Time_Stepping.DT": 86400.0, "io_settings.zob": 0.01},
        "other": {"io_settings.zob": 0.02},
    }
    change = ("zob = 1.0e-2", "zob = 2.0e-2")
    result = compare(tmp_path, change, expected=expected, may_differ=["io_settings.*"])
    record = by_id(result)["namelists.not_expected"]
    assert record.value == 0 and "0 of 4" in record.message
    result = compare(tmp_path, expected=expected)
    record = by_id(result)["namelists.not_expected"]
    assert record.value == 1
    assert "other: io_settings.zob is 0.01, not 0.02" in record.message
    result = compare(tmp_path, ("  zob = 1.0e-2\n", ""),
                     expected={"other": {"io_settings.zob": "0.01"}})  # fmt: skip
    record = by_id(result)["namelists.not_expected"]
    assert "other: io_settings.zob is absent, not '0.01'" in record.message


@pytest.mark.parametrize(
    "kwargs",
    [
        {"must_agree": ["io_settings.zbo"]},
        {"expected": {"*": {"io_settings.zbo": 1}}},
        {"expected": {"other": {"io_settings.zbo": 1}}},
    ],
)
def test_a_misspelled_name_is_never_a_pass(tmp_path, kwargs):
    for record in compare(tmp_path, **kwargs).records:
        check_fault(record, "no file has io_settings.zbo")
    # a difference found beside it is still counted
    result = compare(tmp_path, ("'Run One'", "'x'"), **kwargs)
    assert refused(result).value == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"may_differ": "io_settings.zob"},
        {"must_agree": "io_settings.zob"},
        {"must_agree": ["io_settings.*"]},
        {"expected": {"oter": {"io_settings.zob": 1}}},
        {"expected": {}},
        {"expected": {"*": {}}},
    ],
)
def test_wrong_arguments_raise(tmp_path, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        compare(tmp_path, **kwargs)


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (None, "No such file"),
        ("", "no namelist group"),
        ("title = 'x'\n", "no namelist group"),
        ("&a x = 1\n", "cannot be parsed"),
        ("&a x = 'abc /\n", "cannot be parsed"),
        ("&a x = 1, x = 2 /", "a.x is given more than once"),
        ("&a x = 1, X = 2 /", "a.x is given more than once"),
        ("&a x = 1 /\n&A y = 2 /", "group a is given more than once"),
        ("&a x = 1,\n&b y = 2 /", "not ended"),
        ("&a x = 1, 2, x(1) = 3 /", "a.x is given more than once"),
        ("&a x(1) = 1, x(1) = 3 /", "a.x is given more than once"),
        ("&a x(2) = 5, 6, x(3) = 7 /", "not assigned to any variable"),
        ("&a x(1:2) = 1, 2, x(2:3) = 3, 4 /", "a.x is given more than once"),
        ("&a x(1) = 1, 2 /", "not assigned to any variable"),
        ("&a x == 1 /", "without a name"),
        ("&a x 1 /", "no '='"),
    ],
)
def test_a_bad_file_is_a_fault(tmp_path, capsys, text, said):
    good = nml(tmp_path, "good")
    bad = tmp_path / "bad.nml"
    if text is not None:
        bad.write_text(text)
    result = namelists(
        {"good": good, "bad": bad}, expected={"good": {"io_settings.zob": 0.01}}
    )
    for record in result.records:
        check_fault(record, said, "bad")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "value", ["1_8", "1.0_8", "-.5e3_dp", "3*2_4", "1, 2_8", "(1.0_8, 2.0)"]
)
def test_a_kind_suffix_is_a_fault(tmp_path, value):
    files = {
        "a": nml(tmp_path, "a", text=f"&g x = {value} /"),
        "b": nml(tmp_path, "b", text=f"&g x = {value} /"),
    }
    check_fault(refused(namelists(files)), "kind suffix")


def test_text_with_such_characters_and_nan(tmp_path):
    text = "&g x = '1_8', y = run2_8, z = nan /"
    files = {n: nml(tmp_path, n, text=text) for n in "ab"}
    assert refused(namelists(files)).value == 0


def test_elements_given_one_by_one_are_compared(tmp_path):
    files = {
        "a": nml(tmp_path, "a", text="&g x(1) = 1, x(2) = 2 /"),
        "b": nml(tmp_path, "b", text="&g x = 1, 2 /"),
    }
    assert refused(namelists(files)).value == 0


def test_fewer_than_two_and_the_same_file(tmp_path):
    one = nml(tmp_path, "one")
    for record in namelists({"a": one}).records:
        check_fault(record, "fewer than two")
    for record in namelists({}).records:
        check_fault(record, "nothing was compared")
    for record in namelists({"a": one, "b": one}).records:
        check_fault(record, "file of another label")
    with pytest.raises(ValueError, match="column"):
        namelists({"allowed": one, "b": one})


def test_three_files_against_the_first(tmp_path):
    files = {
        "control": nml(tmp_path, "c"),
        "m2": nml(tmp_path, "m", ("1.0e-2", "2.0e-2")),
        "k1": nml(tmp_path, "k"),
    }
    result = namelists(files)
    assert refused(result).value == 1
    assert "control=0.01, m2=0.02, k1=0.01" in refused(result).message
    assert list(result.table.columns) == ["control", "m2", "k1", "allowed"]
    # one unreadable file does not hide what the others differ in
    result = namelists(files | {"gone": tmp_path / "gone.nml"})
    assert refused(result).value == 1
    check_fault(by_id(result)["namelists.compared"], "gone")
    assert result.table.loc["io_settings.zob", "gone"] == "not read"


def test_missing_f90nml_names_the_install(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "f90nml", None)
    with pytest.raises(ImportError, match=r"ocean-metrics\[namelists\]"):
        namelists({"a": tmp_path / "a", "b": tmp_path / "b"})


# -- in a suite ---------------------------------------------------------------------------


def suite(tmp_path, call, args, defaults, limits):
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": limits}))
    page = {"title": "Compared", "check": {"call": call, "args": args}}
    doc = {
        "name": "compared",
        "output_dir": str(tmp_path / "out"),
        "limits": "limits.yaml",
        "defaults": defaults,
        "pages": [page],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    result = run_suite(tmp_path / "suite.yaml")
    records = json.loads(result.checks_file.read_text())["checks"]
    return result.verdict, {r["id"]: r for r in records}


STOP = {"stop": {"above": 0}, "basis": "made up"}


@pytest.mark.parametrize(
    ("how", "verdict"), [("same", "info"), ("bit", "stop"), ("gone", "unevaluated")]
)
def test_equal_files_in_a_suite(tmp_path, how, verdict):
    data = state()
    if how == "bit":
        data["temp"][1, 0, 0, 0] = np.nextafter(data["temp"][1, 0, 0, 0], np.inf)
    write(tmp_path / "one" / "rst.nc")
    if how != "gone":
        write(tmp_path / "two" / "rst.nc", data)
    args = {
        "files": ["{here}/one/rst.nc"],
        "reference": ["{there}"],
        "skip": ["{counter}"],
    }
    defaults = {
        "here": str(tmp_path),
        "there": str(tmp_path / "two" / "rst.nc"),
        "counter": "time_step",
    }
    call = "ocean_metrics.run_compare:equal_files"
    got, records = suite(tmp_path, call, args, defaults, {"equal_files.differ": STOP})
    assert got == verdict, records
    assert len(records) == 2


@pytest.mark.parametrize(
    ("change", "verdict"),
    [(("zob = 1.0e-2", "zob = 2.0e-2"), "info"), (("'Run One'", "'x'"), "stop"), (None, "unevaluated")],
)  # fmt: skip
def test_namelists_in_a_suite(tmp_path, change, verdict):
    nml(tmp_path, "base")
    if change:
        nml(tmp_path, "other", change)
    args = {
        "files": {"base": "{runs}/base.nml", "other": "{other}"},
        "may_differ": ["{allowed}"],
        "expected": {"*": {"time_stepping.dt": "{dt}"}},
    }
    defaults = {
        "runs": str(tmp_path),
        "other": str(tmp_path / "other.nml"),
        "allowed": "io_settings.zob",
        "dt": 86400,
    }
    limits = {"namelists.differ": STOP, "namelists.not_expected": STOP}
    call = "ocean_metrics.run_compare:namelists"
    got, records = suite(tmp_path, call, args, defaults, limits)
    assert got == verdict, records
    assert len(records) == 3


# -- the request's acceptance test --------------------------------------------------------


def test_acceptance(tmp_path):
    """Equal files pass; one last bit stops and is named; the rest are errors."""
    from ocean_metrics.checks import judge, verdict
    from ocean_metrics.limits import Limits

    limits = Limits.model_validate(
        {"checks": {"equal_files.differ": STOP, "namelists.differ": STOP}}
    )

    def said(result):
        return verdict(judge(r, limits) for r in result.records)

    one = write(tmp_path / "one.nc")
    assert said(equal_files(one, write(tmp_path / "same.nc"))) == "info"
    data = state()
    data["temp"][0, 1, 2, 3] = np.nextafter(data["temp"][0, 1, 2, 3], np.inf)
    result = equal_files(one, write(tmp_path / "bit.nc", data))
    assert said(result) == "stop" and "temp" in differ(result).message
    later = state() | {"ocean_time": np.array([100.0, 201.0])}
    lacking = {k: v for k, v in state().items() if k != "salt"}
    (tmp_path / "junk.nc").write_text("junk")
    for other in (
        write(tmp_path / "later.nc", later),
        write(tmp_path / "lacking.nc", lacking),
        tmp_path / "junk.nc",
    ):
        assert said(equal_files(one, other)) == "unevaluated", other
    zob = ("zob = 1.0e-2", "zob = 2.0e-2")
    assert said(compare(tmp_path, zob, may_differ=["io_settings.zob"])) == "info"
    assert said(compare(tmp_path, zob, may_differ=["io_settings.title"])) == "stop"
