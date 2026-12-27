"""The lower edge below the curves of a monthly table (``lower_edge``)."""

import json

import netCDF4  # noqa: F401  (imported before xarray opens a file)
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from ocean_metrics.cdr_lite_curves import lower_edge, monthly, width_test
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED
from ocean_metrics.suites.run import run_suite
from tests.test_cdr_lite_curves import BETA, DOR, FG_DOR, FIELDS, LEAVES, Curves

TITLE = "CDR-Lite monthly curves"

#: Made-up per cent of each month's rise: January 1, February 2, to December 12.
SHARE = {month: float(month) for month in range(1, 13)}


def write_band(path, releases=("*",), share=SHARE, basis="made up", **more):
    data = {
        "releases": list(releases),
        "share_of_rise_pct": dict(share),
        "basis": basis,
        **more,
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def write_table(path, curves, first="2001-01", months=24):
    """Write a small table as ``monthly``'s: ``{release: (start, [efficiency, ...])}``.

    ``start`` is the release's first instant; its values are those of the month ends
    after it, and the rows before it have none.
    """
    begin = np.datetime64(first, "M")
    ends = (begin + np.arange(1, months + 1)).astype("datetime64[ns]")
    starts, days, values, problems = [], [], [], []
    for start, given in curves.values():
        start = np.datetime64(start, "ns")
        since = (ends - start) / np.timedelta64(1, "D")
        row = np.full(months, np.nan)
        after = np.flatnonzero(since > 0)[: len(given)]
        row[after] = given[: after.size]
        starts.append(start)
        days.append(since)
        values.append(row)
        problems.append(
            ["made-up gap" if s > 0 and np.isnan(v) else "" for s, v in zip(since, row)]
        )
    dims = ("release", "time")
    empty = np.full(np.shape(values), np.nan)
    rest = (
        "co2_uptake alkalinity_added dic_removed amount_added alkalinity_in_domain "
        "dic_in_domain exported_alk exported_dic share_left bound"
    )
    xr.Dataset(
        {
            **{name: (dims, empty) for name in rest.split()},
            **{n: ("release", [""] * len(curves)) for n in ("kind", "tracers")},
            **{n: ("release", [0.0] * len(curves)) for n in ("lon", "lat", "depth")},
            "release_end": ("release", np.array(starts)),
            "efficiency": (dims, np.array(values), {"units": "1"}),
            "days_since_start": (dims, np.array(days), {"units": "days"}),
            "problem": (dims, np.array(problems, dtype=object)),
        },
        coords={
            "release": list(curves),
            "release_start": ("release", np.array(starts)),
            "time": ends,
            "month": ("time", (begin + np.arange(months)).astype(str).astype(object)),
        },
        attrs={"title": TITLE},
    ).to_netcdf(path)
    return path


def edge(tmp_path, curves, bands=None, **kwargs):
    """Return the records and ``W`` by release of ``lower_edge`` on a small table."""
    table = write_table(tmp_path / "in.nc", curves, **kwargs)
    bands = bands or write_band(tmp_path / "band.yaml")
    records = lower_edge(table, bands, tmp_path / "out")
    with xr.open_dataset(tmp_path / "out.nc", decode_timedelta=False) as ds:
        width = ds["efficiency"] - ds["efficiency_low"]
        return records, {
            str(r): width.sel(release=r).values for r in ds["release"].values
        }


RISING = [0.01 * m for m in range(1, 25)]


def test_a_steady_rise_from_january(tmp_path):
    (record,), width = edge(tmp_path, {"a": ("2001-01-01", RISING)})
    w = width["a"]
    # each year takes 1 + 2 + ... + 12 = 78 % of a month's rise of 0.01
    assert w[5] == pytest.approx(0.0021, abs=1e-6)  # 1 to 6: 21 %
    assert w[17] == pytest.approx(0.0099, abs=1e-6)  # 78 + 21 %
    assert w[23] == pytest.approx(0.0156, abs=1e-6)
    assert (record.id, record.level) == ("cdr.band.band", "info")
    assert record.value == pytest.approx(0.0156, abs=1e-6)
    assert record.when == "2002-12"


def test_a_steady_rise_from_july_takes_the_calendar_month(tmp_path):
    _, width = edge(tmp_path, {"a": ("2001-07-01", RISING)}, months=30)
    w = width["a"]
    assert np.isnan(w[:6]).all()  # before the release began
    # July to December: 7 + 8 + ... + 12 = 57 % of 0.01; January to June: 21 %
    assert w[6 + 5] == pytest.approx(0.0057, abs=1e-6)
    assert w[6 + 11] == pytest.approx(0.0078, abs=1e-6)
    assert w[6 + 17] == pytest.approx(0.0135, abs=1e-6)
    assert w[6 + 23] == pytest.approx(0.0156, abs=1e-6)


def test_a_fall_adds_nothing_and_the_next_rise_counts_from_the_lower(tmp_path):
    _, width = edge(tmp_path, {"a": ("2001-01-01", [0.10, 0.06, 0.08])})
    # 1 % of 0.10, nothing, 3 % of 0.02
    assert width["a"][:3] == pytest.approx([0.001, 0.001, 0.0016], abs=1e-9)


def test_a_release_begun_in_the_middle_of_a_month(tmp_path):
    _, width = edge(tmp_path, {"a": ("2001-04-16", [0.02, 0.05])})
    assert np.isnan(width["a"][:3]).all()
    # 4 % of April's 0.02, then 5 % of May's 0.03
    assert width["a"][3:5] == pytest.approx([0.0008, 0.0023], abs=1e-9)


def test_a_month_without_a_number_ends_the_edge(tmp_path):
    (record,), width = edge(tmp_path, {"a": ("2001-01-01", [0.1, np.nan, 0.3, 0.4])})
    assert np.isfinite(width["a"][0])
    assert np.isnan(width["a"][1:]).all()
    assert "a has no lower edge from 2001-02 on: made-up gap" in record.message


def test_a_first_month_without_a_row_gives_no_edge(tmp_path):
    (record,), width = edge(tmp_path, {"a": ("2000-11-01", RISING)})
    assert np.isnan(width["a"]).all()
    assert record.level == UNEVALUATED
    assert "a has no lower edge: its first month is not in the table" in record.message
    assert "no efficiency" not in record.message


def test_releases_are_matched_by_case_and_the_others_have_no_edge(tmp_path):
    bands = write_band(tmp_path / "band.yaml", ["site-*"], site=7)
    (record,), width = edge(
        tmp_path,
        {n: ("2001-01-01", RISING) for n in ("site-1", "Site-2", "other")},
        bands,
    )
    assert np.isfinite(width["site-1"]).all()
    assert np.isnan(width["Site-2"]).all() and np.isnan(width["other"]).all()
    assert record.id == "cdr.band.7"
    assert "1 release(s): site-1" in record.message


def test_a_file_that_matches_nothing_is_said_and_all_unevaluated_when_none_does(
    tmp_path,
):
    curves = {"a": ("2001-01-01", RISING)}
    here = write_band(tmp_path / "here.yaml", ["a"])
    there = write_band(tmp_path / "there.yaml", ["b"])
    records, _ = edge(tmp_path, curves, [here, there])
    assert [r.level for r in records] == ["info", "info"]
    assert "matches no release of the table (b)" in records[1].message
    records, width = edge(tmp_path, curves, [there])
    assert [(r.level, r.cause) for r in records] == [(UNEVALUATED, FAULT)]
    assert np.isnan(width["a"]).all()


def test_the_widest_size_and_share_have_a_month_each(tmp_path):
    (record,), _ = edge(tmp_path, {"a": ("2001-12-01", [0.01, 0.2])}, months=14)
    # December takes 12 % of 0.01, January 1 % of 0.19 more
    assert "widest band: 0.0031 in 2002-01 (a)" in record.message
    assert "12.0% of the curve in 2001-12 (a)" in record.message


def test_two_releases_of_one_name_are_each_read(tmp_path):
    table = write_table(
        tmp_path / "in.nc",
        {"a": ("2001-01-01", [0.1]), "b": ("2001-01-01", RISING)},
    )
    with xr.open_dataset(table, decode_cf=False) as ds:
        same = ds.load().assign_coords(release=np.array(["a", "a"], dtype=object))
    same.to_netcdf(table)
    (record,) = lower_edge(table, write_band(tmp_path / "b.yaml"), tmp_path / "out")
    assert record.value == pytest.approx(0.0156, abs=1e-6)
    assert "2 release(s): a, a" in record.message


def test_a_release_without_an_edge_is_named_with_its_reason(tmp_path):
    curves = {
        "a": ("2001-01-01", RISING),
        "later": ("2005-01-01", []),
        "early": ("2000-11-01", RISING),
        "gap": ("2001-01-01", [np.nan, 0.1]),
    }
    (record,), _ = edge(tmp_path, curves)
    assert record.level == "info"
    for said in (
        "later has no lower edge: it has not begun",
        "early has no lower edge: its first month is not in the table",
        "gap has no lower edge: made-up gap",
    ):
        assert said in record.message


@pytest.mark.parametrize(
    ("starts", "cause"),
    [(["2005-01-01", "2006-01-01"], NOT_DUE), (["2005-01-01", "2000-11-01"], None)],
)
def test_no_release_with_an_edge(tmp_path, starts, cause):
    curves = {
        name: (start, RISING if start < "2001" else [])
        for name, start in zip("ab", starts)
    }
    (record,), _ = edge(tmp_path, curves)
    assert (record.level, record.cause) == (UNEVALUATED, cause)
    assert "a has no lower edge: it has not begun" in record.message
    assert "b has no lower edge: " in record.message


@pytest.mark.parametrize(
    "text",
    [
        "releases: [a]\nreleases: [b]\nbasis: x\nshare_of_rise_pct: {1: 1}\n",
        "releases: [a]\nbasis: x\nshare_of_rise_pct: {1: 1, 2: 1, 1: 2}\n",
    ],
)
def test_a_key_given_twice_in_a_band_file_raises(tmp_path, text):
    table = write_table(tmp_path / "in.nc", {"a": ("2001-01-01", RISING)})
    (tmp_path / "band.yaml").write_text(text)
    with pytest.raises(ValueError, match="band file.*given twice"):
        lower_edge(table, tmp_path / "band.yaml", tmp_path / "out")


@pytest.mark.parametrize("link", ["symlink_to", "hardlink_to"])
def test_a_link_to_the_table_that_is_read_is_that_table(tmp_path, link):
    edge(tmp_path, {"a": ("2001-01-01", RISING)})
    table = tmp_path / "out.nc"  # has an edge, so it may be replaced if not seen
    getattr(tmp_path / "linked.nc", link)(table)
    before = table.read_bytes()
    (record,) = lower_edge(table, tmp_path / "band.yaml", tmp_path / "linked")
    assert "that is read" in record.message
    assert (tmp_path / "linked.nc").read_bytes() == before


def test_a_release_matched_by_two_files_raises(tmp_path):
    table = write_table(tmp_path / "in.nc", {"a": ("2001-01-01", RISING)})
    bands = [write_band(tmp_path / f"{n}.yaml") for n in ("one", "two")]
    with pytest.raises(ValueError, match="'a' is matched by more than one"):
        lower_edge(table, bands, tmp_path / "out")


def test_two_files_of_one_name_raise(tmp_path):
    table = write_table(tmp_path / "in.nc", {"a": ("2001-01-01", RISING)})
    bands = [write_band(tmp_path / f"{n}.yaml", [n], site="x") for n in ("one", "two")]
    with pytest.raises(ValueError, match="two have one name"):
        lower_edge(table, bands, tmp_path / "out")


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        ({"extra": 1}, "unknown key.*'extra'"),
        ({"releases": "a"}, "releases"),
        ({"releases": []}, "releases"),
        ({"releases": [1]}, "releases"),
        ({"basis": "  "}, "basis"),
        ({"site": True}, "site"),
        ({"share_of_rise_pct": {m: 1 for m in range(1, 12)}}, "months 1 to 12"),
        ({"share_of_rise_pct": {m: 1 for m in range(1, 14)}}, "months 1 to 12"),
        (
            {"share_of_rise_pct": {True: 1} | {m: 1 for m in range(2, 13)}},
            "months 1 to 12",
        ),
        ({"share_of_rise_pct": SHARE | {3: 101}}, "month 3"),
        ({"share_of_rise_pct": SHARE | {3: -1}}, "month 3"),
        ({"share_of_rise_pct": SHARE | {3: float("nan")}}, "month 3"),
        ({"share_of_rise_pct": SHARE | {3: True}}, "month 3"),
        ({"share_of_rise_pct": SHARE | {3: "4"}}, "month 3"),
    ],
)
def test_a_wrong_band_file_raises_and_leaves_no_table(tmp_path, changes, said):
    edge(tmp_path, {"a": ("2001-01-01", RISING)})
    data = {"releases": ["a"], "share_of_rise_pct": SHARE, "basis": "b"} | changes
    (tmp_path / "band.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=said):
        lower_edge(tmp_path / "in.nc", tmp_path / "band.yaml", tmp_path / "out")
    assert not (tmp_path / "out.nc").exists()


@pytest.mark.parametrize("text", ["a: [", "- a\n", "releases: [a]\nbasis: b\n"])
def test_a_band_file_that_is_no_band_file_raises(tmp_path, text):
    table = write_table(tmp_path / "in.nc", {"a": ("2001-01-01", RISING)})
    (tmp_path / "band.yaml").write_text(text)
    with pytest.raises(ValueError, match="band file"):
        lower_edge(table, tmp_path / "band.yaml", tmp_path / "out")


@pytest.mark.parametrize(
    "broken", ["no table", "empty table", "other table", "no band", "empty band"]
)
def test_what_cannot_be_read_is_unevaluated_and_writes_nothing(tmp_path, broken):
    table = write_table(tmp_path / "in.nc", {"a": ("2001-01-01", RISING)})
    bands = [
        write_band(tmp_path / "band.yaml", ["a"]),
        write_band(tmp_path / "more.yaml", ["b"]),
    ]
    if broken == "no table":
        table.unlink()
    elif broken == "empty table":
        table.write_bytes(b"")
    elif broken == "other table":
        xr.Dataset(attrs={"title": "something"}).to_netcdf(table, mode="w")
    elif broken == "no band":
        bands[1].unlink()
    else:
        bands[1].write_text("")
    records = lower_edge(table, bands, tmp_path / "out")
    assert [r.id for r in records] == ["cdr.band.band", "cdr.band.more"]
    assert {(r.level, r.cause) for r in records} == {(UNEVALUATED, FAULT)}
    assert not (tmp_path / "out.nc").exists()
    assert not (tmp_path / "out.csv").exists()


@pytest.fixture
def run(tmp_path):
    """A real monthly table: its removal starts in February, after a month of rows."""
    run = Curves(tmp_path / "toy")
    run.monthly(repeated_from="2012-03-01")
    return run


def _raw(path):
    with xr.open_dataset(path, decode_cf=False) as ds:
        return ds.load()


def test_the_table_written_is_the_table_read_with_one_more_column(run, tmp_path):
    table = run.table.with_name("monthly.nc")
    before = table.read_bytes(), table.with_suffix(".csv").read_bytes()
    bands = write_band(tmp_path / "band.yaml", ["alk*", "removal"])
    (record,) = lower_edge(table, bands, tmp_path / "out")
    assert record.level == "info"
    assert (table.read_bytes(), table.with_suffix(".csv").read_bytes()) == before

    old, new = _raw(table), _raw(tmp_path / "out.nc")
    low = new["efficiency_low"]
    assert "estimate" in low.attrs["long_name"]
    xr.testing.assert_identical(
        new.drop_vars("efficiency_low").drop_attrs(deep=False),
        old.drop_attrs(deep=False),
    )
    assert {k: new[k].dtype for k in old.variables} == {
        k: old[k].dtype for k in old.variables
    }
    assert {k: v for k, v in new.attrs.items() if k in old.attrs} == old.attrs
    assert new.attrs["lower_edge_table"] == str(table)
    (said,) = json.loads(new.attrs["lower_edge_bands"])
    assert (said["file"], said["basis"]) == (str(bands), "made up")
    assert said["share_of_rise_pct"]["7"] == 7

    old_csv = pd.read_csv(table.with_suffix(".csv"))
    new_csv = pd.read_csv(tmp_path / "out.csv")
    at = list(old_csv.columns).index("efficiency") + 1
    assert new_csv.columns[at] == "efficiency_low"
    pd.testing.assert_frame_equal(new_csv.drop(columns="efficiency_low"), old_csv)


def test_the_columns_by_side_are_carried_along(tmp_path):
    run = Curves(tmp_path / "toy")
    run.monthly(by_side=True)
    old = pd.read_csv(run.table.with_name("monthly.csv"))
    bands = write_band(tmp_path / "band.yaml")
    for _ in range(2):  # the second replaces the first
        (record,) = lower_edge(
            run.table.with_name("monthly.nc"), bands, tmp_path / "out"
        )
        assert record.level == "info"
    new = pd.read_csv(tmp_path / "out.csv")
    assert "left_depth_west" in new and "efficiency_low" in new
    pd.testing.assert_frame_equal(new.drop(columns="efficiency_low"), old)


def test_rows_before_a_release_began_have_no_number(run, tmp_path):
    lower_edge(
        run.table.with_name("monthly.nc"),
        write_band(tmp_path / "band.yaml"),
        tmp_path / "out",
    )
    with xr.open_dataset(tmp_path / "out.nc", decode_timedelta=False) as ds:
        row = ds.sel(release="removal").load()
    # what monthly writes there: no efficiency and no problem
    assert np.isnan(row["efficiency"].values[0]) and row["problem"].values[0] == ""
    assert np.isnan(row["efficiency_low"].values[0])
    rise = row["efficiency"].values[1]
    assert row["efficiency_low"].values[1] == pytest.approx(rise - 0.02 * rise)


def test_the_new_table_is_read_as_a_monthly_table(run, tmp_path):
    table = run.table.with_name("monthly.nc")
    lower_edge(table, write_band(tmp_path / "band.yaml"), tmp_path / "out")
    group = {
        "name": "g",
        "releases": ["alkaline", "b", "c"],
        "mean_square_radius": [1.0, 2.0, 3.0],
    }
    old = width_test(table, [group]).records
    new = width_test(tmp_path / "out.nc", [group]).records
    assert [r.message for r in new] == [r.message for r in old]
    # and monthly replaces it, netCDF and CSV
    monthly(
        run.segments,
        run.run.grid,
        run.run.forcing,
        tmp_path / "out",
        beta_ref=BETA,
    )
    assert "efficiency_low" not in _raw(tmp_path / "out.nc")
    assert "efficiency_low" not in (tmp_path / "out.csv").read_text()


def test_an_earlier_table_of_its_own_is_replaced(run, tmp_path):
    table = run.table.with_name("monthly.nc")
    bands = write_band(tmp_path / "band.yaml")
    for _ in range(2):
        (record,) = lower_edge(table, bands, tmp_path / "out")
        assert record.level == "info"


@pytest.mark.parametrize("output", ["itself", "a monthly table", "a csv"])
def test_no_other_file_is_replaced(run, tmp_path, output):
    table = run.table.with_name("monthly.nc")
    bands = write_band(tmp_path / "band.yaml")
    target = run.table
    if output == "a monthly table":
        other = tmp_path / "toy" / "copy"
        other.with_suffix(".nc").write_bytes(table.read_bytes())
        target = other
    elif output == "a csv":
        target = tmp_path / "mine"
        target.with_suffix(".csv").write_text("a,b\n")
    files = [p for s in (".nc", ".csv") if (p := target.with_suffix(s)).exists()]
    before = [p.read_bytes() for p in files]
    (record,) = lower_edge(table, bands, target)
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert [p.read_bytes() for p in files] == before


def test_a_table_with_an_edge_already_is_not_given_another(run, tmp_path):
    bands = write_band(tmp_path / "band.yaml")
    lower_edge(run.table.with_name("monthly.nc"), bands, tmp_path / "out")
    (record,) = lower_edge(tmp_path / "out.nc", bands, tmp_path / "again")
    assert record.level == UNEVALUATED and "already" in record.message
    assert not (tmp_path / "again.nc").exists()


def test_a_suite_page(run, tmp_path):
    bands = write_band(tmp_path / "band.yaml")
    args = {
        "table": str(run.table.with_name("monthly.nc")),
        "bands": str(bands),
        "output": str(tmp_path / "out"),
    }
    call = "ocean_metrics.cdr_lite_curves:lower_edge"
    suite = {
        "name": "toy",
        "output_dir": str(tmp_path / "report"),
        "cover": False,
        "pdf": False,
        "pages": [{"title": "Edge", "check": {"call": call, "args": args}}],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    run_suite(path)
    (found,) = (tmp_path / "report").rglob("checks.json")
    assert "cdr.band.band" in found.read_text()
    assert (tmp_path / "out.nc").exists()


def test_a_table_with_an_edge_is_not_removed_to_write_over_itself(run, tmp_path):
    bands = write_band(tmp_path / "band.yaml")
    lower_edge(run.table.with_name("monthly.nc"), bands, tmp_path / "out")
    before = (tmp_path / "out.nc").read_bytes()
    (record,) = lower_edge(tmp_path / "out.nc", bands, tmp_path / "out")
    assert record.level == UNEVALUATED and "that is read" in record.message
    assert (tmp_path / "out.nc").read_bytes() == before


def test_a_release_of_a_monthly_table_that_has_not_begun_is_not_due(tmp_path):
    times = (0, 10.5, 200, 205, 210, 400)
    fields = FIELDS | {FG_DOR: lambda d: 0.0, "int_z_CDR_DOR_DIC1": lambda d: 0.0}
    run = Curves(
        tmp_path / "a", times=times, fields=fields, leaves=LEAVES | {DOR: lambda d: 0.0}
    )
    run.result()
    band = write_band(tmp_path / "band.yaml", releases=["removal"])
    (record,) = lower_edge(f"{run.table}.nc", band, tmp_path / "out")
    assert (record.level, record.cause) == (UNEVALUATED, NOT_DUE)
    assert "removal has no lower edge: it has not begun" in record.message
