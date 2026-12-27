"""The page of efficiency curves (``cdr_lite_curves_page.curves``)."""

import json

import matplotlib
import netCDF4  # noqa: F401  (imported before xarray opens a file)
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg

from ocean_metrics.cdr_lite_curves_page import _MARKERS, curves
from ocean_metrics.checks import FAULT, UNEVALUATED
from ocean_metrics.suites.run import run_suite

MONTH = 365.25 / 12
MONTHS = 36
BEGIN = np.datetime64("2001-01", "M")
ENDS = (BEGIN + np.arange(1, MONTHS + 1)).astype("datetime64[ns]")
NAMES = [str(m) for m in BEGIN + np.arange(MONTHS)]


def release(start, n, *, kind="oae", top=0.6, bound=0.0, gap=None, **more):
    """Return a made-up release: ``n`` months from ``start``; ``gap`` is a month lost."""
    start = np.datetime64(start, "ns")
    days = (ENDS - start) / np.timedelta64(1, "D")
    after = np.flatnonzero(days > 0)[:n]
    y = np.full(MONTHS, np.nan)
    age = np.arange(1, after.size + 1)
    y[after] = top * age / (age + 6)
    b = np.zeros(MONTHS)
    b[after] = bound * age / after.size
    if gap is not None:
        y[after[gap]] = np.nan
    return {
        "start": start,
        "kind": kind,
        "efficiency": y,
        "bound": b,
        "days": days,
        "repeated": more.get("repeated", (ENDS > np.datetime64("2003-01-01")) * 1),
        "low": y * 0.9 if more.get("low") else np.full(MONTHS, np.nan),
        "problem": [
            "made-up gap" if gap is not None and i == after[gap] else ""
            for i in range(MONTHS)
        ],
    }


def write_table(path, releases, *, edged=True):
    """Write ``{name: release(...)}`` as a table of ``monthly``."""
    values = list(releases.values())
    dims = ("release", "time")
    empty = np.full((len(values), MONTHS), np.nan)
    rest = (
        "co2_uptake alkalinity_added dic_removed amount_added alkalinity_in_domain "
        "dic_in_domain exported_alk exported_dic share_left"
    )
    starts = np.array([r["start"] for r in values])
    data = {name: (dims, empty) for name in rest.split()}
    for name, key in (
        ("efficiency", "efficiency"),
        ("bound", "bound"),
        ("days_since_start", "days"),
        ("repeated", "repeated"),
    ):
        data[name] = (dims, np.array([r[key] for r in values]))
    if edged:
        data["efficiency_low"] = (dims, np.array([r["low"] for r in values]))
    data["problem"] = (dims, np.array([r["problem"] for r in values], dtype=object))
    data["kind"] = ("release", [r["kind"] for r in values])
    data["tracers"] = ("release", [""] * len(values))
    for name in ("lon", "lat", "depth"):
        data[name] = ("release", [0.0] * len(values))
    data["release_end"] = ("release", starts)
    xr.Dataset(
        data,
        coords={
            "release": list(releases),
            "release_start": ("release", starts),
            "time": ENDS,
            "month": ("time", np.array(NAMES, dtype=object)),
        },
        attrs={"title": "CDR-Lite monthly curves"},
    ).to_netcdf(path)
    return path


def write_sites(path, *sites):
    path.write_text(yaml.safe_dump({"sites": list(sites)}, sort_keys=False))
    return path


#: Three start months, two kinds, unequal lengths; a flag, a cut, a repeated part, a
#: lower edge and a month without a number.
RELEASES = {
    "n-jan": release("2001-01-01", 36, bound=0.02, low=True),  # flag
    "n-apr": release("2001-04-01", 30, bound=0.08),  # flag and cut
    "n-jul": release("2001-07-01", 20, gap=12),  # ends early
    "n-dor": release("2001-01-01", 24, kind="dor", top=0.8),
    "s-jan": release("2001-01-01", 18),
    "s-jan-wide": release("2001-01-01", 33, top=0.5),
}
NOTES = [
    "A made-up note that is long enough to be wrapped over more than one line of a "
    "page, with $dollars$ and every word of it kept. " * 3,
    "x" * 300,
]
SITES = (
    {"name": "North $1", "releases": ["n-*"], "notes": NOTES},
    {"name": "South", "releases": ["s-*"]},
)


@pytest.fixture
def page(tmp_path):
    table = write_table(tmp_path / "t.nc", RELEASES)
    sites = write_sites(tmp_path / "sites.yaml", *SITES)
    return curves(table, sites, flag_from=0.01, cut_from=0.05)


def _expected(name):
    """Return the months and efficiencies that a release's curve should have."""
    r = RELEASES[name]
    after = np.flatnonzero(r["days"] > 0)
    lost = np.flatnonzero(~np.isfinite(r["efficiency"][after]))
    after = after[: lost[0]] if lost.size else after
    cut = np.flatnonzero(r["bound"][after] >= 0.05)
    after = after[: cut[0]] if cut.size else after
    return r["days"][after] / MONTH, r["efficiency"][after], after


def _lines(fig, name, ls=None):
    return [
        line
        for ax in fig.axes
        for line in ax.lines
        if line.get_gid() == f"curve:{name}"
        and (ls is None or line.get_linestyle() == ls)
    ]


def _points(lines):
    return sorted({(float(x), float(y)) for p in lines for x, y in p.get_xydata()})


def _figures(page):
    return {name: draw() for name, draw in page.figures.items()}


def test_every_curve_matches_the_table(page):
    figures = _figures(page)
    assert list(figures) == ["overview", "site-01-North-1", "site-02-South"]
    for name in RELEASES:
        x, y, _ = _expected(name)
        own = figures["site-01-North-1" if name[0] == "n" else "site-02-South"]
        for fig in (own, figures["overview"]):
            np.testing.assert_allclose(_points(_lines(fig, name)), np.c_[x, y])
    # nothing is drawn past a month without a number, or from the cut on
    assert len(_expected("n-jul")[0]) == 12
    assert len(_expected("n-apr")[0]) == 18


def test_repeated_months_are_dotted_from_the_point_before(page):
    fig = _figures(page)["site-01-North-1"]
    x, y, rows = _expected("n-jan")
    repeated = RELEASES["n-jan"]["repeated"][rows] == 1
    first = np.argmax(repeated)
    np.testing.assert_allclose(
        _points(_lines(fig, "n-jan", ":")), np.c_[x, y][first - 1 :]
    )
    np.testing.assert_allclose(_points(_lines(fig, "n-jan", "-")), np.c_[x, y][:first])


def _areas(ax, label):
    return [c for c in ax.collections if c.get_label() == label]


def test_the_area_starts_at_the_flag_and_outlasts_the_cut(page):
    ax = _figures(page)["site-01-North-1"].axes[0]
    areas = _areas(ax, "may be too low by up to the bound")
    assert len(areas) == 2  # January and April
    for area, name in zip(areas, ("n-jan", "n-apr")):
        r = RELEASES[name]
        rows = np.flatnonzero((r["days"] > 0) & np.isfinite(r["efficiency"]))
        rows = rows[np.argmax(r["bound"][rows] >= 0.01) :]
        xy = area.get_paths()[0].vertices
        assert xy[:, 0].min() == pytest.approx(r["days"][rows[0]] / MONTH)
        assert xy[:, 0].max() == pytest.approx(r["days"][rows[-1]] / MONTH)
        top = r["efficiency"][rows] + r["bound"][rows]
        assert xy[:, 1].max() == pytest.approx(top.max())
    (estimate,) = _areas(ax, "may be too high: an estimate")
    low = estimate.get_paths()[0].vertices[:, 1].min()
    assert low == pytest.approx(np.nanmin(RELEASES["n-jan"]["low"]))
    jan = RELEASES["n-jan"]
    _, _, rows = _expected("n-jan")
    x = estimate.get_paths()[0].vertices[:, 0]
    assert x.min() == pytest.approx(jan["days"][rows[0]] / MONTH)
    assert x.max() == pytest.approx(jan["days"][rows[-1]] / MONTH)
    # the lower edge is a line of its own, dashed, in the release's color
    (edge,) = [p for p in ax.lines if p.get_gid() == "low:n-jan"]
    curve = next(p for p in ax.lines if p.get_gid() == "curve:n-jan")
    assert edge.is_dashed() and edge.get_color() == curve.get_color()
    np.testing.assert_allclose(edge.get_ydata(), RELEASES["n-jan"]["low"][rows])


def test_a_cut_alone_and_in_the_last_month(tmp_path):
    bound = np.zeros(MONTHS)
    bound[11] = 1.0
    one = release("2001-01-01", 12) | {"bound": bound}
    table = write_table(tmp_path / "t.nc", {"a": one})
    sites = write_sites(tmp_path / "s.yaml", {"name": "A", "releases": ["a"]})
    result = curves(table, sites, cut_from=0.5)
    fig = result.figures["site-01-A"]()
    assert len(_points(_lines(fig, "a"))) == 11
    # the area begins at the last month of the line, so that the two join
    (area,) = _areas(fig.axes[0], "may be too low by up to the bound")
    xy = area.get_paths()[0].vertices
    assert xy[:, 0].min() == pytest.approx(_points(_lines(fig, "a"))[-1][0])
    assert xy[:, 1].max() == pytest.approx(one["efficiency"][11] + 1)
    # and a bar stands there, explained by the legend, with the number
    (bar,) = [p for p in fig.axes[0].lines if p.get_gid() == "cut:a"]
    np.testing.assert_allclose(bar.get_xydata(), [_points(_lines(fig, "a"))[-1]])
    assert bar.get_marker() == "|"
    said = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "cut: from the next month on the bound is 0.5 or more" in said
    assert fig.axes[0].get_ylim()[1] > one["efficiency"][11] + 1
    (record,) = result.records
    assert "first cut in 2001-12 (a)" in record.message
    assert "flagged" not in record.message


def test_an_early_end_has_a_cross_at_the_last_point(tmp_path):
    one = release("2001-07-01", 30, gap=12)  # 30 months of the table after the start
    table = write_table(tmp_path / "t.nc", {"a": one})
    sites = write_sites(tmp_path / "s.yaml", {"name": "A", "releases": ["a"]})
    fig = curves(table, sites).figures["site-01-A"]()
    (cross,) = [p for p in fig.axes[0].lines if p.get_marker() == "X"]
    last = np.flatnonzero(one["days"] > 0)[11]
    at = [one["days"][last] / MONTH, one["efficiency"][last]]
    np.testing.assert_allclose(cross.get_xydata(), [at])


def test_a_release_with_no_start_is_said_and_costs_no_other(tmp_path):
    lost = release("2001-01-01", 0) | {
        "start": np.datetime64("NaT", "ns"),
        "days": np.full(MONTHS, np.nan),
        "problem": ["made up: it releases nothing"] * MONTHS,
    }
    releases = {"a": release("2001-01-01", 12), "none": lost}
    table = write_table(tmp_path / "t.nc", releases)
    sites = write_sites(tmp_path / "s.yaml", {"name": "A", "releases": ["*"]})
    result = curves(table, sites)
    (record,) = result.records
    assert (record.level, record.value) == ("info", 1)
    assert (
        "every release with a curve or area has numbers for 12 months" in record.message
    )
    assert "none has no curve: made up: it releases nothing" in record.message
    assert result.table.set_index("release").loc["none", "start"] == ""
    assert len(_figures(result)) == 2


def test_the_records_and_the_table(page):
    north, south = page.records
    assert (north.id, north.level, north.value) == ("cdr.curves.North $1", "info", 4)
    assert "4 curve(s) drawn, of releases with numbers for 12 months to 36 months" in (
        north.message
    )
    assert (
        "every release with a curve or area has numbers for 12 months" in north.message
    )
    assert "0 curve(s) of the page are cut before that" in north.message
    assert "first flagged in 2001-" in north.message
    assert "(n-apr)" in north.message
    assert "n-jul ends early, at 12 months: 2002-07: made-up gap" in north.message
    assert "none cut" in south.message
    table = page.table.set_index("release")
    assert list(table["site"]) == ["North $1"] * 4 + ["South"] * 2
    assert table.loc["n-jul", "months_drawn"] == 12
    assert table.loc["n-dor", "kind"] == "dor"
    assert table.loc["n-apr", "months"] == 30
    assert table.loc["n-apr", "months_drawn"] == 18
    assert table.loc["n-apr", "cut_from"] == "2002-10"
    assert table.loc["n-jan", "cut_from"] == ""
    assert table.loc["n-jan", "last_value"] == pytest.approx(0.6 * 36 / 42)


def test_the_page_shares_axes_colors_and_the_span(page):
    figures = _figures(page)
    axes = [ax for fig in figures.values() for ax in fig.axes]
    assert len({ax.get_xlim() for ax in axes}) == 1
    assert len({ax.get_ylim() for ax in axes}) == 1
    assert [len(f.axes) for f in figures.values()] == [4, 2, 1]
    span = _expected("n-jul")[0][-1]
    for ax in axes:
        if ax.lines:
            assert any(np.allclose(p.get_xdata(), span) for p in ax.lines)
    north, south = figures["site-01-North-1"], figures["site-02-South"]
    january = {_lines(north, "n-jan")[0].get_color()}
    january |= {_lines(south, n)[0].get_color() for n in ("s-jan", "s-jan-wide")}
    assert len(january) == 1
    assert _lines(north, "n-apr")[0].get_color() not in january
    # two releases of one start month: another line, and each named
    assert _lines(south, "s-jan")[0].get_linestyle() == "-"
    assert _lines(south, "s-jan-wide")[0].get_linestyle() == "-."
    said = [t.get_text() for t in south.legends[0].get_texts()]
    assert "Jan start, adds alkalinity: s-jan-wide" in said
    said = [t.get_text() for t in north.legends[0].get_texts()]
    assert {"Jan start", "Apr start", "Jul start"} <= set(said)
    assert "may be too high: an estimate" in said
    assert "repeated sensitivities" in said


def test_the_notes_stand_whole_inside_the_figure(page):
    fig = _figures(page)["site-01-North-1"]
    fig.canvas.draw()
    text = "".join(t.get_text() for t in fig.texts)
    assert ("North $1" + "".join(NOTES)).replace(" ", "") in text.replace(" ", "")
    for artist in (*fig.texts, *fig.legends):
        box = artist.get_window_extent()
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width + 1
        assert box.y0 >= 0 and box.y1 <= fig.bbox.height + 1


def test_a_release_in_no_site_and_a_site_without_one(tmp_path):
    table = write_table(tmp_path / "t.nc", RELEASES)
    sites = write_sites(
        tmp_path / "s.yaml",
        {"name": "A", "releases": ["n-jan", "N-APR"]},
        {"name": "B", "releases": ["nothing*"]},
    )
    result = curves(table, sites)
    found = {r.quantity: r for r in result.records}
    assert "no release matches N-APR" in found["A"].message
    assert found["B"].level == UNEVALUATED
    left = found["(unassigned)"]
    assert (left.level, left.value) == (UNEVALUATED, 5)
    for name in ("n-apr", "n-jul", "n-dor", "s-jan", "s-jan-wide"):
        assert name in left.message
    assert len(result.table) == 6
    assert len(result.figures) == 3
    _figures(result)  # a site without a curve is drawn too


def test_a_release_that_has_no_month_leaves_the_span(tmp_path):
    releases = {"a": release("2001-01-01", 12), "later": release("2005-01-01", 12)}
    table = write_table(tmp_path / "t.nc", releases)
    sites = write_sites(tmp_path / "s.yaml", {"name": "A", "releases": ["*"]})
    (record,) = curves(table, sites).records
    assert (
        "every release with a curve or area has numbers for 12 months" in record.message
    )
    assert "later has no curve: no month has ended" in record.message


def test_two_tables(tmp_path):
    one = write_table(tmp_path / "1.nc", {"a": release("2001-01-01", 12)})
    two = write_table(tmp_path / "2.nc", {"b": release("2001-04-01", 12)}, edged=False)
    sites = write_sites(tmp_path / "s.yaml", {"name": "A", "releases": ["?"]})
    assert curves([one, two], sites).records[0].value == 2
    with pytest.raises(ValueError, match="more than one release named a"):
        curves([one, one], sites)


@pytest.mark.parametrize("broken", ["no table", "empty table", "other table"])
def test_a_table_that_cannot_be_read(tmp_path, broken):
    table = tmp_path / "t.nc"
    if broken == "empty table":
        table.write_bytes(b"")
    elif broken == "other table":
        xr.Dataset(attrs={"title": "something"}).to_netcdf(table)
    good = write_table(tmp_path / "good.nc", RELEASES)
    result = curves([good, table], write_sites(tmp_path / "s.yaml", *SITES))
    assert [(r.level, r.cause) for r in result.records] == [(UNEVALUATED, FAULT)] * 2
    assert not result.figures and result.table is None


@pytest.mark.parametrize("content", [None, "", "sites: []\n"])
def test_a_sites_file_that_is_missing_or_empty(tmp_path, content):
    table = write_table(tmp_path / "t.nc", RELEASES)
    sites = tmp_path / "s.yaml"
    if content is not None:
        sites.write_text(content)
    result = curves(table, sites)
    assert [(r.level, r.cause) for r in result.records] == [(UNEVALUATED, FAULT)]
    assert not result.figures


@pytest.mark.parametrize(
    ("content", "said"),
    [
        ("sites: [", "not YAML"),
        ("other: 1\n", "sites and optionally"),
        ("sites: [{name: a, releases: [x]}]\nsites: []\n", "given twice"),
        ("sites: [{name: a, name: b, releases: [x]}]\n", "given twice"),
        ("sites: [{name: a, releases: [x]}]\nelsewhere: x\n", "elsewhere"),
        ("sites: [{name: a, releases: [x]}]\nelsewhere:\n", "elsewhere"),
        (
            "sites: [{name: a, releases: [n-*]}]\nelsewhere: [n-jan]\n",
            "matched by two sites",
        ),
        ("sites: 3\n", "give a list"),
        ("sites: [{name: a}]\n", "a site has"),
        ("sites: [{name: a, releases: [x], note: [y]}]\n", "a site has"),
        ("sites: [{name: a, releases: x}]\n", "releases"),
        ("sites: [{name: a, releases: []}]\n", "releases"),
        ("sites: [{name: a, releases: [x], notes: y}]\n", "notes"),
        ("sites: [{name: true, releases: [x]}]\n", "name"),
        (
            "sites: [{name: a, releases: [x]}, {name: a, releases: [y]}]\n",
            "one name",
        ),
        (
            "sites: [{name: a, releases: [n-*]}, {name: b, releases: [n-jan]}]\n",
            "matched by two sites",
        ),
    ],
)
def test_a_wrong_sites_file_raises(tmp_path, content, said):
    table = write_table(tmp_path / "t.nc", RELEASES)
    (tmp_path / "s.yaml").write_text(content)
    with pytest.raises(ValueError, match=said):
        curves(table, tmp_path / "s.yaml")


@pytest.mark.parametrize("value", [-1, float("nan"), True, "0.1"])
@pytest.mark.parametrize("argument", ["flag_from", "cut_from"])
def test_a_wrong_threshold_raises(tmp_path, argument, value):
    with pytest.raises(ValueError, match=argument):
        curves("t.nc", "s.yaml", **{argument: value})


def test_a_suite_page(tmp_path):
    args = {
        "tables": str(write_table(tmp_path / "t.nc", RELEASES)),
        "sites": str(write_sites(tmp_path / "s.yaml", *SITES)),
        "flag_from": 0.01,
        "cut_from": 0.05,
        "edge_after_cut": True,
    }
    call = "ocean_metrics.cdr_lite_curves_page:curves"
    suite = {
        "name": "toy",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pages": [{"title": "Curves", "check": {"call": call, "args": args}}],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    before = matplotlib.get_backend()
    run_suite(path)
    assert matplotlib.get_backend() == before
    (checks,) = (tmp_path / "out").rglob("checks.json")
    ids = [r["id"] for r in json.loads(checks.read_text())["checks"]]
    assert ids == ["cdr.curves.North $1", "cdr.curves.South"]
    names = [p.name for p in (tmp_path / "out").rglob("*.png")]
    for suffix in ("-overview", "-site-01-North-1", "-site-02-South"):
        assert any(n.endswith(f"{suffix}.png") for n in names), names


def test_a_length_that_is_not_whole_keeps_its_tenth(tmp_path):
    table = write_table(tmp_path / "t.nc", {"a": release("2001-01-16", 12)})
    sites = write_sites(tmp_path / "s.yaml", {"name": "A", "releases": ["a"]})
    (record,) = curves(table, sites).records
    assert (
        "every release with a curve or area has numbers for 11.5 months"
        in record.message
    )


def _one_site(tmp_path, releases, **kwargs):
    """Return the result and the site's figure for releases of one site ``A``."""
    table = write_table(tmp_path / "t.nc", releases)
    sites = write_sites(tmp_path / "s.yaml", {"name": "A", "releases": ["*"]})
    result = curves(table, sites, **kwargs)
    return result, result.figures["site-01-A"]()


def _said(fig):
    return " ".join(t.get_text() for t in fig.texts)


def _gids(fig):
    return {p.get_gid() for ax in fig.axes for p in ax.lines if p.get_gid()}


def test_every_area_has_an_upper_edge_in_its_line_style(page):
    fig = _figures(page)["site-02-South"]
    assert not _gids(fig) & {"top:s-jan"}  # no flag, no area
    north = _figures(page)["site-01-North-1"]
    for name in ("n-jan", "n-apr"):
        r = RELEASES[name]
        (top,) = [p for p in north.axes[0].lines if p.get_gid() == f"top:{name}"]
        line = _lines(north, name)[0]
        assert (top.get_color(), top.get_linestyle()) == (
            line.get_color(),
            line.get_linestyle(),
        )
        assert top.get_linewidth() < line.get_linewidth()
        x, y = top.get_xydata()[-1]
        last = np.flatnonzero(np.isfinite(r["efficiency"]))[-1]
        assert y == pytest.approx(r["efficiency"][last] + r["bound"][last])


def test_a_cut_curve_has_no_cross_and_no_lower_edge_past_the_cut(tmp_path):
    bound = np.zeros(MONTHS)
    bound[6:] = 1.0
    one = release("2001-01-01", 24, low=True) | {"bound": bound}
    one["low"] = one["efficiency"] * 0.9
    one["low"][8] = -3.0  # past the cut: neither drawn nor in the limits
    result, fig = _one_site(tmp_path, {"a": one}, cut_from=0.5)
    assert not [p for p in fig.axes[0].lines if p.get_marker() == "X"]
    (edge,) = [p for p in fig.axes[0].lines if p.get_gid() == "low:a"]
    assert len(edge.get_xdata()) == 6
    assert fig.axes[0].get_ylim()[0] == 0
    said = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "ends here: the next month has no number" not in said
    # the early end is said all the same
    assert "a ends early, at 24 months" in _said(fig)


def test_the_limits_hold_a_lower_edge_below_zero(tmp_path):
    one = release("2001-01-01", 12, low=True)
    one["low"] = one["efficiency"] - 2
    _, fig = _one_site(tmp_path, {"a": one})
    assert fig.axes[0].get_ylim()[0] < -1.9


def test_a_lower_edge_of_one_month(tmp_path):
    one = release("2001-01-01", 12, low=True)
    one["low"] = np.where(np.arange(MONTHS) == 0, one["efficiency"] * 0.5, np.nan)
    _, fig = _one_site(tmp_path, {"a": one})
    (area,) = _areas(fig.axes[0], "may be too high: an estimate")
    low, high = area.get_segments()[0][:, 1]
    assert (low, high) == pytest.approx(
        (one["efficiency"][0] * 0.5, one["efficiency"][0])
    )


def test_an_area_of_one_month(tmp_path):
    bound = np.zeros(MONTHS)
    bound[11] = 1.0
    one = release("2001-01-01", 12) | {"bound": bound}
    _, fig = _one_site(tmp_path, {"a": one}, flag_from=0.5)
    (area,) = _areas(fig.axes[0], "may be too low by up to the bound")
    assert area.get_segments()[0][:, 1].max() == pytest.approx(
        one["efficiency"][11] + 1
    )


def test_cut_in_the_first_month_and_cut_before_the_dashed_line(tmp_path):
    releases = {
        "a": release("2001-01-01", 24) | {"bound": np.full(MONTHS, 1.0)},
        "b": release("2001-04-01", 24),
    }
    result, fig = _one_site(tmp_path, releases, cut_from=0.5)
    (record,) = result.records
    assert (record.level, record.value) == ("info", 1)
    assert "1 curve(s) of the page are cut before that" in record.message
    assert (
        "a has no curve: its bound is 0.5 or more from its first month"
        in record.message
    )
    assert "a has no curve: its bound is 0.5 or more from its first month" in _said(fig)
    assert not _lines(fig, "a") and "top:a" in _gids(fig)
    assert "cut:a" in _gids(fig)
    table = result.table.set_index("release")
    assert (table.loc["a", "months"], table.loc["a", "months_drawn"]) == (24, 0)


def test_what_is_not_drawn_stands_on_the_figure(tmp_path):
    releases = {
        "a": release("2001-01-01", 12, gap=0),
        "b": release("2001-01-01", 12),
        "c": release("2001-04-01", 12, gap=6),
        "d": release("2001-01-01", 12, gap=0, kind="dor"),
    }
    result, fig = _one_site(tmp_path, releases)
    said = _said(fig)
    assert "a has no curve: 2001-01: made-up gap" in said
    assert "c ends early, at 6 months: 2001-10: made-up gap" in said
    assert "d has no curve: 2001-01: made-up gap" in said
    adds, removes = fig.axes
    assert "no curve" not in [t.get_text() for t in adds.texts]
    assert "no curve" in [t.get_text() for t in removes.texts]
    overview = result.figures["overview"]()
    assert [
        ("no curve" in [t.get_text() for t in ax.texts]) for ax in overview.axes
    ] == [
        False,
        True,
    ]
    # "a" has nothing drawn, so "b" is the first of its month, and is not named
    assert _lines(fig, "b")[0].get_linestyle() == "-"
    assert "Jan start" in [t.get_text() for t in fig.legends[0].get_texts()]


def test_a_site_with_no_release_says_why(tmp_path):
    table = write_table(tmp_path / "t.nc", RELEASES)
    sites = write_sites(tmp_path / "s.yaml", {"name": "A", "releases": ["gone*"]})
    fig = curves(table, sites).figures["site-01-A"]()
    assert "no release matches gone*" in _said(fig)
    assert "no curve" in [t.get_text() for t in fig.axes[0].texts]


def test_each_start_month_has_a_marker_and_each_variant_a_look(tmp_path):
    releases = {f"m{m:02d}": release(f"2001-{m:02d}-01", 12) for m in range(1, 13)}
    releases |= {f"v{i}": release("2001-01-01", 12, kind="mixed") for i in range(9)}
    _, fig = _one_site(tmp_path, releases)
    months = next(ax for ax in fig.axes if ax.get_title() == "Adds alkalinity")
    markers = [
        p.get_marker() for p in months.lines if p.get_marker() not in ("None", "X")
    ]
    assert len(set(markers)) == 12
    looks = []
    for n in range(9):
        line = _lines(fig, f"v{n}")[0]
        (ax,) = [ax for ax in fig.axes if line in ax.lines]
        after = ax.lines[list(ax.lines).index(line) + 1]  # its markers
        looks.append((str(line._unscaled_dash_pattern), after.get_fillstyle()))
    assert len(set(looks)) == 9
    assert looks[6][0] == looks[0][0] and looks[6][1] != looks[0][1]


def test_releases_of_both_tracers_have_a_panel_of_their_own(tmp_path):
    releases = {
        "a": release("2001-01-01", 12),
        "b": release("2001-01-01", 12, kind="mixed"),
        "c": release("2001-01-01", 12, kind="dor"),
    }
    result, fig = _one_site(tmp_path, releases)
    assert [ax.get_title() for ax in fig.axes] == [
        "Adds alkalinity",
        "Changes alkalinity and DIC",
        "Removes DIC",
    ]
    assert [len({p.get_gid() for p in ax.lines if p.get_gid()}) for ax in fig.axes] == [
        1,
        1,
        1,
    ]
    overview = result.figures["overview"]()
    corners = [ax.texts[-1].get_text() for ax in overview.axes]
    assert corners == ["+Alk", "+Alk ±DIC", "−DIC"]


def test_nothing_runs_out_of_a_figure(tmp_path):
    name = "A site with a name of eighty characters, wide ones: " + "WM" * 14
    long = {
        f"release-{'w' * 110}-{n}": release("2001-01-01", 12, kind="mixed", low=True)
        for n in range(3)
    }
    long["short"] = release("2001-04-01", 12, gap=3, bound=1.0)
    table = write_table(tmp_path / "t.nc", long)
    sites = write_sites(
        tmp_path / "s.yaml", {"name": name, "releases": ["*"], "notes": NOTES}
    )
    result = curves(table, sites, flag_from=0.01, cut_from=0.5)
    for draw in result.figures.values():
        fig = draw()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        box = fig.get_tightbbox(renderer)
        width, height = fig.get_size_inches()
        assert box.x0 >= -0.01 and box.x1 <= width + 0.01
        assert box.y0 >= -0.01 and box.y1 <= height + 0.01
        texts = [*fig.texts, *(t for g in fig.legends for t in g.get_texts())]
        texts += [ax.title for ax in fig.axes if ax.get_title()]
        for text in texts:
            extent = text.get_window_extent(renderer)
            assert extent.x0 >= -1 and extent.x1 <= fig.bbox.width + 1, text
            assert extent.y0 >= -1 and extent.y1 <= fig.bbox.height + 1, text


def test_releases_shown_elsewhere(tmp_path):
    releases = RELEASES | {"far": release("2001-01-01", 6, top=9.0)}
    table = write_table(tmp_path / "t.nc", releases)
    path = tmp_path / "s.yaml"
    sites = {"sites": list(SITES)}
    path.write_text(yaml.safe_dump(sites | {"elsewhere": ["f*", "gone"]}))
    result = curves(table, path)
    record = result.records[-1]
    assert (record.id, record.level, record.value) == (
        "cdr.curves.(elsewhere)",
        "info",
        1,
    )
    assert "1 release(s) shown on another page: far; no release matches gone" in (
        record.message
    )
    assert len(result.records) == 3
    assert result.table.set_index("release").loc["far", "site"] == "(elsewhere)"
    fig = result.figures["site-01-North-1"]()
    assert fig.axes[0].get_ylim()[1] < 2  # not in the shared axes
    assert (
        "every release with a curve or area has numbers for 12 months"
        in result.records[0].message
    )
    assert not _lines(fig, "far")
    path.write_text(yaml.safe_dump(sites))
    found = curves(table, path).records
    assert [r.quantity for r in found] == ["North $1", "South", "(unassigned)"]


def test_a_title_of_many_words_ends_inside_the_text_margin(tmp_path):
    table = write_table(tmp_path / "t.nc", {"a": release("2001-01-01", 12)})
    words = ("WM", "MW", "W", "mm", "wide", "a")
    for n in range(20, 140, 3):
        name = " ".join(words[(n + i) % len(words)] for i in range(n))[:n]
        sites = write_sites(tmp_path / "s.yaml", {"name": name, "releases": ["a"]})
        figures = curves(table, sites).figures
        fig = next(draw for key, draw in figures.items() if key != "overview")()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        margin = (fig.get_figwidth() - 0.2) * fig.dpi
        for text in fig.texts:
            if text.get_fontweight() == "bold":
                assert text.get_window_extent(renderer).x1 <= margin, (n, text)


def test_the_upper_edge_of_a_second_release_has_its_line_style(tmp_path):
    releases = {n: release("2001-01-01", 12, bound=0.1) for n in ("a", "b")}
    _, fig = _one_site(tmp_path, releases, flag_from=0.05)
    tops = {p.get_gid(): p for p in fig.axes[0].lines if p.get_gid()}
    assert _lines(fig, "b")[0].get_linestyle() != "-"
    for name in releases:
        line = _lines(fig, name)[0]
        assert tops[f"top:{name}"].get_linestyle() == line.get_linestyle()


def _marked(fig, month):
    """Return the x of the markers of the release that began in ``month``."""
    marker = _MARKERS[month - 1]
    return [
        float(x)
        for p in fig.axes[0].lines
        if p.get_marker() == marker and p.get_linestyle() == "None"
        for x in p.get_xdata()
    ]


@pytest.mark.parametrize("months", [1, 3])
def test_a_line_cut_early_keeps_its_first_and_last_marker(tmp_path, months):
    bound = np.zeros(MONTHS)
    bound[3 + months :] = 1.0  # April: its rows begin at the fourth
    one = release("2001-04-01", 24) | {"bound": bound}
    result, fig = _one_site(tmp_path, {"a": one}, cut_from=0.5)
    x = result.table.set_index("release").loc["a"]
    assert x["months_drawn"] == months
    (bar,) = [p for p in fig.axes[0].lines if p.get_gid() == "cut:a"]
    at = _marked(fig, 4)
    assert len(at) == min(months, 2)
    assert at[0] < 1.1 and at[-1] == pytest.approx(bar.get_xdata()[0])


@pytest.mark.parametrize(("first", "months"), [(0, 0), (1, 1)])
def test_the_legend_of_a_cut_in_the_first_and_in_the_second_month(
    tmp_path, first, months
):
    bound = np.zeros(MONTHS)
    bound[first:] = 1.0
    one = release("2001-01-01", 12) | {"bound": bound}
    result, fig = _one_site(tmp_path, {"a": one}, cut_from=0.5)
    (bar,) = [p for p in fig.axes[0].lines if p.get_gid() == "cut:a"]
    assert bar.get_xdata()[0] < 1.1
    for drawn in (fig, result.figures["overview"]()):
        said = [t.get_text() for t in drawn.legends[0].get_texts()]
        later = "cut: from the next month on the bound is 0.5 or more"
        assert (later in said) == bool(months)
        assert ("cut in its first month" in said) == (not months)


def _drawn(fig):
    """Return every line and area of a figure: what it is, how it looks and where."""

    def look(p):
        return p.get_color(), p.get_linestyle(), p.get_linewidth(), p.get_marker()

    lines = [
        (p.get_gid(), look(p), p.get_xydata().tolist())
        for ax in fig.axes
        for p in ax.lines
    ]
    areas = [
        (c.get_label(), c.get_facecolor().tolist(), c.get_paths()[0].vertices.tolist())
        for ax in fig.axes
        for c in ax.collections
    ]
    return lines, areas


def test_the_edge_after_a_cut_is_all_that_the_option_adds(tmp_path, page):
    table, sites = tmp_path / "t.nc", tmp_path / "sites.yaml"
    thresholds = {"flag_from": 0.01, "cut_from": 0.05}
    edged = curves(table, sites, **thresholds, edge_after_cut=True)
    assert edged.records == page.records
    pd.testing.assert_frame_equal(edged.table, page.table)
    before, after = _figures(page), _figures(edged)
    x, y, rows = _expected("n-apr")  # the one release that is cut, after 18 months
    r = RELEASES["n-apr"]
    last = np.flatnonzero(np.isfinite(r["efficiency"]))[-1]
    rest = np.arange(rows[-1], last + 1)  # from the last month of the line
    for name, fig in after.items():
        (lines, areas), (old_lines, old_areas) = _drawn(fig), _drawn(before[name])
        assert areas == old_areas
        added = [line for line in lines if line[0] == "bottom:n-apr"]
        assert [line for line in lines if line[0] != "bottom:n-apr"] == old_lines
        assert len(added) == (name != "site-02-South")
        for edge in added:
            np.testing.assert_allclose(
                edge[-1], np.c_[r["days"][rest] / MONTH, r["efficiency"][rest]]
            )
            (top,) = [line for line in lines if line[0] == "top:n-apr"]
            assert edge[1] == top[1]  # one look


@pytest.mark.parametrize(("first", "kind"), [(0, "oae"), (1, "oae"), (11, "dor")])
def test_the_edge_begins_where_the_line_ends(tmp_path, first, kind):
    bound = np.zeros(MONTHS)
    bound[first:] = 1.0
    one = release("2001-01-01", 12, kind=kind) | {"bound": bound}
    result, fig = _one_site(tmp_path, {"a": one}, cut_from=0.5, edge_after_cut=True)
    edges = {p.get_gid(): p.get_xydata() for p in fig.axes[0].lines if p.get_gid()}
    start = max(first - 1, 0)
    x = one["days"][start:12] / MONTH
    y = one["efficiency"][start:12]
    np.testing.assert_allclose(edges["bottom:a"], np.c_[x, y])
    np.testing.assert_allclose(edges["top:a"], np.c_[x, y + bound[start:12]])
    assert ("curve:a" in edges) == (first > 0)
    for drawn in (fig, result.figures["overview"]()):
        said = [" ".join(t.get_text().split()) for t in drawn.legends[0].get_texts()]
        later = (
            "from the next month on the bound is 0.5 or more: only the band is drawn, "
            "from the uptake inside the domain to that plus the bound"
        )
        at_once = (
            "the bound is 0.5 or more from the first month: only the band is drawn"
        )
        assert [t for t in said if "bound is" in t] == [later if first else at_once]
        assert not any("cut" in t for t in said)


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_a_wrong_edge_after_cut_raises(value):
    with pytest.raises(ValueError, match="edge_after_cut: give true or false"):
        curves("t.nc", "s.yaml", cut_from=0.1, edge_after_cut=value)


def test_an_edge_after_no_cut_raises():
    with pytest.raises(ValueError, match="edge_after_cut: give cut_from too"):
        curves("t.nc", "s.yaml", flag_from=0.1, edge_after_cut=True)


@pytest.mark.parametrize("first", [0, 6])
def test_the_legend_is_as_wide_with_the_edges_as_without(tmp_path, first):
    bound = np.zeros(MONTHS)
    bound[first:] = 1.0
    one = release("2001-01-01", 12) | {"bound": bound}
    names = [f"nnnn{n}" for n in range(4)]  # names that leave two columns little room
    plain, _ = _one_site(tmp_path, dict.fromkeys(names, one), cut_from=0.5)
    edged = curves(
        tmp_path / "t.nc", tmp_path / "s.yaml", cut_from=0.5, edge_after_cut=True
    )
    for name, draw in plain.figures.items():
        for dpi in (72, 110, 200):
            widths = []
            for fig in (draw(), edged.figures[name]()):
                fig.set_dpi(dpi)
                box = fig.legends[0].get_window_extent(
                    FigureCanvasAgg(fig).get_renderer()
                )
                widths.append(box.width / dpi)
            assert widths[1] <= widths[0] + 0.01, (name, dpi)


@pytest.mark.parametrize(("at", "before"), [(12, 0), (11, 1)])
def test_a_cut_at_the_dashed_line_is_not_before_it(tmp_path, at, before):
    bound = np.zeros(MONTHS)
    bound[at:] = 1.0
    releases = {
        "a": release("2001-01-01", 24) | {"bound": bound},
        "b": release("2001-01-01", 12),
    }
    result, _ = _one_site(tmp_path, releases, cut_from=0.5)
    (record,) = result.records
    assert f"{before} curve(s) of the page are cut before that" in record.message


def test_a_release_without_numbers_is_counted_in_its_panel_s_tag(tmp_path):
    releases = {n: release("2001-01-01", 12) for n in ("a", "b", "c")}
    releases["d"] = release("2001-04-01", 12, gap=0)
    releases["e"] = release("2001-04-01", 12, kind="dor")
    result, fig = _one_site(tmp_path, releases)
    said = "every release with a curve or area has numbers for 12 months"
    assert said in result.records[0].message
    assert said in [t.get_text() for t in fig.legends[0].get_texts()]
    overview = result.figures["overview"]()
    tags = [ax.texts[-1].get_text().replace("\n", " ") for ax in overview.axes]
    assert tags == ["+Alk, 3 of 4", "−DIC"]
    # its white box hides no curve and no area; the dashed line and the grid it may
    for ax in overview.axes:
        drawn = [a.get_zorder() for a in (*ax.lines, *ax.collections)]
        assert ax.texts[-1].get_zorder() < min(z for z in drawn if z)


def test_two_releases_of_one_name_in_a_table_are_refused(tmp_path):
    table = write_table(tmp_path / "t.nc", {n: RELEASES["n-jan"] for n in "ab"})
    with xr.open_dataset(table, decode_cf=False) as ds:
        same = ds.load().assign_coords(release=np.array(["a", "a"], dtype=object))
    same.to_netcdf(table)
    sites = write_sites(tmp_path / "s.yaml", {"name": "A", "releases": ["*"]})
    with pytest.raises(ValueError, match="more than one release named a"):
        curves(table, sites)
