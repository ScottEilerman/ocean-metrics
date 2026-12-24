"""Tests of a release forcing file against its table (ocean_metrics.release_table).

The grid, the file and the table are made by hand. The run is 2012-01-01 to
2012-01-11 with a step of 6 h. Releases A and C are OAE, B and D are DOR, so their
tracers are CDR_OAE_ALK1, CDR_DOR_DIC1, CDR_OAE_ALK2 and CDR_DOR_DIC2.
"""

import json
import math
from datetime import date, datetime

import numpy as np
import pytest
import xarray as xr
import yaml

from ocean_metrics.release_table import compare
from ocean_metrics.suites import run_suite

DT = 21600.0
RUN = ("2012-01-01", "2012-01-11")
LON = np.arange(8) * 0.01
LAT = (np.arange(7) - 3) * 0.01
TRACERS = [
    "temp",
    "salt",
    "CDR_OAE_ALK1",
    "CDR_OAE_DIC1",
    "CDR_OAE_ALK2",
    "CDR_OAE_DIC2",
    "CDR_DOR_DIC1",
    "CDR_DOR_DIC2",
]
COLUMNS = ["name", "kind", "lat", "lon", "depth", "hsc", "vsc", "start", "end"]
COLUMNS += ["rate", "amount", "run", "class"]
WHATS = ["distance", "hsc", "vsc", "depth", "amount", "rate", "other_tracers"]
WHATS += ["start", "end", "nearest_cell", "land_share", "radius", "center_wet"]
# 100 meq/s for 3 days; 10 mmol/s for 4; 50 meq/s for 4; 20 mmol/s for 4
TOTALS = {"A": 25_920_000, "B": 3_456_000, "C": 17_280_000, "D": 6_912_000}


def day(d, hour=0):
    return datetime(2012, 1, d, hour)


def table_rows():
    def row(name, kind, lat, lon, start, end, rate="", amount="", group="x"):
        return dict(
            zip(
                COLUMNS,
                [name, kind, lat, lon, 5, 1500, 2, start, end, rate, amount, 1, group],
            )
        )

    return [
        row("A", "oae", -0.01, 0.01, "2012-01-02", "2012-01-05", rate=100),
        row("B", "dor", 0.01, 0.01, "2012-01-03", "2012-01-07", amount=3_456_000),
        row("C", "oae", -0.01, 0.02, "2012-01-04", "2012-01-08", rate=50, group="y"),
        row("D", "DOR", 0.01, 0.02, "2012-01-05", "2012-01-09", rate=20, group="y"),
    ]


def releases():
    """What the file holds: its own literal numbers, not read from the table."""

    def one(name, lat, lon, tracer, start, end, flux, hsc=1500.0):
        return dict(
            name=name,
            lat=lat,
            lon=lon,
            dep=5.0,
            hsc=hsc,
            vsc=2.0,
            flux=[(tracer, start, end, flux)],
        )

    return [
        one("A", -0.01, 0.01, "CDR_OAE_ALK1", day(2), day(5), 100.0),
        one("B", 0.01, 0.01, "CDR_DOR_DIC1", day(3), day(7), -10.0),
        one("C", -0.01, 0.02, "CDR_OAE_ALK2", day(4), day(8), 50.0),
        one("D", 0.01, 0.02, "CDR_DOR_DIC2", day(5), day(9), -20.0),
    ]


def write_forcing(path, rel=None, last=11, change=None):
    rel = releases() if rel is None else rel
    times = {day(1), day(last)}
    times |= {t for r in rel for _, a, b, _ in r["flux"] for t in (a, b)}
    times = sorted(times)
    flux = np.zeros((len(times), len(TRACERS), len(rel)))
    for k, r in enumerate(rel):
        for tracer, a, b, value in r["flux"]:
            for i, t in enumerate(times):
                if a <= t < b:
                    flux[i, TRACERS.index(tracer), k] = value
    days = [(t - datetime(2000, 1, 1)).total_seconds() / 86400 for t in times]
    note = {"units": "days", "long_name": "days since 2000-01-01 00:00:00"}
    ds = xr.Dataset(
        {
            "cdr_time": ("time", days, note),
            "cdr_trcflx": (("time", "ntracers", "ncdr"), flux),
            "tracer_name": ("ntracers", TRACERS),
            "release_name": ("ncdr", [r["name"] for r in rel]),
        }
        | {
            f"cdr_{n}": ("ncdr", [float(r[n]) for r in rel])
            for n in ("lon", "lat", "dep", "hsc", "vsc")
        }
    )
    if change:
        ds = change(ds)
    ds.to_netcdf(path)
    return path


def write_grid(path, land_from=6):
    lon, lat = np.meshgrid(LON, LAT)
    mask = np.ones(lon.shape)
    mask[:, land_from:] = 0
    xr.Dataset(
        {
            n: (("eta_rho", "xi_rho"), a)
            for n, a in (("lon_rho", lon), ("lat_rho", lat), ("mask_rho", mask))
        }
    ).to_netcdf(path)
    return path


def write_table(path, rows):
    lines = [",".join(COLUMNS)]
    lines += [",".join(str(r.get(c, "")) for c in COLUMNS) for r in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def case(tmp_path):
    """Return ``run(rows, **options)``: compare a table with the hand-made file."""
    grid = write_grid(tmp_path / "grid.nc")
    forcing = write_forcing(tmp_path / "cdr.nc")
    count = [0]

    def run(rows=None, forcing=forcing, grid=grid, period=RUN, dt=DT, **options):
        count[0] += 1
        rows = table_rows() if rows is None else rows
        table = write_table(tmp_path / f"table{count[0]}.csv", rows)
        return compare(table, forcing, grid, *period, dt, **options)

    return run


def numbers(result):
    """Return ``{(what, release): value}``; a fault is the text ``"fault"``."""
    out = {}
    for r in result.records:
        what = r.id.split(".")[1]
        if r.level == "unevaluated":
            assert r.cause == "fault"
        out[what, r.quantity] = "fault" if r.level == "unevaluated" else r.value
    return out


def changed(base, other):
    keys = base.keys() | other.keys()
    return {
        k
        for k in keys
        if k not in base
        or k not in other
        or (base[k] != other[k] and base[k] != pytest.approx(other[k], abs=1e-9))
    }


def altered(release, /, **values):
    rows = table_rows()
    next(r for r in rows if r["name"] == release).update(values)
    return rows


def test_a_file_that_is_its_table(case):
    result = case()
    out = numbers(result)
    assert len(result.records) == 1 + 4 * len(WHATS)
    assert out["rows", "(all)"] == 0
    for name in "ABCD":
        for what in ("distance", "hsc", "vsc", "depth", "other_tracers", "land_share"):
            assert out[what, name] == pytest.approx(0, abs=1e-9), (what, name)
        assert out["amount", name] == pytest.approx(0, abs=1e-12)
        assert out["start", name] == out["end", name] == 0
        assert out["center_wet", name] == 1
    assert list(result.table["tracer"]) == [
        "CDR_OAE_ALK1",
        "CDR_DOR_DIC1",
        "CDR_OAE_ALK2",
        "CDR_DOR_DIC2",
    ]
    assert result.records[1].where == {"lon": 0.01, "lat": -0.01}
    said = {(r.id, r.quantity): r.message for r in result.records}
    assert f"{TOTALS['D']} mmol" in said["release_table.amount", "D"]
    for name in "ABCD":
        assert out["rate", name] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({"rate": 20 * 1.0001}, {"amount": 1 / 1.0001 - 1, "rate": 1 - 1 / 1.0001}),
        ({"lat": 0.02}, {"distance": math.radians(0.01) * 6.371e6}),
        ({"hsc": 1400}, {"hsc": 100.0}),
        ({"vsc": 3}, {"vsc": -1.0}),
        ({"depth": 4}, {"depth": 1.0}),
        ({"start": "2012-01-06"}, {"start": -86400.0, "amount": 1 / 3}),
        ({"start": "2012-01-04"}, {"start": 86400.0, "amount": -0.2, "rate": 1.0}),
        ({"end": "2012-01-08"}, {"end": 86400.0, "amount": 1 / 3}),
        (
            {"kind": "oae"},
            {
                "amount": -1.0,
                "rate": 1.0,
                "other_tracers": 1.0,
                "start": "fault",
                "end": "fault",
            },
        ),
    ],
)
def test_one_field_is_seen_in_its_record_alone(case, values, expected):
    base, other = numbers(case()), numbers(case(altered("D", **values)))
    assert changed(base, other) == {(what, "D") for what in expected}
    for what, value in expected.items():
        assert other[what, "D"] == (
            value if value == "fault" else pytest.approx(value, rel=1e-6)
        )


def test_two_rows_swapped(case):
    rows = table_rows()
    rows[2], rows[3] = rows[3], rows[2]
    base, other = numbers(case()), numbers(case(rows))
    seen = changed(base, other)
    assert {name for _, name in seen} == {"C", "D", "(all)"}
    for name in "CD":
        assert other["amount", name] == -1
        assert other["distance", name] == pytest.approx(
            math.hypot(math.radians(0.02), 0) * 6.371e6, rel=1e-3
        )
    assert other["rows", "(all)"] == "fault"
    assert "calls this release 'C'" in next(
        r.message
        for r in case(rows).records
        if r.id == "release_table.distance" and r.quantity == "D"
    )


def test_a_row_missing_and_a_row_more(case):
    base = numbers(case())
    fewer = numbers(case(table_rows()[:3]))
    assert changed(base, fewer) == {("rows", "(all)")} | {(w, "D") for w in WHATS}
    assert fewer["rows", "(all)"] == 1
    extra = table_rows()[0] | {"name": "E"}
    more = numbers(case([*table_rows(), extra]))
    assert changed(base, more) == {("rows", "(all)")} | {(w, "E") for w in WHATS}
    assert more["rows", "(all)"] == -1
    assert {more[w, "E"] for w in WHATS} == {"fault"}


def test_a_row_missing_in_the_middle_is_a_fault(case):
    rows = table_rows()
    del rows[1]
    out = numbers(case(rows))
    assert out["rows", "(all)"] == "fault"
    assert out["amount", "A"] == 0
    assert out["amount", "C"] != 0


@pytest.mark.parametrize(
    ("hour", "start", "amount"),
    [
        (2, -7200.0, 72 / 70 - 1),  # before the middle of the step at 0 h
        (4, 7200.0, 66 / 68 - 1),  # after it: the step at 6 h is the first
        (3, 10800.0, 66 / 69 - 1),  # at the middle: the record before is kept
    ],
)
def test_a_start_inside_a_step(case, tmp_path, hour, start, amount):
    rel = releases()
    rel[0]["flux"] = [("CDR_OAE_ALK1", day(2, hour), day(5), 100.0)]
    forcing = write_forcing(tmp_path / "inside.nc", rel)
    out = numbers(case(altered("A", start=f"2012-01-02T{hour:02}:00"), forcing=forcing))
    assert out["start", "A"] == start
    assert out["amount", "A"] == pytest.approx(amount)
    assert out["end", "A"] == 0
    assert out["rate", "A"] == 0


def test_an_interpolated_reading_is_not_made(case, tmp_path):
    """A record is held until the next: a later one does not reach back."""
    rel = releases()
    rel[0]["flux"] = [
        ("CDR_OAE_ALK1", day(2), day(3), 100.0),
        ("CDR_OAE_ALK1", day(3), day(5), 200.0),
    ]
    out = numbers(case(forcing=write_forcing(tmp_path / "two.nc", rel)))
    assert out["amount", "A"] == pytest.approx(5 / 3 - 1)
    assert out["rate", "A"] == pytest.approx(1)


def test_records_that_stop_before_the_run_ends(case, tmp_path):
    forcing = write_forcing(tmp_path / "short.nc", last=9)
    result = case(forcing=forcing)
    out = numbers(result)
    assert {out[w, n] for w in WHATS for n in "ABCD"} == {"fault"}
    assert "do not cover the run" in result.records[1].message
    assert out["rows", "(all)"] == 0


def test_a_release_outside_the_run_is_judged_as_it_is(case):
    result = case(period=("2012-01-03", "2012-01-08"))
    out = numbers(result)
    assert out["amount", "A"] == pytest.approx(-1 / 3)
    assert out["start", "A"] == 86400
    assert out["amount", "D"] == pytest.approx(-1 / 4)
    assert out["end", "D"] == -86400
    assert out["rate", "A"] == out["rate", "D"] == 0
    said = {(r.id, r.quantity): r.message for r in result.records}
    assert "starts before the run" in said["release_table.amount", "A"]
    assert "ends after the run" in said["release_table.amount", "D"]


@pytest.mark.parametrize("how", ["dropped", "renamed"])
def test_a_release_that_the_file_has_not(case, tmp_path, how):
    rel = releases()
    if how == "dropped":
        del rel[1]
    else:
        rel[1]["name"] = "Z"
    result = case(forcing=write_forcing(tmp_path / "f.nc", rel))
    out = numbers(result)
    assert {out[w, "B"] for w in WHATS} == {"fault"}
    assert out["amount", "A"] == 0
    assert out["rows", "(all)"] == "fault"
    said = next(r.message for r in result.records if r.quantity == "B")
    assert "no release of the name 'B'" in said
    assert f"calls one '{'C' if how == 'dropped' else 'Z'}'" in said


def test_rows_names_the_release_without_a_row(case):
    rows = table_rows()
    del rows[1]
    assert "without a row: ['B']" in case(rows).records[0].message


def footprint_by_hand(lat0, lon0, hsc, land_from):
    total = land = wet = square = 0.0
    for lat in LAT[1:-1]:
        for i, lon in enumerate(LON[1:-1], start=1):
            p0, p = math.radians(lat0), math.radians(lat)
            cos = math.sin(p0) * math.sin(p) + math.cos(p0) * math.cos(p) * math.cos(
                math.radians(lon - lon0)
            )
            d = 6.371e6 * math.acos(min(1.0, cos))
            frac = math.exp(-((d / hsc) ** 2))
            if frac <= 1e-3:
                continue
            total += frac
            if i >= land_from:
                land += frac
            else:
                wet += frac
                square += frac * d * d
    return 100 * land / total, math.sqrt(square / wet)


def test_a_release_at_the_coast(case, tmp_path):
    rel = releases()
    rel[3]["lon"] = 0.052
    out = case(altered("D", lon=0.052), forcing=write_forcing(tmp_path / "c.nc", rel))
    share, rms = footprint_by_hand(0.01, 0.052, 1500.0, land_from=6)
    got = numbers(out)
    assert 5 < share < 50
    assert got["land_share", "D"] == pytest.approx(share, rel=1e-6)
    assert got["radius", "D"] == pytest.approx(rms / 1500, rel=1e-6)
    assert out.table.loc["D", "radius_km"] == pytest.approx(rms / 1000, rel=1e-6)
    assert got["center_wet", "D"] == 1


@pytest.mark.parametrize(("lon", "wet"), [(0.02, 1), (0.06, 0)])
@pytest.mark.filterwarnings("error::RuntimeWarning")  # no division by hsc
def test_a_point_release(case, tmp_path, lon, wet):
    rel = releases()
    rel[3].update(lon=lon, hsc=0.0)
    result = case(
        altered("D", lon=lon, hsc=0), forcing=write_forcing(tmp_path / "p.nc", rel)
    )
    got = numbers(result)
    assert got["center_wet", "D"] == wet
    assert got["land_share", "D"] == 100 * (1 - wet)
    radius = next(
        r for r in result.records if r.id.endswith("radius") and r.quantity == "D"
    )
    assert (radius.level, radius.value) == ("info", None)


def test_a_footprint_all_on_land(case, tmp_path):
    rel = releases()
    rel[3].update(lon=0.06, hsc=300.0)
    got = numbers(case(forcing=write_forcing(tmp_path / "l.nc", rel)))
    assert got["land_share", "D"] == 100
    assert got["radius", "D"] == "fault"
    assert got["center_wet", "D"] == 0


def test_a_scale_smaller_than_a_cell_takes_the_nearest(case, tmp_path):
    rel = releases()
    rel[3].update(lon=0.021, hsc=10.0)
    got = numbers(case(forcing=write_forcing(tmp_path / "t.nc", rel)))
    assert got["land_share", "D"] == 0
    assert got["radius", "D"] == pytest.approx(math.radians(0.001) * 637100, rel=1e-4)


def test_where_picks_a_run(case):
    other = [r | {"run": 2, "name": f"other{i}"} for i, r in enumerate(table_rows())]
    rows = [other[0], *table_rows(), other[1]]
    out = numbers(case(rows, where={"run": 1}))
    assert out == numbers(case())
    assert numbers(case(rows, where={"run": 3})) == {("rows", "(all)"): "fault"}


def test_group_ends_the_ids_and_two_limits_judge(case):
    from ocean_metrics.checks import judge
    from ocean_metrics.limits import Limits

    limits = Limits(
        checks={
            f"release_table.amount.{g}": {
                "stop": {"below": -t, "above": t},
                "basis": "made up",
            }
            for g, t in (("x", 1e-5), ("y", 1e-2))
        }
    )
    rows = table_rows()
    rows[1]["amount"] = 3_456_000 * 1.001
    rows[3]["rate"] = 20 * 1.001
    result = case(rows, group="class")
    levels = {
        (r.id, r.quantity): judge(r, limits).level
        for r in result.records
        if r.id.startswith("release_table.amount")
    }
    assert levels == {
        ("release_table.amount.x", "A"): "pass",
        ("release_table.amount.x", "B"): "stop",
        ("release_table.amount.y", "C"): "pass",
        ("release_table.amount.y", "D"): "pass",
    }
    assert result.records[0].id == "release_table.rows"
    odd = numbers(case(altered("A", **{"class": "a b"}), group="class"))
    assert odd["amount", "A"] == "fault"
    assert odd["amount", "B"] == 0


@pytest.mark.parametrize(
    "values",
    [
        {"hsc": ""},
        {"lat": "north"},
        {"lon": "nan"},
        {"depth": -1},
        {"start": "1/2/2012"},
        {"end": "2012-01-02"},
        {"rate": ""},
        {"amount": 5},
        {"rate": -100},
        {"kind": "both"},
    ],
)
def test_an_odd_row_takes_away_only_its_own_records(case, values):
    base, other = numbers(case()), numbers(case(altered("A", **values)))
    assert changed(base, other) == {(w, "A") for w in WHATS}
    assert {other[w, "A"] for w in WHATS} == {"fault"}


def test_an_unknown_kind_that_the_file_cannot_number(case, tmp_path):
    rel = releases()
    rel[1]["flux"] = []
    forcing = write_forcing(tmp_path / "n.nc", rel)
    out = numbers(case(altered("B", kind="x"), forcing=forcing))
    assert out["amount", "A"] == 0
    assert out["amount", "C"] == out["amount", "D"] == "fault"
    assert out["distance", "D"] == 0


def test_two_rows_of_one_name(case):
    out = numbers(case(altered("B", name="A")))
    assert {out[w, "A"] for w in WHATS} == {"fault"}
    assert out["amount", "C"] == 0


def test_a_value_that_is_not_finite(case, tmp_path):
    def spoil(ds):
        ds["cdr_trcflx"][3, 2, 0] = np.nan
        ds["cdr_vsc"][1] = np.inf
        return ds

    out = numbers(case(forcing=write_forcing(tmp_path / "nan.nc", change=spoil)))
    base = numbers(case())
    tracers = ("amount", "rate", "other_tracers", "start", "end")
    assert changed(base, out) == {(w, "A") for w in tracers} | {("vsc", "B")}
    assert {out[k] for k in changed(base, out)} == {"fault"}


def test_a_flux_in_another_tracer(case, tmp_path):
    rel = releases()
    rel[0]["flux"].append(("CDR_OAE_DIC1", day(2), day(3), -5.0))
    rel[0]["flux"].append(("CDR_OAE_DIC1", day(3), day(4), 5.0))
    out = numbers(case(forcing=write_forcing(tmp_path / "o.nc", rel)))
    assert out["other_tracers", "A"] == pytest.approx(5 * 2 * 86400 / TOTALS["A"])
    assert out["amount", "A"] == 0


def test_without_a_grid_the_rest_is_judged(case, tmp_path):
    result = case(grid=tmp_path / "none.nc")
    out = numbers(result)
    footprint = ("nearest_cell", "land_share", "radius", "center_wet")
    assert {out[w, n] for w in footprint for n in "ABCD"} == {"fault"}
    assert out["amount", "D"] == 0
    assert "grid file" in result.records[0].message


def cut(path):
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    return path


@pytest.mark.parametrize(
    "spoil",
    [
        lambda p: p.with_name("none.nc"),
        cut,
        lambda p: (p.write_bytes(b""), p)[1],
        lambda p: write_forcing(p, change=lambda d: d.drop_vars("cdr_hsc")),
        lambda p: write_forcing(p, change=lambda d: d.drop_vars("tracer_name")),
        lambda p: write_forcing(p, change=lambda d: d.transpose("ncdr", ...)),
        lambda p: write_forcing(p, change=lambda d: d.isel(time=slice(None, None, -1))),
        lambda p: write_forcing(
            p,
            change=lambda d: d.assign(
                tracer_name=("ntracers", [*TRACERS[:2], *TRACERS[3:1:-1], *TRACERS[4:]])
            ),
        ),
    ],
)
def test_a_forcing_file_that_cannot_be_used(case, tmp_path, spoil):
    forcing = spoil(write_forcing(tmp_path / "bad.nc"))
    out = numbers(case(forcing=forcing))
    assert set(out.values()) == {"fault"}
    assert len(out) == 1 + 4 * len(WHATS)


@pytest.mark.parametrize(
    "text",
    [
        None,  # no file
        "",
        "name,kind\nA,oae\n",
        ",".join(COLUMNS) + "\n",
        ",".join(COLUMNS) + "\nA,oae\n",
    ],
)
def test_a_table_that_cannot_be_used(tmp_path, text):
    table = tmp_path / "t.csv"
    if text is not None:
        table.write_text(text)
    grid = write_grid(tmp_path / "grid.nc")
    forcing = write_forcing(tmp_path / "cdr.nc")
    result = compare(table, forcing, grid, *RUN, DT)
    assert numbers(result) == {("rows", "(all)"): "fault"}
    assert result.table is None


@pytest.mark.parametrize(
    "options",
    [
        {"dt": 0},
        {"dt": float("nan")},
        {"dt": 7000},
        {"period": ("2012-01-11", "2012-01-01")},
        {"period": ("2012-01-01", "soon")},
        {"where": "run"},
        {"group": 3},
        {"reference_date": "soon"},
        {"reference_date": "2000-01-01T12:00"},
        {"reference_date": 2000},
    ],
)
def test_wrong_arguments_raise(case, options):
    with pytest.raises(ValueError):
        case(**options)


@pytest.mark.parametrize(("rate", "verdict"), [(20, "pass"), (20.02, "stop")])
def test_as_a_suite_page(tmp_path, rate, verdict):
    args = {
        "table": str(write_table(tmp_path / "t.csv", altered("D", rate=rate))),
        "forcing": str(write_forcing(tmp_path / "cdr.nc")),
        "grid": str(write_grid(tmp_path / "grid.nc")),
        "start": date(2012, 1, 1),
        "end": "2012-01-11 00:00",
        "time_step": 21600,
    }
    rules = {w: {"above": 1e-4, "below": -1e-4} for w in WHATS}
    rules["rows"] = {"above": 0, "below": 0}
    rules["nearest_cell"] = {"above": 1200}
    rules["land_share"] = {"above": 10}
    rules["radius"] = {"above": 2}
    rules["center_wet"] = {"below": 1}
    checks = {
        f"release_table.{w}": {"stop": rule, "basis": "made up"}
        for w, rule in rules.items()
    }
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": checks}))
    call = "ocean_metrics.release_table:compare"
    page = {"title": "Releases", "check": {"call": call, "args": args}}
    doc = {"name": "rel", "output_dir": str(tmp_path / "out"), "limits": "limits.yaml"}
    suite = tmp_path / "suite.yaml"
    suite.write_text(yaml.safe_dump(doc | {"pages": [page]}))
    result = run_suite(suite)
    assert result.verdict == verdict
    records = json.loads(result.checks_file.read_text())["checks"]
    assert len(records) == 1 + 4 * len(WHATS)
    stopped = [(r["id"], r["quantity"]) for r in records if r["level"] == "stop"]
    both = [("release_table.amount", "D"), ("release_table.rate", "D")]
    assert stopped == ([] if verdict == "pass" else both)


def spoil_grid(change):
    def spoil(path):
        with xr.open_dataset(path) as ds:
            new = change(ds.load())
        new.to_netcdf(path)
        return path

    return spoil


def put(name, value):
    def change(ds):
        ds[name][2, 2] = value
        return ds

    return change


@pytest.mark.parametrize(
    "spoil",
    [
        cut,
        spoil_grid(lambda d: d.drop_vars("mask_rho")),
        spoil_grid(put("mask_rho", 2)),
        spoil_grid(put("lon_rho", np.nan)),
        spoil_grid(lambda d: d.isel(eta_rho=slice(0, 2))),
    ],
)
def test_a_grid_that_cannot_be_used(case, tmp_path, spoil):
    out = numbers(case(grid=spoil(write_grid(tmp_path / "bad_grid.nc"))))
    footprint = ("nearest_cell", "land_share", "radius", "center_wet")
    assert {k for k, v in out.items() if v == "fault"} == {
        (w, n) for w in footprint for n in "ABCD"
    }


def set_value(name, index, value):
    def change(ds):
        ds[name][index] = value
        return ds

    return change


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.drop_vars("release_name").assign(release_name=("other", ["A"])),
        lambda d: d.assign(cdr_time=("time", d["cdr_time"].values)),  # no date
        set_value("cdr_time", 2, np.nan),
        lambda d: d.assign(cdr_hsc=("other", d["cdr_hsc"].values)),
    ],
)
def test_a_forcing_file_with_a_part_that_does_not_fit(case, tmp_path, change):
    forcing = write_forcing(tmp_path / "bad.nc", change=change)
    assert set(numbers(case(forcing=forcing)).values()) == {"fault"}


def test_a_file_with_no_release_names_is_judged(case, tmp_path):
    forcing = write_forcing(
        tmp_path / "nameless.nc", change=lambda d: d.drop_vars("release_name")
    )
    assert numbers(case(forcing=forcing)) == numbers(case())


@pytest.mark.parametrize(("name", "value"), [("hsc", -1.0), ("lat", np.nan)])
def test_a_position_or_scale_of_the_file_that_cannot_be_used(
    case, tmp_path, name, value
):
    forcing = write_forcing(
        tmp_path / "v.nc", change=set_value(f"cdr_{name}", 3, value)
    )
    out = numbers(case(forcing=forcing))
    faults = {w for w in WHATS if out[w, "D"] == "fault"}
    expected = {"nearest_cell", "land_share", "radius", "center_wet"}
    if name == "lat":
        assert faults == expected | {"distance"}
    else:
        assert faults == expected
        assert out["hsc", "D"] == -1501


def table_text(tmp_path, edit, **options):
    table = write_table(tmp_path / "t.csv", table_rows())
    table.write_text("\n".join(edit(table.read_text().splitlines())) + "\n")
    grid = write_grid(tmp_path / "grid.nc")
    forcing = write_forcing(tmp_path / "cdr.nc")
    return numbers(compare(table, forcing, grid, *RUN, DT, **options))


@pytest.mark.parametrize(
    ("edit", "options"),
    [
        (lambda t: [t[0] + ",name", *(line + ",z" for line in t[1:])], {}),
        (lambda t: [t[0] + ",", t[1] + ",5", *(line + "," for line in t[2:])], {}),
        (lambda t: [t[0], t[1] + ",5", *t[2:]], {}),
        (lambda t: [t[0].replace("vsc", "x"), *t[1:]], {}),
        (lambda t: t, {"where": {"nothing": 1}}),
        (lambda t: t, {"group": "nothing"}),
        (lambda t: t, {"where": {"rate": 100}}),  # blank in one row
    ],
)
def test_a_table_that_is_refused(tmp_path, edit, options):
    assert table_text(tmp_path, edit, **options) == {("rows", "(all)"): "fault"}


def test_a_table_from_a_spreadsheet(tmp_path):
    def edit(lines):
        return ["\ufeff" + lines[0], "", *lines[1:], "," * (len(COLUMNS) - 1)]

    out = table_text(tmp_path, edit, where={"run": 1.0})
    assert out["rows", "(all)"] == 0
    assert out["amount", "D"] == 0


def test_a_cdr_time_with_a_unit_and_no_date(case, tmp_path):
    def undated(ds):
        ds["cdr_time"].attrs = {"units": "days"}
        return ds

    result = case(forcing=write_forcing(tmp_path / "u.nc", change=undated))
    assert set(numbers(result).values()) == {"fault"}
    assert "a date to count from" in result.records[0].message


def test_a_first_record_time_that_is_not_finite(case, tmp_path):
    forcing = write_forcing(
        tmp_path / "first.nc", change=set_value("cdr_time", 0, np.nan)
    )
    result = case(forcing=forcing)
    assert set(numbers(result).values()) == {"fault"}
    assert "not finite" in result.records[0].message


def test_a_record_that_no_step_takes(case, tmp_path):
    """04:00 to 05:00 holds no middle of a step (03:00, 09:00)."""
    rel = releases()
    rel[0]["flux"].append(("CDR_OAE_ALK1", day(1, 4), day(1, 5), 999.0))
    rel[0]["flux"].append(("CDR_OAE_ALK1", day(3, 4), day(3, 5), 999.0))
    out = numbers(case(forcing=write_forcing(tmp_path / "pulse.nc", rel)))
    assert out["start", "A"] == 0
    assert out["amount", "A"] == 0
    assert out["rate", "A"] == 0


def test_a_time_with_a_time_zone(case):
    out = numbers(case(altered("A", start="2012-01-02T00:00+01:00")))
    assert {out[w, "A"] for w in WHATS} == {"fault"}
    assert out["amount", "B"] == 0
    with pytest.raises(ValueError, match="time zone"):
        case(period=("2012-01-01T00:00+00:00", "2012-01-11"))


def test_a_rate_right_in_total_and_wrong_in_time(case, tmp_path):
    rel = releases()
    rel[0]["flux"] = [
        ("CDR_OAE_ALK1", day(2), day(3, 12), 50.0),
        ("CDR_OAE_ALK1", day(3, 12), day(5), 150.0),
    ]
    base = numbers(case())
    out = numbers(case(forcing=write_forcing(tmp_path / "time.nc", rel)))
    assert changed(base, out) == {("rate", "A")}
    assert out["rate", "A"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("values", "period"),
    [
        ({"start": "2012-01-02T04:00", "end": "2012-01-02T05:00"}, RUN),
        ({}, ("2012-01-01", "2012-01-02")),  # the release is after the run
    ],
)
def test_a_release_with_no_step_inside_its_dates(case, values, period):
    result = case(altered("A", **values), period=period)
    assert numbers(result)["rate", "A"] == "fault"
    said = {(r.id, r.quantity): r.message for r in result.records}
    assert "inside the dates" in said["release_table.rate", "A"]


def test_a_center_far_outside_the_grid(case, tmp_path):
    grid = write_grid(tmp_path / "wet.nc", land_from=8)
    far = 0.06 + 9.0  # the last interior column is at 0.06: 1,000 km to the east
    rel = releases()
    rel[3].update(lon=far, hsc=0.0)
    rows = altered("D", lon=far, hsc=0)
    out = numbers(
        case(rows, forcing=write_forcing(tmp_path / "far.nc", rel), grid=grid)
    )
    base = numbers(case(grid=grid))
    assert out["nearest_cell", "D"] == pytest.approx(
        math.radians(9) * 6.371e6, rel=1e-4
    )
    assert base["nearest_cell", "D"] == pytest.approx(0, abs=1e-6)
    assert out["distance", "D"] == out["land_share", "D"] == 0
    assert out["center_wet", "D"] == 1


def test_a_cdr_time_in_hours(case, tmp_path):
    def hours(ds):
        ds["cdr_time"] = ds["cdr_time"] * 24
        ds["cdr_time"].attrs = {
            "units": "hours",
            "long_name": "hours since 2000-01-01 00:00:00",
        }
        return ds

    result = case(forcing=write_forcing(tmp_path / "h.nc", change=hours))
    assert set(numbers(result).values()) == {"fault"}
    assert "reads it as days" in result.records[0].message


def test_a_file_that_counts_from_another_date(case, tmp_path):
    def from_1999(ds):
        note = {"units": "days", "long_name": "days since 1999-12-31 00:00:00"}
        ds["cdr_time"] = ("time", ds["cdr_time"].values + 1, note)
        return ds

    forcing = write_forcing(tmp_path / "y.nc", change=from_1999)
    base = numbers(case())
    assert numbers(case(forcing=forcing)) == base
    assert numbers(case(forcing=forcing, reference_date="1999-12-31")) == base
    result = case(forcing=forcing, reference_date=date(2000, 1, 1))
    assert set(numbers(result).values()) == {"fault"}
    said = result.records[0].message
    assert "1999-12-31" in said and "2000-01-01" in said


def test_a_group_with_no_limit_is_unevaluated(tmp_path):
    args = {
        "table": str(write_table(tmp_path / "t.csv", table_rows())),
        "forcing": str(write_forcing(tmp_path / "cdr.nc")),
        "grid": str(write_grid(tmp_path / "grid.nc")),
        "start": RUN[0],
        "end": RUN[1],
        "time_step": 21600,
        "group": "class",
    }
    wide = {"stop": {"above": 1e9, "below": -1e9}, "basis": "made up"}
    checks = {f"release_table.{w}.x": wide for w in WHATS}
    checks["release_table.rows"] = wide
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": checks}))
    call = "ocean_metrics.release_table:compare"
    page = {"title": "Releases", "check": {"call": call, "args": args}}
    doc = {"name": "rel", "output_dir": str(tmp_path / "out"), "limits": "limits.yaml"}
    suite = tmp_path / "suite.yaml"
    suite.write_text(yaml.safe_dump(doc | {"pages": [page]}))
    assert run_suite(suite).verdict == "unevaluated"


def test_a_forcing_that_repeats_in_a_cycle_is_a_fault(case, tmp_path):
    def cycle(ds):
        ds["cdr_time"].attrs["cycle_length"] = 365.25
        return ds

    result = case(forcing=write_forcing(tmp_path / "cycle.nc", change=cycle))
    assert set(numbers(result).values()) == {"fault"}
    assert "repeats in a cycle" in result.records[0].message
