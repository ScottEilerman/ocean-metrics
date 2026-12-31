"""How much of each release lies in silent and slow cells, and for how long.

The runs are those of ``tests/test_cdr_lite.py``: an alkalinity release from day 0.5 and
a removal of DIC from day 2, in three windows of which the second is two days long. Every
number here is made up. The grid gets two layers that are each half the depth
(``Cs_w = sigma_w``), and its cells (1, 1) and (1, 2), of 1 and 2 km2, are shallow.
"""

import json
from types import SimpleNamespace

import netCDF4  # noqa: F401  (imported before xarray opens a file)
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from ocean_metrics import cdr_lite, cdr_lite_late_days
from ocean_metrics.cdr_lite_late_days import late_days, surface_factor
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, judge
from ocean_metrics.suites.run import run_suite
from tests.test_cdr_lite import (
    FG_DOR,
    FG_OAE,
    INSIDE,
    TOY,
    WINDOWS,
    Run,
    _sensitivity_file,
)

ALK, DIC, DOR = "CDR_OAE_ALK1", "CDR_OAE_DIC1", "CDR_DOR_DIC1"
A, B, C = (1, 1), (2, 1), (1, 2)  # shallow 1 km2, deep 1 km2, shallow 2 km2
DEPTH = np.full((4, 5), 100.0)
DEPTH[1, 1] = DEPTH[1, 2] = 10.0
SHALLOW = 20.0  # m
SLOW = 25.0
UNREAD = 10.0
HEADER = "release,tracer,time,top_share,column_share,factor,problem,shallow,least_share"


def _day(d):
    stamp = pd.Timestamp("2012-01-01") + pd.Timedelta(days=d)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S")


def _map(cells):
    """Return a field that is 0 but in ``{cell: value}``."""
    out = np.zeros((4, 5))
    for cell, value in cells.items():
        out[cell] = value
    return out


#: The depth integrals in each window.
ALK_INT = [_map({A: 1, B: 3}), _map({A: 1, B: 1, C: 1}), _map({A: -1, B: 3})]
DOR_INT = [_map({}), _map({A: -2, B: -2}), _map({B: -1})]


def _silent(record, cell):
    return [(f, record, cell, 0.0) for f in ("ddic_dco2", "ddic_dalk")]


#: A silent in windows 0 and 2, C slow in window 1, and B on the line in window 0.
SPOIL = [
    *_silent(0, A),
    *_silent(2, A),
    ("ddic_dco2", 1, C, 40.0),
    ("ddic_dco2", 0, B, SLOW),
]


class Late(Run):
    def __init__(self, folder):
        super().__init__(folder)
        with xr.open_dataset(self.grid) as ds:
            ds = ds.load()
        ds["h"] = (("eta_rho", "xi_rho"), DEPTH)
        ds["sigma_w"] = ("s_w", np.array([-1.0, -0.5, 0.0]))
        ds["Cs_w"] = ("s_w", np.array([-1.0, -0.5, 0.0]))
        ds.attrs["hc"] = 5.0
        self.grid.unlink()
        ds.to_netcdf(self.grid)
        self.gas = folder / "gas"
        self.gas.mkdir()
        self.factors = folder / "tables" / "factors.csv"

    def output_of(self, records=(0, 1, 2), windows=WINDOWS, **fields):
        given = {
            FG_OAE: TOY[FG_OAE],
            FG_DOR: TOY[FG_DOR],
            f"int_z_{ALK}": ALK_INT,
            f"int_z_{DOR}": DOR_INT,
        } | fields
        given = {k: v for k, v in given.items() if v is not None}
        return self.write(records, given, windows)

    def sensitivity(self, spoil=SPOIL, windows=WINDOWS, name="a"):
        begins, ends = zip(*windows)
        path = _sensitivity_file(
            self,
            spoil,
            name=f"{name}_cdrgas.20120101000000.nc",
            ends=ends,
            begins=begins,
        )
        return path.rename(self.gas / path.name)

    def factor_table(self, rows, name="factors.csv", shallow=SHALLOW):
        """Write factors as ``(release, tracer, day, factor or "")``."""
        path = self.factors.with_name(name)
        path.parent.mkdir(exist_ok=True)
        lines = [HEADER]
        lines += [f"{r},{t},{_day(d)},1,1,{f},,{shallow},0.1" for r, t, d, f in rows]
        path.write_text("\n".join(lines) + "\n")
        return path

    def late(self, factors=(), restarts=(), **kwargs):
        kwargs = {"slow_above": SLOW, "unread_factor": UNREAD} | kwargs
        return late_days(
            self.output,
            self.gas,
            self.grid,
            self.forcing,
            [str(f) for f in factors],
            [_day(d) for d in restarts],
            **kwargs,
        )

    def restart(
        self, day, tracers, *, zeta=None, drop=(), name=None, first_record=999.0
    ):
        """Write a restart whose last record holds ``{tracer: (bottom, top)}``."""
        zeta = np.zeros((4, 5)) if zeta is None else zeta
        stamp = pd.Timestamp(_day(day))
        t = float((stamp - pd.Timestamp("2000-01-01")) / pd.Timedelta(seconds=1))
        data = {
            "ocean_time": (
                "time",
                [t - 3600, t],
                {"long_name": "Time since 2000/01/01", "units": "second"},
            ),
            "zeta": (("time", "eta_rho", "xi_rho"), np.stack([zeta + 50, zeta])),
        }
        for tracer, levels in tracers.items():
            last = np.where(INSIDE, np.stack(levels), 1e3)  # junk outside
            data[tracer] = (
                ("time", "s_rho", "eta_rho", "xi_rho"),
                np.stack([np.full(last.shape, first_record), last]),
            )
        path = self.folder / (name or f"toy_rst.{stamp:%Y%m%d%H%M%S}.nc")
        xr.Dataset(data).drop_vars(list(drop)).to_netcdf(path, unlimited_dims=["time"])
        return path

    def factor(self, files, **kwargs):
        kwargs = {"shallow": SHALLOW, "least_share": 0.01} | kwargs
        return surface_factor(
            files, self.grid, self.forcing, self.factors.with_suffix(""), **kwargs
        )


@pytest.fixture
def run(tmp_path):
    return Late(tmp_path)


@pytest.fixture
def toy(run):
    run.output_of()
    run.sensitivity()
    return run


def _by_id(records):
    return {r.id.removeprefix("cdr_lite."): r for r in records}


def _values(result, release="alkaline"):
    found = _by_id(result.records)
    names = ("silent_days", "slow_days", "late_days")
    return [found[f"{n}.{release}"].value for n in names]


# -- the factor at a restart ---------------------------------------------------------------

#: (bottom, top) of a tracer, and the factor, top share and column share it gives.
CASES = {
    "all in one shallow cell": ({A: 2}, {A: 5}, 1.0, 1.0, 1.0),
    # top 2 of 3; column 2 x 10 of 2 x 10 + 1 x 100
    "shallow and deep": ({A: 2, B: 1}, {A: 2, B: 1}, 4.0, 2 / 3, 1 / 6),
    # top 1 of 5; column (3 + 1) x 5 = 20 of 20 + (-3.6 + 4) x 50 = 40
    "below 1, with a negative part": ({A: 3, B: -3.6}, {A: 1, B: 4}, 0.4, 0.2, 0.5),
    # a removal of DIC is negative, and its shares are not
    "negative": ({A: -2, B: -1}, {A: -2, B: -1}, 4.0, 2 / 3, 1 / 6),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_factor_is_the_hand_calculation(run, case):
    bottom, top, factor, top_share, column_share = CASES[case]
    path = run.restart(1, {ALK: (_map(bottom), _map(top))})
    (record,) = run.factor(path)
    assert record.id == "cdr_lite.surface_factor.alkaline"
    assert (record.quantity, record.level, record.when) == (ALK, "info", _day(1))
    assert record.value == pytest.approx(factor)
    (row,) = pd.read_csv(run.factors).to_dict("records")
    assert (row["release"], row["tracer"], row["time"]) == ("alkaline", ALK, _day(1))
    assert row["top_share"] == pytest.approx(top_share)
    assert row["column_share"] == pytest.approx(column_share)
    assert row["factor"] == pytest.approx(factor)
    assert (row["shallow"], row["least_share"]) == (SHALLOW, 0.01)


def test_the_factor_with_a_surface_that_is_not_flat(run):
    rng = np.random.default_rng(1)
    levels = rng.uniform(0.1, 3.0, (2, 4, 5))
    zeta = rng.uniform(-2.0, 2.0, (4, 5))
    path = run.restart(
        3, {ALK: (levels[0], levels[1]), DOR: (-levels[1], -levels[0])}, zeta=zeta
    )
    with xr.open_dataset(run.grid) as ds:
        area = 1.0 / (ds["pm"] * ds["pn"]).values
    found = {r.quantity: r.value for r in run.factor(path)}
    for tracer, (bottom, top) in ((ALK, levels), (DOR, (-levels[1], -levels[0]))):
        sums = dict.fromkeys(("top", "top_shallow", "column", "column_shallow"), 0.0)
        for cell in zip(*np.nonzero(INSIDE)):
            thickness = (DEPTH[cell] + zeta[cell]) / 2  # each of the two layers
            in_top = top[cell] * area[cell]
            in_column = (bottom[cell] + top[cell]) * thickness * area[cell]
            sums["top"] += in_top
            sums["column"] += in_column
            if DEPTH[cell] <= SHALLOW:
                sums["top_shallow"] += in_top
                sums["column_shallow"] += in_column
        expected = (sums["top_shallow"] / sums["top"]) / (
            sums["column_shallow"] / sums["column"]
        )
        assert found[tracer] == pytest.approx(expected, rel=1e-12)


def test_water_exactly_as_deep_as_shallow_is_shallow(run):
    path = run.restart(1, {ALK: (_map({A: 2, B: 1}), _map({A: 2, B: 1}))})
    (record,) = run.factor(path, shallow=10.0)
    assert record.value == pytest.approx(4.0)


@pytest.mark.parametrize("share, value", [(1 / 6, 4.0), (np.nextafter(1 / 6, 1), None)])
def test_a_column_share_under_the_least_is_not_divided_by(run, share, value):
    path = run.restart(1, {ALK: (_map({A: 2, B: 1}), _map({A: 2, B: 1}))})
    (record,) = run.factor(path, least_share=float(share))
    if value:
        assert record.value == pytest.approx(value)
    else:
        assert (record.value, record.level, record.cause) == (None, UNEVALUATED, None)
        assert "too small to divide by" in record.message
        (row,) = pd.read_csv(run.factors).to_dict("records")
        assert row["column_share"] == pytest.approx(1 / 6) and np.isnan(row["factor"])


@pytest.mark.parametrize(
    "bottom, top",
    [
        ({B: 1}, {B: 1}),  # nothing in shallow water
        ({A: 1}, {B: 1}),  # nothing of the top level there
        ({}, {}),  # a total of 0
        ({A: -1, B: 3}, {A: -1, B: 3}),  # a share below 0
    ],
)
def test_a_share_that_is_not_positive_is_no_factor_and_no_fault(run, bottom, top):
    path = run.restart(1, {ALK: (_map(bottom), _map(top))})
    (record,) = run.factor(path)
    assert (record.level, record.cause, record.value) == (UNEVALUATED, None, None)
    assert record.message.startswith("could not evaluate: a share")


def _spoiled(run, how):
    levels = (_map({A: 1}), _map({A: 1}))
    if how == "no tracer":
        return run.restart(1, {DOR: levels})
    if how == "no zeta":
        return run.restart(1, {ALK: levels}, drop=["zeta"])
    if how == "tracer not finite":
        return run.restart(1, {ALK: (_map({A: np.nan}), levels[1])})
    if how == "zeta not finite":
        return run.restart(1, {ALK: levels}, zeta=_map({A: np.inf}))
    path = run.restart(1, {ALK: levels})
    path.write_bytes(b"not a netCDF file")
    return path


@pytest.mark.parametrize(
    "how",
    ["no tracer", "no zeta", "tracer not finite", "zeta not finite", "not readable"],
)
def test_a_restart_that_cannot_be_used_is_a_fault(run, how):
    (record,) = [r for r in run.factor(_spoiled(run, how)) if r.quantity != DOR]
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert record.message.startswith("could not evaluate: ")


def test_one_unreadable_restart_does_not_take_the_others_away(run):
    levels = (_map({A: 1}), _map({A: 1}))
    run.restart(1, {ALK: levels})
    (run.folder / "toy_rst.20120103000000.nc").write_bytes(b"not a netCDF file")
    records = run.factor(run.folder / "toy_rst.*.nc")
    # its time is not known, so it stands against every release
    assert [(r.id.rsplit(".", 1)[1], r.level) for r in records] == [
        ("alkaline", UNEVALUATED),
        ("removal", UNEVALUATED),
        ("alkaline", "info"),
    ]


def test_only_releases_that_have_begun_are_read(run):
    """The alkalinity begins at day 0.5: nothing yet at that instant."""
    levels = (_map({A: 1}), _map({A: 1}))
    (record,) = run.factor(run.restart(0.5, {ALK: levels, DOR: levels}))
    assert (record.level, record.cause) == (UNEVALUATED, NOT_DUE)
    assert run.factors.read_text() == HEADER + "\n"
    records = run.factor(run.restart(2, {ALK: levels, DOR: levels}))
    assert [r.id.rsplit(".", 1)[1] for r in records] == ["alkaline"]
    run.factors.unlink()  # which holds a factor at day 2
    records = run.factor(run.restart(3, {ALK: levels, DOR: levels}))
    assert [r.id.rsplit(".", 1)[1] for r in records] == ["alkaline", "removal"]


@pytest.mark.parametrize("name", ["shallow", "least_share"])
@pytest.mark.parametrize("value", [0, -1, np.nan, True, "5", None])
def test_a_factor_argument_that_is_wrong_is_refused(run, name, value):
    with pytest.raises(ValueError, match=name):
        run.factor(run.folder, **{name: value})


@pytest.mark.parametrize("how", ["gone", "not readable", "damaged", "no forcing"])
def test_an_earlier_table_is_kept_when_no_restart_can_be_read(run, how):
    levels = (_map({A: 1}), _map({A: 1}))
    path = run.restart(1, {ALK: levels})
    run.factor(path)
    had = run.factors.read_text()
    if how == "gone":
        path.unlink()
    elif how == "not readable":
        path.write_bytes(b"not a netCDF file")
    elif how == "damaged":  # its times can be read, its fields cannot
        path.unlink()
        run.restart(1, {ALK: levels}, drop=["zeta"])
    else:
        run.forcing.unlink()
    records = run.factor(path)
    assert run.factors.read_text() == had
    assert {r.cause for r in records} == {FAULT}
    message = records[-1].message
    assert f"the earlier table {str(run.factors)!r} is kept" in message
    assert "does not have 1 of the factors of the earlier table" in message
    assert "made with shallow 20 and least_share 0.01" in message
    assert "give another output, or remove the table" in message


def test_a_restart_before_every_release_keeps_the_table_and_is_not_due(run):
    levels = (_map({A: 1}), _map({A: 1}))
    path = run.restart(1, {ALK: levels})
    run.factor(path)
    had = run.factors.read_text()
    path.unlink()
    (record,) = run.factor(run.restart(0.5, {ALK: levels}))
    assert run.factors.read_text() == had
    assert record.cause == NOT_DUE
    assert f"the earlier table {str(run.factors)!r} is kept" in record.message


def test_a_table_with_no_rows_is_written_again(run):
    path = run.restart(0.5, {ALK: (_map({A: 1}), _map({A: 1}))})
    for _ in range(2):
        (record,) = run.factor(path)
        assert record.cause == NOT_DUE


def test_a_run_with_every_factor_of_the_table_replaces_it(run):
    levels = (_map({A: 1}), _map({A: 1}))
    first = run.restart(1, {ALK: levels})
    run.factor(first)
    second = run.restart(3, {ALK: levels, DOR: levels})
    records = run.factor([first, second])
    assert {r.level for r in records} == {"info"}
    assert set(pd.read_csv(run.factors)["time"]) == {_day(1), _day(3)}


@pytest.mark.parametrize(
    "how, lost, first",
    [
        ("one restart of two gone", 2, ("alkaline", 1)),
        ("one tracer of three damaged", 1, ("removal", 3)),
        ("zeros", 3, ("alkaline", 3)),
    ],
)
def test_a_run_that_lacks_a_factor_of_the_table_keeps_it(run, how, lost, first):
    alk2 = "CDR_OAE_ALK2"
    run.write_forcing(
        rates=(
            ("alkaline", ALK, (0, 1000, 0, 0, 0)),
            ("other", alk2, (0, 1000, 0, 0, 0)),
            ("removal", DOR, (0, 0, -500, 0, 0)),
        ),
        tracers=("temp", "salt", ALK, DIC, alk2, "CDR_OAE_DIC2", DOR),
    )
    levels = (_map({A: 1}), _map({A: 1}))
    tracers = {ALK: levels, alk2: levels, DOR: levels}
    early = run.restart(1, tracers)  # the removal has not begun
    late = run.restart(3, tracers)
    files = [early, late] if how == "one restart of two gone" else [late]
    run.factor(files)
    had = run.factors.read_text()
    if how == "one restart of two gone":
        early.unlink()
        files = [late]
    elif how == "one tracer of three damaged":
        run.restart(3, tracers | {DOR: (_map({A: np.nan}), levels[1])})
    else:
        run.restart(3, {t: (_map({}), _map({})) for t in tracers})
    records = run.factor(files)
    assert run.factors.read_text() == had
    record = records[-1]
    assert (record.quantity, record.cause) == ("(all)", FAULT)
    assert (
        f"does not have {lost} of the factors of the earlier table, the first "
        f"{first[0]}'s at {_day(first[1])}. It was made with shallow 20 and "
        "least_share 0.01. Nothing is written: give another output, or remove the table"
    ) in record.message
    assert [r.quantity for r in records].count("(all)") == 1


def test_another_file_at_the_output_is_left_alone(run):
    path = run.restart(1, {ALK: (_map({A: 1}), _map({A: 1}))})
    run.factors.parent.mkdir()
    run.factors.write_text("mine\n")
    (record,) = run.factor(path)
    assert record.cause == FAULT and "not a table of surface" in record.message
    assert run.factors.read_text() == "mine\n"


def test_a_relative_output_is_a_fault(run):
    path = run.restart(1, {ALK: (_map({A: 1}), _map({A: 1}))})
    (record,) = surface_factor(
        path, run.grid, run.forcing, "factors", shallow=SHALLOW, least_share=0.01
    )
    assert record.cause == FAULT and "is relative" in record.message


# -- the late days -------------------------------------------------------------------------

#: The alkalinity's days: silent 1/4 of window 0 and -1/2 of window 2; slow 1/2 of the
#: two days of window 1.
TWO = [("alkaline", ALK, 1, 4.0), ("alkaline", ALK, 3, 2.0)]


def test_the_days_are_the_hand_calculation(toy):
    result = toy.late([toy.factor_table(TWO)], [1, 3])
    # silent 0.25 - 0.5; slow 0.5 x 2; late 4 x 0.25 + 4 x 1 - 2 x 0.5
    assert _values(result) == pytest.approx([-0.25, 1.0, 4.0])
    found = _by_id(result.records)
    silent = found["silent_days.alkaline"]
    assert (silent.level, silent.quantity) == ("info", ALK)
    assert "over 4 day(s), 3 window(s)" in silent.message
    assert "largest share of a day is -0.5, on 2012-01-04T12:00:00" in silent.message
    assert "0.5, on 2012-01-03T00:00:00" in found["slow_days.alkaline"].message
    message = found["late_days.alkaline"].message
    assert "2 to 4 on the 3 window(s) that count, on 0 of them" in message
    # uptake / added: 777.6 / 43200 half a day in, then 9936 / 129600 from 2160 / 129600
    rise = found["steepest_rise.alkaline"]
    assert rise.value == pytest.approx((9936 - 2160) / 129600)
    assert "to 2012-01-05T00:00:00" in rise.message
    late = found["late_efficiency.alkaline"]
    assert late.value == pytest.approx(4.0 * (9936 - 2160) / 129600)
    read = found["late_days_read"]
    assert (read.level, read.value) == ("info", 3)
    assert (
        "3 window(s) counted with 3 sensitivity record(s); 2 restart(s)" in read.message
    )
    assert "2 of them in the tables; 1 factor(s)" in read.message
    row = result.table.set_index("release").loc["alkaline"]
    assert (row["late_days"], row["stand_in_windows"]) == (pytest.approx(4.0), 0)
    assert row["largest_slow_share"] == 0.5 and row["problem"] != row["problem"]


def test_a_release_that_begins_in_the_middle(toy):
    """The removal begins at day 2, inside the second window, which counts whole."""
    toy.sensitivity(_silent(1, A), name="b")
    result = toy.late([], [1, 2, 3])
    # silent 1/2 of the two days of window 1; window 2 has none of it in A
    assert _values(result, "removal") == pytest.approx([1.0, 0.0, UNREAD])
    found = _by_id(result.records)
    assert "over 3 day(s), 2 window(s)" in found["silent_days.removal"].message
    assert "on 1 of them the stand-in 10" in found["late_days.removal"].message


@pytest.mark.parametrize(
    "rows, restarts, late, stood_in",
    [
        # the second restart is in no table: it counts 10
        (TWO[:1], [1, 3], 4 * 0.25 + 10 * 1 - 10 * 0.5, 2),
        # or could not be evaluated there
        ([*TWO[:1], ("alkaline", ALK, 3, "")], [1, 3], 6.0, 2),
        ([], [1, 3], 10 * 0.75, 3),
        ([], [], 10 * 0.75, 3),
        # a restart inside window 1 counts for it
        ([*TWO, ("alkaline", ALK, 2, 7.0)], [1, 2, 3], 1 + 7 - 1, 0),
        # never under 1
        ([("alkaline", ALK, 1, 0.4)], [1], 0.75, 0),
        # at its start a release has not begun: that restart is none of its
        (TWO, [0.5, 1, 3], 4.0, 0),
        # of two alike, the one that was read
        ([("alkaline", ALK, 1, UNREAD)], [1, 3], 10 * 0.75, 1),
        # another release's row, and another tracer's
        ([("removal", DOR, 1, 4.0), ("alkaline", DIC, 1, 4.0)], [1], 7.5, 3),
    ],
)
def test_the_factor_of_a_day(toy, rows, restarts, late, stood_in):
    result = toy.late([toy.factor_table(rows)], restarts)
    assert _values(result)[2] == pytest.approx(late)
    row = result.table.set_index("release").loc["alkaline"]
    assert row["stand_in_windows"] == stood_in


def test_a_table_that_is_not_there_is_said(toy):
    absent = toy.factors.with_name("absent.csv")
    result = toy.late([toy.factor_table(TWO), absent], [1, 3])
    assert _values(result)[2] == pytest.approx(4.0)
    assert f"Not there: {absent}" in _by_id(result.records)["late_days_read"].message


def _read_said(result):
    return _by_id(result.records)["late_days_read"].message


def test_a_factor_at_a_time_that_restarts_does_not_list_is_used(toy):
    stray = ("alkaline", ALK, 2, 7.0)
    result = toy.late([toy.factor_table([*TWO, stray])], [1, 3])
    # window 1: the larger of 4, 7 and 2
    assert _values(result)[2] == pytest.approx(1 + 7 - 1)
    assert "3 restart(s) expected since a release began, 3 of them" in _read_said(
        result
    )
    assert (
        "1 time(s) are in the tables alone, the first 2012-01-03T00:00:00: they count "
        "as if they were listed"
    ) in _read_said(result)


def test_a_time_in_a_table_alone_with_no_factor_counts_as_a_listed_one(toy):
    table = toy.factor_table([TWO[0], ("alkaline", ALK, 3, "")])
    alone, listed = toy.late([table], [1]), toy.late([table], [1, 3])
    assert _values(alone)[2] == _values(listed)[2] == pytest.approx(6.0)
    stand_ins = "2 factor(s) of a release at a restart stood in for"
    assert stand_ins in _read_said(alone) and stand_ins in _read_said(listed)


def test_a_time_two_tables_alone_hold_counts_once(toy):
    first = toy.factor_table([*TWO, ("alkaline", ALK, 2, 7.0)])
    second = toy.factor_table([("alkaline", ALK, 2, "")], "other.csv")
    result = toy.late([first, second], [1, 3])
    assert _values(result)[2] == pytest.approx(7.0)
    assert "3 restart(s) expected" in _read_said(result)
    assert "1 time(s) are in the tables alone" in _read_said(result)


def test_a_time_in_a_table_alone_before_a_release_began_is_none_of_its(toy):
    early = ("alkaline", ALK, 0.25, 50.0)
    result = toy.late([toy.factor_table([*TWO, early])], [1, 3])
    assert _values(result)[2] == pytest.approx(4.0)
    assert "2 restart(s) expected" in _read_said(result)


def test_of_two_tables_that_hold_a_restart_the_larger_factor_counts(toy):
    first = toy.factor_table(TWO)
    second = toy.factor_table([("alkaline", ALK, 1, 2.0)], "other.csv")
    assert _values(toy.late([first, second], [1, 3]))[2] == pytest.approx(4.0)
    assert _values(toy.late([first, second]))[2] == pytest.approx(4.0)


def test_no_late_day_needs_no_factor(run):
    run.output_of()
    run.sensitivity([])
    result = run.late([], [1, 3])
    assert _values(result) == [0, 0, 0]
    found = _by_id(result.records)
    assert (
        "no window has any tracer in such cells" in found["late_days.alkaline"].message
    )
    assert "no day has any share" in found["silent_days.alkaline"].message
    assert found["late_efficiency.alkaline"].value == 0


def test_a_cell_silent_in_one_copy_of_a_window_is_silent(toy):
    toy.sensitivity(_silent(1, B), name="b")
    result = toy.late()
    # window 1: B holds 1/4, for two days, beside what was there
    assert _values(result)[0] == pytest.approx(-0.25 + 0.5)
    assert (
        "with 6 sensitivity record(s)"
        in _by_id(result.records)["late_days_read"].message
    )


def test_a_release_of_dic_in_a_pair_goes_by_its_dic(run):
    run.write_forcing(rates=(("alkaline", DIC, (0, 1000, 0, 0, 0)),))
    run.output_of(
        **{
            f"int_z_{DIC}": ALK_INT,
            f"int_z_{ALK}": None,
            f"int_z_{DOR}": None,
            FG_DOR: None,
        }
    )
    run.sensitivity()
    result = run.late()
    assert _by_id(result.records)["silent_days.alkaline"].quantity == DIC
    assert _values(result)[:2] == pytest.approx([-0.25, 1.0])


def test_a_cell_with_0_in_one_field_only_is_faulty_and_not_silent(run):
    run.output_of()
    run.sensitivity([("ddic_dalk", 0, A, 0.0)])
    found = _by_id(run.late().records)
    assert found["silent_days.alkaline"].value == 0
    assert found["late_days_read"].cause == FAULT


def test_a_release_whose_dic_begins_first_waits_for_its_alkalinity(run):
    """DIC from day 0.5, alkalinity from day 2: nothing of it in the first window."""
    run.write_forcing(
        rates=(
            ("alkaline", DIC, (0, 100, 0, 0, 0)),
            ("alkaline", ALK, (0, 0, 1000, 0, 0)),
        )
    )
    run.output_of(
        **{
            f"int_z_{ALK}": [_map({}), ALK_INT[1], ALK_INT[2]],
            f"int_z_{DOR}": None,
            FG_DOR: None,
        }
    )
    run.sensitivity()
    assert _values(run.late())[:2] == pytest.approx([-0.5, 1.0])


def test_a_restart_that_is_not_there_is_named(run):
    (record,) = run.factor(run.folder / "nothing_rst.nc")
    assert "has no _rst file, or is not there" in record.message


def test_a_faulty_cell_is_not_known_either(toy):
    toy.sensitivity([("ddic_dalk", 2, B, np.nan)], name="b")
    found = _by_id(toy.late().records)
    read = found["late_days_read"]
    assert (read.level, read.cause) == (UNEVALUATED, FAULT)
    assert "1 cell(s) of the sensitivity records used are faulty" in read.message
    assert (
        "row 2, column 1 (counted from 0) in the window that starts at 2012-01-04"
        in read.message
    )
    assert found["silent_days.alkaline"].level == "info"


def _no_record(run):
    run.output_of()
    run.sensitivity(windows=WINDOWS[:2], spoil=SPOIL[:2])


def _other_window(run):
    run.output_of()
    run.sensitivity(windows=[(0, 1), (1, 3), (3, 3.5)], spoil=[])


def _gap(run):
    run.output_of((0, 2))
    run.sensitivity()


def _late_output(run):
    run.output_of((1, 2))
    run.sensitivity()


def _overlap(run):
    run.output_of(windows=[(0, 1), (1, 3), (2, 4)])
    run.sensitivity(windows=[(0, 1), (1, 3), (2, 4)])


def _no_integral(run):
    run.output_of(**{f"int_z_{ALK}": None})
    run.sensitivity()


def _integral_not_finite(run):
    run.output_of(**{f"int_z_{ALK}": [ALK_INT[0], _map({A: np.nan}), ALK_INT[2]]})
    run.sensitivity()


def _nothing_there(run):
    run.output_of(**{f"int_z_{ALK}": [ALK_INT[0], _map({}), ALK_INT[2]]})
    run.sensitivity()


#: How each run is spoiled, and what the alkalinity's records then say.
UNCOUNTED = {
    "no sensitivity record": (
        _no_record,
        "no sensitivity record has the window 2012-01-04",
    ),
    "another window": (
        _other_window,
        "no sensitivity record has the window 2012-01-04",
    ),
    "a gap": (_gap, "the output has a gap from 2012-01-02T00:00:00 to 2012-01-04"),
    "begins before the output": (_late_output, "before the output at 2012-01-02"),
    "an overlap": (_overlap, "the output windows overlap at 2012-01-03"),
    "no depth integral": (_no_integral, f"has no int_z_{ALK}"),
    "not finite": (_integral_not_finite, f"int_z_{ALK} is not finite"),
    "exactly 0": (
        _nothing_there,
        f"int_z_{ALK} adds up to exactly 0 in the window that starts at 2012-01-02",
    ),
}


@pytest.mark.parametrize("how", list(UNCOUNTED))
def test_days_that_cannot_be_counted(run, how):
    spoil, said = UNCOUNTED[how]
    spoil(run)
    result = run.late()
    found = _by_id(result.records)
    for check in (
        "silent_days",
        "slow_days",
        "late_days",
        "steepest_rise",
        "late_efficiency",
    ):
        record = found[f"{check}.alkaline"]
        assert (record.level, record.cause, record.value) == (UNEVALUATED, FAULT, None)
        assert said in record.message
    assert said in result.table.set_index("release").loc["alkaline"]["problem"]


def test_a_total_of_0_within_the_last_step_is_not_yet_in_the_model(run):
    """The alkalinity begins half an hour before the first window ends."""
    run.write_forcing(days=(0, 1 - 1 / 48, 2, 4, 10))
    run.output_of(**{f"int_z_{ALK}": [_map({}), ALK_INT[1], ALK_INT[2]]})
    run.sensitivity()
    assert _values(run.late())[:2] == pytest.approx([-0.5, 1.0])
    short = run.late(time_step=60)
    assert _by_id(short.records)["silent_days.alkaline"].cause == FAULT


def test_a_release_that_has_not_begun_is_not_due(run):
    run.output_of((0,))
    run.sensitivity()
    found = _by_id(run.late().records)
    record = found["late_days.removal"]
    assert (record.level, record.cause) == (UNEVALUATED, NOT_DUE)
    assert found["late_days.alkaline"].level == "info"


def test_a_release_nothing_feeds_has_no_days(run):
    run.write_forcing(rates=(("alkaline", ALK, (0, 1000, 0, 0, 0)),))
    run.output_of(**{f"int_z_{DOR}": None, FG_DOR: None})
    run.sensitivity()
    found = _by_id(run.late().records)
    record = found[f"late_days.{DOR}"]
    assert (record.level, record.cause) == (UNEVALUATED, None)
    assert "releases nothing" in record.message
    assert found["late_days.alkaline"].level == "info"


@pytest.mark.parametrize(
    "fields, cause, said",
    [
        ({FG_OAE: None}, FAULT, f"has no {FG_OAE}"),
        ({FG_OAE: [1e-6, np.nan, 1e-5]}, FAULT, "CO2 flux is not finite"),
    ],
)
def test_no_efficiency_leaves_the_days(run, fields, cause, said):
    run.output_of(**fields)
    run.sensitivity()
    result = run.late()
    assert _values(result) == pytest.approx([-0.25, 1.0, 7.5])
    found = _by_id(result.records)
    for check in ("steepest_rise", "late_efficiency"):
        record = found[f"{check}.alkaline"]
        assert (record.level, record.cause) == (UNEVALUATED, cause)
        assert said in record.message


def test_an_efficiency_that_cannot_be_read_at_all_leaves_the_days(toy):
    toy.write_forcing(days=(0, 0.5, 2, 3, 3.5))  # does not cover the output
    result = toy.late()
    assert _values(result)[:2] == pytest.approx([-0.25, 1.0])
    record = _by_id(result.records)["late_efficiency.alkaline"]
    assert record.cause == FAULT and "covers" in record.message


def _not_a_table(run):
    path = run.factors.with_name("other.csv")
    path.parent.mkdir()
    path.write_text("a,b\n1,2\n")
    return run.late([path])


def _two_definitions(run):
    return run.late(
        [run.factor_table(TWO), run.factor_table(TWO, "b.csv", shallow=5.0)]
    )


def _no_gas(run):
    for path in run.gas.iterdir():
        path.unlink()
    return run.late()


def _no_forcing(run):
    run.forcing.unlink()
    return run.late()


def _instantaneous(run):
    run.write((2,), {FG_OAE: TOY[FG_OAE]}, [(0, 1), (1, 3), (5, 5)])
    return run.late()


@pytest.mark.parametrize(
    "spoil", [_not_a_table, _two_definitions, _no_gas, _no_forcing, _instantaneous]
)
def test_what_cannot_be_read_is_a_fault_in_every_record(toy, spoil):
    result = spoil(toy)
    assert [r.id.split(".")[1] for r in result.records] == [
        "silent_days",
        "slow_days",
        "late_days",
        "steepest_rise",
        "late_efficiency",
        "late_days_read",
    ]
    assert {(r.level, r.cause) for r in result.records} == {(UNEVALUATED, FAULT)}


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"slow_above": 0}, "slow_above"),
        ({"slow_above": None}, "slow_above"),
        ({"unread_factor": -1}, "unread_factor"),
        ({"unread_factor": np.inf}, "unread_factor"),
        ({"time_step": "soon"}, "time_step"),
    ],
)
def test_a_late_days_argument_that_is_wrong_is_refused(toy, kwargs, name):
    with pytest.raises(ValueError, match=name):
        toy.late(**kwargs)


@pytest.mark.parametrize("restarts", ["2012-01-01", None, ["soon"]])
def test_restarts_that_are_not_times_are_refused(toy, restarts):
    with pytest.raises(ValueError, match="restarts"):
        late_days(
            toy.output,
            toy.gas,
            toy.grid,
            toy.forcing,
            [],
            restarts,
            slow_above=SLOW,
            unread_factor=UNREAD,
        )


# -- in a suite ----------------------------------------------------------------------------


def test_both_pages_in_a_suite(toy, tmp_path):
    """The second page reads the table of the first."""
    levels = (_map({A: 2, B: 1}), _map({A: 2, B: 1}))  # a factor of 4
    toy.restart(1, {ALK: levels, DOR: levels})
    toy.restart(3, {ALK: levels, DOR: levels})
    pages = [
        {
            "title": "Factor",
            "check": {
                "call": "ocean_metrics.cdr_lite_late_days:surface_factor",
                "args": {
                    "files": str(toy.folder / "toy_rst.*.nc"),
                    "grid": str(toy.grid),
                    "forcing": str(toy.forcing),
                    "output": str(toy.factors.with_suffix("")),
                    "shallow": SHALLOW,
                    "least_share": 0.01,
                },
            },
        },
        {
            "title": "Late days",
            "check": {
                "call": "ocean_metrics.cdr_lite_late_days:late_days",
                "args": {
                    "files": str(toy.output),
                    "sensitivities": str(toy.gas),
                    "grid": str(toy.grid),
                    "forcing": str(toy.forcing),
                    "factors": [str(toy.factors)],
                    "restarts": [_day(1), _day(3)],
                    "slow_above": SLOW,
                    "unread_factor": UNREAD,
                },
            },
        },
    ]
    suite = {
        "name": "late",
        "output_dir": str(tmp_path / "out"),
        "cover": False,
        "pdf": False,
        "pages": pages,
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    run_suite(path)
    (written,) = (tmp_path / "out").rglob("checks.json")
    data = json.loads(written.read_text())
    assert data["verdict"] == "info"
    values = {r["id"]: r["value"] for r in data["checks"]}
    assert values["cdr_lite.late_days.alkaline"] == pytest.approx(4 * 0.75)
    (table,) = (tmp_path / "out").rglob("*.csv")
    assert set(pd.read_csv(table)["release"]) == {"alkaline", "removal"}
    assert judge(toy.late().records[0]).level == "info"


def test_late_days_below_0_still_cost_by_their_size(run):
    """Only window 2 has a silent cell, where the tracer is negative."""
    run.output_of()
    run.sensitivity(_silent(2, A))
    found = _by_id(run.late().records)
    assert found["late_days.alkaline"].value == pytest.approx(-0.5 * UNREAD)
    rise = found["steepest_rise.alkaline"].value
    assert found["late_efficiency.alkaline"].value == pytest.approx(5.0 * rise)


def test_a_stand_in_under_1_counts_as_1(toy):
    assert _values(toy.late(unread_factor=0.5))[2] == pytest.approx(0.75)


def test_a_read_that_fails_ends_only_the_releases_read_there(toy, monkeypatch):
    """The first window is read for the alkalinity alone: the removal begins later."""
    toy.sensitivity(_silent(1, A))  # in place of the first, for the removal
    read = cdr_lite._sensitivity

    def damaged(ds, name, record, inside):
        if record == 0:
            raise RuntimeError("NetCDF: HDF error")
        return read(ds, name, record, inside)

    monkeypatch.setattr(cdr_lite, "_sensitivity", damaged)
    result = toy.late()
    found = _by_id(result.records)
    record = found["silent_days.alkaline"]
    assert (record.level, record.cause) == (UNEVALUATED, FAULT)
    assert "a read failed in the window 2012-01-01T00:00:00 to" in record.message
    assert "a_cdrgas.20120101000000.nc" in record.message
    assert "HDF error" in record.message
    assert "cdrtrc" not in record.message
    read_record = found["late_days_read"]
    assert (read_record.level, read_record.cause) == (UNEVALUATED, FAULT)
    assert (
        "a read failed in 1 window(s), the first 2012-01-01T00:00:00 to "
        "2012-01-02T00:00:00"
    ) in read_record.message
    assert found["silent_days.removal"].value == pytest.approx(1.0)
    assert set(result.table["release"]) == {"alkaline", "removal"}


def test_the_largest_share_is_the_largest_in_size(run):
    run.output_of()
    run.sensitivity([*_silent(0, A), *_silent(2, A)])
    result = run.late()
    # 0.25 in window 0 and -0.5 in window 2
    row = result.table.set_index("release").loc["alkaline"]
    assert row["largest_silent_share"] == -0.5
    assert row["largest_silent_date"] == "2012-01-04T12:00:00"


def test_the_largest_share_need_not_be_of_the_last_day(run):
    run.output_of()
    run.sensitivity([*_silent(0, B), *_silent(1, A), *_silent(2, A)])
    row = run.late().table.set_index("release").loc["alkaline"]
    # 0.75, then 0.25, then -0.5
    assert row["largest_silent_share"] == 0.75
    assert row["largest_silent_date"] == "2012-01-01T12:00:00"


def test_days_above_and_below_0_are_said_apart(toy):
    message = _by_id(toy.late().records)["late_days.alkaline"].message
    # 10 x (0.25 + 1) above 0 and 10 x -0.5 below
    assert "(days above 0 add up to 12.5, days below 0 to -5)" in message


def test_no_day_below_0_says_nothing_of_it(run):
    run.output_of()
    run.sensitivity(_silent(0, A))
    found = _by_id(run.late().records)
    assert "below 0" not in found["late_days.alkaline"].message
    assert "below 0" not in found["late_efficiency.alkaline"].message


def test_the_late_efficiency_is_said_as_an_estimate(run):
    run.output_of()
    run.sensitivity(_silent(2, A))
    record = _by_id(run.late().records)["late_efficiency.alkaline"]
    assert record.message.startswith("the efficiency may read up to 0.3 too low (estim")
    assert "add up to below 0, and their size is taken" in record.message


def test_records_at_an_instant_are_counted_as_not_used(toy):
    path = _sensitivity_file(toy, name="c_cdrgas.20120101000000.nc", ends=(0, 1, 2))
    path.rename(toy.gas / path.name)
    message = _by_id(toy.late().records)["late_days_read"].message
    assert "3 record(s) at an instant in the sensitivity files were not used" in message


def test_a_sensitivity_file_that_lacks_a_field_is_a_fault(toy):
    """Also one whose windows the output does not have."""
    path = _sensitivity_file(
        toy,
        name="c_cdrgas.20120111000000.nc",
        drop=["ddic_dalk"],
        ends=(11,),
        begins=(10,),
    )
    path.rename(toy.gas / path.name)
    record = toy.late().records[0]
    assert record.cause == FAULT and "has no ddic_dalk" in record.message


def test_slow_in_one_copy_of_a_window_is_slow(toy):
    toy.sensitivity([], name="b")
    assert _values(toy.late())[1] == pytest.approx(1.0)


def test_silent_in_one_copy_and_slow_in_another_counts_in_both(toy):
    toy.sensitivity(_silent(1, C), name="b")
    silent, slow, _ = _values(toy.late())
    assert (silent, slow) == pytest.approx((-0.25 + 1.0, 1.0))


def test_faulty_in_one_copy_of_a_window_is_faulty(toy):
    toy.sensitivity([*SPOIL, ("ddic_dalk", 2, B, np.nan)])
    toy.sensitivity([], name="b")
    assert _by_id(toy.late().records)["late_days_read"].cause == FAULT


def test_a_window_that_ends_as_a_release_begins_is_none_of_its(run):
    windows = [(0, 1), (1, 2), (2, 4)]  # the removal begins at day 2
    run.output_of(windows=windows)
    run.sensitivity([], windows=windows)
    message = _by_id(run.late().records)["silent_days.removal"].message
    assert "over 2 day(s), 1 window(s)" in message


def test_the_steepest_rise_is_per_day(run):
    """Its first rise, in the half day from the release's start, is the steepest."""
    run.output_of(**{FG_OAE: [1e-5, 1e-9, 1e-5]})
    run.sensitivity()
    rise = _by_id(run.late().records)["steepest_rise.alkaline"]
    assert rise.value == pytest.approx(7776 / 43200 / 0.5)


def test_an_interpolated_forcing_moves_the_start_for_the_factor(run):
    """The rate then rises from day 0, not from day 0.5."""
    path = run.restart(0.25, {ALK: (_map({A: 1}), _map({A: 1}))})
    (record,) = run.factor(path)
    assert record.cause == NOT_DUE
    (record,) = run.factor(path, time_interpolation=True)
    assert record.id == "cdr_lite.surface_factor.alkaline"


def test_an_interpolated_forcing_for_the_late_days(run):
    """The removal then begins at day 0.5, in the first window, and ramps add more."""
    run.output_of(**{f"int_z_{DOR}": [_map({B: -1}), *DOR_INT[1:]]})
    run.sensitivity()
    found = _by_id(run.late(time_interpolation=True).records)
    assert "3 window(s)" in found["silent_days.removal"].message
    # alkalinity by each window's end: 57600, 86400, 86400 mol; from day 0
    assert found["steepest_rise.alkaline"].value == pytest.approx((9936 - 2160) / 86400)


# -- the two signs apart -------------------------------------------------------------------


def test_signs_apart_takes_the_larger_part(toy):
    tables = [toy.factor_table(TWO)]
    both = toy.late(tables, [1, 3])
    apart = toy.late(tables, [1, 3], signs_apart=True)
    rise = (9936 - 2160) / 129600
    # 4 x 0.25 + 4 x 1 above 0, 2 x -0.5 below: the sum is 4, the larger part 5
    record = _by_id(apart.records)["late_efficiency.alkaline"]
    assert record.value == pytest.approx(5.0 * rise)
    assert _by_id(both.records)["late_efficiency.alkaline"].value == pytest.approx(
        4.0 * rise
    )
    assert "the larger in size of the days above 0" in record.message
    assert "days above 0 add up to 5, days below 0 to -1" in record.message
    table = apart.table.set_index("release")
    assert table.loc["alkaline", "late_efficiency"] == record.value

    def others(result):
        return [r for r in result.records if "late_efficiency" not in r.id]

    assert others(apart) == others(both)


@pytest.mark.parametrize(("window", "parts"), [(0, "above"), (2, "below"), (None, "")])
def test_signs_apart_with_one_sign_or_none_is_the_same_number(run, window, parts):
    run.output_of()
    run.sensitivity([] if window is None else _silent(window, A))
    both = _by_id(run.late().records)["late_efficiency.alkaline"]
    apart = _by_id(run.late(signs_apart=True).records)["late_efficiency.alkaline"]
    assert apart.value == both.value
    assert (apart.value > 0) is bool(parts)
    # with one sign or none there are no two parts to give
    assert apart.message == (
        f"the efficiency may read up to {apart.value:.6g} too low (estimated: the "
        "larger in size of the days above 0 and those below 0, times the steepest rise)"
    )


@pytest.mark.parametrize("value", [1, 0, "yes", None])
def test_signs_apart_that_is_not_a_bool_is_refused(toy, value):
    with pytest.raises(ValueError, match="signs_apart: give true or false"):
        toy.late(signs_apart=value)


def test_signs_apart_comes_through_a_check_page(toy, tmp_path):
    args = {
        "files": str(toy.output),
        "sensitivities": str(toy.gas),
        "grid": str(toy.grid),
        "forcing": str(toy.forcing),
        "factors": [str(toy.factor_table(TWO))],
        "restarts": [_day(1), _day(3)],
        "slow_above": SLOW,
        "unread_factor": UNREAD,
        "signs_apart": True,
    }
    call = "ocean_metrics.cdr_lite_late_days:late_days"
    page = {"title": "Late days", "check": {"call": call, "args": args}}
    suite = tmp_path / "suite.yaml"
    doc = {"name": "late", "output_dir": str(tmp_path / "out"), "pages": [page]}
    suite.write_text(yaml.safe_dump(doc | {"cover": False, "pdf": False}))
    result = run_suite(suite)
    records = json.loads(result.checks_file.read_text())["checks"]
    values = {r["id"]: r["value"] for r in records}
    rise = (9936 - 2160) / 129600
    assert values["cdr_lite.late_efficiency.alkaline"] == pytest.approx(5.0 * rise)


# -- day by day ----------------------------------------------------------------------------

#: The alkalinity's rise per day in each window: 777.6 of 43200 mol half a day after its
#: start, then 2160 of 129600 two days later (a fall), then 9936 of 129600 one day later.
RISES = (
    777.6 / 43200 / 0.5,
    (2160 / 129600 - 777.6 / 43200) / 2,
    (9936 - 2160) / 129600,
)
BY_DAY = "late_efficiency_by_day"
LARGEST = "late_efficiency_by_day_largest"
MOST = "most_late_days_a_day"


def _by_day(result, release="alkaline", check=BY_DAY):
    return _by_id(result.records)[f"{check}.{release}"]


def test_by_day_charges_each_window_the_rise_in_it(run):
    """A silent in windows 0 and 1, a quarter of each, with the stand-in 10."""
    run.output_of()
    run.sensitivity([*_silent(0, A), *_silent(1, A)])
    result = run.late(by_day=True)
    record = _by_day(result)
    by_hand = 2.5 * RISES[0] + 5.0 * RISES[1]
    assert record.value == pytest.approx(by_hand, rel=1e-6)
    steepest = _by_id(result.records)["late_efficiency.alkaline"].value
    assert steepest == pytest.approx(7.5 * RISES[2])
    assert record.value < steepest
    assert (record.level, record.quantity) == ("info", ALK)
    assert record.message == (
        f"the efficiency may read about {by_hand:.6g} too low (estimated: each "
        "window's late days times the rise per day in it, summed; this is the sum at the "
        f"end of the output, and it was largest in size, {2.5 * RISES[0]:.6g}, at "
        "2012-01-02T00:00:00: take that for the curve there); at most 2.5 late days a "
        "day (from about 0.5 on, such days can cost more "
        "than twice what they are charged); late_efficiency, with every late "
        f"day at the steepest rise, is {steepest:.6g}; late days by month: 2012-01 7.5"
    )
    row = result.table.set_index("release").loc["alkaline"]
    assert row[BY_DAY] == record.value


def test_by_day_of_a_constant_rise_is_the_late_efficiency(run):
    """The uptake that makes the efficiency rise 0.036 a day in every window."""
    run.output_of(**{FG_OAE: [1e-6, 7e-6, 6e-6]})
    run.sensitivity([*_silent(0, A), *_silent(1, A)])
    result = run.late(by_day=True)
    assert _by_day(result).value == pytest.approx(7.5 * 0.036, rel=1e-6)
    steepest = _by_id(result.records)["late_efficiency.alkaline"].value
    assert _by_day(result).value == pytest.approx(steepest, rel=1e-6)
    assert "0.27 too low" in _by_day(result).message
    assert "largest in size" not in _by_day(result).message  # that is at the end


def test_by_day_says_that_the_efficiency_may_read_too_high(run):
    """It falls by 0.048 a day in window 1, 5 late days, and by 0.036 in window 2, -5."""
    run.output_of(**{FG_OAE: [1e-6, -7e-6, -6e-6]})
    run.sensitivity([*_silent(1, A), *_silent(2, A)])
    record = _by_day(run.late(by_day=True))
    assert record.value == pytest.approx(5.0 * 0.048 - 5.0 * 0.036, rel=1e-6)
    assert "0.06 too high" in record.message
    assert "largest in size, -0.24, at 2012-01-04T00:00:00:" in record.message
    assert "at most 2.5 late days a day" in record.message  # not the -5 of window 2


def test_by_day_finds_the_largest_sum_of_days_below_0(monkeypatch):
    """-2 late days in each of two windows; the efficiency rises, then falls."""
    ends = np.array(["2012-01-02", "2012-01-03"], "datetime64[s]")
    monkeypatch.setattr(
        cdr_lite_late_days, "_rises", lambda table, j: (ends, [0.1, -0.05])
    )
    count = SimpleNamespace(late_windows=[(t, t, -2.0, -1.0) for t in ends], below=-4.0)
    found = cdr_lite_late_days._by_day(count, None, 0, True, 0.4)
    assert found[BY_DAY]["value"] == pytest.approx(0.1)
    assert "0.1 too high" in found[BY_DAY]["message"]
    assert "largest in size, -0.2, at 2012-01-02T00:00:00:" in found[BY_DAY]["message"]
    assert found[LARGEST]["value"] == pytest.approx(-0.2)
    assert found[MOST] == {"value": 0, "message": "no window has late days above 0"}


@pytest.mark.parametrize("signs_apart", [False, True])
def test_by_day_with_days_of_both_signs(toy, signs_apart):
    """1 and 4 late days in windows 0 and 1, and -1 in window 2."""
    result = toy.late(
        [toy.factor_table(TWO)], [1, 3], by_day=True, signs_apart=signs_apart
    )
    above = 1.0 * RISES[0] + 4.0 * RISES[1]
    below = -1.0 * RISES[2]
    value = max(above, -below) if signs_apart else abs(above + below)
    record = _by_day(result)
    assert record.value == pytest.approx(value, rel=1e-6)
    assert (
        f"the windows with late days above 0 cost {above:.6g}, those with days below 0 "
        f"{below:.6g}"
    ) in record.message
    assert ("the larger in size" in record.message) is signs_apart
    assert f"{value:.6g} too high" in record.message
    assert "the sum is below 0, and its size is given" in record.message
    # the 4 late days in the two days of window 1, not the -1 in the one of window 2
    assert "at most 2 late days a day" in record.message
    assert "late days by month: 2012-01 4" in record.message


def test_by_day_gives_the_largest_sum_and_the_most_late_days_as_records(run):
    """The efficiency rises in window 0 and falls in window 1, and both are late."""
    run.output_of()
    run.sensitivity([*_silent(0, A), *_silent(1, A)])
    result = run.late(by_day=True)
    first = 2.5 * RISES[0]
    largest, most = (_by_day(result, check=c) for c in (LARGEST, MOST))
    assert largest.value == pytest.approx(first, rel=1e-6)
    assert largest.value > _by_day(result).value
    assert largest.message == (
        f"the sum behind late_efficiency_by_day was largest in size, {first:.6g}, at "
        f"2012-01-02T00:00:00: the efficiency may read about {first:.6g} too low there "
        "(an estimate)"
    )
    # as many a day in both windows: the first is named
    assert most.value == pytest.approx(2.5)
    assert most.message == (
        "at most 2.5 late days a day, in the window to 2012-01-02T00:00:00"
    )
    for record in (largest, most):
        assert (record.level, record.quantity) == ("info", ALK)
        assert record.when == _by_day(result).when


@pytest.mark.parametrize(
    "late, rises, signs_apart",
    [
        ([1.0, 1.0], [0.1, -0.2], False),
        ([1.0, 1.0], [0.1, -0.2 * (1 - 1e-12)], False),
        ([1.0, 1.0, -1.0], [0.1, -0.05, 0.1 * (1 - 1e-12)], True),
    ],
)
def test_a_sum_as_large_at_the_end_is_the_largest(
    monkeypatch, late, rises, signs_apart
):
    """It was 0.1 after the first window and is -0.1 at the end."""
    ends = np.arange("2012-01-02", "2012-01-05", dtype="datetime64[D]")[: len(late)]
    ends = ends.astype("datetime64[s]")
    monkeypatch.setattr(cdr_lite_late_days, "_rises", lambda table, j: (ends, rises))
    windows = [(t, t, x, x) for t, x in zip(ends, late, strict=True)]
    count = SimpleNamespace(late_windows=windows, below=min(0.0, *late))
    found = cdr_lite_late_days._by_day(count, None, 0, signs_apart, 0.4)
    assert found[LARGEST]["value"] == pytest.approx(-0.1)
    assert (
        f"at {ends[-1]}: the efficiency may read about 0.1 too high there"
        in (found[LARGEST]["message"])
    )
    assert "about 0.1 too high (estimated" in found[BY_DAY]["message"]
    assert "largest in size" not in found[BY_DAY]["message"]


def test_the_fullest_window_is_named(monkeypatch):
    ends = np.array(["2012-01-02", "2012-01-04", "2012-01-05"], "datetime64[s]")
    monkeypatch.setattr(
        cdr_lite_late_days, "_rises", lambda table, j: (ends, [0.1] * 3)
    )
    windows = [
        (t, t, late, a_day)
        for t, late, a_day in zip(ends, (1.0, 3.0, 1.2), (1.0, 1.5, 1.2), strict=True)
    ]
    count = SimpleNamespace(late_windows=windows, below=0.0)
    found = cdr_lite_late_days._by_day(count, None, 0, False, 0.4)[MOST]
    assert found["value"] == 1.5
    assert found["message"].endswith("in the window to 2012-01-04T00:00:00")


def test_the_largest_sum_keeps_its_sign_and_can_be_that_at_the_end(run):
    """The one late window is that in which the efficiency falls."""
    run.output_of()
    run.sensitivity(_silent(1, A))
    result = run.late(by_day=True)
    record = _by_day(result, check=LARGEST)
    assert record.value == pytest.approx(5.0 * RISES[1], rel=1e-6)
    assert record.value == pytest.approx(-_by_day(result).value)
    assert "at 2012-01-04T00:00:00: the efficiency may read about" in record.message
    assert "too high there" in record.message


def test_by_day_keeps_a_rise_below_0(run):
    """The one late window is that in which the efficiency falls."""
    run.output_of()
    run.sensitivity(_silent(1, A))
    record = _by_day(run.late(by_day=True))
    assert record.value == pytest.approx(5.0 * -RISES[1], rel=1e-6)
    assert "too high (estimated" in record.message
    assert "the sum is below 0, and its size is given" in record.message
    assert "the windows with late days above 0" not in record.message


@pytest.mark.parametrize("signs_apart", [False, True])
def test_by_day_says_where_the_sum_was_largest(run, signs_apart):
    """Late in windows 0 and 1; the efficiency falls in window 1."""
    run.output_of()
    run.sensitivity([*_silent(0, A), *_silent(1, A)])
    record = _by_day(run.late(by_day=True, signs_apart=signs_apart))
    first = 2.5 * RISES[0]
    assert record.value == pytest.approx(first + 5.0 * RISES[1], rel=1e-6)
    assert f"largest in size, {first:.6g}, at 2012-01-02T00:00:00:" in record.message


def test_by_day_of_a_release_that_begins_inside_a_window(toy):
    """The removal begins at day 2: 0.144 in the one day of window 1 that is after."""
    toy.sensitivity(_silent(1, A), name="b")
    record = _by_day(toy.late(by_day=True), "removal")
    # half of two days, with the stand-in 10
    assert record.value == pytest.approx(10.0 * 6220.8 / 43200, rel=1e-6)


def test_by_day_without_late_days_is_0(run):
    run.output_of()
    run.sensitivity([])
    record = _by_day(run.late(by_day=True))
    assert (record.level, record.value) == ("info", 0)
    assert record.message.endswith("late days by month: none")
    assert "late days a day" not in record.message
    result = run.late(by_day=True)
    assert [_by_day(result, check=c).value for c in (LARGEST, MOST)] == [0, 0]
    assert _by_day(result, check=LARGEST).message == (
        "the sum behind late_efficiency_by_day was 0 at the end of every window"
    )


@pytest.mark.parametrize(
    "windows, months",
    [
        # the second window ends in February and its middle is in January
        ([(29, 30), (30, 31.5), (31.5, 33)], "2012-01 6.25, 2012-02 -7.5"),
        # the second begins in January and its middle is in February
        ([(29, 30.5), (30.5, 32.5), (32.5, 33)], "2012-01 3.75, 2012-02 2.5"),
    ],
)
def test_by_day_gives_the_late_days_by_the_month_of_the_middle(run, windows, months):
    run.write_forcing(days=(29, 29.5, 31, 33, 39))
    run.output_of(windows=windows)
    silent = [s for k in range(3) for s in _silent(k, A)]
    run.sensitivity(silent, windows=windows)
    message = _by_day(run.late(by_day=True)).message
    assert message.endswith(f"late days by month: {months}")


def _says_the_same(result, release="alkaline"):
    found = _by_id(result.records)
    other = found[f"late_efficiency.{release}"]
    fields = ("message", "cause", "quantity", "when")
    for check in (BY_DAY, LARGEST, MOST):
        record = found[f"{check}.{release}"]
        assert (record.level, record.value) == (UNEVALUATED, None)
        for f in fields:
            assert getattr(record, f) == getattr(other, f)
    return record


def _no_efficiency(run):
    run.output_of(**{FG_OAE: None})
    run.sensitivity()


def _not_finite_flux(run):
    run.output_of(**{FG_OAE: [1e-6, np.nan, 1e-5]})
    run.sensitivity()


@pytest.mark.parametrize("spoil", [_gap, _no_efficiency, _not_finite_flux])
def test_by_day_is_unevaluated_where_late_efficiency_is(run, spoil):
    spoil(run)
    result = run.late(by_day=True)
    assert _says_the_same(result).cause == FAULT
    assert np.isnan(result.table.set_index("release").loc["alkaline", BY_DAY])


def test_by_day_of_a_release_not_begun_or_not_fed(run):
    run.output_of((0,))
    run.sensitivity()
    assert _says_the_same(run.late(by_day=True), "removal").cause == NOT_DUE
    run.write_forcing(rates=(("alkaline", ALK, (0, 1000, 0, 0, 0)),))
    run.output_of(**{f"int_z_{DOR}": None, FG_DOR: None})
    assert _says_the_same(run.late(by_day=True), DOR).cause is None


def test_by_day_when_nothing_can_be_read(toy):
    toy.forcing.unlink()
    result = toy.late(by_day=True)
    found = _by_id(result.records)
    assert list(found)[-4:] == [BY_DAY, LARGEST, MOST, "late_days_read"]
    record, other = found[BY_DAY], found["late_efficiency"]
    assert (record.level, record.cause, record.value) == (UNEVALUATED, FAULT, None)
    assert (record.message, record.quantity) == (other.message, "(all)")


def test_by_day_of_a_late_window_that_the_efficiency_lacks_is_a_fault(toy, monkeypatch):
    evaluate = cdr_lite._evaluate

    def short(*args, **kwargs):
        table, causes = evaluate(*args, **kwargs)
        return table.isel(time=slice(0, -1)), causes

    monkeypatch.setattr(cdr_lite, "_evaluate", short)
    result = toy.late(by_day=True)
    for check in (BY_DAY, LARGEST, MOST):
        record = _by_day(result, check=check)
        assert (record.level, record.cause, record.value) == (UNEVALUATED, FAULT, None)
        assert "no window that ends at 2012-01-05T00:00:00" in record.message
    assert _by_id(result.records)["late_efficiency.alkaline"].level == "info"
    row = result.table.set_index("release").loc["alkaline"]
    assert "no window that ends at" in row["problem"] and np.isnan(row[BY_DAY])


@pytest.mark.parametrize("signs_apart", [False, True])
def test_by_day_adds_three_records_and_one_column_and_no_more(toy, signs_apart):
    tables = [toy.factor_table(TWO)]
    off = toy.late(tables, [1, 3], signs_apart=signs_apart)
    on = toy.late(tables, [1, 3], signs_apart=signs_apart, by_day=True)
    added = [r for r in on.records if r not in off.records]
    assert [r.id for r in added] == [
        f"cdr_lite.{check}.{release}"
        for release in ("alkaline", "removal")
        for check in (BY_DAY, LARGEST, MOST)
    ]
    assert [r for r in on.records if r not in added] == off.records
    assert not any(BY_DAY in r.id or "by month" in r.message for r in off.records)
    assert BY_DAY not in off.table.columns
    pd.testing.assert_frame_equal(on.table.drop(columns=BY_DAY), off.table)


@pytest.mark.parametrize("value", [1, 0, "yes", None])
def test_by_day_that_is_not_a_bool_is_refused(toy, value):
    with pytest.raises(ValueError, match="by_day: give true or false"):
        toy.late(by_day=value)


def test_by_day_comes_through_a_check_page(toy, tmp_path):
    args = {
        "files": str(toy.output),
        "sensitivities": str(toy.gas),
        "grid": str(toy.grid),
        "forcing": str(toy.forcing),
        "factors": [str(toy.factor_table(TWO))],
        "restarts": [_day(1), _day(3)],
        "slow_above": SLOW,
        "unread_factor": UNREAD,
        "by_day": True,
    }
    call = "ocean_metrics.cdr_lite_late_days:late_days"
    page = {"title": "Late days", "check": {"call": call, "args": args}}
    suite = tmp_path / "suite.yaml"
    doc = {"name": "late", "output_dir": str(tmp_path / "out"), "pages": [page]}
    suite.write_text(yaml.safe_dump(doc | {"cover": False, "pdf": False}))
    result = run_suite(suite)
    records = json.loads(result.checks_file.read_text())["checks"]
    values = {r["id"]: r["value"] for r in records}
    by_hand = abs(1.0 * RISES[0] + 4.0 * RISES[1] - 1.0 * RISES[2])
    assert values[f"cdr_lite.{BY_DAY}.alkaline"] == pytest.approx(by_hand, rel=1e-6)
