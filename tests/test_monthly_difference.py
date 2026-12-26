"""``region_checks.monthly_difference``: one month's surface field beside another's.

The runs are the small synthetic ROMS files of ``test_region_checks`` (3 levels, a 3 x 4
grid with one land cell) with fields added, their cells of unequal area. The region is row
1, whose four cells have areas in the ratio 5 : 6 : 7 : 8.
"""

from __future__ import annotations

import json
import weakref
from dataclasses import dataclass

import netCDF4
import numpy as np
import pandas as pd
import pytest
import yaml

from ocean_metrics import region_checks
from ocean_metrics.checks import FAULT, NOT_DUE, UNEVALUATED, judge
from ocean_metrics.limits import Limits
from ocean_metrics.region_checks import monthly_difference
from ocean_metrics.run_reading import Run
from ocean_metrics.suites.run import run_suite
from tests.test_region_checks import (
    DAY,
    LAND,
    NS,
    NX,
    NY,
    ROW1,
    _days_since_epoch,
    by_id,
    write_mask,
    write_run,
    write_table,
)
from tests.test_region_checks import register as register  # a fixture

PN = 1 / (5000.0 * (1.0 + np.arange(NY * NX).reshape(NY, NX)))
MEAN = "monthly_difference.mean.x"
WITHIN = "monthly_difference.within.x"
LARGEST = "monthly_difference.largest.x"


def row(values, elsewhere=1000.0):
    """Return a field with ``values`` in the region's four cells."""
    out = np.full((NY, NX), elsewhere)
    out[1] = values
    out[LAND] = np.nan
    return out


def area_mean(values):
    return float(np.dot([5, 6, 7, 8], np.broadcast_to(values, 4)) / 26)


def month(when):
    """Return one window that is the whole calendar month."""
    period = pd.Period(when, freq="M")
    return [(f"{when}-01", period.days_in_month)]


def months(*when):
    return [w for one in when for w in month(one)]


def daily(first, last):
    return [(str(d.date()), 1) for d in pd.date_range(first, last)]


@pytest.fixture
def model(tmp_path, register):
    """Return ``make(windows, ALK=value, ...) -> source``.

    A value is a scalar, a field, or a function of the record; ``windowed=False`` writes
    daily records without averaging windows, stamped at their ends.
    """
    count = iter(range(1000))

    def make(windows, windowed=True, units="mmol/m^3", pn=PN, lon0=200.0, **fields):
        path = tmp_path / f"run{next(count)}.nc"
        starts = [start for start, _ in windows]
        salt = fields.pop("salt", 35.0)
        write_run(
            path,
            starts,
            salt=salt,
            pn=pn,
            lon0=lon0,
            stamp="window" if windowed else 1.0,
        )
        with netCDF4.Dataset(path, "a") as nc:
            if windowed:
                begins = np.array([_days_since_epoch(d) * DAY for d in starts])
                ends = begins + DAY * np.array([n for _, n in windows])
                nc["avg_begin_time"][:] = begins
                nc["avg_end_time"][:] = ends
                nc["ocean_time"][:] = (begins + ends) / 2
            for name, value in fields.items():
                var = nc.createVariable(name, "f8", ("time", "eta_rho", "xi_rho"))
                if units is not None:
                    var.units = units
                var[:] = np.stack(
                    [
                        np.broadcast_to(
                            value(i) if callable(value) else value, (NY, NX)
                        )
                        for i in range(len(windows))
                    ]
                )
        return register(path)

    return make


def per_record(*values):
    return lambda i: values[i]


@pytest.fixture
def check(tmp_path):
    """Return ``call(source, reference, variable="ALK", cells=ROW1, **kw)``, by id."""

    def call(source, reference, variable="ALK", cells=ROW1, **kw):
        mask = write_mask(tmp_path / "region.nc", cells)
        kw.setdefault("name", "x")
        return by_id(monthly_difference(source, reference, variable, mask, **kw))

    return call


def when(got, check_id, month):
    (one,) = [r for r in got[check_id] if r.when == month]
    return one


def only(got, check_id=MEAN):
    (one,) = got[check_id]
    return one


def unfit(record, cause, *words):
    assert (record.level, record.cause, record.value) == (UNEVALUATED, cause, None)
    for word in words:
        assert word in record.message


# -- the numbers --------------------------------------------------------------------------


def test_this_year_minus_last_is_by_area(model, check):
    run = model(
        months("2011-01", *[f"2011-{m:02d}" for m in range(2, 13)], "2012-01"),
        ALK=lambda i: row([2, 4, 6, 8] if i == 12 else [1, 2, 3, 4]),
    )
    got = check(run, run, years_later=1)
    record = only(got)
    assert (record.when, record.level, record.quantity) == ("2012-01", None, "ALK")
    assert record.value == pytest.approx(area_mean([1, 2, 3, 4]))
    now, then = area_mean([2, 4, 6, 8]), area_mean([1, 2, 3, 4])
    for words in (
        f"in 2012-01 the region's mean of ALK is {now:.6g} mmol/m^3",
        f"in 2011-01 that of ALK is {then:.6g} mmol/m^3",
        "(1 records, 2011-01-01 to 2011-01-31)",
    ):
        assert words in record.message
    largest = only(got, LARGEST)
    assert (largest.level, largest.when) == ("info", "2012-01")
    assert largest.value == record.value


def test_a_month_is_the_windows_with_their_middle_in_it_weighted_by_days(model, check):
    windows = [
        ("2012-01-01", 29),
        ("2012-01-30", 4),  # its middle is 00:00 of 1 February
        ("2012-02-03", 24),
        ("2012-02-27", 7),
        ("2012-03-05", 24),
        ("2012-03-29", 5),
        ("2012-04-03", 28),
    ]
    run = model(windows, ALK=per_record(1.0, 10.0, 3.0, 100.0, 5.0, 50.0, 7.0))
    zero = model(months("2011-01", "2011-02", "2011-03", "2011-04"), ALK=0.0)
    got = check(run, zero, years_later=1)
    values = {r.when: r.value for r in got[MEAN]}
    assert values == pytest.approx(
        {
            "2012-01": 1.0,
            "2012-02": (10 * 4 + 3 * 24) / 28,
            "2012-03": (100 * 7 + 5 * 24 + 50 * 5) / 36,
            "2012-04": 7.0,
        }
    )
    february = when(got, MEAN, "2012-02").message
    assert "(2 records, 2012-01-30 to 2012-02-26)" in february
    assert "(1 records, 2011-02-01 to 2011-02-28)" in february


def test_daily_records_without_windows_are_their_one_day(model, check):
    days = daily("2012-01-01", "2012-01-31")
    plain = model(days, windowed=False, ALK=lambda i: float(i))
    windowed = model(days, ALK=lambda i: float(i))
    got = check(plain, windowed)
    assert [r.when for r in got[MEAN]] == ["2012-01"]
    record = only(got)
    assert record.value == 0.0
    assert record.message.count("(31 records, 2012-01-01 to 2012-01-31)") == 2


def test_relative_is_in_per_cent_of_the_size_of_the_references_mean(model, check):
    ref = model(month("2012-01"), ALK=-4.0)
    run = model(month("2012-01"), ALK=-3.0)
    got = check(run, ref, relative=True)
    record = only(got)
    assert record.value == pytest.approx(25.0)
    assert "+25 per cent" in record.message
    assert only(got, LARGEST).value == pytest.approx(25.0)


def test_relative_to_a_mean_of_zero_could_not_be_evaluated(model, check):
    got = check(
        model(month("2012-01"), ALK=1.0),
        model(month("2012-01"), ALK=0.0),
        relative=True,
    )
    unfit(only(got), FAULT, "is 0")


def test_two_runs_with_other_field_names_differ_window_by_window(model, check):
    windows = [("2012-01-01", 7), ("2012-01-08", 24)]
    one = model(windows, ALK_A=per_record(row([3, 3, 3, 3]), row([4, 4, 4, 4])))
    two = model(
        windows, ALK=per_record(row([1, 1, 1, 1]), row([1, 1, 1, 2])), ALK_A=99.0
    )
    record = only(check(one, two, "ALK_A", reference_variable="ALK"))
    first, second = 2.0, area_mean([3, 3, 3, 2])
    assert record.value == pytest.approx((7 * first + 24 * second) / 31)
    assert "that of ALK is" in record.message


def test_only_the_top_level_is_read(model, check):
    def salt(top):
        out = np.full((NS, NY, NX), 99.0)
        out[-1] = top
        return out

    one = model(month("2012-01"), salt=salt(35.0))
    two = model(month("2012-01"), salt=salt(34.0))
    assert only(check(one, two, "salt")).value == pytest.approx(1.0)


def test_29_february_on_one_side_only(model, check):
    days = daily("2011-02-01", "2012-02-29")
    run = model(days, ALK=lambda i: float(pd.Timestamp(days[i][0]).day))
    got = check(run, run, years_later=1, first="2012-02")
    record = only(got)
    assert record.value == pytest.approx(15.0 - 14.5)
    assert "(29 records, " in record.message and "(28 records, " in record.message


def test_the_same_source_twice_differs_by_nothing(model, check):
    run = model(months("2012-01", "2012-02"), ALK=row([1.5, 2.5, 3.5, 4.5]))
    got = check(run, run)
    assert [r.value for r in got[MEAN]] == [0.0, 0.0]


def test_each_record_is_read_once(model, check, monkeypatch):
    years = [f"{y}-{m:02d}" for y in (2010, 2011, 2012) for m in range(1, 13)]
    run = model(months(*years), ALK=1.0)
    reads = []
    read = Run.read

    def counted(self, name, i, level=None):
        reads.append((name, i))
        return read(self, name, i, level=level)

    monkeypatch.setattr(Run, "read", counted)
    got = check(run, run, years_later=1, salt_source=run, skip_zero=True)
    assert len(got[MEAN]) == 24
    assert sorted(reads) == sorted((n, i) for n in ("ALK", "salt") for i in range(36))


# -- at salinity 35 -----------------------------------------------------------------------

# a cell beside a river among three at sea
SALT = row([1e-6, 34.0, 35.0, 36.0], elsewhere=35.0)
#: 31 days of windows that lie around January: the last day is 2 February
WINDOWS = [("2012-01-03", 24), ("2012-01-27", 7)]
ONE = pd.Timedelta(days=1)


def salt_on(day):
    return SALT * (1 + 0.01 * (pd.Timestamp(day) - pd.Timestamp("2012-01-01")).days)


def salty_field(k):
    """Return records of ``k x salt``, the salt the mean over the record's window."""

    def field(i):
        start, n = WINDOWS[i]
        return k * np.mean(
            [salt_on(d) for d, _ in daily(start, pd.Timestamp(start) + (n - 1) * ONE)],
            axis=0,
        )

    return field


def test_at_salinity_35_over_the_very_days_of_the_fields_records(model, check):
    days = daily("2012-01-01", "2012-02-02")

    def salt(i):
        return np.broadcast_to(salt_on(days[i][0]), (NS, NY, NX))

    # January's windows run from 3 January to 2 February
    windows = [("2011-12-02", 32), *WINDOWS]

    def field(k):
        return lambda i: k * SALT if i == 0 else salty_field(k)(i - 1)

    one, two = model(windows, ALK=field(66.0)), model(windows, ALK=field(65.0))
    salinity = model(days, salt=salt)
    got = check(
        one,
        two,
        salt_source=salinity,
        reference_salt_source=salinity,
        first="2012-01",
    )
    record = only(got)
    assert record.value == pytest.approx(35.0, abs=1e-6)
    assert f"{35 * 66:.6g} mmol/m^3 at salinity 35" in record.message


def test_the_regional_means_are_divided_not_the_cells(model, check):
    one = model(month("2012-01"), ALK=70.0, salt=np.broadcast_to(SALT, (NS, NY, NX)))
    two = model(month("2012-01"), ALK=0.0, salt=35.0)
    record = only(check(one, two, salt_source=one, reference_salt_source=two))
    assert record.value == pytest.approx(35 * 70 / area_mean([1e-6, 34, 35, 36]))


def test_one_source_has_the_references_salinity_in_the_sources(model, check):
    run = model(
        months(*[f"2011-{m:02d}" for m in range(1, 13)], "2012-01"),
        ALK=70.0,
        salt=lambda i: np.full((NS, NY, NX), 35.0 if i == 12 else 70.0),
    )
    got = check(run, run, years_later=1, salt_source=run)
    assert only(got).value == pytest.approx(70.0 - 35.0)


@pytest.mark.parametrize(
    "windows, words",
    [
        ([("2012-01-01", 30)], "1 day(s) missing"),
        ([("2012-01-01", 30), ("2012-01-31", 2)], "reaches beyond"),
    ],
)
def test_salinity_that_does_not_fill_the_fields_days_is_a_fault(
    model, check, windows, words
):
    run = model(month("2012-01"), ALK=1.0)
    salinity = model(windows)
    got = check(run, run, salt_source=salinity)
    unfit(only(got), FAULT, words, f"the salinity's source {salinity!r}")


def test_salinity_in_windows_that_fill_the_days_is_weighted_by_them(model, check):
    run = model(month("2012-01"), ALK=70.0)
    salinity = model(
        [("2012-01-01", 1), ("2012-01-02", 30)],
        salt=lambda i: np.full((NS, NY, NX), [4.0, 35.0][i]),
    )
    got = check(
        run,
        model(month("2012-01"), ALK=0.0),
        salt_source=salinity,
        reference_salt_source=salinity,
    )
    assert only(got).value == pytest.approx(35 * 70 / ((4 + 35 * 30) / 31))


def test_a_mean_salinity_of_zero_is_a_fault(model, check):
    run = model(month("2012-01"), ALK=1.0, salt=0.0)
    unfit(only(check(run, run, salt_source=run)), FAULT, "not above 0")


# -- the share within a line --------------------------------------------------------------


def test_within_counts_the_cells_on_and_under_the_line(model, check):
    one = model(month("2012-01"), ALK=row([11.25, 11.5, 11.75, 8.5]))
    two = model(month("2012-01"), ALK=row([10, 10, 10, 10]))
    got = check(one, two, within=1.5)
    record = only(got, WITHIN)
    assert (record.value, record.level) == (75.0, None)
    assert "3 of 4 cells" in record.message and "at most 1.5" in record.message
    assert only(got).value == pytest.approx(area_mean([1.25, 1.5, 1.75, -1.5]))


def test_within_is_of_each_cells_month_mean(model, check):
    windows = [("2012-01-01", 1), ("2012-01-02", 30)]
    one = model(windows, ALK=per_record(row([31, 0, 0, 0]), row([0, 0, 0, 0])))
    two = model(windows, ALK=row([0, 0, 0, 0]))
    assert only(check(one, two, within=1.0), WITHIN).value == 100.0


# -- what a month is ----------------------------------------------------------------------


@pytest.mark.parametrize("side", ["source", "reference"])
def test_a_day_missing_is_a_fault(model, check, side):
    days = daily("2012-01-01", "2012-01-31")
    holed = model([d for d in days if d[0] != "2012-01-05"], ALK=1.0)
    whole = model(days, ALK=1.0)
    pair = (holed, whole) if side == "source" else (whole, holed)
    got = check(*pair)
    unfit(only(got), FAULT, "1 day(s) missing", "2012-01-05", holed)
    unfit(only(got, LARGEST), FAULT, "2012-01")


def test_a_day_twice_is_a_fault(model, check):
    days = daily("2012-01-01", "2012-01-31")
    twice = model(sorted([*days, ("2012-01-31", 1)]), windowed=False, ALK=1.0)
    got = check(twice, model(days, ALK=1.0))
    unfit(only(got), FAULT, "more than once")


def test_a_month_the_source_ends_in_is_not_due(model, check):
    run = model(daily("2012-01-01", "2012-02-10"), ALK=1.0)
    ref = model(daily("2011-01-01", "2011-12-31"), ALK=1.0)
    got = check(run, ref, years_later=1, last="2012-03")
    assert when(got, MEAN, "2012-01").value == 0.0
    unfit(when(got, MEAN, "2012-02"), NOT_DUE, "missing", "2012-02-11")
    unfit(when(got, MEAN, "2012-03"), NOT_DUE, "2012-03-01")
    unfit(only(got, LARGEST), NOT_DUE, "2012-02")


def test_a_month_the_reference_lacks_is_a_fault_even_if_the_source_ends_in_it(
    model, check
):
    run = model(daily("2012-01-01", "2012-01-10"), ALK=1.0)
    ref = model(daily("2012-01-01", "2012-01-10"), ALK=1.0)
    unfit(only(check(run, ref)), FAULT, "to compare with", ref)


def test_two_fields_of_one_unfinished_source_are_not_due(model, check):
    run = model(daily("2012-01-01", "2012-01-10"), ALK=1.0, ALK_A=1.0)
    got = check(run, run, "ALK_A", reference_variable="ALK")
    unfit(only(got), NOT_DUE, "missing")


def test_an_unfinished_month_beside_a_whole_one_is_not_due(model, check):
    run = model(daily("2012-01-01", "2012-01-10"), ALK=1.0)
    ref = model(daily("2012-01-01", "2012-01-31"), ALK=1.0)
    unfit(only(check(run, ref)), NOT_DUE, "missing")


def test_two_runs_need_the_same_windows(model, check):
    one = model([("2012-01-01", 5), ("2012-01-06", 26)], ALK=1.0)
    two = model([("2012-01-01", 7), ("2012-01-08", 24)], ALK=1.0)
    got = check(one, two)
    unfit(only(got), FAULT, f"that of 2012-01-01 to 2012-01-05, in {one} alone")


def test_years_apart_need_not_have_the_same_windows(model, check):
    run = model(
        [("2011-01-01", 5), ("2011-01-06", 26), *daily("2011-02-01", "2012-01-31")],
        ALK=1.0,
    )
    got = check(run, run, years_later=1, first="2012-01")
    assert only(got).value == 0.0


def test_a_month_no_window_has_its_middle_in_is_unevaluated(model, check):
    run = model([("2012-01-01", 91)], ALK=1.0)
    ref = model([("2010-12-01", 31), ("2011-01-01", 90)], ALK=1.0)
    got = check(run, ref, years_later=1, first="2012-01", last="2012-01")
    unfit(only(got), FAULT, "2011-01")
    own = model(months("2011-01"), ALK=1.0)
    got = check(run, own, years_later=1, first="2012-01", last="2012-01")
    unfit(only(got), None, "has its middle in 2012-01")


# -- skip_zero ----------------------------------------------------------------------------


@pytest.mark.parametrize("side", [0, 1])
def test_a_zero_on_one_day_of_one_side_takes_the_cell_out_of_both(model, check, side):
    days = daily("2012-01-01", "2012-01-31")
    values = [[9, 5, 5, 6], [5, 5, 5, 5]]
    pair = [model(days, ALK=row(v)) for v in values]
    zeroed = row([0, *values[side][1:]])
    pair[side] = model(days, ALK=lambda i: zeroed if i == 3 else row(values[side]))
    got = check(*pair, skip_zero=True, within=0.5)
    expected = np.dot([6, 7, 8], [0, 0, 1]) / 21
    assert only(got).value == pytest.approx(expected)
    assert "1 cell(s) with a 0" in only(got).message
    assert "2 of the 3 cells used, of the region's 4," in only(got, WITHIN).message
    assert only(got, WITHIN).value == pytest.approx(100 * 2 / 3)


def test_without_skip_zero_a_zero_is_a_value(model, check):
    one = model(month("2012-01"), ALK=row([0, 5, 5, 5]))
    two = model(month("2012-01"), ALK=row([5, 5, 5, 5]))
    assert only(check(one, two)).value == pytest.approx(-25 / 26)


def test_every_cell_left_out_is_a_fault(model, check):
    run = model(month("2012-01"), ALK=row([0, 0, 0, 0]))
    unfit(only(check(run, run, skip_zero=True)), FAULT, "all 4 cells")


def test_the_cells_left_out_leave_the_salinity_too(model, check):
    one = model(
        month("2012-01"),
        ALK=row([0, 70, 70, 70]),
        salt=np.broadcast_to(row([1, 35, 35, 35], 35.0), (NS, NY, NX)),
    )
    two = model(month("2012-01"), ALK=35.0)
    got = check(one, two, salt_source=one, reference_salt_source=two, skip_zero=True)
    assert only(got).value == pytest.approx(70.0 - 35.0)


# -- records at an instant ----------------------------------------------------------------


def segments():
    """Return two segments of daily means, each between two records at an instant."""
    return [
        ("2012-01-01", 0),
        *daily("2012-01-01", "2012-01-31"),
        ("2012-02-01", 0),
        ("2012-02-01", 0),
        *daily("2012-02-01", "2012-02-29"),
        ("2012-03-01", 0),
    ]


def test_records_at_an_instant_are_passed_over(model, check):
    windows = segments()
    run = model(windows, ALK=lambda i: 3.0 if windows[i][1] else 999.0)
    ref = model(windows, ALK=lambda i: 1.0 if windows[i][1] else np.nan)
    got = check(run, ref, within=5.0)
    assert [(r.when, r.value, r.cause) for r in got[MEAN]] == [
        ("2012-01", 2.0, None),
        ("2012-02", 2.0, None),
    ]
    for record in [*got[MEAN], *got[WITHIN]]:
        for of in (run, ref):
            assert (
                f"4 record(s) of {of} at an instant are passed over" in record.message
            )
    assert "(31 records, 2012-01-01 to 2012-01-31)" in got[MEAN][0].message


def test_a_source_of_instants_alone_raises(model, check):
    run = model([("2012-01-01", 0), ("2012-02-01", 0)], ALK=1.0)
    with pytest.raises(ValueError, match="every record is at an instant"):
        check(run, run)


def test_month_sums_are_let_go_once_no_later_month_needs_them(
    model, check, monkeypatch
):
    years = [f"{y}-{m:02d}" for y in (2010, 2011, 2012) for m in range(1, 13)]
    run = model(months(*years), ALK=1.0)
    made, alive = [], []

    @dataclass(frozen=True)
    class Counted(region_checks._MonthSums):
        def __post_init__(self):
            made.append(weakref.ref(self))
            alive.append(sum(one() is not None for one in made))
            assert self.zero is None  # kept with skip_zero alone

    monkeypatch.setattr(region_checks, "_MonthSums", Counted)
    got = check(run, run, years_later=1)
    assert len(got[MEAN]) == 24 and len(made) == 36
    assert max(alive) == 13  # a year back, and the month being summed


# -- which months -------------------------------------------------------------------------


def three_months(model):
    run = model(months("2012-01", "2012-02", "2012-03"), ALK=per_record(2.0, -6.0, 3.0))
    return run, model(months("2012-01", "2012-02", "2012-03"), ALK=1.0)


def test_first_and_last_bound_the_months(model, check):
    got = check(*three_months(model), first="2012-02", last="2012-02")
    assert [r.when for r in got[MEAN]] == ["2012-02"]


def test_months_of_the_reference_that_the_source_does_not_hold_are_named(model, check):
    full = model(months("2012-01", "2012-02", "2012-03", "2012-04"), ALK=1.0)
    march = model(month("2012-03"), ALK=1.0)
    message = only(check(march, full), LARGEST).message
    words = f"of {full}, which {march} does not hold"
    assert f"2 month(s), 2012-01 to 2012-02 {words}" in message
    assert f"1 month(s), 2012-04 {words}" in message
    # months that first and last leave out are left out by them
    got = check(march, full, first="2012-03", last="2012-03")
    assert "not compared" not in only(got, LARGEST).message


def test_years_apart_name_no_month_of_the_reference(model, check):
    run = model(month("2012-01"), ALK=1.0)
    ref = model(months("2011-01", "2011-02", "2012-05"), ALK=1.0)
    message = only(check(run, ref, years_later=1), LARGEST).message
    assert "not compared" not in message


def test_one_source_and_a_month_of_other_months_windows_has_no_cause(model, check):
    run = model([("2011-12-01", 31), ("2012-01-01", 91)], ALK=1.0)
    got = check(run, run, first="2012-01", last="2012-01")
    unfit(only(got), None, "has its middle in 2012-01")


def test_two_runs_that_do_not_meet_name_both(model, check):
    january, march = model(month("2012-01"), ALK=1.0), model(month("2012-03"), ALK=1.0)
    record = only(check(january, march), LARGEST)
    assert record.level == UNEVALUATED
    assert f"2012-03 of {march}, which {january} does not hold" in record.message


@pytest.mark.parametrize("itself", [True, False])
def test_a_month_still_to_come_of_one_source_is_not_due(model, check, itself):
    days = daily("2012-01-01", "2012-07-15")
    run = model(days, ALK=1.0)
    ref = run if itself else model(days, ALK=1.0)
    got = check(run, ref, years_later=1, last="2013-09")
    for when_ in ("2013-07", "2013-09"):
        record = when(got, MEAN, when_)
        unfit(record, NOT_DUE if itself else FAULT, "missing")


def test_the_largest_is_the_largest_in_size_with_its_sign(model, check):
    largest = only(check(*three_months(model)), LARGEST)
    assert (largest.value, largest.when) == (-7.0, "2012-02")


def test_a_month_asked_for_that_the_source_does_not_hold_is_unevaluated(model, check):
    got = check(*three_months(model), first="2011-12")
    assert [r.when for r in got[MEAN]] == ["2012-01", "2012-02", "2012-03"]
    ref = model(months("2011-11", "2011-12", "2012-01"), ALK=1.0)
    got = check(model(month("2012-01"), ALK=1.0), ref, first="2011-12")
    unfit(when(got, MEAN, "2011-12"), FAULT, "missing")


def test_months_before_the_reference_begins_are_left_out_and_named(model, check):
    run = model(months(*[f"2011-{m:02d}" for m in range(1, 13)], "2012-01"), ALK=1.0)
    got = check(run, run, years_later=1)
    assert [r.when for r in got[MEAN]] == ["2012-01"]
    words = f"of {run}, whose counterparts are before {run} begins (2011-01)"
    assert (
        f"not compared: 12 month(s), 2011-01 to 2011-12 {words}"
        in only(got, LARGEST).message
    )
    got = check(run, run, years_later=1, first="2011-11")
    assert [r.when for r in got[MEAN]] == ["2012-01"]
    assert (
        f"not compared: 2 month(s), 2011-11 to 2011-12 {words}"
        in only(got, LARGEST).message
    )


def test_the_largest_with_a_month_missing_names_it_and_the_others(model, check):
    run = model(months("2012-01", "2012-03"), ALK=per_record(4.0, 2.0))
    ref = model(months("2012-01", "2012-02", "2012-03"), ALK=1.0)
    got = check(run, ref, last="2012-04")
    unfit(
        only(got, LARGEST),
        FAULT,
        "2 month(s) could not be had, the first 2012-02: source",
        "of the 2 had, the difference largest in size is +3 mmol/m^3 in 2012-01",
    )
    assert only(got, LARGEST).when == "2012-02"


def test_a_lost_month_outranks_an_earlier_one_still_to_come(model, check):
    run = model(daily("2012-01-01", "2012-01-10"), ALK=1.0)
    ref = model(month("2012-01"), ALK=1.0)
    got = check(run, ref, last="2012-02")
    assert when(got, MEAN, "2012-01").cause == NOT_DUE
    unfit(
        only(got, LARGEST),
        FAULT,
        "2 month(s) could not be had, the first lost: 2012-02, to compare",
        "none was had",
    )
    assert only(got, LARGEST).when == "2012-02"


@pytest.mark.parametrize("last, cause", [(None, NOT_DUE), ("2012-02", FAULT)])
def test_no_month_with_a_counterpart_could_not_be_evaluated(model, check, last, cause):
    run = model(months("2012-01", "2012-02"), ALK=1.0)
    got = check(run, run, years_later=1, last=last, within=1.0)
    assert sorted(got) == [LARGEST, MEAN, WITHIN]
    for check_id in got:
        unfit(only(got, check_id), cause, "has its counterpart")


# -- what raises --------------------------------------------------------------------------


def test_units_that_differ_raise_and_spellings_do_not(model, check):
    one = model(month("2012-01"), ALK=1.0)
    same = model(month("2012-01"), ALK=1.0, units="mmol m-3")
    assert only(check(one, same)).value == 0.0
    other = model(month("2012-01"), ALK=1.0, units="umol/kg")
    with pytest.raises(ValueError, match="units differ"):
        check(one, other)


@pytest.mark.parametrize("side", [0, 1])
def test_a_value_that_is_not_finite_raises_naming_it(model, check, side):
    pair = [model(month("2012-01"), ALK=1.0), model(month("2012-01"), ALK=1.0)]
    pair[side] = model(month("2012-01"), ALK=row([1, np.nan, 1, 1]))
    with pytest.raises(ValueError, match=rf"{pair[side]}.*surface ALK.*2012-01-16"):
        check(*pair)


@pytest.mark.parametrize(
    "argument", ["reference", "salt_source", "reference_salt_source"]
)
def test_a_source_on_another_grid_raises(model, check, argument):
    run = model(month("2012-01"), ALK=1.0)
    off = model(month("2012-01"), ALK=1.0, lon0=201.0)
    with pytest.raises(ValueError, match=rf"^{argument} .* is not on the grid"):
        if argument == "reference":
            check(run, off)
        elif argument == "salt_source":
            check(run, run, salt_source=off)
        else:
            check(run, run, salt_source=run, reference_salt_source=off)


@pytest.mark.parametrize(
    "kw, words",
    [
        ({"name": " "}, "name:"),
        ({"years_later": -1}, "years_later"),
        ({"years_later": 1.0}, "years_later"),
        ({"years_later": True}, "years_later"),
        ({"first": "2012-13"}, "first: give a month"),
        ({"last": "2012-1"}, "last: give a month"),
        ({"first": "2012-02", "last": "2012-01"}, "is after"),
        ({"within": 0.0}, "within: give"),
        ({"within": np.inf}, "within: give"),
        ({"within": True}, "within: give"),
        ({"within": 1.0, "relative": True}, "cannot be combined"),
        ({"within": 1.0, "salt_source": "a:b"}, "cannot be combined"),
        ({"reference_salt_source": "a:b"}, "without salt_source"),
    ],
)
def test_an_argument_that_does_not_fit_raises(model, check, kw, words):
    run = model(month("2012-01"), ALK=1.0)
    ref = model(month("2012-01"), ALK=1.0)
    with pytest.raises(ValueError, match=words):
        check(run, ref, **kw)


def test_another_reference_needs_its_own_salinity(model, check):
    run = model(month("2012-01"), ALK=1.0)
    ref = model(month("2012-01"), ALK=1.0)
    with pytest.raises(ValueError, match="give its salinity"):
        check(run, ref, salt_source=run)


# -- in a suite ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case, verdict",
    [("pass", "info"), ("drifts", "report"), ("a day missing", UNEVALUATED)],
)
def test_a_suite_judges_the_mean_and_the_share(tmp_path, model, case, verdict):
    shift = 4.0 if case == "drifts" else 0.0
    one = daily("2012-01-01", "2012-01-31")
    if case == "a day missing":
        del one[4]
    run = model(one, ALK=10.0 + shift)
    ref = model(daily("2012-01-01", "2012-01-31"), ALK=10.0)
    limits = {
        "monthly_difference.mean.x.*": {"report": {"below": -1, "above": 1}},
        "monthly_difference.within.x.*": {"report": {"below": 80}},
    }
    for entry in limits.values():
        entry["basis"] = "made up"
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"checks": limits}))
    write_table(tmp_path / "table.yaml", south={"lat": [10.5, 11.5]})
    args = {
        "source": run,
        "reference": ref,
        "variable": "ALK",
        "region_mask": str(tmp_path / "table.yaml"),
        "mask_variable": "south",
        "name": "x",
        "within": 3.0,
    }
    call = "ocean_metrics.region_checks:monthly_difference"
    page = {"title": "difference", "check": {"call": call, "args": args}}
    suite = tmp_path / "suite.yaml"
    doc = {"name": "drift", "limits": "limits.yaml", "pages": [page]}
    doc["output_dir"] = str(tmp_path / "out")
    suite.write_text(yaml.safe_dump(doc))
    result = run_suite(suite)
    assert result.verdict == verdict
    records = {r["id"]: r for r in json.loads(result.checks_file.read_text())["checks"]}
    assert sorted(records) == [f"{i}.south" for i in (LARGEST, MEAN, WITHIN)]
    mean = records[f"{MEAN}.south"]
    assert mean["message"].startswith("region south: ")
    if case == "pass":
        assert mean["level"] == "pass"
    if case == "drifts":
        assert records[f"{WITHIN}.south"]["level"] == "report"


# -- the year of a monthly difference ------------------------------------------------------

YEAR = "monthly_difference.year.x"
ABOVE = "monthly_difference.months_above.x"
BELOW = "monthly_difference.months_below.x"
THREE = (YEAR, ABOVE, BELOW)
#: made-up monthly differences: 7 above 1.5, 2 below -1.5; they add up to 18
DIFFERENCES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, -1.0, -2.0, -3.0]


def two_years(model, differences=DIFFERENCES, first="2011-01-01", last="2012-12-31"):
    """Return a run of monthly windows: 100 in 2011, 100 + ``differences`` in 2012."""
    when = [
        str(m) for m in pd.period_range(first, last, freq="M") if m.year in (2011, 2012)
    ]

    def alk(i):
        month = pd.Period(when[i], freq="M")
        return 100.0 + (differences[month.month - 1] if month.year == 2012 else 0.0)

    return model(months(*when), ALK=alk)


def test_a_year_is_the_mean_and_the_months_beyond_the_line(model, check):
    run = two_years(model)
    got = check(run, run, years_later=1, year_line=1.5)
    for check_id, value in zip(THREE, (1.5, 7, 2), strict=True):
        record = only(got, check_id)  # the reference year of the run gives none
        assert (record.when, record.level, record.quantity) == ("2012", None, "ALK")
        assert record.value == pytest.approx(value)
        assert record.message == only(got, YEAR).message
    assert only(got, YEAR).message == (
        "in 2012 the mean of the twelve monthly differences of ALK is +1.5 mmol/m^3; "
        "7 month(s) are above 1.5 mmol/m^3 and 2 below -1.5 mmol/m^3: 2012-03 (+2), "
        "2012-04 (+3), 2012-05 (+4), 2012-06 (+5), 2012-07 (+4), 2012-08 (+3), "
        "2012-09 (+2), 2012-11 (-2), 2012-12 (-3)"
    )


def test_each_month_counts_the_same_in_a_year(model, check):
    run = two_years(model, [31.0, -29.0] + [0.0] * 10)
    got = check(run, run, years_later=1, year_line=100.0)
    assert only(got, YEAR).value == pytest.approx(2.0 / 12)
    assert only(got, ABOVE).value == only(got, BELOW).value == 0
    assert "none beyond the line" in only(got, YEAR).message


def test_the_year_records_come_before_largest_and_change_nothing_else(model, tmp_path):
    run = two_years(model)
    mask = write_mask(tmp_path / "region.nc", ROW1)
    args = (run, run, "ALK", mask)
    plain = monthly_difference(*args, name="x", years_later=1)
    got = monthly_difference(*args, name="x", years_later=1, year_line=1.5)
    assert [r.id for r in got[-4:]] == [*THREE, LARGEST]
    assert got[:-4] + got[-1:] == plain
    assert not {r.id for r in plain} & set(THREE)


def test_the_counts_are_those_of_a_limit_at_the_line(model, check):
    run = two_years(model)
    values = [r.value for r in check(run, run, years_later=1)[MEAN]]
    line = abs(values[2])  # exactly the size of a month: not beyond it, on either side
    got = check(run, run, years_later=1, year_line=line)
    limits = Limits.model_validate(
        {"checks": {MEAN: {"report": {"below": -line, "above": line}, "basis": "b"}}}
    )
    reported = [r.value for r in got[MEAN] if judge(r, limits).level == "report"]
    assert only(got, ABOVE).value == sum(v > 0 for v in reported)
    assert only(got, BELOW).value == sum(v < 0 for v in reported)
    assert only(got, ABOVE).value + only(got, BELOW).value == sum(
        abs(v) > line for v in values
    )


def test_a_line_on_a_relative_difference_is_in_per_cent(model, check):
    run = two_years(model)
    got = check(run, run, years_later=1, relative=True, year_line=1.5, salt_source=run)
    assert only(got, ABOVE).value == 7
    assert "7 month(s) are above 1.5 per cent" in only(got, YEAR).message


@pytest.mark.parametrize(
    "kwargs, cause, words",
    [
        ({"last": "2012-10"}, None, ["lacks 2 of its 12", "2012-11", "by last"]),
        ({"first": "2012-03"}, None, ["lacks 2 of its 12", "2012-01", "by first"]),
    ],
)
def test_a_year_cut_by_an_argument_is_not_a_year(model, check, kwargs, cause, words):
    run = two_years(model)
    got = check(run, run, years_later=1, year_line=1.5, **kwargs)
    for check_id in THREE:
        unfit(only(got, check_id), cause, *words)
        assert only(got, check_id).when == "2012"


def test_a_year_the_run_has_not_finished_is_not_due(model, check):
    run = two_years(model, last="2012-10-31")
    got = check(run, run, years_later=1, year_line=1.5, last="2012-11")
    record = only(got, YEAR)
    # December is cut by last, which outranks November, still to come
    unfit(record, None, "lacks 2 of its 12", "the first 2012-11", "2012-12: not comp")
    got = check(run, run, years_later=1, year_line=1.5)
    unfit(only(got, YEAR), NOT_DUE, "lacks 2 of its 12", "the first 2012-11")


def test_a_year_with_a_lost_month_is_a_fault(model, check):
    when = [f"{y}-{m:02d}" for y in (2011, 2012) for m in range(1, 13)]
    when.remove("2012-05")
    run = model(months(*when[:-1]), ALK=100.0)
    got = check(run, run, years_later=1, year_line=1.5)
    unfit(only(got, YEAR), FAULT, "lacks 2 of its 12", "the first 2012-05")


def test_a_counterpart_before_the_reference_begins_has_no_cause(model, check):
    run = two_years(model, first="2011-03-01", last="2012-10-31")
    got = check(run, run, years_later=1, year_line=1.5)
    record = only(got, YEAR)
    # January and February never, November and December still to come
    unfit(record, None, "lacks 4 of its 12", "the first 2012-01", "2011-01")


@pytest.mark.parametrize("kwargs", [{}, {"first": "2012-01"}])
def test_a_year_before_the_source_begins_has_no_cause(model, check, kwargs):
    run = model(months(*[f"2012-{m:02d}" for m in range(3, 13)]), ALK=1.0)
    ref = model(months(*[f"2012-{m:02d}" for m in range(1, 13)]), ALK=1.0)
    got = check(run, ref, year_line=1.5, **kwargs)
    unfit(only(got, YEAR), None, "lacks 2 of its 12", "the first 2012-01")


def test_a_year_before_another_reference_begins_has_no_cause(model, check):
    run = model(months(*[f"2012-{m:02d}" for m in range(1, 13)]), ALK=1.0)
    ref = model(months(*[f"2012-{m:02d}" for m in range(3, 13)]), ALK=1.0)
    got = check(run, ref, year_line=1.5)
    unfit(only(got, YEAR), None, "lacks 2 of its 12", "the first 2012-01")


def test_a_year_without_any_month_compared_gives_no_record(model, check):
    run = model(months("2012-01", "2012-02"), ALK=1.0)
    got = check(run, run, years_later=1, year_line=1.5)
    assert not set(got) & set(THREE)
    assert only(got, MEAN).level == UNEVALUATED


@pytest.mark.parametrize("line", [True, 0, -1.0, float("nan"), float("inf"), "2"])
def test_a_year_line_that_is_no_line_is_refused(model, check, line):
    run = model(month("2012-01"), ALK=1.0)
    with pytest.raises(ValueError, match="year_line: give a finite number above 0"):
        check(run, run, year_line=line)


def test_a_lost_month_outranks_a_cut_one_and_is_named(model, check):
    when = [f"{y}-{m:02d}" for y in (2011, 2012) for m in range(1, 13)]
    when.remove("2012-05")
    run = model(months(*when), ALK=100.0)
    got = check(run, run, years_later=1, year_line=1.5, first="2012-02")
    unfit(
        only(got, YEAR),
        FAULT,
        "lacks 2 of its 12",
        "the first 2012-01",
        "; the cause is that of 2012-05: ",
    )


def test_two_sources_that_end_alike_leave_a_year_not_due(model, check):
    when = months(*[f"2012-{m:02d}" for m in range(1, 9)])
    got = check(model(when, ALK=2.0), model(when, ALK=1.0), year_line=1.5)
    unfit(only(got, YEAR), NOT_DUE, "lacks 4 of its 12", "the first 2012-09")
    assert [r.when for r in got[MEAN]] == [f"2012-{m:02d}" for m in range(1, 9)]


def test_a_reference_that_ends_first_is_a_fault_for_the_year(model, check):
    run = model(months(*[f"2012-{m:02d}" for m in range(1, 13)]), ALK=1.0)
    ref = model(months(*[f"2012-{m:02d}" for m in range(1, 9)]), ALK=1.0)
    got = check(run, ref, year_line=1.5)
    unfit(only(got, YEAR), FAULT, "lacks 4 of its 12", "the first 2012-09")


@pytest.mark.parametrize("last, cause", [("2013-02", None), ("2013-12", NOT_DUE)])
def test_a_year_asked_for_and_not_reached_has_its_records(model, check, last, cause):
    run = two_years(model)
    got = check(run, run, years_later=1, year_line=1.5, last=last)
    for check_id in THREE:
        first, second = got[check_id]
        assert (first.when, second.when) == ("2012", "2013")
        unfit(second, cause, "lacks 12 of its 12", "the first 2013-01")


def test_a_month_just_beyond_the_line_does_not_read_as_on_it(model, check):
    run = two_years(model, [4.00001] + [0.0] * 11)
    got = check(run, run, years_later=1, year_line=4.0)
    assert "2012-01 (+4.00001)" in only(got, ABOVE).message


def test_a_year_line_comes_through_a_check_page(tmp_path, model):
    run = two_years(model)
    write_table(tmp_path / "table.yaml", south={"lat": [10.5, 11.5]})
    args = {
        "source": run,
        "reference": run,
        "variable": "ALK",
        "region_mask": str(tmp_path / "table.yaml"),
        "mask_variable": "south",
        "name": "x",
        "years_later": 1,
        "year_line": 1.5,
    }
    call = "ocean_metrics.region_checks:monthly_difference"
    page = {"title": "difference", "check": {"call": call, "args": args}}
    suite = tmp_path / "suite.yaml"
    doc = {"name": "drift", "output_dir": str(tmp_path / "out"), "pages": [page]}
    suite.write_text(yaml.safe_dump(doc))
    records = json.loads(run_suite(suite).checks_file.read_text())["checks"]
    values = {r["id"]: r["value"] for r in records if r["when"] == "2012"}
    assert values == pytest.approx(
        {f"{YEAR}.south": 1.5, f"{ABOVE}.south": 7, f"{BELOW}.south": 2}
    )
