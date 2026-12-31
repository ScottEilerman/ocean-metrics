r"""The curves of a CDR-Lite run by calendar month, and what is compared with them.

* :func:`monthly` writes, for every release, one row for each calendar month: what the
  efficiency table of :func:`ocean_metrics.cdr_lite.release_efficiency` holds at the
  month's end, what has left the domain since the release began (from the ``_uscl``
  files), and the most that the efficiency can be too low because of that.
* :func:`lower_edge` writes that table again with a lower edge below the curves of some
  releases, from a share of each month's rise that may be too much, by calendar month.
* :func:`width_test` compares releases that differ only in their width.
* :func:`beside` puts a published source's curves beside a run's.
* :func:`pair_ratios` divides one release's efficiency by another's at the same place.

All are for a suite's ``check:`` page. A row stands for the end of its month (UTC) and
is cumulative from the release's start. Nothing is interpolated: a month without a number
says why. See "By calendar month" in ``docs/guide/cdr-lite.md``.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import numbers
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from ocean_metrics import cdr_lite, cdr_lite_budget, efficiency_checks
from ocean_metrics.checks import (
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    CheckRecord,
    CheckResult,
    _joint_cause,
)
from ocean_metrics.config import _load_yaml

__all__ = ["beside", "lower_edge", "monthly", "pair_ratios", "width_test"]

#: Marks a table as this module's, so that nothing else is ever replaced or compared.
_TITLE = "CDR-Lite monthly curves"

#: The variables that the efficiency table has too, with the same meaning.
_TAKEN = (
    "days_since_start",
    "co2_uptake",
    "alkalinity_added",
    "dic_removed",
    "amount_added",
    "efficiency",
    "alkalinity_in_domain",
    "dic_in_domain",
)

#: The variables that are this table's own: units and long name.
_OWN = {
    "exported_alk": (
        "mol",
        "cumulative alkalinity anomaly that left through the open boundaries since the "
        "release began, outward positive",
    ),
    "exported_dic": (
        "mol",
        "cumulative DIC anomaly that left through the open boundaries since the release "
        "began, outward positive",
    ),
    "share_left": (
        "1",
        "export of the released tracer (alkalinity; a release of DIC alone: DIC) over "
        "the amount of it added",
    ),
    "bound": (
        "1",
        "the most that the efficiency can be too low because of what had left the "
        "domain by the month's end, if beta_ref is at least the largest mole of DIC "
        "taken up for a mole of alkalinity anywhere that water may go (1 always is)",
    ),
}

_REPEATED = {
    "repeated": ("1", "1 where the month ends after repeated_from"),
    "uptake_repeated": (
        "1",
        "CO2 uptake since repeated_from over the amount added",
    ),
}

#: With ``by_side``: what left through each side, and where. By name before ``_<side>``.
_SIDED = {
    "exported_alk": ("mol", "the part of exported_alk that left through the {} side"),
    "exported_dic": ("mol", "the part of exported_dic that left through the {} side"),
    "left_lat": (
        "degrees_north",
        "mean latitude of where the released tracer left through the {} side, by the "
        "outward fluxes since the release began",
    ),
    "left_lon": (
        "degrees_east",
        "mean longitude of where the released tracer left through the {} side, by the "
        "outward fluxes since the release began",
    ),
    "left_depth": (
        "m",
        "mean depth at which the released tracer left through the {} side, by the "
        "outward fluxes since the release began",
    ),
}
_BY_SIDE = {
    f"{name}_{side}": (units, label.format(side))
    for side in cdr_lite_budget._SIDES
    for name, (units, label) in _SIDED.items()
}

#: What identifies a release, ahead of the numbers in the CSV.
_WHAT = (
    "release",
    "kind",
    "tracers",
    "lon",
    "lat",
    "depth",
    "release_start",
    "release_end",
    "month",
    "time",
)


#: The variable that :func:`lower_edge` adds, after ``efficiency`` in the CSV.
_LOW = "efficiency_low"


def _csv_columns(
    repeated: bool, low: bool = False, by_side: bool = False
) -> tuple[str, ...]:
    taken = list(_TAKEN)
    if low:
        taken.insert(taken.index("efficiency") + 1, _LOW)
    more = (*(_REPEATED if repeated else ()), *(_BY_SIDE if by_side else ()))
    return (*_WHAT, *taken, *_OWN, *more, "problem")


# -- writing the table --------------------------------------------------------------------


def _remove(netcdf: Path, csv: Path, *, edged: bool = False) -> None:
    """Remove an earlier table at these paths; raise if a file is something else.

    With ``edged``, only a table of :func:`lower_edge` is removed, so that a table of
    :func:`monthly` is never lost to it; without it, a table of either.
    Each file that is a table's is removed, also beside one that is not.
    :func:`ocean_metrics.cdr_lite._remove_table` knows only the efficiency table's CSV.
    """
    others = []
    if netcdf.exists():
        try:
            with cdr_lite._open(netcdf, "the file at output,") as ds:
                ours = ds.attrs.get("title") == _TITLE and (not edged or _LOW in ds)
        except (OSError, ValueError):
            ours = False
        if ours:
            netcdf.unlink()
        else:
            others.append(netcdf)
    if csv.exists():
        with open(csv, encoding="utf-8", errors="replace") as f:
            header = f.readline().strip()
        lows = (True,) if edged else (False, True)
        headers = {
            ",".join(_csv_columns(repeated, low, by_side))
            for repeated in (False, True)
            for low in lows
            for by_side in (False, True)
        }
        if header in headers:
            csv.unlink()
        else:
            others.append(csv)
    if others:
        names = " and ".join(repr(str(p)) for p in others)
        kind = "monthly curves with a lower edge" if edged else "monthly curves"
        raise ValueError(
            f"{names}: not a table of {kind}, and left alone: give another output"
        )


# -- the months ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Run:
    """What :func:`monthly` read: the efficiency table by window, and the export."""

    table: xr.Dataset
    causes: list[str | None]
    export: cdr_lite_budget._Windows
    opened: list
    begin: np.ndarray  # of the _cdrtrc windows
    end: np.ndarray
    reach: np.datetime64  # the latest end of either stream
    segments: int


def _read(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    time_interpolation: bool,
    time_step: float,
    by_side: bool,
) -> _Run:
    streams = cdr_lite_budget._streams(files, ("cdrtrc", "uscl"))
    for stream, paths in streams.items():
        if not paths:
            raise ValueError(f"there is no _{stream} file")
    table, causes = cdr_lite._evaluate(
        streams["cdrtrc"],
        grid,
        forcing,
        time_interpolation=time_interpolation,
        time_step=time_step,
    )
    shape = cdr_lite._read_grid(grid).wet.shape
    lines = sorted(
        (cdr_lite._scan(p, shape, lines=True) for p in streams["uscl"]),
        key=lambda f: (f.begin[0], f.end[-1]),
    )
    export, opened = cdr_lite_budget._read_export(lines, by_side=by_side)
    begin, end = (
        table[name].values.astype("datetime64[s]") for name in ("window_begin", "time")
    )
    return _Run(
        table,
        causes,
        export,
        opened,
        begin,
        end,
        max(end[-1], export.end.max()),
        len({p.parent for p in streams["cdrtrc"]}),
    )


_ONE_MONTH = np.timedelta64(1, "M")


def _month(t: np.datetime64) -> str:
    """Return the month (``YYYY-MM``) of a row that stands for ``t``, its end."""
    return str((t - cdr_lite._JOIN).astype("datetime64[M]"))


def _month_ends(first: np.datetime64, last: np.datetime64) -> np.ndarray:
    """Return the first instant of every month that begins after ``first``, to ``last``."""
    months = np.arange(
        first.astype("datetime64[M]") + _ONE_MONTH,
        last.astype("datetime64[M]") + 2 * _ONE_MONTH,
    )
    ends = months.astype("datetime64[s]")
    return ends[(ends > first + cdr_lite._JOIN) & (ends <= last + cdr_lite._JOIN)]


def _across(begin: np.ndarray, end: np.ndarray, t: np.datetime64, stream: str) -> str:
    """Return which window of ``stream`` runs across the month's end ``t``, or ``""``."""
    at = np.flatnonzero((begin < t - cdr_lite._JOIN) & (end > t + cdr_lite._JOIN))
    if not at.size:
        return ""
    k = int(at[0])
    return (
        f"the month ends inside the {stream} window from {begin[k]} to {end[k]}, and "
        "nothing is interpolated"
    )


def _ending(run: _Run, t: np.datetime64) -> tuple[int | None, str]:
    """Return the ``_cdrtrc`` window that ends at ``t``, else why none does."""
    at = np.flatnonzero(np.abs(run.end - t) <= cdr_lite._JOIN)
    if at.size:
        return int(at[0]), ""
    return None, _across(run.begin, run.end, t, "_cdrtrc") or (
        f"no _cdrtrc window ends at {t}: windows are missing"
    )


def _lost_from(run: _Run, j: int) -> np.datetime64 | None:
    """Return the end of the first window that release ``j`` has no result for.

    ``None`` when the efficiency table has no problem with it. A problem beside numbers
    (an integral that cannot be read) takes them from where it shows, and one that shows
    nowhere in particular takes them all.
    """
    row = run.table.isel(release=j)
    if not str(row["problem"].values):
        return None
    unknown = np.isnan(row["co2_uptake"].values)
    if not unknown.any():
        unknown = np.isnan(row["dic_in_domain"].values)
        if " " in str(row["tracers"].values):
            unknown |= np.isnan(row["alkalinity_in_domain"].values)
        unknown &= run.end > row["release_start"].values.astype("datetime64[s]")
    return run.end[int(np.argmax(unknown))] if unknown.any() else run.end[0]


def _left(
    run: _Run, tracers: list[str], start: np.datetime64, t: np.datetime64
) -> tuple[dict[str, float], np.ndarray, str]:
    """Return the mol of each tracer that left from ``start`` to ``t``, or why not.

    Second, the ``_uscl`` windows that this is the sum of.
    """
    windows = run.export
    none = np.array([], dtype="int64")
    if across := _across(windows.begin, windows.end, t, windows.stream):
        return {}, none, across
    # a window that the release begins in counts whole: nothing left before it did
    around = (windows.begin < start) & (windows.end > start)
    since = windows.begin[around].min() if around.any() else start
    if uneven := cdr_lite_budget._uneven_sides(run.opened, since, t):
        return {}, none, "; ".join(uneven)
    picked, gap = windows.between(since, t)
    if gap:
        return {}, none, gap
    out = {}
    for tracer in tracers:
        values = windows.totals.get(tracer)
        if values is None:
            return {}, none, f"no _uscl file has {tracer}_add_<side>"
        if (bad := picked[np.isnan(values[picked])]).size:
            why = windows.why.get(int(bad[0]), "")
            return (
                {},
                none,
                (
                    f"the _uscl record of {tracer} in the window that starts at "
                    f"{windows.begin[bad[0]]} lacks a side, is not finite or was not written"
                    + (f": {why}" if why else "")
                ),
            )
        out[tracer] = float(values[picked] @ windows.seconds[picked])
    return out, picked, ""


def _left_by_side(
    windows: cdr_lite_budget._Windows,
    picked: np.ndarray,
    alk: str | None,
    dic: str,
    added: float,
) -> dict[str, float]:
    """Return the values of ``_BY_SIDE`` over the windows that :func:`_left` picked.

    Nothing of a side that the files do not have. ``added`` is what was added of the
    released tracer: when it is negative, so is what leaves.
    """
    seconds = windows.seconds[picked]
    out = {}
    for side in cdr_lite_budget._SIDES:
        for name, tracer in (("exported_alk", alk), ("exported_dic", dic)):
            if part := windows.by_side.get((tracer, side)):
                out[f"{name}_{side}"] = float(part.total[picked] @ seconds)
                if tracer == (alk or dic):
                    size, *weighted = part.outward[int(added < 0)][:, picked] @ seconds
                    for what, value in zip(
                        ("lat", "lon", "depth"), weighted, strict=True
                    ):
                        out[f"left_{what}_{side}"] = value / size if size else np.nan
    return out


@dataclass
class _Curve:
    """One release's rows, and what takes a result from it."""

    values: dict[str, np.ndarray]
    problems: list[str]
    lost: str = ""  # the first month since the start with no result, and why
    cause: str | None = None
    unbased: str = ""  # why uptake_repeated has no number


def _early_export(run: _Run, tracers: list[str], start: np.datetime64) -> str:
    """Return what says that a release's tracers left before it began, or ``""``."""
    windows = run.export
    before = windows.end <= start  # as for the CO2 flux
    for tracer in tracers:
        values = windows.totals.get(tracer)
        if values is None:
            continue
        # a window with NaN (unwritten, or a file without the tracer) enters no sum
        shows = before & np.isfinite(values) & (values != 0)
        if (shown := np.flatnonzero(shows)).size:
            return (
                f"the export of {tracer} is not 0 in the _uscl window that starts at "
                f"{windows.begin[shown[0]]}, before the forcing starts the release at "
                f"{start}: the forcing (or its time interpolation) is not what this run "
                "used, or the boundary files are another run's"
            )
    return ""


def _curve(
    run: _Run,
    j: int,
    ends: np.ndarray,
    beta_ref: float,
    repeated_from: np.datetime64 | None,
    by_side: bool,
) -> _Curve:
    row = run.table.isel(release=j)
    start = row["release_start"].values.astype("datetime64[s]")
    tracers = str(row["tracers"].values).split()
    alk, dic = tracers if len(tracers) == 2 else (None, tracers[0])
    names = [*_TAKEN, *_OWN, *(_REPEATED if repeated_from is not None else ())]
    names += _BY_SIDE if by_side else ()
    out = _Curve({n: np.full(len(ends), np.nan) for n in names}, [""] * len(ends))
    v = out.values
    problem = str(row["problem"].values)
    lost_from = _lost_from(run, j)
    early = _early_export(run, tracers, start)
    if early:
        out.lost, out.cause = early, FAULT
    v["days_since_start"][:] = (ends - start) / cdr_lite._DAY
    for i, t in enumerate(ends):
        begun = not t <= start  # also a release with no start
        k, why = _ending(run, t)
        cause = FAULT
        if lost_from is not None and t > lost_from - cdr_lite._JOIN:
            why, cause = problem, run.causes[j]
        if early:
            why, cause = early, FAULT
        if k is not None:
            for name in _TAKEN[1:]:
                v[name][i] = row[name].values[k]
        exported, picked = {}, np.array([], dtype="int64")
        if not why and begun:
            exported, picked, why = _left(run, tracers, start, t)
        if why:
            for name in (
                "co2_uptake",
                "efficiency",
                "alkalinity_in_domain",
                "dic_in_domain",
            ):
                v[name][i] = np.nan
            out.problems[i] = why
            if begun and not out.lost:
                out.lost, out.cause = f"{_month(t)}: {why}", cause
            continue
        if alk:
            v["exported_alk"][i] = exported.get(alk, 0.0)
        v["exported_dic"][i] = exported.get(dic, 0.0)
        if by_side:
            fed = v["alkalinity_added"][i] if alk else 0 - v["dic_removed"][i]
            sided = _left_by_side(run.export, picked, alk, dic, fed)
            for name, value in sided.items():
                v[name][i] = value

    added = v["amount_added"]
    if alk:
        v["share_left"] = cdr_lite._divide(v["exported_alk"], v["alkalinity_added"])
        taken = beta_ref * v["exported_alk"]
    else:  # DIC removed is negative, and so is what leaves of it
        v["share_left"] = cdr_lite._divide(0 - v["exported_dic"], v["dic_removed"])
        taken = 0.0
    v["bound"] = cdr_lite._divide(taken - v["exported_dic"], added)
    if repeated_from is not None:
        base, unbased = _base(run, j, start, repeated_from)
        repeated = ends > repeated_from
        v["repeated"] = repeated.astype("float64")
        uptake = v["co2_uptake"]
        since = np.where(repeated, uptake - base, uptake * 0)
        v["uptake_repeated"] = cdr_lite._divide(since, added)
        for i in np.flatnonzero(repeated):
            if unbased and not out.problems[i]:
                out.problems[i] = out.unbased = unbased
    if problem and not (ends > start).any():  # also a release with no start
        out.lost, out.cause = problem, run.causes[j]
    return out


def _base(
    run: _Run, j: int, start: np.datetime64, repeated_from: np.datetime64 | None
) -> tuple[float, str]:
    """Return the uptake at ``repeated_from``, or why it is not to be had."""
    if repeated_from is None or repeated_from <= start:
        return 0.0, ""
    at = np.flatnonzero(np.abs(run.end - repeated_from) <= cdr_lite._JOIN)
    if at.size:
        return float(run.table["co2_uptake"].values[j, at[0]]), ""
    return np.nan, (
        f"uptake_repeated: no window ends at repeated_from ({repeated_from}), and "
        "nothing is interpolated"
    )


def _dataset(
    run: _Run,
    curves: list[_Curve],
    ends: np.ndarray,
    repeated: bool,
    by_side: bool,
    attrs: dict[str, Any],
) -> xr.Dataset:
    labels = {
        name: (
            run.table[name].attrs["units"],
            run.table[name].attrs["long_name"].replace("window", "month"),
        )
        for name in _TAKEN
    }
    labels["days_since_start"] = (
        "days",
        "time since the release began, at the month's end",
    )
    labels["alkalinity_in_domain"] = (
        "mol",
        "alkalinity anomaly in the domain, mean of the month's last window",
    )
    labels["dic_in_domain"] = (
        "mol",
        "DIC anomaly in the domain, mean of the month's last window",
    )
    labels |= _OWN | (_REPEATED if repeated else {}) | (_BY_SIDE if by_side else {})
    data: dict[str, Any] = {}
    for name, (units, label) in labels.items():
        values = np.stack([c.values[name] for c in curves])
        if name == "repeated":
            values = values.astype("int8")
        data[name] = (("release", "time"), values, {"units": units, "long_name": label})
    data["problem"] = (
        ("release", "time"),
        np.array([c.problems for c in curves], dtype=object).reshape(
            len(curves), len(ends)
        ),
    )
    kept = ("release", "kind", "tracers", "release_start", "release_end")
    coords: dict[str, Any] = {
        name: run.table[name].variable for name in (*kept, "lon", "lat", "depth")
    }
    coords["time"] = ("time", ends.astype("datetime64[ns]"), {"long_name": "month end"})
    coords["month"] = ("time", np.array([_month(t) for t in ends], dtype=object))
    return xr.Dataset(data, coords=coords, attrs={"title": _TITLE} | attrs)


# -- the records of a run -----------------------------------------------------------------


def _release_records(
    run: _Run, curves: list[_Curve], ends: np.ndarray, record: Callable[..., Any]
) -> list[CheckRecord]:
    """Return ``cdr.monthly.bound``, ``.bound_lowest`` and ``.share_left`` of all."""
    records = []
    months = [_month(t) for t in ends]
    for j, curve in enumerate(curves):
        row = run.table.isel(release=j)
        name = str(row["release"].values)
        start = row["release_start"].values.astype("datetime64[s]")
        since = np.flatnonzero(ends > start)
        bound = curve.values["bound"][since]
        share = curve.values["share_left"][since]
        found: dict[str, Any] | None = None
        if curve.lost:
            found = {
                "message": f"could not evaluate: {curve.lost}",
                "level": UNEVALUATED,
                "cause": curve.cause,
            }
        elif start >= run.end[-1]:
            found = {
                "message": f"not applicable: the release begins at {start}, after the "
                "output ends",
                "level": "info",
            }
        elif not since.size:
            found = {
                "message": f"could not evaluate: the release began at {start}, and no "
                f"month has ended since: the output ends at {run.reach}",
                "level": UNEVALUATED,
                "cause": NOT_DUE,
            }
        elif not (np.isfinite(bound).all() and np.isfinite(share).all()):
            found = {
                "message": "could not evaluate: what was added adds up to 0",
                "level": UNEVALUATED,
            }
        if found:
            records += [record("bound", name, **found)]
            records += [record("bound_lowest", name, **found)]
            records += [record("share_left", name, **found)]
            continue
        k, low = int(np.argmax(bound)), int(np.argmin(bound))
        records.append(
            record(
                "bound",
                name,
                f"at most {bound[k]:.4g}, in {months[since[k]]}, of {since.size} "
                "month(s): the most that the efficiency can be too low because water "
                "left the domain",
                value=float(bound[k]),
                when=months[since[k]],
            )
        )
        pair = " " in str(row["tracers"].values)
        means = ("beta_ref is too small or " if pair else "") + "the input is wrong"
        records.append(
            record(
                "bound_lowest",
                name,
                f"{bound[low]:.4g}, the smallest, in {months[since[low]]}, of "
                f"{since.size} month(s): a value clearly below 0 means that {means}",
                value=float(bound[low]),
                when=months[since[low]],
            )
        )
        records.append(
            record(
                "share_left",
                name,
                f"{share[-1]:.4g} had left by the end of {months[since[-1]]}",
                value=float(share[-1]),
                when=months[since[-1]],
                level="info",
            )
        )
    return records


def _read_record(
    run: _Run, curves: list[_Curve], ends: np.ndarray, record: Callable[..., Any]
) -> CheckRecord:
    message = (
        f"{len(ends)} month(s), from {len(run.end)} _cdrtrc and {len(run.export.end)} "
        f"_uscl windows of {run.segments} segment(s), to {run.reach}"
    )
    sides = set().union(*(found for _, found in run.opened))
    listed = ", ".join(x for x in cdr_lite_budget._SIDES if x in sides) or "none"
    message += f"; open sides counted: {listed}"
    if not ends.size or run.reach > ends[-1] + cdr_lite._JOIN:
        message += f"; the output ends inside {_month(run.reach)}, which has no row"
    for j, curve in enumerate(curves):  # a fault after the last month takes no number
        row = run.table.isel(release=j)
        if not curve.lost and (problem := str(row["problem"].values)):
            message += f"; after the last month, {row['release'].values}: {problem}"
    unplaced = {
        side
        for (_, side), part in run.export.by_side.items()
        if (np.isnan(part.outward[0, 1:3]).any(axis=0) & np.isfinite(part.total)).any()
    }
    for side in sorted(unplaced):
        message += f"; a _uscl file has no usable lat_{side} or lon_{side}"
    if unbased := sorted({c.unbased for c in curves if c.unbased}):
        message += f"; {'; '.join(unbased)}"
    return record("read", "(all)", message, value=len(ends), level="info")


def monthly(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    output: str | Path,
    *,
    beta_ref: float,
    repeated_from: str | date | None = None,
    by_side: bool = False,
    time_interpolation: bool = False,
    time_step: float = cdr_lite._TIME_STEP,
) -> list[CheckRecord]:
    """Write a CDR-Lite run's curves by calendar month, with what left the domain.

    For a suite's ``check:`` page. ``grid``, ``forcing``, ``time_interpolation`` and
    ``time_step`` are those of :func:`ocean_metrics.cdr_lite.release_efficiency`.

    Parameters
    ----------
    files
        The run's output: folders (of all its segments), files or glob patterns,
        holding the ``_cdrtrc`` window means with the gas exchange and the boundary
        fluxes (``_uscl``).
    output
        Absolute path of the table, without a suffix, as for
        :func:`ocean_metrics.cdr_lite.efficiency`: ``<output>.nc`` and
        ``<output>.csv``.
    beta_ref
        The largest mole of DIC taken up for a mole of alkalinity anywhere that the
        water that left may go, not only in the region: with a smaller number ``bound``
        is no bound. Colder water has a larger value, and 1 is always enough. It sets
        ``bound`` for a release of alkalinity. ``bound`` counts what had left by its
        month's end: the uptake that tracer missed while it was outside is not in it
        once the tracer has come back.
    repeated_from
        A date from which the run's carbonate sensitivities are an earlier year's
        again. Months that end after it are marked ``repeated``, with
        ``uptake_repeated``.
    by_side
        Also write what left through each open side, and the mean latitude, longitude
        and depth at which the released tracer left there.

    Returns
    -------
    list of CheckRecord
        For each release ``cdr.monthly.bound``, the largest bound over its months, and
        ``cdr.monthly.bound_lowest``, the smallest, both with no level (the limits file
        decides), and ``cdr.monthly.share_left`` at its last month (``info``); and one
        ``cdr.monthly.read`` (``info``). A release with any month that could not be
        evaluated is ``unevaluated``. One that has not begun is ``info``, and one that
        no month end has followed yet is ``unevaluated`` with the cause ``not_due``.
        When nothing can be read, all four are ``unevaluated`` with the cause
        ``fault``.

    Raises
    ------
    ValueError
        If ``beta_ref`` or ``repeated_from`` is wrong. A file that cannot be used does
        not raise.
    """
    # first, so that a wrong argument leaves no earlier table to be read as its result
    refused = None
    try:
        paths = cdr_lite._table_paths(output)
        _remove(*paths)
    except (OSError, ValueError) as exc:
        refused = exc
    if (
        isinstance(beta_ref, bool)
        or not isinstance(beta_ref, numbers.Real)
        or not (math.isfinite(beta_ref) and beta_ref > 0)
    ):
        raise ValueError(f"beta_ref: give a number above 0, not {beta_ref!r}")
    since = None
    if repeated_from is not None:
        since = cdr_lite_budget._moment(repeated_from, "repeated_from")
    source = cdr_lite._name_files(files)

    def record(check: str, quantity: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"cdr.monthly.{check}",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    try:
        if refused:
            raise refused
        run = _read(files, grid, forcing, time_interpolation, time_step, by_side)
        ends = _month_ends(run.begin[0], run.reach)
        curves = [
            _curve(run, j, ends, float(beta_ref), since, by_side)
            for j in range(run.table.sizes["release"])
        ]
        attrs: dict[str, Any] = {
            "forcing": str(forcing),
            "grid": str(grid),
            "files": source,
            "beta_ref": float(beta_ref),
            "forcing_time_interpolation": str(time_interpolation),
        }
        if since is not None:
            attrs["repeated_from"] = str(since)
        table = _dataset(run, curves, ends, since is not None, by_side, attrs)
        columns = _csv_columns(since is not None, by_side=by_side)
        cdr_lite._write_table(table, *paths, columns)
    except (OSError, ValueError) as exc:
        message = f"could not evaluate: {exc}"
        fault = {"level": UNEVALUATED, "cause": FAULT}
        return [
            record(check, "(all)", message, **fault)
            for check in ("bound", "bound_lowest", "share_left", "read")
        ]
    return [
        *_release_records(run, curves, ends, record),
        _read_record(run, curves, ends, record),
    ]


# -- the lower edge -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Band:
    """One band file: which releases it is for, and its share of each month's rise."""

    path: str
    name: str  # of its record: the site, or the file's stem
    releases: list[str] = field(default_factory=list)
    share: dict[int, float] = field(default_factory=dict)  # per cent, by month 1 to 12
    basis: str = ""
    unread: str = ""  # why there is nothing in it

    def matches(self, release: str) -> bool:
        return any(fnmatchcase(release, pattern) for pattern in self.releases)


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _band(path: str | Path) -> _Band:
    """Read a band file; raise :class:`ValueError` if a key or a number in it is wrong.

    A file that cannot be read, or is empty, is returned with ``unread``.
    """
    stem = Path(path).stem
    where = f"the band file {str(path)!r}"
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return _Band(str(path), stem, unread=f"{where} cannot be read: {exc}")
    try:
        data = _load_yaml(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{where} is not YAML: {exc}") from exc
    except ValueError as exc:  # a key given twice
        raise ValueError(f"{where}: {exc}") from exc
    if data is None:
        return _Band(str(path), stem, unread=f"{where} is empty")
    if not isinstance(data, Mapping):
        raise ValueError(f"{where}: give keys and values, not {data!r}")
    needed = ("releases", "share_of_rise_pct", "basis")
    if other := [k for k in data if k not in (*needed, "site")]:
        raise ValueError(f"{where}: unknown key(s) {', '.join(map(repr, other))}")
    if lacking := [k for k in needed if k not in data]:
        raise ValueError(f"{where}: {', '.join(lacking)} is needed")
    releases, share, basis = (data[k] for k in needed)
    if not isinstance(releases, list) or not releases or not all(map(_text, releases)):
        raise ValueError(
            f"{where}: releases: give a list of names or patterns, not {releases!r}"
        )
    if (
        not isinstance(share, Mapping)
        or any(type(month) is not int for month in share)
        or set(share) != set(range(1, 13))
    ):
        raise ValueError(
            f"{where}: share_of_rise_pct: give the months 1 to 12 and no other, "
            f"not {share!r}"
        )
    for month, value in share.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not 0 <= value <= 100
        ):
            raise ValueError(
                f"{where}: share_of_rise_pct: month {month}: give a number from 0 to "
                f"100, not {value!r}"
            )
    if not _text(basis):
        raise ValueError(f"{where}: basis: give a text, not {basis!r}")
    site = data.get("site", stem)
    if not (_text(site) or type(site) in (int, float)):
        raise ValueError(f"{where}: site: give a text or a number, not {site!r}")
    return _Band(
        str(path),
        str(site),
        releases,
        {month: float(share[month]) for month in range(1, 13)},
        basis,
    )


def _edge(
    efficiency: np.ndarray,
    months: list[str],
    begun: np.ndarray,
    share: dict[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the width ``W`` and the lower edge of one release, by row.

    ``begun`` are the rows that end after its start. The first of them without a number
    ends both, for that row and every later one.
    """
    width = np.full(len(months), np.nan)
    before, total = 0.0, 0.0
    for i in np.flatnonzero(begun):
        value = efficiency[i]
        if not np.isfinite(value):
            break
        total += share[int(months[i][5:7])] / 100 * max(value - before, 0.0)
        width[i], before = total, value
    return width, efficiency - width


def _read_table(path: str | Path) -> tuple[xr.Dataset, xr.Dataset]:
    """Return a table of :func:`monthly`, decoded and as it is stored in the file."""
    where = f"the table {str(path)!r}"
    with cdr_lite._open(path, "the table") as raw:
        if raw.attrs.get("title") != _TITLE:
            raise ValueError(f"{where} is not a table of monthly curves")
        ds = xr.decode_cf(raw, decode_timedelta=False).load()
    with xr.open_dataset(path, decode_cf=False, engine="netcdf4") as raw:
        stored = raw.load()
    if lacking := [n for n in _csv_columns(False) if n not in ds.variables]:
        raise ValueError(f"{where} has no {', '.join(lacking)}")
    return ds, stored


def _lacks_first(row: xr.Dataset, months: list[str]) -> bool:
    """Return whether a release that has begun has no row for its first month.

    Its rises cannot then be added up, and it has no lower edge.
    """
    begun = row["days_since_start"].values > 0
    start = row["release_start"].values.astype("datetime64[M]")
    return bool(begun.any()) and np.datetime64(months[int(np.argmax(begun))]) > start


def _edges(
    table: xr.Dataset, bands: list[_Band]
) -> tuple[np.ndarray, dict[str, list[int]], list[str]]:
    """Return ``efficiency_low``, the releases of each band file, and all names.

    The second result is ``{path: [position, ...]}``, the releases by their place in
    the table, since two may have one name. Raise :class:`ValueError` if a release is
    matched by two files.
    """
    names = [str(n) for n in table["release"].values]
    matched: dict[str, list[int]] = {band.path: [] for band in bands}
    low = np.full(table["efficiency"].shape, np.nan)
    months = [str(m) for m in table["month"].values]
    for j, name in enumerate(names):
        found = [band for band in bands if band.matches(name)]
        if not found:
            continue
        if len(found) > 1:
            raise ValueError(
                f"release {name!r} is matched by more than one band file: "
                f"{', '.join(band.path for band in found)}"
            )
        (band,) = found
        matched[band.path].append(j)
        row = table.isel(release=j)
        begun = row["days_since_start"].values > 0
        if _lacks_first(row, months):
            continue
        low[j] = _edge(row["efficiency"].values, months, begun, band.share)[1]
    return low, matched, names


def _why_no_edge(row: xr.Dataset, months: list[str]) -> tuple[str, bool]:
    """Return why a release has no lower edge in any month, and whether it only waits.

    It only waits when it has a start, no month has ended since, and the table has no
    problem with it.
    """
    problems = [str(p) for p in row["problem"].values]
    begun = row["days_since_start"].values > 0
    if np.isnat(row["release_start"].values):
        return next(filter(None, problems), "it has no start"), False
    if not begun.any():
        if why := next(filter(None, problems), ""):
            return why, False
        return "it has not begun, or no month has ended since its start", True
    if _lacks_first(row, months):
        return "its first month is not in the table", False
    return problems[int(np.argmax(begun))] or "no efficiency", False


def _band_record(
    band: _Band,
    table: xr.Dataset,
    low: np.ndarray,
    releases: list[int],
    names: list[str],
) -> dict[str, Any]:
    """Return what the record of one band file says, as fields of the record."""
    if not releases:
        return {
            "message": f"matches no release of the table ({', '.join(band.releases)})",
            "level": "info",
        }
    months = [str(m) for m in table["month"].values]
    size, part = (-np.inf, ""), (-np.inf, "")
    value = when = None
    ends, waiting = [], []
    for j in releases:
        name, row = names[j], table.isel(release=j)
        efficiency = row["efficiency"].values
        width = efficiency - low[j]
        have = np.flatnonzero(np.isfinite(width))
        if not have.size:
            why, only_waits = _why_no_edge(row, months)
            ends.append(f"{name} has no lower edge: {why}")
            waiting.append(only_waits)
            continue
        later = np.flatnonzero(
            (row["days_since_start"].values > 0) & ~np.isfinite(width)
        )
        if later.size:
            why = str(row["problem"].values[later[0]]) or "no efficiency"
            ends.append(f"{name} has no lower edge from {months[later[0]]} on: {why}")
        for i in have:
            if width[i] > size[0]:
                size = (width[i], f"{width[i]:.4g} in {months[i]} ({name})")
                value, when = float(width[i]), months[i]
            if efficiency[i] > 0 and (share := width[i] / efficiency[i]) > part[0]:
                part = (share, f"{share:.1%} of the curve in {months[i]} ({name})")
    said = f"{len(releases)} release(s): {', '.join(names[j] for j in releases)}"
    if value is None:
        return {
            "message": "; ".join(
                [f"could not evaluate: no month has a lower edge; {said}", *ends]
            ),
            "level": UNEVALUATED,
            "cause": NOT_DUE if all(waiting) else None,
        }
    widest = f"widest band: {size[1]}" + (f", and {part[1]}" if part[1] else "")
    return {
        "message": "; ".join([said, widest, *ends]),
        "value": value,
        "when": when,
        "level": "info",
    }


def _same_file(a: Path, b: Path) -> bool:
    if a.exists() and b.exists():
        return a.samefile(b)
    return a.resolve() == b.resolve()


def lower_edge(
    table: str | Path,
    bands: str | Path | Sequence[str | Path],
    output: str | Path,
) -> list[CheckRecord]:
    """Write a table of :func:`monthly` again, with a lower edge below some curves.

    For a suite's ``check:`` page. A band file says for which releases, and which share
    of each month's rise in efficiency may be too much, by calendar month. With ``E(m)``
    the efficiency at the end of a release's month ``m`` and ``E(0) = 0``, ``W(m)`` is
    the sum over its months ``k`` up to ``m`` of ``share / 100 * (E(k) - E(k-1))`` where
    that rise is above 0, and ``efficiency_low = E(m) - W(m)``. It is an estimate.

    Parameters
    ----------
    table
        The ``.nc`` table of :func:`monthly`.
    bands
        One YAML file or a list of them, each with ``releases`` (names or ``fnmatch``
        patterns, with upper and lower case apart), ``share_of_rise_pct`` (a number from
        0 to 100 for each month 1 to 12), ``basis`` (text) and, optionally, ``site`` (a
        label).
    output
        As for :func:`monthly`. An earlier table of this function there is removed
        first; any other file is left alone, and nothing is written.

    Returns
    -------
    list of CheckRecord
        For each band file ``cdr.band.<site, or the file's stem>``, ``info``: the
        releases it matches, and the widest band in size (the value) and as a share of
        the curve, with their months. A release without a lower edge is named with the
        reason. A file that matches no release says so. A file none of whose releases
        has a lower edge is ``unevaluated``, with the cause ``not_due`` if all of them
        have simply not begun. All are ``unevaluated``, with the cause ``fault``, when
        no file matches any release (the table is then written, with no edge), and
        when the table or a band file cannot be read or the output cannot be written
        (then nothing is written).

    Raises
    ------
    ValueError
        If a band file has a wrong key or number or a key twice, two have one
        record's name, or a release is matched by two.
    """
    paths = [bands] if isinstance(bands, (str, Path)) else list(bands)
    if not paths:
        raise ValueError("bands: no band file was given")
    # first, so that a wrong band file leaves no earlier table to be read as its result
    refused = None
    try:
        written = cdr_lite._table_paths(output)
        for path in written:
            if _same_file(path, Path(table).expanduser()):
                raise ValueError(
                    f"output {str(output)!r} is the table that is read: give another"
                )
        _remove(*written, edged=True)
    except (OSError, ValueError) as exc:
        refused = exc
    read = [_band(path) for path in paths]
    if len({band.name for band in read}) != len(read):
        raise ValueError(
            f"bands: two have one name: {', '.join(band.name for band in read)}"
        )
    source = cdr_lite._name_files([table, *paths])

    def record(band: _Band, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"cdr.band.{band.name}", source=source, quantity=band.name, **fields
        )

    def nothing(why: str) -> list[CheckRecord]:
        return [
            record(
                band,
                message=f"could not evaluate: {band.unread or why}",
                level=UNEVALUATED,
                cause=FAULT,
            )
            for band in read
        ]

    try:
        if refused:
            raise refused
        if unread := [band.unread for band in read if band.unread]:
            return nothing(f"nothing was written: {'; '.join(unread)}")
        ds, stored = _read_table(table)
        if _LOW in ds:
            raise ValueError(
                f"the table {str(table)!r} has a lower edge already: give the table of "
                "monthly, and all band files at once"
            )
    except (OSError, ValueError) as exc:
        return nothing(str(exc))
    low, matched, names = _edges(ds, read)
    ds[_LOW] = (
        ds["efficiency"].dims,
        low,
        {
            "units": "1",
            "long_name": "estimate of the lower edge of the efficiency: less a share of "
            "each month's rise",
        },
    )
    stored[_LOW] = ds[_LOW].variable.copy()
    stored[_LOW].attrs["_FillValue"] = np.nan
    stored.attrs["lower_edge_table"] = str(table)
    stored.attrs["lower_edge_bands"] = json.dumps(
        [
            {
                "file": band.path,
                "releases": band.releases,
                "basis": band.basis,
                "share_of_rise_pct": band.share,
            }
            for band in read
        ]
    )
    try:
        columns = _csv_columns("repeated" in ds, True, not _BY_SIDE.keys() - set(ds))
        cdr_lite._write_table(ds, *written, columns, stored=stored)
    except (OSError, ValueError) as exc:
        return nothing(str(exc))
    found = [_band_record(band, ds, low, matched[band.path], names) for band in read]
    if not any(matched.values()):
        found = [
            {
                "message": f"could not evaluate: no band file matches any release of "
                f"the table; this one {said['message']}",
                "level": UNEVALUATED,
                "cause": FAULT,
            }
            for said in found
        ]
    return [record(band, **said) for band, said in zip(read, found, strict=True)]


# -- the width test -----------------------------------------------------------------------

_MEMBERS = ("narrow", "standard", "wide")

#: Amounts of two releases that differ by less than this share are one amount.
_SAME_AMOUNT = 1e-6


@dataclass(frozen=True)
class _Release:
    """One release of a monthly table: what it is, and its values by month."""

    name: str
    kind: str
    start: np.datetime64
    end: np.datetime64
    place: dict[str, float]
    #: ``{month: (efficiency, amount added, problem)}``
    months: dict[np.datetime64, tuple[float, float, str]]


def _read_releases(path: str | Path) -> list[_Release]:
    where = f"the table {str(path)!r}"
    with cdr_lite._open(path, "the table") as raw:
        if raw.attrs.get("title") != _TITLE:
            raise ValueError(f"{where} is not a table of monthly curves")
        ds = xr.decode_cf(raw, decode_timedelta=False).load()
    months = [np.datetime64(str(m), "M") for m in ds["month"].values]
    out = []
    for j in range(ds.sizes["release"]):
        row = ds.isel(release=j)
        out.append(
            _Release(
                name=str(row["release"].values),
                kind=str(row["kind"].values),
                start=row["release_start"].values,
                end=row["release_end"].values,
                place={k: float(row[k].values) for k in ("lon", "lat", "depth")},
                months={
                    month: (float(value), float(added), str(problem))
                    for month, value, added, problem in zip(
                        months,
                        row["efficiency"].values,
                        row["amount_added"].values,
                        row["problem"].values,
                        strict=True,
                    )
                },
            )
        )
    return out


def _check_group(group: Any) -> tuple[str, list[str], list[float]]:
    keys = ("name", "releases", "mean_square_radius")
    if not isinstance(group, Mapping) or set(group) != set(keys):
        raise ValueError(f"groups: each needs {', '.join(keys)}, not {group!r}")
    name, releases, radii = (group[k] for k in keys)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"groups: give each a name, not {name!r}")
    if (
        not isinstance(releases, (list, tuple))
        or len(releases) != 3
        or len({str(r) for r in releases}) != 3
    ):
        raise ValueError(
            f"group {name!r}: releases: give three different names "
            f"[{', '.join(_MEMBERS)}], not {releases!r}"
        )
    try:
        q = [float(v) for v in radii]
    except (TypeError, ValueError):
        q = []
    if len(q) != 3 or not (0 < q[0] < q[1] < q[2] < math.inf):
        raise ValueError(
            f"group {name!r}: mean_square_radius: give three areas in m2 that increase, "
            f"not {radii!r}"
        )
    return name, [str(r) for r in releases], q


def _members(found: list[_Release], names: list[str]) -> list[_Release]:
    """Return the group's releases, raising if they are not there or not alike."""
    picked = []
    for name in names:
        matches = [r for r in found if r.name == name]
        if len(matches) != 1:
            raise ValueError(
                f"{len(matches)} releases named {name!r} are in the tables, not one"
            )
        if np.isnat(matches[0].start):
            raise ValueError(f"{name} has no release_start in its table")
        picked.append(matches[0])
    for other in (picked[0], picked[2]):
        if unlike := efficiency_checks._unlike(picked[1], other):
            raise ValueError(
                f"{picked[1].name} and {other.name} differ in more than width: "
                f"{', '.join(unlike)}"
            )
    return picked


def _months_of(
    releases: list[_Release], name: str, q: list[float], from_month: int
) -> tuple[list[dict[str, Any]], str, str]:
    """Return a row per month compared, what is lacking, and what is not alike."""
    q1, q2, q3 = q
    after = pd.Timestamp(releases[1].start) + pd.DateOffset(months=from_month)
    # the first month that ends at or after that, and after the start
    first = np.datetime64(after.to_datetime64(), "s") - cdr_lite._JOIN
    first = first.astype("datetime64[M]")
    if first + _ONE_MONTH <= releases[1].start:
        first += _ONE_MONTH
    if not all(r.months for r in releases):
        return [], "", ""
    # by each release's last row, with a number or not: a failed tail is not dropped
    last = min(max(r.months) for r in releases)
    rows, lacking, unlike = [], "", ""
    for month in np.arange(first, last + _ONE_MONTH):
        values, amounts = [], []
        for release in releases:
            value, added, problem = release.months.get(
                month, (np.nan, np.nan, "no row")
            )
            values.append(value)
            amounts.append(added)
            if not np.isfinite([value, added]).all() and not lacking:
                lacking = f"{release.name} has no efficiency for {month}" + (
                    f": {problem}" if problem else ""
                )
        e1, e2, e3 = values
        d = ((e3 - e2) / (q3 - q2) - (e2 - e1) / (q2 - q1)) / (q3 - q1)
        if np.isfinite(amounts).all() and not unlike:
            if not all(
                math.isclose(a, amounts[1], rel_tol=_SAME_AMOUNT) for a in amounts
            ):
                unlike = (
                    f"the amounts added by {month} differ "
                    f"({', '.join(f'{a:.6g}' for a in amounts)} mol)"
                )
        rows.append(
            {
                "group": name,
                "month": str(month),
                **{f"efficiency_{m}": v for m, v in zip(_MEMBERS, values)},
                "shape": q2**2 * abs(d) / 3,
                "sensitivity": max(abs(e1 - e2), abs(e3 - e2))
                if np.isfinite(values).all()
                else np.nan,
            }
        )
    return rows, lacking, unlike


def width_test(
    tables: str | Path | Sequence[str | Path],
    groups: Sequence[Mapping[str, Any]],
    *,
    from_month: int = 2,
) -> CheckResult:
    """Compare the efficiencies of releases that differ only in their width.

    For a suite's ``check:`` page. With ``E1, E2, E3`` the efficiencies of the narrow,
    standard and wide release at a month's end, and ``q1, q2, q3`` their mean square
    radii::

        D = ((E3 - E2) / (q3 - q2) - (E2 - E1) / (q2 - q1)) / (q3 - q1)
        shape = q2**2 * |D| / 3
        sensitivity = max(|E1 - E2|, |E3 - E2|)

    Parameters
    ----------
    tables
        One or more ``.nc`` tables of :func:`monthly`.
    groups
        A list of ``{name, releases: [narrow, standard, wide],
        mean_square_radius: [q1, q2, q3]}``: release names as in the tables, and areas
        in m2 (``(1000 * radius_km) ** 2`` from
        :func:`ocean_metrics.release_table.compare`).
    from_month
        The months compared are those that end this many calendar months after the
        releases' start or later, up to the last that all three tables have a row for.

    Returns
    -------
    CheckResult
        For each group ``cdr.width.shape.<name>`` and ``cdr.width.sensitivity.<name>``,
        the largest value over the months, with the month and no level: the limits file
        decides. Both are ``unevaluated``, with the cause ``fault``, when a table cannot
        be read, a release is not in exactly one table, the three differ in kind,
        start, end, place or amount, or one lacks a number for a month; and with the
        cause ``not_due`` when there is no month to compare yet. The table has a row
        for each month.

    Raises
    ------
    ValueError
        If ``groups`` or ``from_month`` is wrong. A file that cannot be used does not
        raise.
    """
    if type(from_month) is not int or from_month < 0:
        raise ValueError(f"from_month: give a whole number, not {from_month!r}")
    if not isinstance(groups, (list, tuple)) or not groups:
        raise ValueError(f"groups: give a list of groups, not {groups!r}")
    checked = [_check_group(g) for g in groups]
    if len({name for name, _, _ in checked}) != len(checked):
        raise ValueError("groups: two have one name")
    paths = [tables] if isinstance(tables, (str, Path)) else list(tables)
    if not paths:
        raise ValueError("no tables were given")
    source = cdr_lite._name_files(paths)

    found: list[_Release] = []
    unread = ""
    for path in paths:
        try:
            found += _read_releases(path)
        except (OSError, ValueError, KeyError) as exc:
            unread = f"the table {str(path)!r} cannot be used: {exc}"
            break

    records: list[CheckRecord] = []
    rows: list[dict[str, Any]] = []
    for name, names, q in checked:

        def one(what: str, message: str, **fields: Any) -> CheckRecord:
            return CheckRecord(
                id=f"cdr.width.{what}.{name}",
                source=source,
                quantity=name,
                message=message,
                **fields,
            )

        cause = FAULT
        try:
            if unread:
                raise ValueError(unread)
            releases = _members(found, names)
            months, lacking, unlike = _months_of(releases, name, q, from_month)
            rows += months
            if unlike or lacking:
                raise ValueError(unlike or lacking)
            if not months:
                cause = NOT_DUE
                raise ValueError(
                    f"no month ends {from_month} month(s) or more after the release's "
                    "start in all three tables"
                )
        except ValueError as exc:
            message = f"could not evaluate: {exc}"
            records += [
                one(what, message, level=UNEVALUATED, cause=cause)
                for what in ("shape", "sensitivity")
            ]
            continue
        for what in ("shape", "sensitivity"):
            worst = max(months, key=lambda r: r[what])
            records.append(
                one(
                    what,
                    f"at most {worst[what]:.4g}, in {worst['month']}, of "
                    f"{len(months)} month(s) ({' / '.join(names)})",
                    value=worst[what],
                    when=worst["month"],
                )
            )
    return CheckResult(records, pd.DataFrame(rows) if rows else None)


# -- beside a published source's curves ---------------------------------------------------

_PUBLISHED = ("release", "area", "nearest", "months_since_start", "efficiency")


def _parsed(text: Any) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def _read_published(
    path: str | Path,
) -> dict[str, tuple[str, dict[str, list[float]]]]:
    """Return ``{release: (nearest area, {area: [value of month 1, 2, ...]})}``."""
    where = f"published {str(path)!r}"
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            lines = [line for line in csv.reader(f, skipinitialspace=True) if line]
    except (OSError, ValueError, csv.Error) as exc:
        raise ValueError(f"{where} cannot be read: {exc}") from exc
    if len(lines) < 2:
        raise ValueError(f"{where} has no rows")
    header, *body = lines
    if lacking := [c for c in _PUBLISHED if c not in header]:
        raise ValueError(f"{where} has no column {', '.join(lacking)}")
    if twice := sorted({c for c in header if header.count(c) > 1}):
        raise ValueError(f"{where} names a column twice: {', '.join(map(repr, twice))}")
    found: dict[str, dict[str, dict[int, float]]] = {}
    nearest: dict[str, dict[str, str]] = {}
    for n, fields in enumerate(body, 1):
        if len(fields) != len(header):
            raise ValueError(
                f"{where}, row {n}: {len(fields)} field(s), and the header has "
                f"{len(header)}: {','.join(fields)!r}"
            )
        row = dict(zip(header, fields, strict=True))
        release, area, flag, month_text, value_text = (row[c] for c in _PUBLISHED)
        here = f"{where}, row {n} (release {release!r}, area {area!r})"
        month, value = _parsed(month_text), _parsed(value_text)
        if not release or not area:
            raise ValueError(f"{here}: a release or an area without a name")
        if not (month >= 1 and month.is_integer()):
            raise ValueError(
                f"{here}: months_since_start is not a whole number of 1 or more: "
                f"{month_text!r}"
            )
        if flag not in ("yes", "no"):
            raise ValueError(f"{here}: nearest is not yes or no: {flag!r}")
        if not math.isfinite(value):
            raise ValueError(f"{here}: the efficiency is not finite: {value_text!r}")
        values = found.setdefault(release, {}).setdefault(area, {})
        if month in values:
            raise ValueError(f"{here}: month {int(month)} comes twice")
        values[int(month)] = value
        if nearest.setdefault(release, {}).setdefault(area, flag) != flag:
            raise ValueError(f"{here}: the area is marked nearest in some months only")
    out = {}
    for release, areas in found.items():
        marked = [a for a, flag in nearest[release].items() if flag == "yes"]
        if len(marked) != 1:
            raise ValueError(
                f"{where}: release {release!r} has {len(marked)} areas marked nearest, "
                "not one"
            )
        curves = {}
        for area, values in areas.items():
            if sorted(values) != list(range(1, len(values) + 1)):
                raise ValueError(
                    f"{where}: release {release!r}, area {area!r} has a gap in its "
                    "months, which start at 1"
                )
            curves[area] = [values[m] for m in range(1, len(values) + 1)]
        out[release] = (marked[0], curves)
    return out


#: One release of the curves that are asked for: the calendar month of its start,
#: ``{calendar month: (efficiency, bound, problem)}``, what the table's rows say of it
#: (``lon``, ``lat``, ``release_start``), and its ``release_end``.
_Joined = tuple[np.datetime64, dict, dict[str, Any], np.datetime64]


def _at(release: _Joined, m: int) -> tuple[float, float, str | None, str]:
    """Return efficiency and bound of month ``m`` of a release; else cause and reason."""
    first, months, *_ = release
    month = first + (m - 1) * _ONE_MONTH
    value, bound, problem = months.get(month, (np.nan, np.nan, None))
    cause, why = FAULT, ""
    if problem is None:
        if months and month <= max(months):
            why = "the table has no row for it"
        else:
            # A last row since the start without a number holds for later months:
            # monthly blanks all after a lost record. A problem beside a number does
            # not, nor one before the start.
            last = max(months, default=first - _ONE_MONTH)
            efficiency, _, said = months.get(last, (np.nan, np.nan, ""))
            if last >= first and not np.isfinite(efficiency):
                why = said or "what was added adds up to 0"
            if not why:
                cause, why = NOT_DUE, "not reached: the table has no row for it yet"
    elif not np.isfinite(value):
        why = problem or "what was added adds up to 0"
    elif not np.isfinite(bound):
        why = "no bound beside an efficiency"
    return value, bound, cause if why else None, why


def _read_curves(
    paths: Sequence[str | Path], names: Container[str]
) -> tuple[dict[str, _Joined], int]:
    """Return the releases of ``names`` in the tables, and how many others are there."""
    found: dict[str, _Joined] = {}
    others = 0
    for path in paths:
        try:
            ds = _read_table(path)[0]
            months = [np.datetime64(str(m), "M") for m in ds["month"].values]
            for j, name in enumerate(str(n) for n in ds["release"].values):
                if name not in names:
                    others += 1
                    continue
                if name in found:
                    raise ValueError(f"release {name!r} is in the curves tables twice")
                row = ds.isel(release=j)
                start = row["release_start"].values.astype("datetime64[s]")
                if np.isnat(start):
                    raise ValueError(f"release {name!r} has no release_start")
                first = (start + cdr_lite._JOIN).astype("datetime64[M]")
                if start - first > cdr_lite._JOIN:
                    raise ValueError(
                        f"release {name!r} starts at {start}, not at the first instant "
                        "of a month"
                    )
                values = (row[n].values.astype(float) for n in ("efficiency", "bound"))
                problems = (str(p) for p in row["problem"].values)
                place = {k: float(row[k].values) for k in ("lon", "lat")}
                found[name] = (
                    first,
                    dict(zip(months, zip(*values, problems), strict=True)),
                    place | {"release_start": start},
                    row["release_end"].values.astype("datetime64[s]"),
                )
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"the table {str(path)!r} cannot be used: {exc}") from exc
    return found, others


def _by_reason(pairs: Sequence[tuple[str, str]]) -> str:
    """Return ``"a, b: reason; c: reason"`` for pairs of name and reason."""
    names: dict[str, list[str]] = {}
    for name, why in pairs:
        names.setdefault(why, []).append(name)
    return "; ".join(f"{', '.join(n)}: {why}" for why, n in names.items())


def _join(
    ours: dict[str, _Joined],
    published: dict[str, tuple[str, dict[str, list[float]]]],
    own: dict[str, tuple[str, dict[str, list[float]]]] | None,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]], set[str]]:
    """Return the table's rows, what one side lacks by release, and the causes.

    ``own`` are the file's values where ``published`` are means taken of them.
    """
    rows: list[dict[str, Any]] = []
    lacking: list[tuple[str, str]] = []
    causes: set[str] = set()
    for name, release in ours.items():
        nearest, areas = published[name]
        longest = max(map(len, areas.values()))
        without: dict[str, list[int]] = {}
        first, months, place, _ = release
        reached = int((max(months, default=first) - first) / _ONE_MONTH) + 1
        for m in range(1, max(longest, reached) + 1):
            value, bound, cause, why = _at(release, m)
            if cause:
                if m <= longest:
                    without.setdefault(why, []).append(m)
                    causes.add(cause)
                continue
            for area, curve in areas.items():
                if m > len(curve):
                    without.setdefault(f"no published value of area {area}", []).append(
                        m
                    )
                    continue
                rows.append(
                    {
                        "release": name,
                        **place,
                        "months_since_start": m,
                        "month": str(first + (m - 1) * _ONE_MONTH),
                        "efficiency": value,
                        "bound": bound,
                        "area": area,
                        "nearest": "yes" if area == nearest else "no",
                        "published": curve[m - 1],
                    }
                    | ({"published_mean": own[name][1][area][m - 1]} if own else {})
                )
        lacking += [
            (
                name,
                f"{len(at)} month(s), the first month {at[0]} "
                f"({first + (at[0] - 1) * _ONE_MONTH}), {why}",
            )
            for why, at in without.items()
        ]
    return rows, lacking, causes


def _unjudged(why: str, cause: str | None) -> dict[str, Any]:
    """Return the fields of a record that could not be made."""
    return {
        "message": f"could not evaluate: {why}",
        "level": UNEVALUATED,
        "cause": cause,
    }


def _check_at(at: Any) -> None:
    if not (
        isinstance(at, (list, tuple))
        and at
        and all(
            isinstance(m, numbers.Integral) and not isinstance(m, bool) and m >= 1
            for m in at
        )
        and len(set(at)) == len(at)
    ):
        raise ValueError(
            f"at: give a list of different whole numbers from 1, not {at!r}"
        )


def _group(
    members: dict[str, _Joined],
    published: dict[str, tuple[str, dict[str, list[float]]]],
    m: int,
    range_from: float,
    apart: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return what the ``ratio`` and ``apart`` records of one group say."""
    values: dict[str, tuple[float, float]] = {}
    ranges, lacking, causes = [], [], set()
    for name, release in members.items():
        value, bound, cause, why = _at(release, m)
        nearest, areas = published[name]
        curve = areas[nearest]
        if cause:
            lacking.append((name, why))
            causes.add(cause)
        if m > len(curve):
            lacking.append((name, f"the published curve has no month {m}"))
            causes.add(FAULT)
        elif not cause:
            if bound >= range_from:
                ranges.append(name)
            else:
                values[name] = (float(value), curve[m - 1])

    if lacking:
        said = _unjudged(_by_reason(lacking), _joint_cause(causes))
        return said, said
    if not values:
        said = _unjudged(
            f"every release of the group is a range (bound at month {m} of "
            f"{range_from:g} or more): {', '.join(ranges)}",
            None,
        )
        return said, said
    left = f"; left out as ranges: {', '.join(ranges)}" if ranges else ""
    ours, theirs = (np.array(v) for v in zip(*values.values()))
    names, n = list(values), len(values)

    if low := [f"{k} ({v[1]:.4g})" for k, v in values.items() if not v[1] > 0]:
        ratio = _unjudged(
            f"a ratio needs a published value above 0: {', '.join(low)}{left}", FAULT
        )
    else:
        each = ours / theirs
        i, k = int(np.argmin(each)), int(np.argmax(each))
        ratio = {
            "value": float(np.median(each)),
            "message": f"median ratio, ours over theirs, {np.median(each):.3g} at month "
            f"{m} of {n} release(s), from {each[i]:.3g} ({names[i]}) to {each[k]:.3g} "
            f"({names[k]}); medians {np.median(ours):.3g} ours and "
            f"{np.median(theirs):.3g} theirs; ours higher at {int((ours > theirs).sum())}"
            f"{left}",
        }
    more = ours - theirs
    k = int(np.argmax(more))
    far = int((more > apart).sum())
    return ratio, {
        "value": far / n,
        "message": f"ours exceeds theirs by more than {apart:g} at {far} of {n} "
        f"release(s) at month {m}; the largest difference, ours less theirs, is "
        f"{more[k]:.3g} ({names[k]}){left}",
    }


_CLOSES = ("suffix", "least_apart", "least_difference")


def _check_number(key: str, value: Any, zero: bool) -> None:
    """Raise unless ``value`` is a finite number above 0, or 0 where ``zero``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not (math.isfinite(value) and (value > 0 or (zero and value == 0)))
    ):
        least = "of 0 or more" if zero else "above 0"
        raise ValueError(f"{key}: give a number {least}, not {value!r}")


def _check_closes(closes: Any) -> None:
    if not (isinstance(closes, Mapping) and set(closes) == set(_CLOSES)):
        raise ValueError(f"closes: give {', '.join(_CLOSES)}, not {closes!r}")
    suffix = closes["suffix"]
    if not (isinstance(suffix, str) and suffix):
        raise ValueError(f"closes: suffix: give a text, not {suffix!r}")
    for key, zero in (("least_apart", False), ("least_difference", True)):
        _check_number(f"closes: {key}", closes[key], zero)


def _closes(
    pair: Mapping[str, _Joined | None],
    curve: list[float],
    m: int,
    range_from: float,
    least_apart: float,
    least_difference: float,
) -> tuple[float | None, str, str | None]:
    """Return the share of the difference from ``curve`` that a second release closes.

    ``pair`` is the release and then the second one, by name, ``None`` for one that no
    curves table holds. Without a share: why, and the cause if it could not be
    evaluated; no cause where there is none to have.
    """
    (name, release), (other, second) = pair.items()
    if missing := [k for k, v in pair.items() if v is None]:
        return None, f"in no curves table: {', '.join(missing)}", FAULT
    if why := _differ(release, second):
        return None, f"{name} and {other} are not of one time and place: {why}", FAULT
    both = {k: _at(v, m) for k, v in pair.items()}
    lacks = [(k, why) for k, (_, _, cause, why) in both.items() if cause]
    causes = {cause for _, _, cause, _ in both.values() if cause}
    if m > len(curve):
        lacks.append(("published", f"the curve has no month {m}"))
        causes.add(FAULT)
    if lacks:
        return None, _by_reason(lacks), _joint_cause(causes)
    (value, bound, _, _), (wide, wide_bound, _, _) = both.values()
    theirs = curve[m - 1]

    both_bounds = ((name, bound), (other, wide_bound))
    ranges = [k for k, b in both_bounds if b >= range_from]
    reasons = []
    if abs(theirs - value) < least_apart:
        reasons.append(
            f"published ({theirs:.4g}) and {name} ({value:.4g}) lie less than "
            f"{least_apart:g} apart"
        )
    months = [(_at(release, k), _at(second, k)) for k in range(1, m + 1)]
    # a month without a number gives NaN, which reaches no line
    if not any(abs(b[0] - a[0]) >= least_difference for a, b in months):
        lacking = [
            (f"{who} month {k}", why, cause)
            for k, each in enumerate(months, 1)
            for who, (a, _, cause, why) in zip(pair, each)
            if not np.isfinite(a)
        ]
        if not lacking:
            reasons.append(
                f"{name} and {other} differ by less than {least_difference:g} at every "
                f"month's end up to month {m}"
            )
        elif not (reasons or ranges):  # nothing else says that there is no g
            said = _by_reason([(who, why) for who, why, _ in lacking])
            return None, said, _joint_cause(cause for *_, cause in lacking)
    if ranges:
        reasons.append(
            f"a range (bound at month {m} of {range_from:g} or more): "
            f"{', '.join(ranges)}"
        )
    if reasons:
        return None, "; ".join(reasons), None
    return float((wide - value) / (theirs - value)), "", None


def _closes_record(
    name: str,
    pair: Mapping[str, _Joined | None],
    nearest: str,
    areas: dict[str, list[float]],
    m: int,
    lines: tuple[float, float, float],
) -> dict[str, Any]:
    """Return what the ``closes`` record of one release says; ``lines`` as `_closes`."""
    release = pair[name]
    fields: dict[str, Any] = {}
    if release is not None:
        first, _, place, _ = release
        fields["where"] = {k: place[k] for k in ("lon", "lat")}
        fields["when"] = str(first + (m - 1) * _ONE_MONTH)
    g, why, cause = _closes(pair, areas[nearest], m, *lines)
    if cause:
        return fields | _unjudged(f"against area {nearest}: {why}", cause)
    said = f"no g at month {m}: {why}" if g is None else f"g {g:.3g} at month {m}"
    said += f"; against the published area {nearest}"
    for area, curve in areas.items():
        if area == nearest:
            continue
        other, why, cause = _closes(pair, curve, m, *lines)
        if other is not None:
            found = f"g {other:.3g}"
        else:
            found = f"{'could not evaluate' if cause else 'no g'}, {why}"
        said += f"; area {area}: {found}"
    return fields | {
        "message": said,
        "value": g,
        "level": "info" if g is None else None,
    }


def beside(
    curves: str | Path | Sequence[str | Path],
    published: str | Path,
    *,
    at: Sequence[int],
    range_from: float,
    apart: float,
    published_are_means: bool = False,
    closes: Mapping[str, Any] | None = None,
) -> CheckResult:
    """Put a published source's curves beside a run's, release by release.

    For a suite's ``check:`` page. Month ``m`` of a release is the table's row of the
    calendar month of ``release_start`` plus ``m - 1``, and ours is the value at its
    end. Releases are joined by name, and must start at the first instant of a month.

    Parameters
    ----------
    curves
        One or more ``.nc`` tables of :func:`monthly`.
    published
        A CSV file with the columns ``release``, ``area``, ``nearest`` (``yes`` for one
        area of each release, else ``no``), ``months_since_start`` (1 for the release's
        first calendar month) and ``efficiency``.
    at
        The months since the start at which the releases are compared.
    range_from
        A release whose ``bound`` at that month is this or more is a range, and is left
        out of ``ratio`` and ``apart``.
    apart
        ``apart`` counts the releases at which ours exceeds theirs by more than this.
    published_are_means
        The published values are means of a month: theirs at the end of month ``m`` is
        the mean of their months ``m`` and ``m + 1``.
    closes
        Off when ``None``. ``{"suffix": ..., "least_apart": ..., "least_difference": ...}``:
        each release has a second one in the curves tables, named with ``suffix`` after
        its name, such as a wider one. g is the share of the difference from the
        published value that the second release closes at a month's end: the second less
        the first, over published less the first. There is no g where published and the
        first lie less than ``least_apart`` apart at that month, where the two releases
        differ by less than ``least_difference`` at every month's end up to that month, or
        where the ``bound`` of either at that month is ``range_from`` or more. If no
        month with numbers shows that difference, an earlier month without a number in
        either release makes the record "could not evaluate", unless g is ruled out
        otherwise.

    Returns
    -------
    CheckResult
        ``cdr.beside.read``; ``cdr.beside.efficiency``, the largest efficiency of ours
        over every month of the releases that ``published`` names; and for each of
        ``at`` and each month in which releases start
        ``cdr.beside.ratio.<months>.<YYYY-MM>``, the median of ours over theirs of the
        nearest area, and ``cdr.beside.apart.<months>.<YYYY-MM>``, a share of the
        releases. A record that could be made has no level: the limits file decides.
        When a file cannot be used, or no published release is in any table, the start
        months are unknown and their place in the id is ``(all)``. The table has a row
        for each release, month and area that both have; with ``published_are_means``
        the column ``published_mean`` is the file's own value for the month. With
        ``closes``, the last column is ``g`` against the row's area, empty where there
        is none, and there is for each of ``at`` and each release that ``published``
        names a record ``cdr.beside.closes.<months>.<release>``: g against the nearest
        area, those of other areas in the message. Without a g for one of the three
        reasons its level is ``info``.

    Raises
    ------
    ValueError
        If ``at``, ``range_from``, ``apart``, ``published_are_means`` or ``closes`` is
        wrong, or no table is given. A file that cannot be used does not raise.
    """
    _check_at(at)
    for key, value, zero in (("range_from", range_from, False), ("apart", apart, True)):
        _check_number(key, value, zero)
    if not isinstance(published_are_means, bool):
        raise ValueError(
            f"published_are_means: give true or false, not {published_are_means!r}"
        )
    if closes is not None:
        _check_closes(closes)
    paths = [curves] if isinstance(curves, (str, Path)) else list(curves)
    if not paths:
        raise ValueError("no curves tables were given")
    source = cdr_lite._name_files([*paths, published])

    def record(what: str, quantity: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"cdr.beside.{what}",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    def pairs(start: str) -> list[tuple[int, str]]:
        return [
            (m, f"{kind}.{m}.{start}")
            for m in sorted(at)
            for kind in ("ratio", "apart")
        ]

    try:
        theirs = own = _read_published(published)
        ours, others = _read_curves(paths, theirs)
    except ValueError as exc:
        ids = ["read", "efficiency", *(what for _, what in pairs("(all)"))]
        if closes is not None:
            ids += [f"closes.{m}.(all)" for m in sorted(at)]
        said = f"could not evaluate: {exc}"
        return CheckResult(
            [record(i, "(all)", said, level=UNEVALUATED, cause=FAULT) for i in ids]
        )
    if published_are_means:
        theirs = {
            release: (
                nearest,
                {
                    area: [(a + b) / 2 for a, b in itertools.pairwise(curve)]
                    for area, curve in areas.items()
                },
            )
            for release, (nearest, areas) in own.items()
        }
    # in the order of the published file
    ours = {name: ours[name] for name in theirs if name in ours}
    missing = [name for name in theirs if name not in ours]
    rows, lacking, causes = _join(ours, theirs, own if published_are_means else None)

    compared = {r["release"] for r in rows}
    said = f"{len(compared)} release(s) compared"
    if rows:
        said += (
            f", the latest month {max(r['month'] for r in rows)}, the most months since "
            f"a start {max(r['months_since_start'] for r in rows)}"
        )
    said += "; theirs read as " + (
        "means of a month: at a month's end the mean of that month's and the next one's"
        if published_are_means
        else "values at a month's end"
    )
    said += f"; {others} release(s) of the curves not in published"
    if missing:
        said += f"; in published and in no curves table: {', '.join(missing)}"
    if lacking:
        said += f"; lacking: {_by_reason(lacking)}"
    records = [
        record(
            "read",
            "(all)",
            f"could not evaluate: {said}" if missing else said,
            value=len(compared),
            level=UNEVALUATED if missing else None,
            cause=FAULT if missing else None,
        )
    ]

    gone = f"; missing from every curves table: {', '.join(missing)}" if missing else ""
    # every month with a number, also where theirs or a bound lacks
    numbers_of_ours = [
        (value, name, month, place)
        for name, (_, months, place, _) in ours.items()
        for month, (value, _, _) in months.items()
        if np.isfinite(value)
    ]
    if numbers_of_ours:
        value, name, month, place = max(numbers_of_ours, key=lambda x: x[0])
        records.append(
            record(
                "efficiency",
                name,
                f"at most {value:.4g}, at {name} in {month}, of "
                f"{len({x[1] for x in numbers_of_ours})} release(s){gone}",
                value=value,
                where={k: place[k] for k in ("lon", "lat")},
                when=str(month),
            )
        )
    else:
        records.append(
            record(
                "efficiency",
                "(all)",
                f"could not evaluate: no release has a month with a number{gone}",
                level=UNEVALUATED,
                cause=_joint_cause(causes) or FAULT,
            )
        )

    starts = sorted({r[0] for r in ours.values()})
    if not starts:
        why = f"could not evaluate: no published release is in a curves table{gone}"
        records += [
            record(what, "(all)", why, level=UNEVALUATED, cause=FAULT)
            for _, what in pairs("(all)")
        ]
    for m in sorted(at):
        for start in starts:
            members = {k: r for k, r in ours.items() if r[0] == start}
            found = _group(members, theirs, int(m), range_from, apart)
            for kind, fields in zip(("ratio", "apart"), found, strict=True):
                fields = fields | {"message": fields["message"] + gone}
                records.append(
                    record(
                        f"{kind}.{m}.{start}",
                        str(start),
                        when=str(start + (int(m) - 1) * _ONE_MONTH),
                        **fields,
                    )
                )

    if closes is not None:
        suffix = closes["suffix"]
        lines = (range_from, closes["least_apart"], closes["least_difference"])
        # read apart from the releases above, whose records it must not change
        unread = ""
        try:
            seconds, _ = _read_curves(paths, {name + suffix for name in theirs})
        except ValueError as exc:
            seconds, unread = {}, str(exc)

        def pair_of(name: str) -> dict[str, _Joined | None]:
            return {name: ours.get(name), name + suffix: seconds.get(name + suffix)}

        for row in rows:
            name = row["release"]
            curve = theirs[name][1][row["area"]]
            g = _closes(pair_of(name), curve, row["months_since_start"], *lines)[0]
            row["g"] = np.nan if g is None else g
        for m in sorted(at):
            for name, (nearest, areas) in theirs.items():
                fields = (
                    _unjudged(unread, FAULT)
                    if unread
                    else _closes_record(
                        name, pair_of(name), nearest, areas, int(m), lines
                    )
                )
                records.append(record(f"closes.{m}.{name}", name, **fields))
    return CheckResult(records, pd.DataFrame(rows) if rows else None)


# -- one release over another ------------------------------------------------------------


def _differ(release: _Joined, other: _Joined) -> str:
    """Return what says that two releases are not of one time and place, or ``""``."""
    (_, _, here, end), (_, _, there, other_end) = release, other
    out = []
    times = {
        "release_start": (here["release_start"], there["release_start"]),
        "release_end": (end, other_end),
    }
    for key, (a, b) in times.items():
        if not (abs(a - b) <= cdr_lite._JOIN or (np.isnat(a) and np.isnat(b))):
            out.append(f"{key} ({a}, {b})")
    off = {
        "lon": (here["lon"] - there["lon"] + 180) % 360 - 180,
        "lat": here["lat"] - there["lat"],
    }
    for key, by in off.items():
        if not abs(by) <= efficiency_checks._PLACE_DEGREES:  # also NaN
            out.append(f"{key} ({here[key]:g}, {there[key]:g})")
    return ", ".join(out)


def _pair_at(
    release: _Joined, other: _Joined, m: int
) -> tuple[tuple[float, float, float, float], list[tuple[int, str, str]], bool]:
    """Return the parts of one pair's ratio at month ``m``, and why it has none.

    The parts are efficiency and bound of ``release``, then of ``other``. A reason is
    ``(0 or 1 for release or other, why, cause)``. Last, whether the efficiency of
    ``other`` is there and not above 0.
    """
    both = (_at(release, m), _at(other, m))
    lacks = [(side, why, c) for side, (_, _, c, why) in enumerate(both) if c]
    (value, bound, _, _), (under, other_bound, other_cause, _) = both
    below = not other_cause and not under > 0
    if below:
        lacks.append((1, f"the efficiency is not above 0 at month {m}", FAULT))
    return (value, bound, under, other_bound), lacks, below


def _pair_group(
    members: list[tuple[str, str]], found: dict[str, _Joined], m: int
) -> tuple[list[tuple[float, str, str]], str, str | None]:
    """Return ``(ratio, release, other)`` of the pairs that have one at month ``m``.

    Second and third, why the other pairs have none, and the cause.
    """
    values: list[tuple[float, str, str]] = []
    lacking: dict[tuple[str, str], None] = {}  # in order, and each only once
    causes: set[str] = set()
    for names in members:
        name, other = names
        if why := _differ(found[name], found[other]):
            why = f"not of one time and place: {why}"
            lacking[f"{name} over {other}", why] = None
            causes.add(FAULT)
            continue
        (value, _, under, _), lacks, _ = _pair_at(found[name], found[other], m)
        for side, why, cause in lacks:
            lacking[names[side], why] = None
            causes.add(cause)
        if not lacks:
            values.append((value / under, name, other))
    return values, _by_reason(list(lacking)), _joint_cause(causes)


def _pair_rows(
    held: list[tuple[str, str]], found: dict[str, _Joined]
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Return the table's rows, and by pair what is not compared."""
    rows: list[dict[str, Any]] = []
    notes: list[tuple[str, str]] = []
    for name, other in held:
        pair = f"{name} over {other}"
        if why := _differ(found[name], found[other]):
            notes.append((pair, f"not of one time and place: {why}"))
            continue
        first, months, place, _ = found[name]
        last = max([first, *months, *found[other][1]])
        below, before = [], len(rows)
        for m in range(1, int((last - first) / _ONE_MONTH) + 2):
            parts, lacks, not_above_0 = _pair_at(found[name], found[other], m)
            if not_above_0:
                below.append(m)
            if lacks:
                continue
            value, bound, under, other_bound = parts
            rows.append(
                {
                    "release": name,
                    "other": other,
                    **place,
                    "months_since_start": m,
                    "month": str(first + (m - 1) * _ONE_MONTH),
                    "efficiency": value,
                    "other_efficiency": under,
                    "bound": bound,
                    "other_bound": other_bound,
                    "ratio": value / under,
                }
            )
        if below:
            notes.append(
                (
                    pair,
                    f"{len(below)} month(s), the first month {below[0]} "
                    f"({first + (below[0] - 1) * _ONE_MONTH}), with an efficiency of "
                    f"{other} not above 0",
                )
            )
        if len(rows) == before:
            notes.append((pair, "no month to compare"))
    return rows, notes


def pair_ratios(
    curves: str | Path | Sequence[str | Path],
    pairs: Sequence[Sequence[str]],
    *,
    at: Sequence[int],
) -> CheckResult:
    """Divide the efficiency of one release by that of another, month by month.

    For a suite's ``check:`` page, to compare two releases at the same time and place,
    such as one that adds alkalinity and one that removes DIC. Month ``m`` of each
    release, and whether a missing one is not due or a fault, are as in
    :func:`beside`.

    Parameters
    ----------
    curves
        One or more ``.nc`` tables of :func:`monthly`.
    pairs
        ``[release, other]`` lists of names: the ratio is the efficiency of ``release``
        over that of ``other``. A release may be in several pairs.
    at
        The months since the start at which the pairs are compared.

    Returns
    -------
    CheckResult
        ``cdr.pairs.read``; and for each of ``at`` and each month in which pairs start
        ``cdr.pairs.lowest.<months>.<YYYY-MM>`` and
        ``cdr.pairs.highest.<months>.<YYYY-MM>``, the smallest and largest ratio, with no
        level: the limits file decides. When a table cannot be used, or no table holds
        both releases of any pair, their place of the start month is ``(all)``. The
        table has a row for each pair of one time and place, and each month at which
        both have an efficiency and a ``bound`` and the efficiency of ``other`` is above
        0; its place and start are those of ``release``.

    Raises
    ------
    ValueError
        If ``at`` or ``pairs`` is wrong, or no table is given. A file that cannot be
        used does not raise.
    """
    _check_at(at)
    if not (
        isinstance(pairs, (list, tuple))
        and pairs
        and all(
            isinstance(p, (list, tuple))
            and len(p) == 2
            and all(isinstance(n, str) and n for n in p)
            and p[0] != p[1]
            for p in pairs
        )
        and len({tuple(p) for p in pairs}) == len(pairs)
    ):
        raise ValueError(
            "pairs: give a list of [release, other], two different names each and no "
            f"pair twice, not {pairs!r}"
        )
    paths = [curves] if isinstance(curves, (str, Path)) else list(curves)
    if not paths:
        raise ValueError("no curves tables were given")
    source = cdr_lite._name_files(paths)

    def record(what: str, quantity: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"cdr.pairs.{what}", source=source, quantity=quantity, **fields
        )

    def nothing(why: str) -> list[CheckRecord]:
        return [
            record(f"{end}.{m}.(all)", "(all)", **_unjudged(why, FAULT))
            for m in sorted(at)
            for end in ("lowest", "highest")
        ]

    names = dict.fromkeys(n for p in pairs for n in p)
    try:
        found, _ = _read_curves(paths, names)
    except ValueError as exc:
        read = record("read", "(all)", **_unjudged(str(exc), FAULT))
        return CheckResult([read, *nothing(str(exc))])
    held = [(a, b) for a, b in pairs if a in found and b in found]
    rows, notes = _pair_rows(held, found)
    compared = {(r["release"], r["other"]) for r in rows}
    said = f"{len(compared)} pair(s) compared"
    if rows:
        said += (
            f", the latest month {max(r['month'] for r in rows)}, the most months since "
            f"a start {max(r['months_since_start'] for r in rows)}"
        )
    gone = ""
    if missing := [n for n in names if n not in found]:
        unheld = (f"{a} over {b}" for a, b in pairs if {a, b} & set(missing))
        gone = (
            f"; no curves table holds {', '.join(missing)}: left out, "
            f"{', '.join(unheld)}"
        )
    said += gone
    if notes:
        said += f"; lacking: {_by_reason(notes)}"
    records = [
        record(
            "read",
            "(all)",
            message=f"could not evaluate: {said}" if missing else said,
            value=len(compared),
            level=UNEVALUATED if missing else None,
            cause=FAULT if missing else None,
        )
    ]

    # a pair whose releases start in two months is a fault in both
    starts = sorted({found[n][0] for p in held for n in p})
    if not starts:
        records += nothing(f"no pair has both releases in a curves table{gone}")
    for m in sorted(at):
        for start in starts:
            members = [p for p in held if start in (found[p[0]][0], found[p[1]][0])]
            values, why, cause = _pair_group(members, found, int(m))
            month = str(start + (int(m) - 1) * _ONE_MONTH)
            for end, pick in (("lowest", min), ("highest", max)):
                if values:
                    ratio, name, other = pick(values, key=lambda v: v[0])
                if why:
                    others = (
                        f"; of the {len(values)} pair(s) compared, the {end} is "
                        f"{ratio:.4g} ({name} over {other})"
                        if values
                        else ""
                    )
                    fields = _unjudged(why + gone + others, cause)
                else:
                    place = found[name][2]
                    fields = {
                        "value": ratio,
                        "where": {k: place[k] for k in ("lon", "lat")},
                        "message": f"{end} ratio {ratio:.4g} at month {m}, {name} over "
                        f"{other}; {len(values)} pair(s), median "
                        f"{np.median([v[0] for v in values]):.4g}{gone}",
                    }
                records.append(
                    record(f"{end}.{m}.{start}", str(start), when=month, **fields)
                )
    return CheckResult(records, pd.DataFrame(rows) if rows else None)
