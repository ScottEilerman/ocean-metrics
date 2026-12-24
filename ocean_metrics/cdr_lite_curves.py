r"""The curves of a CDR-Lite run by calendar month, and how much the width of a release matters.

* :func:`monthly` writes, for every release, one row for each calendar month: what the
  efficiency table of :func:`ocean_metrics.cdr_lite.release_efficiency` holds at the
  month's end, what has left the domain since the release began (from the ``_uscl``
  files), and the most that the efficiency can be too low because of that.
* :func:`width_test` compares releases that differ only in their width.

Both are for a suite's ``check:`` page. A row stands for the end of its month (UTC) and
is cumulative from the release's start. Nothing is interpolated: a month without a number
says why. See "By calendar month" in ``docs/guide/cdr-lite.md``.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ocean_metrics import cdr_lite, cdr_lite_budget, efficiency_checks
from ocean_metrics.checks import (
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    CheckRecord,
    CheckResult,
)

__all__ = ["monthly", "width_test"]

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


def _csv_columns(repeated: bool) -> tuple[str, ...]:
    return (*_WHAT, *_TAKEN, *_OWN, *(_REPEATED if repeated else ()), "problem")


# -- writing the table --------------------------------------------------------------------


def _remove(netcdf: Path, csv: Path) -> None:
    """Remove an earlier table of :func:`monthly`; raise if a file is something else.

    Each file that is a table's is removed, also beside one that is not.
    :func:`ocean_metrics.cdr_lite._remove_table` knows only the efficiency table's CSV.
    """
    others = []
    if netcdf.exists():
        try:
            with cdr_lite._open(netcdf, "the file at output,") as ds:
                ours = ds.attrs.get("title") == _TITLE
        except (OSError, ValueError):
            ours = False
        if ours:
            netcdf.unlink()
        else:
            others.append(netcdf)
    if csv.exists():
        with open(csv, encoding="utf-8", errors="replace") as f:
            header = f.readline().strip()
        if header in {",".join(_csv_columns(r)) for r in (False, True)}:
            csv.unlink()
        else:
            others.append(csv)
    if others:
        names = " and ".join(repr(str(p)) for p in others)
        raise ValueError(
            f"{names}: not a table of monthly curves, and left alone: give another output"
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
    export, opened = cdr_lite_budget._read_export(lines)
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
) -> tuple[dict[str, float], str]:
    """Return the mol of each tracer that left from ``start`` to ``t``, or why not."""
    windows = run.export
    if across := _across(windows.begin, windows.end, t, windows.stream):
        return {}, across
    # a window that the release begins in counts whole: nothing left before it did
    around = (windows.begin < start) & (windows.end > start)
    since = windows.begin[around].min() if around.any() else start
    if uneven := cdr_lite_budget._uneven_sides(run.opened, since, t):
        return {}, "; ".join(uneven)
    picked, gap = windows.between(since, t)
    if gap:
        return {}, gap
    out = {}
    for tracer in tracers:
        values = windows.totals.get(tracer)
        if values is None:
            return {}, f"no _uscl file has {tracer}_add_<side>"
        if (bad := picked[np.isnan(values[picked])]).size:
            why = windows.why.get(int(bad[0]), "")
            return {}, (
                f"the _uscl record of {tracer} in the window that starts at "
                f"{windows.begin[bad[0]]} lacks a side, is not finite or was not written"
                + (f": {why}" if why else "")
            )
        out[tracer] = float(values[picked] @ windows.seconds[picked])
    return out, ""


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
) -> _Curve:
    row = run.table.isel(release=j)
    start = row["release_start"].values.astype("datetime64[s]")
    tracers = str(row["tracers"].values).split()
    alk, dic = tracers if len(tracers) == 2 else (None, tracers[0])
    names = (*_TAKEN, *_OWN, *(_REPEATED if repeated_from is not None else ()))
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
        exported = {}
        if not why and begun:
            exported, why = _left(run, tracers, start, t)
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
    labels |= _OWN | (_REPEATED if repeated else {})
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
        run = _read(files, grid, forcing, time_interpolation, time_step)
        ends = _month_ends(run.begin[0], run.reach)
        curves = [
            _curve(run, j, ends, float(beta_ref), since)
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
        table = _dataset(run, curves, ends, since is not None, attrs)
        columns = _csv_columns(since is not None)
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
