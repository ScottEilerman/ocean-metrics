r"""How much of each release of a CDR-Lite run exchanges gas late, for ``check:`` pages.

A release's tracer in a cell where the model computed no carbonate sensitivity exchanges
nothing with the air that day (the cell is *silent*: both fields are exactly 0); where
``ddic_dco2`` is very large it exchanges very slowly (*slow*). Both make the efficiency of
the release read lower than it would at that time. A run writes each tracer's depth
integral every day, but its surface value only in the restarts, so:

* :func:`surface_factor` reads the restarts, and gives for each release how much more of
  it the top level holds in shallow water than the depth integral does;
* :func:`late_days` counts, from the daily depth integrals, the days each release spent
  in silent and slow cells, multiplies each day by the factor, and turns the sum into an
  estimate of how much too low the efficiency may read.

A release's tracer here is its alkalinity tracer, or its DIC tracer where the release is
of DIC alone. Cells are the ocean cells inside the grid's outermost ring, and sums keep
their sign. See "Days in silent and slow cells" in ``docs/guide/cdr-lite.md``.
"""

from __future__ import annotations

import glob
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ocean_metrics import cdr_lite, cdr_lite_budget
from ocean_metrics.checks import (
    FAULT,
    NOT_DUE,
    UNEVALUATED,
    CheckRecord,
    CheckResult,
)
from ocean_metrics.run_reading import unusable

__all__ = ["late_days", "surface_factor"]

_JOIN = cdr_lite._JOIN
_DAY = cdr_lite._DAY

#: The columns of the table of :func:`surface_factor`.
_FACTOR_COLUMNS = (
    "release",
    "tracer",
    "time",
    "top_share",
    "column_share",
    "factor",
    "problem",
    "shallow",
    "least_share",
)

#: The columns of the table of :func:`late_days`.
_COLUMNS = (
    "release",
    "tracer",
    "release_start",
    "until",
    "silent_days",
    "slow_days",
    "late_days",
    "largest_silent_share",
    "largest_silent_date",
    "largest_slow_share",
    "largest_slow_date",
    "factor_smallest",
    "factor_largest",
    "stand_in_windows",
    "steepest_rise",
    "steepest_rise_date",
    "late_efficiency",
    "problem",
)

#: The records of each release that :func:`late_days` makes, in order.
_CHECKS = (
    "silent_days",
    "slow_days",
    "late_days",
    "steepest_rise",
    "late_efficiency",
)

#: The records of each release that ``by_day`` adds, in order.
_BY_DAY_CHECKS = (
    "late_efficiency_by_day",
    "late_efficiency_by_day_largest",
    "most_late_days_a_day",
)


def _began(
    release: Any, times: np.ndarray, time_interpolation: bool
) -> tuple[np.datetime64, Any, Any]:
    """Return when a release that is fed begins, and its alkalinity and DIC in mol."""
    seconds = (times - times[0]) / np.timedelta64(1, "s")
    start, _, alk, dic = cdr_lite._timing(release, times, seconds, time_interpolation)
    return start, alk, dic


def _has_begun(start: np.datetime64, t: np.datetime64) -> bool:
    """Whether a release holds something by ``t``: nothing yet at its start itself."""
    return bool(t > start + _JOIN)


def _tracer(release: Any) -> str:
    """Return the tracer that stands for a release."""
    if release.alk is None or not release.alk_rate.any():
        return release.dic
    return release.alk


# -- the factor at a restart --------------------------------------------------------------


def _is_factor_table(path: Path) -> bool:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.readline().strip() == ",".join(_FACTOR_COLUMNS)


def _write_factor_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        pd.DataFrame(rows, columns=list(_FACTOR_COLUMNS)).to_csv(part, index=False)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _shares(
    values: np.ndarray, volume: np.ndarray, area: np.ndarray, shallow: np.ndarray
) -> tuple[float, float]:
    """Return the share in ``shallow`` cells of the top level, and of the column.

    ``values`` and ``volume`` are ``(s_rho, cell)``, the last level the surface. A share
    of a total of 0 is NaN. Raises when a value is not finite.
    """
    column = column_shallow = 0.0
    for layer, size in zip(values, volume, strict=True):
        if unusable(layer).any():
            raise ValueError("is not finite in an ocean cell")
        layer = layer.astype("float64")
        column += float(np.dot(layer, size))
        column_shallow += float(np.dot(layer[shallow], size[shallow]))
    surface = values[-1].astype("float64") * area
    top, top_shallow = float(surface.sum()), float(surface[shallow].sum())
    return (
        top_shallow / top if top else np.nan,
        column_shallow / column if column else np.nan,
    )


def surface_factor(
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    output: str | Path,
    *,
    shallow: float,
    least_share: float,
    time_interpolation: bool = False,
) -> list[CheckRecord]:
    """Say at each restart how much more of a release the surface holds in shallow water.

    For a suite's ``check:`` page: run it when a segment has ended, while its restart is
    there. For each restart and each release that has begun by then:

    * *top share*: the share of the top level's tracer (concentration times cell area)
      that lies in water at most ``shallow`` deep;
    * *column share*: the same share of the depth-integrated tracer (concentration times
      layer thickness, with the restart's own ``zeta``, over all levels, times area);
    * *factor*: top share over column share.

    Parameters
    ----------
    files
        Restarts (``_rst``): a file, a folder, a glob pattern, or a list of them. Of each
        file the last record is read.
    grid
        The run's ROMS grid file (``pm``, ``pn``, ``mask_rho``, ``h``, ``sigma_w``,
        ``Cs_w`` and ``hc``).
    forcing
        The run's CDR forcing file, which says when each release begins.
    output
        Absolute path of the table, without a suffix: it is written as ``<output>.csv``,
        for :func:`late_days`. A table of factors there is replaced whole, and only if
        this run has a factor, for the same release and restart, wherever it holds one.
        Else it is kept, nothing is written, and an ``(all)`` record, ``fault``, says
        which are not there. Give each segment its own. Any other file there is left
        alone, and nothing is written.
    shallow
        Meters: water at most this deep, by the grid's ``h``, is shallow.
    least_share
        A column share under this is too small to divide by.
    time_interpolation
        Whether the run interpolated the forcing in time, which moves a release's start.

    Returns
    -------
    list of CheckRecord
        ``cdr_lite.surface_factor.<release>`` (``info``) for each restart, ``when`` its
        time. It is ``unevaluated`` with no cause where the column share is under
        ``least_share``, a share is not above 0, or a total is 0; and with the cause
        ``fault`` where a restart cannot be read, lacks the tracer or ``zeta``, or holds
        a value that is not finite. A release that has not begun at a restart has no
        record for it; if none has begun at any restart, there is one record, of
        ``(all)``, ``unevaluated`` with the cause ``not_due``.

    Raises
    ------
    ValueError
        If ``shallow`` or ``least_share`` is not a finite number above 0. A file that
        cannot be used does not raise.
    """
    shallow = cdr_lite._positive("shallow", shallow)
    least_share = cdr_lite._positive("least_share", least_share)
    source = cdr_lite._name_files(files)

    def record(release: str, quantity: str, message: str, **fields: Any) -> CheckRecord:
        check = "cdr_lite.surface_factor"
        return CheckRecord(
            id=f"{check}.{release}" if release else check,
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    # an earlier table holds factors whose restarts may be gone
    path, had, kept = None, _Factors({}, [], set()), ""

    def lacking(rows: list[dict[str, Any]]) -> str:
        """Say which factors of the earlier table ``rows`` lack; "" if none."""
        have = {
            (r["release"], r["tracer"], np.datetime64(r["time"], "s"))
            for r in rows
            if np.isfinite(r["factor"])
        }
        lost = sorted(
            (t, release)
            for (release, tracer), found in had.rows.items()
            for t, factor in found
            if np.isfinite(factor) and (release, tracer, t) not in have
        )
        if not lost:
            return ""
        ((shallow_had, least_had),) = had.definitions
        t, release = lost[0]
        return (
            f"this run does not have {len(lost)} of the factors of the earlier table, "
            f"the first {release}'s at {t}. It was made with shallow {shallow_had:g} "
            f"and least_share {least_had:g}. Nothing is written: give another output, "
            "or remove the table"
        )

    def fault(release: str, quantity: str, why: Any, **fields: Any) -> CheckRecord:
        return record(
            release,
            quantity,
            f"could not evaluate: {why}",
            level=UNEVALUATED,
            cause=FAULT,
            **fields,
        )

    scanned, unread = [], []
    try:
        path = cdr_lite._table_paths(output)[1]
        if path.exists():
            had = _read_factors([path])
            kept = f"; the earlier table {str(path)!r} is kept"
        cells = cdr_lite._read_grid(grid)
        column = cdr_lite_budget._read_column(grid, cells)
        for file in cdr_lite_budget._streams(files, ("rst",))["rst"]:
            try:
                scanned.append(cdr_lite._scan(file, cells.wet.shape))
            except (OSError, ValueError) as exc:
                unread.append(str(exc))
        if not scanned:
            raise ValueError("; ".join(unread) or "no restart was given")
        times, releases = cdr_lite._read_forcing(forcing, scanned)
    except (OSError, ValueError) as exc:
        why = "; ".join(filter(None, (str(exc), lacking([]))))
        return [fault("", "(all)", f"{why}{kept}")]

    fed = [(r, _began(r, times, time_interpolation)[0]) for r in releases if r.fed]
    records = [fault(r.name, _tracer(r), why) for why in unread for r, _ in fed]
    rows: list[dict[str, Any]] = []
    in_shallow = column.h <= shallow
    for file in sorted(scanned, key=lambda f: (f.end[-1], f.path)):
        last = len(file.end) - 1
        t = file.end[last]
        begun = [r for r, start in fed if _has_begun(start, t)]
        if not begun:
            continue
        when = pd.Timestamp(t).isoformat()
        found: dict[str, tuple[float, float, str, str | None]] = {}
        try:
            with cdr_lite._open(file.path, "restart file") as ds:
                volume = cdr_lite_budget._volumes(ds, file, last, cells, column)
                for release in begun:
                    name = _tracer(release)
                    at = f"the restart {file.path.name} at {t}"
                    top = share = np.nan
                    problem, cause = "", FAULT
                    if name not in ds.variables:
                        problem = f"{at} has no {name}"
                    else:
                        try:
                            values = cdr_lite_budget._layers(
                                ds, name, last, cells, len(volume)
                            )
                            top, share = _shares(
                                values, volume, column.area, in_shallow
                            )
                            del values  # one tracer at a time
                        except (OSError, RuntimeError, ValueError) as exc:
                            problem = f"{at}: {name} {exc}"
                    if not problem:
                        cause = None
                        if not (top > 0 and share > 0):
                            problem = (
                                "a share in shallow water is not above 0, or the "
                                "tracer adds up to 0"
                            )
                        elif share < least_share:
                            problem = (
                                f"the column share, {share:.6g}, is under "
                                f"{least_share:g}: too small to divide by"
                            )
                    found[release.dic] = top, share, problem, cause
        except (OSError, ValueError) as exc:
            found = {r.dic: (np.nan, np.nan, str(exc), FAULT) for r in begun}
        for release in begun:
            top, share, problem, cause = found[release.dic]
            factor = np.nan if problem else top / share
            rows.append(
                {
                    "release": release.name,
                    "tracer": _tracer(release),
                    "time": when,
                    "top_share": top,
                    "column_share": share,
                    "factor": factor,
                    "problem": problem,
                    "shallow": shallow,
                    "least_share": least_share,
                }
            )
            shares = (
                f"the top level holds {top:.6g} and the column {share:.6g} of it in "
                f"water at most {shallow:g} m deep"
            )
            if problem:
                said = f"could not evaluate: {problem}"
                if not cause:
                    said += f" ({shares})"
                extra = {"level": UNEVALUATED, "cause": cause}
            else:
                said = f"{factor:.6g}: {shares}"
                extra = {"value": factor, "level": "info"}
            records.append(
                record(release.name, _tracer(release), said, when=when, **extra)
            )
    if not (lack := lacking(rows)):
        try:
            _write_factor_table(path, rows)
        except OSError as exc:
            why = f"the table cannot be written: {exc}{kept}"
            return [*records, fault("", "(all)", why)]
    if not records:
        said = "not applicable: no release has begun by the time of any restart read"
        records.append(
            record(
                "",
                "(all)",
                said + (kept if lack else ""),
                level=UNEVALUATED,
                cause=NOT_DUE,
            )
        )
    elif lack:
        records.append(fault("", "(all)", f"{lack}{kept}"))
    return records


# -- the late days ------------------------------------------------------------------------


@dataclass
class _Factors:
    """The tables of :func:`surface_factor`: each release's factor by restart time."""

    # (release, tracer): [(restart time, factor or NaN)]
    rows: dict[tuple[str, str], list[tuple[np.datetime64, float]]]
    missing: list[str]  # what was named and is not there
    definitions: set[tuple[float, float]]  # each (shallow, least_share)


def _read_factors(factors: str | Path | Sequence[str | Path]) -> _Factors:
    """Read the tables, raising for a file that is not one or tables that disagree."""
    items = [factors] if isinstance(factors, (str, Path)) else list(factors)
    paths: dict[Path, None] = {}
    missing = []
    for item in items:
        path = Path(item).expanduser()
        found = [path] if path.exists() else map(Path, sorted(glob.glob(str(path))))
        found = [p.resolve() for p in found]
        if not found:
            missing.append(str(path))
        paths.update(dict.fromkeys(found))
    rows: dict[tuple[str, str], list[tuple[np.datetime64, float]]] = {}
    definitions = set()
    for path in paths:
        if not _is_factor_table(path):
            raise ValueError(f"{str(path)!r} is not a table of surface factors")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        for row in frame.to_dict("records"):
            definitions.add((float(row["shallow"]), float(row["least_share"])))
            rows.setdefault((row["release"], row["tracer"]), []).append(
                (
                    np.datetime64(row["time"], "s"),
                    float(row["factor"]) if row["factor"] else np.nan,
                )
            )
    if len(definitions) > 1:
        raise ValueError(
            "the tables of factors were made with different shallow or least_share "
            f"({', '.join(f'{a:g} and {b:g}' for a, b in sorted(definitions))})"
        )
    return _Factors(rows, missing, definitions)


@dataclass
class _Count:
    """One release's days so far."""

    release: Any
    tracer: str
    start: np.datetime64
    added: Any  # what the forcing adds to that tracer
    # its restarts since it began: (time, factor, whether it is the stand-in)
    restarts: list[tuple[np.datetime64, float, bool]]
    end: np.datetime64 | None = None  # of the last window counted
    windows: int = 0
    days: float = 0.0
    silent: float = 0.0
    slow: float = 0.0
    late: float = 0.0
    above: float = 0.0  # of late, what the windows above 0 add
    below: float = 0.0  # and those below 0
    # the windows that have late days: (end, middle, late days, their share of a day)
    late_windows: list[tuple] = field(default_factory=list)
    largest: dict[str, tuple[float, str]] = field(default_factory=dict)
    factors: list[float] = field(default_factory=list)  # of the windows that count
    stood_in: int = 0
    problem: str = ""

    def factor(self, begin: np.datetime64, end: np.datetime64, unread: float) -> tuple:
        """Return a window's factor, never under 1, and whether it is the stand-in.

        The larger of the factors at the restart before the window and the one after it,
        and of any inside it.
        """
        before = [r for r in self.restarts if r[0] <= begin + _JOIN]
        rest = self.restarts[len(before) :]
        inside = [r for r in rest if r[0] < end - _JOIN]
        after = rest[len(inside) :]
        near = [*before[-1:], *inside, *after[:1]]
        if not near:
            return max(unread, 1.0), True
        # of two alike, the one that was read
        _, value, stand_in = max(near, key=lambda r: (r[1], not r[2]))
        return max(value, 1.0), stand_in

    def add(
        self,
        begin: np.datetime64,
        end: np.datetime64,
        shares: tuple[float, float],
        unread: float,
    ) -> None:
        length = float((end - begin) / _DAY)
        silent, slow = shares
        self.windows += 1
        self.days += length
        self.silent += silent * length
        self.slow += slow * length
        date = str(cdr_lite._middle(begin, end))
        for kind, share in (("silent", silent), ("slow", slow)):
            if share and abs(share) > abs(self.largest.get(kind, (0.0,))[0]):
                self.largest[kind] = share, date
        if silent or slow:
            factor, stand_in = self.factor(begin, end, unread)
            late = factor * (silent + slow) * length
            self.late += late
            self.above += max(late, 0.0)
            self.below += min(late, 0.0)
            self.factors.append(factor)
            self.stood_in += stand_in
            if late:
                middle = cdr_lite._middle(begin, end)
                self.late_windows.append(
                    (end.astype("datetime64[s]"), middle, late, late / length)
                )


def _rises(table: Any, j: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the windows that end after a release's start, and its rise per day in each.

    A window is given by its end. The rise is that of the efficiency since the window
    before, from 0 at the start.
    """
    days = table["days_since_start"].values[j]
    after = days > 0
    days, value = days[after], table["efficiency"].values[j][after]
    if not np.isfinite(value).all():
        raise ValueError("what was added adds up to 0 in some window")
    rise = np.diff(value, prepend=0.0) / np.diff(days, prepend=0.0)
    return table["time"].values[after].astype("datetime64[s]"), rise


def _steepest(table: Any, j: int) -> tuple[float, str]:
    """Return the largest rise per day of a release's efficiency, and its date.

    0 if it never rises.
    """
    ends, rise = _rises(table, j)
    k = int(np.argmax(rise))
    if not rise[k] > 0:
        return 0.0, ""
    return float(rise[k]), str(ends[k])


def _by_day(
    count: _Count, table: Any, j: int, signs_apart: bool, steepest: float
) -> dict[str, dict[str, Any]]:
    """Return the value and message of each of a release's :data:`_BY_DAY_CHECKS`.

    ``steepest`` is its ``late_efficiency``. Raises when the efficiency lacks a window
    that has late days.
    """
    rises = dict(zip(*_rises(table, j)))
    # the sums window by window, for days above and below 0
    above, below = [0.0], [0.0]
    dates, months = [""], {}
    for end, middle, late, _ in count.late_windows:
        if end not in rises:
            raise ValueError(
                f"the efficiency has no window that ends at {end}, which has late days"
            )
        cost = late * rises[end]
        above.append(above[-1] + (cost if late > 0 else 0.0))
        below.append(below[-1] + (cost if late < 0 else 0.0))
        dates.append(str(end))
        months[str(middle)[:7]] = months.get(str(middle)[:7], 0.0) + late
    basis, size = "each window's late days times the rise per day in it, summed", ""
    sums = [np.add(above, below)]
    if signs_apart:
        sums = [np.array(above), np.array(below)]
        basis = f"the larger in size, for days above and below 0, of {basis}"
    total = max((s[-1] for s in sums), key=abs)
    if total < 0:
        size = "; the sum is below 0, and its size is given"
    if count.below:
        size += (
            f"; the windows with late days above 0 cost {above[-1]:.6g}, those with "
            f"days below 0 {below[-1]:.6g}"
        )
    part, k = np.unravel_index(np.argmax(np.abs(sums)), np.shape(sums))
    largest, date = float(total), dates[-1]
    if abs(sums[part][k]) > abs(total) * (1 + 1e-9):
        largest, date = float(sums[part][k]), dates[k]
        size += (
            "; this is the sum at the end of the output, and it was largest in size, "
            f"{largest:.6g}, at {date}: take that for the curve there"
        )
    fullest = max(count.late_windows, key=lambda w: w[3], default=("", "", 0.0, 0.0))
    most = max(float(fullest[3]), 0.0)
    dense = (
        f"at most {most:.3g} late days a day (from about 0.5 on, such days can cost "
        "more than twice what they are charged); "
        if most > 0
        else ""
    )
    by_month = ", ".join(f"{month} {late:.6g}" for month, late in months.items())
    said = (
        f"the efficiency may read about {abs(total):.6g} too "
        f"{'high' if total < 0 else 'low'} (estimated: {basis}{size}); "
        f"{dense}late_efficiency, with every late day at the steepest rise, is {steepest:.6g}; "
        f"late days by month: {by_month or 'none'}"
    )
    said_largest = (
        "the sum behind late_efficiency_by_day was 0 at the end of every window"
    )
    if largest:
        said_largest = (
            f"the sum behind late_efficiency_by_day was largest in size, {largest:.6g}, at "
            f"{date}: the efficiency may read about {abs(largest):.6g} too "
            f"{'high' if largest < 0 else 'low'} there (an estimate)"
        )
    said_most = "no window has late days above 0"
    if most:
        said_most = f"at most {most:.6g} late days a day, in the window to {fullest[0]}"
    fields = ((float(abs(total)), said), (largest, said_largest), (most, said_most))
    return {
        check: {"value": value, "message": message}
        for check, (value, message) in zip(_BY_DAY_CHECKS, fields, strict=True)
    }


def _listed(t: np.datetime64, times: Any) -> bool:
    """Whether ``t`` is one of ``times``."""
    return any(abs(t - u) <= _JOIN for u in times)


class _Sensitivities:
    """The records of the ``_cdrgas`` files by window, read one window at a time."""

    def __init__(self, files: Any, cells: Any, slow_above: float) -> None:
        self.cells = cells
        self.slow_above = slow_above
        self.records: dict[tuple[Any, Any], list[tuple[Any, int]]] = {}
        self.instants = 0  # records that are not window means, which are not used
        for file in cdr_lite._scan_all(
            cdr_lite._find(files, "cdrgas"), cells.wet.shape
        ):
            if missing := [n for n in cdr_lite._REPEATED if n not in file.variables]:
                raise ValueError(f"{file.path.name} has no {', '.join(missing)}")
            for i, window in enumerate(zip(file.begin, file.end)):
                if window[1] <= window[0]:  # at an instant: the window of no output
                    self.instants += 1
                    continue
                self.records.setdefault(window, []).append((file, i))

    def read(self, window: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Return the silent, slow and faulty cells of a window, and how many copies.

        A cell is of a kind if it is so in any copy; a silent one is not faulty.
        """
        inside = self.cells.inside
        silent, slow, faulty = (np.zeros(inside.sum(), bool) for _ in range(3))
        copies = self.records[window]
        for file, i in copies:
            with cdr_lite._open(file.path, "output file") as ds:
                zero = np.ones(len(silent), bool)
                bad = np.zeros(len(silent), bool)
                for name in cdr_lite._REPEATED:
                    values, none = cdr_lite._sensitivity(ds, name, i, inside)
                    zero &= values == 0
                    bad |= none
                    if name == "ddic_dco2":
                        slow |= ~none & (values > self.slow_above)
                silent |= zero
                faulty |= bad & ~zero
        return silent, slow, faulty, len(copies)


def late_days(
    files: str | Path | Sequence[str | Path],
    sensitivities: str | Path | Sequence[str | Path],
    grid: str | Path,
    forcing: str | Path,
    factors: str | Path | Sequence[str | Path],
    restarts: Sequence[Any],
    *,
    slow_above: float,
    unread_factor: float,
    time_interpolation: bool = False,
    time_step: float = cdr_lite._TIME_STEP,
    signs_apart: bool = False,
    by_day: bool = False,
) -> CheckResult:
    """Count the days each release exchanged gas late, and what that can cost.

    For a suite's ``check:`` page. In each window of the output (a day), the share of a
    release's depth-integrated tracer (``int_z_<tracer>`` times cell area) that lies in
    *silent* cells (both sensitivities exactly 0) and in *slow* ones (a usable
    ``ddic_dco2`` above ``slow_above``) is taken from the sensitivity record with the same
    averaging window. A share times the window's length in days, summed over the windows
    that end after the release begins, is its days in those cells. Each day is then
    multiplied by its factor: the larger of the factors at the restart before it and the
    restart after it, never under 1.

    Parameters
    ----------
    files
        The run's ``_cdrtrc`` window means, with the gas exchange and the depth integrals.
    sensitivities
        The ``_cdrgas`` files the run read.
    grid
        The run's ROMS grid file.
    forcing
        The run's CDR forcing file.
    factors
        Tables of :func:`surface_factor`: a path, a glob pattern, or a list of them, which
        may be empty. One that is not there stands for restarts that were not read.
    restarts
        The times of all the restarts the run wrote, whether read or not. A time that
        only a table holds counts as if it were listed.
    slow_above
        A value of ``ddic_dco2`` above which a cell is slow, as
        :func:`~ocean_metrics.cdr_lite.sensitivities` takes it.
    unread_factor
        The factor of a restart that has none: it is in no table, or could not be
        evaluated there. It stands for every day of a release with no restart since it
        began.
    time_interpolation, time_step
        Those of :func:`~ocean_metrics.cdr_lite.release_efficiency`.
    signs_apart
        The late days are the sum of days above 0 and days below 0 (a tracer below 0),
        which cancel. With ``True``, ``late_efficiency`` is instead the larger in size
        of those two parts times the steepest rise. Days of opposite sign within one
        window still cancel. Every other record is the same, but for
        the sum of ``by_day``, which takes its two parts apart too.
    by_day
        With ``True``, each release also has ``late_efficiency_by_day``, which charges
        the late days of each window with the rise of the release's efficiency in that
        window, not with the steepest, and the two numbers needed to read it,
        ``late_efficiency_by_day_largest`` and ``most_late_days_a_day``. Every other
        record is the same.

    Returns
    -------
    CheckResult
        For each release, all ``info``: ``cdr_lite.silent_days.<release>`` and
        ``cdr_lite.slow_days.<release>``; ``cdr_lite.late_days.<release>``, the days of
        both with their factors; ``cdr_lite.steepest_rise.<release>``, the largest rise
        of its efficiency in a day; and ``cdr_lite.late_efficiency.<release>``, the size
        of the late days times that rise: an estimate, not a bound, of how much too low
        the efficiency may read because of them (with ``signs_apart``, see there). Then
        ``cdr_lite.late_days_read``, what was read; it is ``unevaluated`` (``fault``) if a
        cell of a sensitivity record used is faulty, or a read failed in a window.
        The table has one row for each release.

        With ``by_day``, each release has three more ``info`` records. The first is
        ``cdr_lite.late_efficiency_by_day.<release>``, also a column of the table: the
        size of the sum, over the windows, of the window's late days times the rise per
        day of the efficiency in that window, also where it is negative (with
        ``signs_apart``, the larger in size of the sums over the windows with days above
        0 and below 0). It too is an estimate, not a bound. Its message gives
        ``late_efficiency`` and the late days by the month of each window's middle. Then
        ``cdr_lite.late_efficiency_by_day_largest.<release>``, that sum where it was
        largest in size at the end of any window, with its sign (above 0: the efficiency
        may read too low there), or the sum at the end if it was never larger; the
        message gives the date. Then
        ``cdr_lite.most_late_days_a_day.<release>``, the most late days a day of any
        window with days above 0, and 0 if there is none. All three are ``unevaluated``
        wherever ``late_efficiency`` is, and with the cause ``fault`` if the efficiency
        lacks a window that has late days.

        A release whose days cannot be counted from some date on is ``unevaluated`` in
        all five (eight with ``by_day``), with the cause ``fault``; one that has not
        begun by the last window, with ``not_due``. Where the efficiency cannot be
        evaluated, only the last two are (five with ``by_day``).
        A read that fails in a window is such a date for the releases read there; a depth
        integral or gas exchange that cannot be read also costs every release its
        ``steepest_rise``, ``late_efficiency`` and what ``by_day`` adds, for the
        efficiency is read as a whole. All records are ``unevaluated`` only for what is
        found before the first window: the grid, the forcing, the tables, and the look
        through the files.

    Raises
    ------
    ValueError
        If ``slow_above``, ``unread_factor``, ``restarts``, ``time_step``,
        ``signs_apart`` or ``by_day`` is wrong. A file that cannot be used does not raise.
    """
    if not isinstance(signs_apart, bool):
        raise ValueError(f"signs_apart: give true or false, not {signs_apart!r}")
    if not isinstance(by_day, bool):
        raise ValueError(f"by_day: give true or false, not {by_day!r}")
    checks, columns = _CHECKS, list(_COLUMNS)
    if by_day:
        checks = (*_CHECKS, *_BY_DAY_CHECKS)
        columns.insert(columns.index("problem"), "late_efficiency_by_day")
    slow_above = cdr_lite._positive("slow_above", slow_above)
    unread_factor = cdr_lite._positive("unread_factor", unread_factor)
    if isinstance(restarts, str) or not isinstance(restarts, Sequence):
        raise ValueError(f"restarts: give a list of times, not {restarts!r}")
    written = sorted({cdr_lite_budget._moment(t, "restarts") for t in restarts})
    step = cdr_lite._seconds(time_step)
    source = cdr_lite._name_files(files)

    def record(check: str, quantity: str, message: str, **fields: Any) -> CheckRecord:
        return CheckRecord(
            id=f"cdr_lite.{check}",
            source=source,
            quantity=quantity,
            message=message,
            **fields,
        )

    def unread(why: Exception) -> CheckResult:
        said = f"could not evaluate: {why}"
        fault = {"level": UNEVALUATED, "cause": FAULT}
        return CheckResult(
            [record(c, "(all)", said, **fault) for c in (*checks, "late_days_read")]
        )

    try:
        cells = cdr_lite._read_grid(grid)
        scanned = cdr_lite._scan_all(cdr_lite._find(files, "cdrtrc"), cells.wet.shape)
        if instant := [f.path.name for f in scanned if not f.averaged]:
            raise ValueError(f"{instant[0]} holds instantaneous records")
        if any((f.end <= f.begin).any() for f in scanned):
            raise ValueError("a record's averaging window has no length")
        times, releases = cdr_lite._read_forcing(forcing, scanned)
        given = _read_factors(factors)
        gas = _Sensitivities(sensitivities, cells, slow_above)
    except (OSError, ValueError) as exc:
        return unread(exc)

    table = causes = None
    no_efficiency = ""
    try:
        table, causes = cdr_lite._evaluate(
            files,
            grid,
            forcing,
            time_interpolation=time_interpolation,
            time_step=step,
        )
    except (OSError, ValueError) as exc:
        no_efficiency = str(exc)

    in_tables = sorted({t for found in given.rows.values() for t, _ in found})
    alone = [t for t in in_tables if not _listed(t, written)]
    written = sorted([*written, *alone])  # those count as listed ones
    counts: dict[int, _Count] = {}
    stood_in = 0
    for j, release in enumerate(releases):
        if not release.fed:
            continue
        start, alk, dic = _began(release, times, time_interpolation)
        tracer = _tracer(release)
        rows = given.rows.get((release.name, tracer), [])
        at = []
        for t in written:
            if not _has_begun(start, t):
                continue
            here = [v for when, v in rows if abs(when - t) <= _JOIN]
            read = [v for v in here if np.isfinite(v)]
            at.append((t, max(read) if read else unread_factor, not read))
            stood_in += not read
        added = dic if tracer == release.dic else alk
        counts[j] = _Count(release, tracer, start, added, at)

    area = cells.area[cells.inside]
    began = scanned[0].begin[0]
    matched = windows = faulty = 0
    faulty_at = ""
    failed: list[str] = []  # the windows in which a read failed
    for file in scanned:
        for i, (begin, end) in enumerate(zip(file.begin, file.end)):
            active = []
            for count in counts.values():
                if count.problem or end <= count.start:
                    continue
                if count.end is None and begin > count.start + _JOIN:
                    count.problem = (
                        f"it began at {count.start}, before the output at {begin}"
                        if begin == began
                        else f"there is a gap in the output before {begin}"
                    )
                elif count.end is not None and begin > count.end + _JOIN:
                    count.problem = f"the output has a gap from {count.end} to {begin}"
                elif count.end is not None and begin < count.end - _JOIN:
                    count.problem = f"the output windows overlap at {begin}"
                elif (begin, end) not in gas.records:
                    count.problem = (
                        f"no sensitivity record has the window {begin} to {end}"
                    )
                else:
                    active.append(count)
            if not active:
                continue
            try:
                with cdr_lite._open(file.path, "output file") as ds:
                    silent, slow, bad, copies = gas.read((begin, end))
                    windows += 1
                    matched += copies
                    if bad.any():
                        faulty += int(bad.sum())
                        if not faulty_at:
                            row, col = (
                                n[np.argmax(bad)] for n in np.nonzero(cells.inside)
                            )
                            faulty_at = (
                                f"row {row}, column {col} (counted from 0) in the window "
                                f"that starts at {begin}"
                            )
                    # silent in one copy and slow in another: counted in both
                    for count in active:
                        count.end = end
                        name = f"int_z_{count.tracer}"
                        if name not in file.variables:
                            count.problem = (
                                f"{file.path.name} has no {name} (window from {begin})"
                            )
                            continue
                        values = np.asarray(ds[name].isel(time=i).values)[cells.inside]
                        if unusable(values).any():
                            count.problem = (
                                f"{name} is not finite, or is a fill, in the window that "
                                f"starts at {begin}"
                            )
                            continue
                        values = values.astype("float64") * area
                        total = float(values.sum())
                        shares = 0.0, 0.0
                        if total:
                            shares = tuple(
                                float(values[kind].sum()) / total
                                for kind in (silent, slow)
                            )
                        else:
                            # as for the efficiency: what is added in the last step
                            # of a window may not be in the model yet
                            taken = max(end - np.timedelta64(int(step), "s"), begin)
                            seconds = (taken - times[0]) / np.timedelta64(1, "s")
                            if count.added.total(np.array(seconds)) != 0:
                                count.problem = (
                                    f"{name} adds up to exactly 0 in the window that "
                                    f"starts at {begin}, after the release began"
                                )
                                continue
                        count.add(begin, end, shares, unread_factor)
            except (OSError, ValueError) as exc:  # it names the file
                failed.append(f"{begin} to {end}")
                for count in active:
                    count.problem = f"a read failed in the window {failed[-1]}: {exc}"

    last = max(f.end.max() for f in scanned)
    records, rows = [], []
    for j, release in enumerate(releases):
        count = counts.get(j)
        tracer = _tracer(release)
        row: dict[str, Any] = {
            "release": release.name,
            "tracer": tracer,
            "until": str(last),
        }
        rows.append(row)
        if count:
            row["release_start"] = str(count.start)
        found: dict[str, dict[str, Any]] = {}
        problem, cause = "", FAULT
        if not count:
            problem = release.problem
            cause = causes[j] if causes else None
        elif count.problem:
            problem = count.problem
        elif count.start >= last:
            problem = (
                f"the release begins at {count.start}, and the output ends at {last}"
            )
            cause = NOT_DUE
        if problem:
            row["problem"] = problem
            said = "not yet due" if cause == NOT_DUE else "could not evaluate"
            for check in checks:
                found[check] = {
                    "message": f"{said}: {problem}",
                    "level": UNEVALUATED,
                    "cause": cause,
                }
        else:
            when = f"{pd.Timestamp(count.start).isoformat()}/{pd.Timestamp(last).isoformat()}"
            over = (
                f"over {count.days:g} day(s), {count.windows} window(s) from the "
                "release's start"
            )
            for kind, total in (("silent", count.silent), ("slow", count.slow)):
                share, date = count.largest.get(kind, (0.0, ""))
                row[f"{kind}_days"] = total
                row[f"largest_{kind}_share"] = share
                row[f"largest_{kind}_date"] = date
                most = (
                    f"the largest share of a day is {share:.6g}, on {date}"
                    if date
                    else "no day has any share there"
                )
                found[f"{kind}_days"] = {
                    "message": f"{total:.6g} day(s) in {kind} cells, {over}; {most}",
                    "value": total,
                }
            row["late_days"] = count.late
            row["stand_in_windows"] = count.stood_in
            used = "no window has any tracer in such cells"
            if count.factors:
                low, high = min(count.factors), max(count.factors)
                row["factor_smallest"], row["factor_largest"] = low, high
                used = (
                    f"the factor was {low:.6g} to {high:.6g} on the "
                    f"{len(count.factors)} window(s) that count, on {count.stood_in} of "
                    f"them the stand-in {unread_factor:g}"
                )
            signs = ""
            if count.below:
                signs = (
                    f" (days above 0 add up to {count.above:.6g}, days below 0 to "
                    f"{count.below:.6g})"
                )
            found["late_days"] = {
                "message": f"{count.late:.6g} day(s) with their factors{signs}, {over}; "
                f"{used}",
                "value": count.late,
            }
            why, its_cause = no_efficiency, FAULT
            if not why:
                why, its_cause = str(table["problem"].values[j]), causes[j]
            if not why:
                try:
                    rise, date = _steepest(table, j)
                except ValueError as exc:
                    why, its_cause = str(exc), None
            if why:
                row["problem"] = why
                for check in checks[checks.index("steepest_rise") :]:
                    found[check] = {
                        "message": f"could not evaluate: {why}",
                        "level": UNEVALUATED,
                        "cause": its_cause,
                    }
            else:
                if signs_apart:
                    cost = max(count.above, abs(count.below)) * rise
                else:
                    cost = abs(count.late) * rise
                row["steepest_rise"], row["steepest_rise_date"] = rise, date
                row["late_efficiency"] = cost
                found["steepest_rise"] = {
                    "message": f"the efficiency rose at most {rise:.6g} in a day"
                    + (f", to {date}" if date else ": it never rose"),
                    "value": rise,
                }
                basis, size = "the late days", ""
                if signs_apart:
                    basis = "the larger in size of the days above 0 and those below 0,"
                    if count.above and count.below:
                        size = (
                            f"; days above 0 add up to {count.above:.6g}, days below "
                            f"0 to {count.below:.6g}"
                        )
                elif count.late < 0:
                    size = "; the late days add up to below 0, and their size is taken"
                found["late_efficiency"] = {
                    "message": f"the efficiency may read up to {cost:.6g} too low "
                    f"(estimated: {basis} times the steepest rise{size})",
                    "value": cost,
                }
                if by_day:
                    try:
                        added = _by_day(count, table, j, signs_apart, cost)
                    except ValueError as exc:
                        row["problem"] = str(exc)
                        for check in _BY_DAY_CHECKS:
                            found[check] = {
                                "message": f"could not evaluate: {exc}",
                                "level": UNEVALUATED,
                                "cause": FAULT,
                            }
                    else:
                        found |= added
                        row["late_efficiency_by_day"] = added["late_efficiency_by_day"][
                            "value"
                        ]
            for fields in found.values():
                fields.setdefault("level", "info")
                fields["when"] = when
        records += [
            record(f"{check}.{release.name}", tracer, **found[check])
            for check in checks
        ]

    seen = [t for t in written if any(_has_begun(c.start, t) for c in counts.values())]
    read = sum(_listed(t, in_tables) for t in seen)
    said = (
        f"{windows} window(s) counted with {matched} sensitivity record(s); "
        f"{len(seen)} restart(s) expected since a release began, {read} of them in the "
        f"tables; {stood_in} factor(s) of a release at a restart stood in for"
    )
    if given.missing:
        said += f". Not there: {', '.join(given.missing)}"
    if alone:
        said += (
            f". {len(alone)} time(s) are in the tables alone, the first {alone[0]}: "
            "they count as if they were listed"
        )
    if gas.instants:
        said += (
            f". {gas.instants} record(s) at an instant in the sensitivity files were "
            "not used"
        )
    fields: dict[str, Any] = {"value": windows, "level": "info"}
    wrong = []
    if faulty:
        wrong.append(
            f"{faulty} cell(s) of the sensitivity records used are faulty (unusable "
            f"and not silent), so their exchange is not known; one is at {faulty_at}"
        )
    if failed:
        wrong.append(f"a read failed in {len(failed)} window(s), the first {failed[0]}")
    if wrong:
        said = f"could not evaluate: {'; '.join(wrong)}. {said}"
        fields = {"level": UNEVALUATED, "cause": FAULT}
    records.append(record("late_days_read", "(all)", said, **fields))
    return CheckResult(records, table=pd.DataFrame(rows, columns=columns))
